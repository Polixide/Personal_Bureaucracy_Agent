"""The agent plans the next steps (src/agent/planner.py): the model orders code's candidates, code verifies."""
from datetime import date

import pytest

from src.agent.briefing import build_briefing
from src.agent.gate1 import build_gate_context
from src.agent.planner import agent_plan, candidates_for_model, plan_key, plan_messages
from src.pack import load_pack
from src.rules import evaluate_rules
from src.tools.common import ToolContext
from src.twin import service
from src.twin.store import TwinStore
from tests.fakes import ScriptedBackend

PACK = load_pack("ikamet_first")
USER = "planner-user"


@pytest.fixture()
def case(tmp_path):
    """A case with a failing passport rule and many open questions: several candidate steps."""
    with TwinStore(tmp_path / "twin.sqlite") as store:
        store.set_active_procedure(USER, PACK.id)
        service.record_app_value(store, PACK, USER, "passport_expiry_date", "2027-07-15")
        service.record_app_value(store, PACK, USER, "requested_permit_end_date", "2027-06-01")
        ctx = ToolContext(store=store, packs={PACK.id: PACK}, user_id=USER, today=date(2026, 11, 28),
                          procedure_id=PACK.id)
        view = ctx.view()
        briefing = build_briefing(PACK, [], [], view, evaluate_rules(PACK, view.fact_map()))
        yield briefing, build_gate_context(ctx)


def test_the_model_sees_opaque_ids_and_no_code_order(case):
    briefing, _ = case
    candidates = candidates_for_model(briefing.steps)
    assert candidates[0]["id"] == "S1" and len(candidates) >= 3
    assert '"steps"' not in plan_messages(briefing)[1]["content"]           # the code's order is not suggested


def test_the_agents_order_and_words_are_used(case):
    briefing, gate = case
    reply = {"summary": "Your passport ends too early; let us fix that first.",
             "steps": [{"id": "S3", "why": "It unblocks two questions.", "say": "Do you have your student certificate?"},
                       {"id": "S1", "why": "This blocks the application.", "say": "Your passport must be renewed."}]}
    plan = agent_plan(ScriptedBackend([reply]), briefing, gate, "gpt-test")
    assert plan.by == "agent" and plan.model == "gpt-test" and plan.summary.startswith("Your passport")
    assert plan.steps[0] == briefing.steps[2].model_copy(update={"why": "It unblocks two questions.",
                                                                 "say": "Do you have your student certificate?",
                                                                 "by": "agent"})
    assert plan.steps[1].ref == briefing.steps[0].ref and plan.steps[1].by == "agent"
    assert len(plan.steps) == len(briefing.steps)                          # nothing lost: the rest follows


def test_unknown_ids_and_repeats_are_dropped(case):
    briefing, gate = case
    reply = {"summary": "", "steps": [{"id": "S99"}, {"id": "S2"}, {"id": "S2"}]}
    plan = agent_plan(ScriptedBackend([reply]), briefing, gate)
    assert plan.steps[0].ref == briefing.steps[1].ref and [s.ref for s in plan.steps].count(briefing.steps[1].ref) == 1


def test_words_that_fail_gate1_are_replaced_by_the_code_title(case):
    briefing, gate = case
    reply = {"summary": "Your permit has been approved.",
             "steps": [{"id": "S1", "why": "Submit before 2031-01-01.", "say": "Your application was submitted."}]}
    plan = agent_plan(ScriptedBackend([reply]), briefing, gate)
    assert plan.by == "agent" and plan.summary == "" and plan.steps[0].why == "" and plan.steps[0].say == ""


def test_without_a_usable_model_the_plan_is_the_code_order(case):
    briefing, gate = case
    plan = agent_plan(ScriptedBackend(["not json", "still not json"]), briefing, gate)
    assert plan.by == "code" and plan.steps == briefing.steps and plan.error
    nothing_valid = agent_plan(ScriptedBackend([{"summary": "", "steps": [{"id": "S99"}]}]), briefing, gate)
    assert nothing_valid.by == "code" and nothing_valid.steps == briefing.steps


def test_the_plan_is_asked_again_only_when_the_case_or_the_model_changes(case):
    briefing, _ = case
    assert plan_key(briefing, "gpt") == plan_key(briefing, "gpt")
    assert plan_key(briefing, "gpt") != plan_key(briefing, "qwen")
    shorter = briefing.model_copy(update={"steps": briefing.steps[1:]})
    assert plan_key(shorter, "gpt") != plan_key(briefing, "gpt")


# ------------------------------------------------- tools and done steps (2026-11-30) --
def reminder(field: str = "passport_expiry_date"):
    from src.agent.actions import Suggestion
    return Suggestion(tool="create_ics", label=f"Calendar: {field}", why="A reminder.",
                      args={"title": "Reminder", "date_field": field, "description": "From your file."})


def test_the_agent_names_the_tool_it_would_use_and_code_gives_its_arguments(case):
    briefing, gate = case
    reply = {"summary": "", "steps": [{"id": "S1", "tool": "T1", "say": "I can put the date in your calendar."},
                                      {"id": "S2", "tool": "T9"}]}
    plan = agent_plan(ScriptedBackend([reply]), briefing, gate, tools=[reminder()])
    assert plan.steps[0].tool == "create_ics" and plan.steps[0].tool_args["date_field"] == "passport_expiry_date"
    assert plan.steps[1].tool == ""                                        # an unknown tool id is dropped
    assert '"TOOLS"' in plan_messages(briefing, [reminder()])[1]["content"]


def test_a_tool_already_waiting_for_approval_is_not_offered_again(case):
    briefing, gate = case
    waiting = reminder().model_copy(update={"pending": True})
    reply = {"summary": "", "steps": [{"id": "S1", "tool": "T1"}]}
    assert agent_plan(ScriptedBackend([reply]), briefing, gate, tools=[waiting]).steps[0].tool == ""


def test_a_step_the_file_shows_done_is_proposed_only_with_evidence(tmp_path):
    from src.twin.models import TwinDocument
    with TwinStore(tmp_path / "twin.sqlite") as store:
        store.set_active_procedure(USER, PACK.id)
        ctx = ToolContext(store=store, packs={PACK.id: PACK}, user_id=USER, today=date(2026, 11, 28),
                          procedure_id=PACK.id)
        view = ctx.view()
        form = TwinDocument(doc_id="d1", file_path="form.pdf", status="analyzed", doc_type="ikamet_application_form")
        briefing = build_briefing(PACK, [form], [], view, evaluate_rules(PACK, view.fact_map()))
        gate = build_gate_context(ctx)
    assert list(briefing.maybe_done) == ["official_application"]          # the printed form exists: it looks done
    reply = {"summary": "", "steps": [{"id": "S1"}], "looks_done": ["D1", "D7"]}
    assert agent_plan(ScriptedBackend([reply]), briefing, gate).looks_done == ["official_application"]
    reply = {"summary": "", "steps": [{"id": "S1"}], "looks_done": []}
    assert agent_plan(ScriptedBackend([reply]), briefing, gate).looks_done == []   # the agent does not agree


def test_without_the_agent_the_deadline_reminder_goes_with_the_official_step(tmp_path):
    from src.agent.planner import code_plan
    with TwinStore(tmp_path / "twin.sqlite") as store:
        store.set_active_procedure(USER, PACK.id)
        for field, value in {"latest_entry_date": "2026-09-10", "nationality": "Italian"}.items():
            service.record_app_value(store, PACK, USER, field, value)
        ctx = ToolContext(store=store, packs={PACK.id: PACK}, user_id=USER, today=date(2026, 11, 28),
                          procedure_id=PACK.id)
        view = ctx.view()
        briefing = build_briefing(PACK, [], [], view, evaluate_rules(PACK, view.fact_map()))
    deadline = briefing.current.deadline_field
    plan = code_plan(briefing, [reminder("passport_expiry_date"), reminder(deadline)])
    do = next(step for step in plan.steps if step.kind == "do")
    assert do.tool == "create_ics" and do.tool_args["date_field"] == deadline == "legal_stay_expiry_date"
