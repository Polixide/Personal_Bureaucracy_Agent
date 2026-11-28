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
