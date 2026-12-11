"""app.py: pure helpers, and headless runs of the real page with Streamlit's AppTest.

The agent is replaced by a fake (no model call); everything else (Twin, rules, sandbox, approval) is real.
"""
import sys
from datetime import date, datetime, timezone

import pytest
from streamlit.testing.v1 import AppTest

import app
import config
import src.agent.chat as chat
import src.agent.orchestrator as orchestrator
from src.agent.briefing import build_briefing
from src.agent.chat import ChatReply
from src.agent.answer import AgentResult, FinalAnswer, NextAction
from src.pack import load_all_packs, load_pack
from src.rules import evaluate_rules
from src.sandbox.mock_world import simulate
from src.twin import service
from src.twin.facts import build_view
from src.twin.models import ChatMessage, RunRecord, RunRuleResult, TwinDocument
from src.twin.store import TwinStore

IKAMET = load_pack("ikamet_first")
APP_FILE = str(config.PROJECT_ROOT / "app.py")


# ---------------------------------------------------------- pure helpers --
def test_save_upload_uses_content_names_inside_the_project():
    folder = config.PROJECT_ROOT / ".test-temp" / "uploads"
    path = app.save_upload("../../evil name.PDF", b"%PDF-1.4 synthetic", "u", folder)
    assert path.parent == folder.resolve() and path.suffix == ".pdf" and ".." not in path.name
    assert path == app.save_upload("other.pdf", b"%PDF-1.4 synthetic", "u", folder)


@pytest.mark.parametrize("name,content,user", [("a.exe", b"x", "u"), ("a.txt", b"", "u")])
def test_save_upload_rejects_bad_files(name, content, user):
    with pytest.raises(ValueError):
        app.save_upload(name, content, user, config.PROJECT_ROOT / ".test-temp" / "uploads")


def test_save_upload_refuses_folders_outside_the_project():
    outside = config.PROJECT_ROOT.parent / "outside_uploads"
    with pytest.raises(ValueError):
        app.save_upload("a.txt", b"x", "u", outside)


@pytest.mark.parametrize("message,expected", [
    ("RapidOCR failed on page 1", "scanned pages"), ("Local Ollama timed out during extraction", "timed out"),
    ("Ollama unavailable: connection refused", "not running"), ("PDF contains no extractable text", "No readable text"),
    ("something else", "could not finish")])
def test_friendly_errors(message, expected):
    assert expected in app.friendly_error(message)


@pytest.mark.parametrize("issue,expected", [
    ("coverage_end_date: value absent from reliable source candidates; discarded", "Could not read the coverage end date"),
    ("holder_name: conflicting values; manual review needed", "holder name is unclear"),
    ("Invalid source_pages discarded", "Invalid source_pages discarded")])
def test_extraction_issues_are_shown_in_plain_words(issue, expected):
    assert expected in app.friendly_issue(issue)


def test_follow_up_goal_keeps_the_original_goal_the_question_and_the_answer():
    text = app.follow_up_goal("I want a permit", "Which permit?", "the first one")
    assert text.splitlines() == ["I want a permit", "You asked: Which permit?", "My answer: the first one"]


def test_step_rows_hide_an_empty_thought_column():
    steps = [{"step": 1, "thought": "", "action": "read_twin", "ok": True, "error": None},
             {"step": 2, "thought": "", "action": "evaluate_rules", "ok": False, "error": "repeated call"}]
    rows = app.step_rows({"steps": steps})
    assert list(rows[0]) == ["step", "tool", "ok"] and rows[1]["ok"] == "❌ repeated call"
    steps[0]["thought"] = "Look at the Twin."
    assert list(app.step_rows({"steps": steps})[0]) == ["step", "thought", "tool", "ok"]


def test_fact_rows_say_where_each_value_came_from():
    with TwinStore(":memory:") as store:
        service.record_app_value(store, IKAMET, "u", "age", 22)
        view = build_view(IKAMET, store.current_facts("u", IKAMET.id), [], date(2026, 11, 18))
    rows = {row["fact"]: row for row in app.fact_rows(view)}
    assert rows["age"]["from"] == "you" and rows["current date"]["from"] == "computed"


def test_rule_line_shows_status_missing_information_and_unverified_label():
    passport = app.in_section(evaluate_rules(IKAMET, {}), "passport_photo")
    assert [r.rule_id for r in passport] == ["R006", "R008", "R009"]
    line = app.rule_line(passport[0])
    assert line.startswith("❔") and "passport expiry date" in line
    unverified = passport[0].model_copy(update={"rule_status": "unverified"})
    assert "(unverified rule)" in app.rule_line(unverified)


def test_guardrail_sections_are_not_shown_as_user_progress():
    ids = [section.id for section in app.user_sections(IKAMET)]
    assert "guardrails" not in ids and ids[0] == "eligibility" and len(ids) == 6


def test_derived_fields_are_asked_through_their_inputs():
    asked = app.askable_fields(IKAMET, ["planned_stay_months", "student_certificate_present", "age"])
    assert asked == ["program_start_date", "program_end_date", "age"]


def test_documents_that_would_answer_missing_fields_are_suggested():
    suggested = app.documents_for(IKAMET, ["student_certificate_present", "insurance_end_date"])
    assert any("Student certificate" in text for text in suggested)
    assert "Health insurance policy or certificate" in suggested


def test_field_question_falls_back_to_a_short_question():
    assert app.field_question(IKAMET, "is_in_turkiye") == "Are you currently in Türkiye?"
    # nationality has its own question since 2026-11-28 (migration_plan 10.12): another field without one
    assert app.field_question(IKAMET, "student_id") == "Student id"
    assert app.field_question(IKAMET, "entry_stamp_present") == "Entry stamp present?"


def test_open_item_count_is_the_number_of_plan_steps_and_grows_with_a_value_to_check():
    # The status bar counts what the To do view lists: the steps of the plan (it used to count every askable field,
    # also those a document upload answers, so the number did not match the list).
    results = evaluate_rules(IKAMET, {})
    with TwinStore(":memory:") as store:
        empty = build_view(IKAMET, [], [], date(2026, 11, 18))
        service.record_statement(store, IKAMET, "u", "age", 22, confirmed=False, source_ref="chat")
        waiting = build_view(IKAMET, store.current_facts("u", IKAMET.id), [], date(2026, 11, 18))
    first = build_briefing(IKAMET, [], [], empty, results)
    second = build_briefing(IKAMET, [], [], waiting, results)
    assert app.open_item_count(first) == len(first.steps)
    assert app.open_item_count(second) == app.open_item_count(first) + 1


def test_sandbox_refusal_is_explained_in_plain_words():
    outcome = simulate(IKAMET, {"current_date": date(2026, 11, 18)}, "official_application")
    lines = app.sandbox_lines(IKAMET, outcome)
    assert lines and all(line.startswith(("Problem:", "Missing for")) for line in lines)
    assert not any("R0" in line for line in lines)



def test_document_checklist_follows_the_twin():
    with TwinStore(":memory:") as store:
        empty = build_view(IKAMET, [], [], date(2026, 11, 18))
        rows = {row["doc_type"]: row["status"] for row in app.checklist_rows(IKAMET, [], empty)}
        assert set(rows.values()) == {"missing"} and len(rows) == len(IKAMET.procedure.documents)
        service.register_upload(store, "u", "doc_1", "x.pdf", IKAMET.id)
        documents = store.list_documents("u")
    pending = app.document_status(IKAMET, [d.model_copy(update={"doc_type": "passport_identity_page"}) for d in documents],
                                  empty, "passport_identity_page")
    assert pending == "ambiguous"


def test_run_labels_are_plain_words():
    assert app.run_label(None) == "Not started"
    assert app.run_label("fallback") == "Answer built from the rules alone"


# ----------------------------------------------------- one run per profile --
def test_second_action_is_refused_while_a_run_holds_the_lock():
    calls = []
    lock = app.profile_lock("guard-busy")
    assert lock.acquire(blocking=False)                 # another tab is mid-run
    try:
        assert app.run_locked("guard-busy", "working", lambda: calls.append(1)) is False
        assert calls == []
    finally:
        lock.release()


def test_lock_is_released_after_success_and_after_failure():
    assert app.run_locked("guard-free", "working", lambda: None) is True
    assert not app.profile_lock("guard-free").locked()

    def failing():
        raise RuntimeError("model down")

    assert app.run_locked("guard-free", "working", failing) is False
    assert not app.profile_lock("guard-free").locked()


def test_profiles_do_not_block_each_other():
    lock = app.profile_lock("guard-a")
    assert lock.acquire(blocking=False)
    try:
        assert app.profile_lock("guard-a") is lock      # same profile, same lock
        assert not app.profile_lock("guard-b").locked()
    finally:
        lock.release()


# ------------------------------------------------------- headless page runs --
@pytest.fixture()
def page_env(tmp_path, monkeypatch):
    """A fresh Twin file and outbox for each page run."""
    database = tmp_path / "twin.sqlite"
    monkeypatch.setattr(config, "DATABASE_PATH", database)
    monkeypatch.setattr(config, "OUTBOX_DIR", tmp_path / "outbox")
    return database


def run_page(view: str | None = None) -> AppTest:
    page = AppTest.from_file(APP_FILE, default_timeout=60)
    if view:
        page.session_state["view"] = view
    return page.run()


def widget(widgets, label):
    """The first widget with this label."""
    return next(w for w in widgets if w.label == label)


def seed(database, procedure_id: str = "ikamet_first", **facts) -> None:
    pack = load_pack(procedure_id)
    with TwinStore(database) as store:
        store.set_active_procedure("demo-user", procedure_id)
        for field, value in facts.items():
            service.record_app_value(store, pack, "demo-user", field, value)


def run_with_provider(provider: str) -> AppTest:
    page = AppTest.from_file(APP_FILE, default_timeout=60)
    page.session_state["provider"] = provider
    return page.run()


def test_openai_without_its_key_warns_and_the_local_model_answers(page_env, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    page = run_with_provider("openai")
    assert not page.exception
    assert any("OPENAI_API_KEY" in warning.value for warning in page.warning)
    assert page.session_state["provider_in_use"] == "ollama"


def test_openai_with_its_key_runs_the_agent_and_offers_cloud_document_reading(page_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    page = run_with_provider("openai")
    assert not page.exception
    assert page.session_state["provider_in_use"] == "openai"
    assert any(toggle.label == "The cloud model also reads my documents" for toggle in page.toggle)
    assert any("OpenAI, cloud" in caption.value for caption in page.caption)


def test_provider_model_and_effort_can_come_from_the_terminal(page_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    monkeypatch.setattr(sys, "argv", ["app.py", "--provider", "openai", "--model", "gpt-test", "--effort", "high"])
    page = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not page.exception
    assert page.session_state["provider_in_use"] == "openai"
    assert any("gpt-test, effort high (OpenAI, cloud)" in caption.value for caption in page.caption)


def test_invalid_terminal_options_are_reported_and_ignored(page_env, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["app.py", "--provider", "ollama", "--effort", "high"])
    page = AppTest.from_file(APP_FILE, default_timeout=60).run()
    assert not page.exception
    assert any("terminal options" in warning.value for warning in page.warning)


def test_the_page_says_who_chose_the_procedure_and_offers_a_way_out(page_env):
    from src.twin.models import Event
    seed(page_env)
    with TwinStore(page_env) as store:
        store.add_event(Event(user_id="demo-user", procedure_id="ikamet_first", kind="procedure_selected",
                              direction="internal", payload={"reason": "you are an exchange student", "by": "agent"}))
    page = run_page()
    assert not page.exception
    assert any("Chosen by the agent" in c.value and "exchange student" in c.value for c in page.caption)
    widget(page.button, "Not this one").click().run()
    with TwinStore(page_env) as store:
        assert store.active_procedure("demo-user") is None


def test_each_document_names_the_official_source_that_asks_for_it():
    spec = next(s for s in IKAMET.procedure.documents if s.doc_type == "declaration_control_document")
    assert [source.source_id for source in app.document_sources(IKAMET, spec)] == ["SAB_EXCHANGE_CURRENT"]


def test_the_now_box_shows_the_step_the_agent_chose_and_why(page_env, monkeypatch):
    import src.llm as llm
    from tests.fakes import ScriptedBackend
    seed(page_env, passport_expiry_date="2027-07-15", requested_permit_end_date="2027-06-01")
    plan = {"summary": "Your passport is the main problem.",
            "steps": [{"id": "S2", "why": "It answers several questions at once.", "say": "Let us start here."}]}
    monkeypatch.setattr(config, "AGENT_PLANNING", "1")
    def fake_backend(*args, **kwargs):
        backend = ScriptedBackend([plan])
        backend.model, backend.effort = "fake-model", ""
        return backend
    monkeypatch.setattr(llm, "agent_backend", fake_backend)
    page = run_page()
    assert not page.exception
    assert any("Your passport is the main problem." in m.value for m in page.markdown)
    assert any("Why now: It answers several questions at once." in c.value for c in page.caption)
    assert any("Planned by the agent" in c.value for c in page.caption)


def test_with_the_local_model_the_plan_is_ordered_by_code_and_says_so(page_env):
    seed(page_env, passport_expiry_date="2027-07-15", requested_permit_end_date="2027-06-01")
    page = run_page()
    assert not page.exception
    assert any("Ordered by code" in c.value for c in page.caption)


def test_each_reply_shows_how_it_was_obtained_as_a_graph(page_env):
    seed(page_env)
    details = {"status": "answered", "model": "gpt-test (OpenAI, cloud)", "seconds": 3.2, "tokens": 1500,
               "cost_usd": 0.0021, "gate_issues": [],
               "steps": [{"step": 1, "thought": "", "action": "search_sources", "args": {}, "ok": True, "error": None},
                         {"step": 2, "thought": "", "action": "final_answer", "args": {}, "ok": True, "error": None}],
               "reflections": [{"by": "Gate 1", "issues": ["CLAIM_MISMATCH R006"]}]}
    with TwinStore(page_env) as store:
        store.add_chat_message(ChatMessage(user_id="demo-user", role="assistant", content="Fix your passport first.",
                                           procedure_id="ikamet_first", details=details))
    page = run_page()
    assert not page.exception
    labels = [e.label for e in page.expander]
    assert any(l.startswith("How I got this answer") and "1,500 tokens" in l and "$0.0021" in l for l in labels)
    graphs = page.get("graphviz_chart")
    assert graphs and "search_sources" in graphs[0].proto.spec and "Gate 0" in graphs[0].proto.spec


def test_turn_and_team_graphs_follow_the_agent_path():
    turn = app.turn_graph({"steps": [{"step": 1, "action": "record_fact", "ok": False}], "status": "fallback",
                           "gate_issues": [{"code": "X"}], "reflections": []})
    assert "record_fact" in turn and "refused" in turn and "1 issue(s) left" in turn and "g0 -> s1" in turn
    team = app.team_graph({"findings": [{"section": "Passport", "passed": 2, "failed": 1, "unknown": 0},
                                        {"section": "Insurance", "passed": 1, "failed": 0, "unknown": 2}],
                           "gate_issues": [], "status": "answered"})
    assert "orch -> w1" in team and "orch -> w2" in team and "w2 -> g1" in team and "Worker: Insurance" in team
    assert app.usage_line({"seconds": 4.0, "tokens": None, "cost_usd": None}) == "4.0 s"


def test_finding_rows_count_each_workers_rules():
    from src.agent.answer import Finding
    from src.models import RuleResult
    results = [RuleResult(rule_id="R006", status="fail", severity="blocking", section="passport_photo",
                          description="d", rule_status="verified"),
               RuleResult(rule_id="R008", status="unknown", severity="blocking", section="passport_photo",
                          description="d", rule_status="verified")]
    finding = Finding(finding_id="F1", section_id="passport_photo", summary="", rule_results=results)
    [row] = app.finding_rows(IKAMET, [finding])
    assert row["failed"] == 1 and row["unknown"] == 1 and row["passed"] == 0 and row["section"] != "passport_photo"


def test_the_evaluation_view_scores_the_session_and_runs_the_offline_evaluation(page_env):
    seed(page_env)
    now = datetime.now(timezone.utc)
    with TwinStore(page_env) as store:
        store.log_run(RunRecord(trace_id="t1", user_id="demo-user", procedure_id="ikamet_first", goal="g",
                                status="answered", llm_calls=2, repairs=1, started_at=now, finished_at=now))
    page = run_page("evaluation")
    assert not page.exception
    metrics = {m.label: m.value for m in page.metric}
    assert metrics["Agent answers"] == "1" and metrics["Repaired by reflection"] == "1"
    page = widget(page.button, "Run the offline evaluation").click().run()
    assert not page.exception and len(page.dataframe) == 2
    assert any("10/10 goals" in c.value for c in page.caption)
    assert any(e.label.startswith("Agent vs baselines") for e in page.expander)


def test_empty_twin_opens_the_chat_with_a_welcome(page_env):
    page = run_page()
    assert not page.exception
    assert "What do you want to do?" in [t.value for t in page.title]
    assert any("Tell me what you need" in m.value for m in page.markdown)
    assert len(page.chat_input) == 1


def test_the_journey_shows_where_you_are_and_details_list_every_requirement(page_env):
    seed(page_env, passport_expiry_date="2027-07-15")
    page = run_page()
    assert not page.exception
    first_stage = IKAMET.procedure.stages[0].title
    assert any(first_stage in m.value and "you are here" in m.value for m in page.markdown)
    details = run_page("details")
    assert not details.exception
    assert any("Eligibility and legal stay · 0/4" in m.value for m in details.markdown)
    assert any("Official sources" in m.value for m in details.markdown)


@pytest.mark.parametrize("procedure_id", sorted(load_all_packs()))
def test_every_view_of_every_procedure_renders(page_env, procedure_id):
    seed(page_env, procedure_id)
    for view in app.VIEWS:
        page = run_page(view)
        assert not page.exception, (procedure_id, view, page.exception)


SKIP_LABELS = ("I don't have it yet", "I don't know yet", "Skip for now")


def test_the_now_box_asks_one_thing_at_a_time_and_a_click_answers_it(page_env):
    seed(page_env)
    page = run_page()
    for _ in range(12):        # the documents come first: skip them until the first question
        if any(button.label == "Yes" for button in page.button):
            break
        next(button for button in page.button if button.label in SKIP_LABELS).click()
        page.run()
    # "Did you enter with your passport?" is answered by the entry stamp since 2026-11-28 (migration_plan 10.13):
    # the first yes/no question is now one no document answers
    assert any("Are you currently in Türkiye?" in m.value for m in page.markdown)
    widget(page.button, "Yes").click()
    page.run()
    assert not page.exception
    with TwinStore(page_env) as store:
        facts = {f.field: f for f in store.current_facts("demo-user", IKAMET.id)}
    assert facts["is_in_turkiye"].value is True and facts["is_in_turkiye"].confirmed


def test_an_approved_e_mail_opens_in_gmail_already_filled_in(page_env):
    seed(page_env)
    with TwinStore(page_env) as store:
        ctx = app.tool_context(store, load_all_packs(), "demo-user", date(2026, 11, 18))
        assert app.run_tool(app.build_registry(), "draft_email", {
            "to_role": "IRO", "subject": "My residence permit file",
            "body": "Dear IRO, could you tell me which documents are still missing?"}, ctx, "orchestrator").ok
    page = run_page()
    assert any("E-mail draft to" in m.value for m in page.markdown)          # the Now box asks for approval
    widget(page.button, "Approve").click()
    page.run()
    assert not page.exception
    links = page.get("link_button")
    assert links and "mail.google.com" in links[0].proto.url and "irolegal%40sabanciuniv.edu" in links[0].proto.url


def test_checklist_is_proposed_then_written_only_after_approval(page_env):
    seed(page_env)
    page = run_page()
    widget(page.button, "Checklist of my file").click()      # in "The agent can prepare for you"
    page.run()
    with TwinStore(page_env) as store:
        [proposal] = store.list_proposals("demo-user")
    assert proposal.status == "proposed" and not (config.OUTBOX_DIR / "demo-user").exists()
    assert any("Waiting for your decision" in m.value for m in page.markdown)
    assert any("# Checklist:" in m.value for m in page.markdown)      # the preview shows what approving writes
    widget(page.button, "Approve").click()
    page.run()
    assert not page.exception
    with TwinStore(page_env) as store:
        [proposal] = store.list_proposals("demo-user")
    assert proposal.status == "executed" and list((config.OUTBOX_DIR / "demo-user").iterdir())


def test_sandbox_button_stores_a_simulation_and_explains_the_refusal(page_env):
    seed(page_env)
    page = run_page("details")
    widget(page.button, "Check official readiness").click()
    page.run()
    assert not page.exception
    assert any("would refuse" in warning.value for warning in page.warning)
    with TwinStore(page_env) as store:
        assert store.list_simulations("demo-user", IKAMET.id)[-1].accepted is False


def fake_chat(calls):
    """Stands in for the chat assistant: stores the turn like the real one, without a model."""
    def run(message, store, packs, user_id, today, backend, outbox_dir=None, embedder=None, progress=None, **kwargs):
        calls.append(message)
        if progress:
            progress("Writing the answer")
        store.add_chat_message(ChatMessage(user_id=user_id, role="user", content=message))
        reply = ChatReply(text=f"Answer to: {message}", status="answered", trace_id=f"t{len(calls)}",
                          sources=[{"source_id": "GOV_FAQ", "title": "Official FAQ", "url": "https://example.org"}])
        store.add_chat_message(ChatMessage(user_id=user_id, role="assistant", content=reply.text,
                                           details=reply.model_dump(exclude={"text"})))
        return reply
    return run


def test_the_plan_opens_the_chat_and_a_message_gets_an_answer(page_env, monkeypatch):
    calls = []
    monkeypatch.setattr(chat, "run_chat", fake_chat(calls))
    seed(page_env, passport_expiry_date="2027-07-15")
    page = run_page()
    assert any("Now" in m.value for m in page.markdown)
    page.chat_input[0].set_value("When does my passport expire?").run()
    assert not page.exception and calls == ["When does my passport expire?"]
    assert "Answer to: When does my passport expire?" in [m.value for m in page.markdown]
    assert any("Official FAQ" in c.value for c in page.caption)
    assert not app.profile_lock("demo-user").locked()


def test_a_suggestion_is_sent_with_one_click(page_env, monkeypatch):
    calls = []
    monkeypatch.setattr(chat, "run_chat", fake_chat(calls))
    seed(page_env)
    page = run_page()
    widget(page.button, app.SUGGESTIONS[0]).click()
    page.run()
    assert not page.exception and calls == [app.SUGGESTIONS[0]]


def test_a_fact_from_the_chat_is_confirmed_with_its_button(page_env):
    seed(page_env)
    pack = load_pack("ikamet_first")
    with TwinStore(page_env) as store:
        fact = service.record_statement(store, pack, "demo-user", "permit_type", "short-term residence permit",
                                        confirmed=False)
        store.add_chat_message(ChatMessage(user_id="demo-user", role="assistant", content="Noted.",
                                           details={"status": "answered", "facts": [
                                               {"fact_id": fact.fact_id, "field": "permit_type", "value": fact.value}]}))
    page = run_page()
    widget(page.button, "Confirm").click()
    page.run()
    assert not page.exception
    with TwinStore(page_env) as store:
        facts = {f.field: f for f in store.current_facts("demo-user", pack.id)}
    assert facts["permit_type"].confirmed


def test_full_check_by_the_agent_team_is_posted_in_the_chat(page_env, monkeypatch):
    goals = []

    def fake_run_agent(goal, store, packs, user_id, today, backend, outbox_dir, **kwargs):
        goals.append(goal)
        answer = FinalAnswer(summary="Here is where you are.", next_actions=[NextAction(title="Upload passport", ref="R006")])
        return AgentResult(trace_id="t2", status="answered", answer=answer)

    monkeypatch.setattr(orchestrator, "run_agent", fake_run_agent)
    seed(page_env)
    page = run_page()
    widget(page.button, "Run a full check").click()
    page.run()
    assert not page.exception and goals == [app.FULL_CHECK_GOAL]
    assert any("Here is where you are." in m.value and "1. Upload passport" in m.value for m in page.markdown)


def test_reading_summary_says_what_each_document_of_an_upload_gave():
    pack = load_pack("tc_kimlik_renewal")
    card = TwinDocument(doc_id="d", file_path="x.pdf", status="analyzed", doc_type="tc_kimlik_karti",
                        observation={"pages": [1, 2], "found_by": "mrz", "facts": [
                            {"field": "birth_date", "requires_confirmation": False},
                            {"field": "holder_name", "requires_confirmation": True}]})
    unknown = TwinDocument(doc_id="d_part2", file_path="x.pdf", status="analyzed", doc_type="unknown",
                           observation={"pages": [3]})
    text = app.reading_summary(pack, "scan.pdf", [card, unknown])
    assert "found 2 documents" in text and "pages 1–2" in text and "machine-readable zone" in text
    assert "2 values read, 1 to confirm" in text and "page 3: I could not tell" in text


def test_technical_view_shows_the_run_log_with_its_rule_results(page_env):
    seed(page_env)
    results = [RunRuleResult(rule_id=r.rule_id, status=r.status, severity=r.severity)
               for r in evaluate_rules(IKAMET, {})]
    with TwinStore(page_env) as store:
        store.log_run(RunRecord(trace_id="t9", user_id="demo-user", procedure_id=IKAMET.id, goal="g",
                                status="answered", started_at=datetime.now(timezone.utc),
                                finished_at=datetime.now(timezone.utc), results=results))
    page = run_page("details")
    assert not page.exception
    assert any("Run log" in m.value for m in page.markdown)
    assert app.run_passed(RunRecord(trace_id="x", user_id="u", procedure_id=None, goal="g", status="answered",
                                    started_at=datetime.now(timezone.utc), finished_at=datetime.now(timezone.utc),
                                    results=results)) == f"0/{len(results)}"


def test_a_question_used_by_several_sections_is_asked_once():
    pack = load_pack("tc_kimlik_renewal")
    view = build_view(pack, [], [], date(2026, 11, 18))
    briefing = build_briefing(pack, [], [], view, evaluate_rules(pack, view.fact_map()))
    refs = [step.ref for step in briefing.steps if step.kind == "answer"]
    assert "renewal_reason" in refs and len(refs) == len(set(refs))


def test_a_long_list_of_gate1_problems_is_shortened():
    rounds = [{"by": "Gate 1", "issues": [f"R0{n} is unknown, not pass" for n in range(10, 22)]}]
    lines = app.issue_digest(rounds)
    assert len(lines) == app.ISSUES_SHOWN + 1 and "9 more" in lines[-1]


def test_a_reply_with_general_information_says_so(page_env):
    seed(page_env)
    with TwinStore(page_env) as store:
        store.add_chat_message(ChatMessage(user_id="demo-user", role="assistant", procedure_id="ikamet_first",
                                           content="General information (not from the official sources I have, "
                                                   "please verify): ...",
                                           details={"status": "answered", "general_information": True}))
    page = run_page()
    assert not page.exception
    assert any("general information, not from the official sources" in c.value for c in page.caption)


def test_every_value_of_a_document_can_be_corrected_or_filled_in_by_hand(page_env):
    """User feedback (2026-11-28): a wrong or missing reading could not be edited."""
    from src.document_processing.observations import DocumentObservation, ExtractionResult, FactProposal
    seed(page_env)
    observation = DocumentObservation(doc_type="passport_identity_page", facts=[
        FactProposal(field="passport_expiry_date", value=date(2027, 7, 15), from_field="expiry_date", page=1,
                     snippet="15.07.2027")])
    with TwinStore(page_env) as store:
        service.register_upload(store, "demo-user", "doc_p", "passport.pdf", IKAMET.id)
        [document] = service.store_extraction(store, IKAMET, "demo-user", "doc_p", ExtractionResult(observations=[observation]))
    page = run_page("documents")
    assert not page.exception
    assert any(e.label == "Edit the values of this document" for e in page.expander)
    key = f"edit_{document.doc_id}_"
    page.date_input(key=key + "passport_expiry_date").set_value(date(2028, 1, 31))
    page.text_input(key=key + "nationality").input("Italian")
    widget(page.button, "Save my corrections").click().run()
    assert not page.exception
    with TwinStore(page_env) as store:
        view = service.twin_view(store, IKAMET, "demo-user", date(2026, 11, 28))
    assert view.values["passport_expiry_date"] == date(2028, 1, 31) and view.values["nationality"] == "Italian"

def test_manual_home_pack_choice_keeps_chat(page_env):
    page=run_page()
    page.button(key="home_ikamet_first").click().run()
    assert not page.exception and len(page.chat_input)==1
    with TwinStore(page_env) as store:
        assert store.active_procedure("demo-user")=="ikamet_first"

def test_review_case_value_persists_correction(page_env):
    seed(page_env, application_channel="other")
    page = run_page()
    picker = next(w for w in page.selectbox if w.key and w.key.startswith("pick_case_"))
    picker.select(next(label for label in picker.options if "application channel" in label)).run()
    editor = next(w for w in page.text_input if w.key and w.key.startswith("case_value_case_"))
    editor.input("https://e-ikamet.goc.gov.tr/")
    next(b for b in page.button if b.key and "case_edit_case_" in b.key).click().run()
    assert not page.exception
    with TwinStore(page_env) as store:
        view=service.twin_view(store,IKAMET,"demo-user",date.today())
        assert view.values["application_channel"] == "https://e-ikamet.goc.gov.tr/"

def test_deferral_is_reversible(page_env):
    seed(page_env)
    page=run_page()
    button=next(w for w in page.button if w.key and w.key.startswith("skip_"))
    key=button.key.removeprefix("skip_")
    button.click().run()
    assert not page.exception
    second = next(w for w in page.button if w.key and w.key.startswith("skip_"))
    second_key = second.key.removeprefix("skip_")
    second.click().run()
    page.button(key="resume_"+key).click().run()
    page.button(key="resume_"+second_key).click().run()
    assert page.button(key="skip_"+second_key)
    page.button(key="skip_"+second_key).click().run()
    assert not page.exception and page.button(key="skip_"+key)
    page.button(key="resume_"+second_key).click().run()
    widget(page.button, "Checklist of my file").click().run()
    assert not page.exception and widget(page.button, "Approve")


def test_official_completion_advances_the_visible_stage(page_env):
    from src.document_processing.observations import DocumentObservation, ExtractionResult
    seed(page_env, exchange_student=True, planned_stay_months=5, permit_type="short_term",
         is_in_turkiye=True, entered_with_passport=True, application_date="2026-10-11",
         legal_stay_expiry_date="2026-12-20", application_channel="https://e-ikamet.goc.gov.tr/",
         passport_expiry_date="2029-01-01", requested_permit_end_date="2027-04-01",
         application_form_generated=True, application_form_signed=True)
    with TwinStore(page_env) as store:
        service.register_upload(store,"demo-user","official","official.pdf",IKAMET.id)
        service.store_extraction(store,IKAMET,"demo-user","official",ExtractionResult(
            observations=[DocumentObservation(doc_type="ikamet_application_form",found_by="title")]))
    page = run_page()
    assert any("Step 1 of 4" in m.value for m in page.markdown)
    page.button(key="answer_online_application_completed_0").click().run()
    assert not page.exception
    assert any("Step 2 of 4" in m.value for m in page.markdown)
    page.button(key="answer_fingerprint_step_completed_0").click().run()
    assert any("Step 3 of 4" in m.value for m in page.markdown)

@pytest.mark.parametrize("missing_stamp_date", [False, True])
def test_guided_uploads_address_review_and_official_progression(page_env, monkeypatch, missing_stamp_date):
    """Fixture readings replace the model. Upload, evidence, review, rule and stage paths are real."""
    from pathlib import Path
    from src.document_processing.observations import DocumentObservation, ExtractionResult, FactProposal
    from src.document_processing.extractor import TextPage
    from src.tools import extract_document
    from src.pack import coerce_fact

    monkeypatch.setattr(config, "UPLOAD_DIR", page_env.parent / "uploads")
    home=run_page()
    home.button(key="home_ikamet_first").click().run()
    seed(page_env, is_in_turkiye=True, entered_with_passport=True)
    readings = {
        "passport_identity_page": {"nationality":"Italian", "passport_expiry_date":"2030-01-01"},
        "turkiye_entry_stamp": {"latest_entry_date":"2026-10-10"},
        "student_enrollment_certificate": {"exchange_student":True, "student_id":"SYN123",
            "program_start_date":"2026-09-01", "program_end_date":"2027-02-01"},
        "health_insurance_certificate": {"insurance_policy_number":"SYN1234"},
        "declaration_control_document": {"declaration_control_document_signed":True},
        "card_fee_receipt": {"fee_receipt_present":True},
        "address_proof_document": {"address_proof_type":"off_campus_statement","turkey_address":"Sample Mah. Park Sk. No:14/3"},
        "utility_bill": {"utility_bill_type":"water","turkey_address":"Sample Mah. Park Sk. No:14/4"},
        "ikamet_application_form": {"permit_type":"short_term","requested_permit_end_date":"2027-02-01"},
    }
    if missing_stamp_date:
        readings["turkiye_entry_stamp"] = {"entry_stamp_present": True}
        readings["passport_identity_page"]["passport_issue_date"] = "2020-01-01"
        readings["health_insurance_certificate"].update(holder_name="Example Student", insurance_insurer="Example Insurer",
            insurance_start_date="2026-09-02", insurance_end_date="2027-07-31", insurance_evidence_type="private_health_insurance")
        readings["ikamet_application_form"].update(requested_start_date="2026-09-01", requested_end_date="2027-09-18",
                                                  requested_permit_end_date="2027-09-18")
    def reader(path, pack, *args, **kwargs):
        text = Path(path).read_text(encoding="utf8")
        kind = text.splitlines()[0]
        facts = [FactProposal(field=k,value=coerce_fact(pack,k,v),from_field=k,page=1,snippet=str(v),
                              requires_confirmation=kind=="student_enrollment_certificate")
                 for k,v in readings[kind].items()]
        obs = DocumentObservation(doc_type=kind,found_by="title",facts=facts,pages=[1])
        if kind=="ikamet_application_form":
            obs = extract_document.complete_typed(obs,pack,[TextPage(1,text)],None)
        return ExtractionResult(observations=[obs])
    monkeypatch.setattr(extract_document,"extract_file",reader)
    for kind in readings:
        if kind=="address_proof_document":
            route_page=run_page()
            for _ in range(40):
                choice=next((r for r in route_page.radio if r.key=="answer_value_address_proof_type"),None)
                if choice:
                    choice.set_value(next(label for label in choice.options if "off-campus" in label.lower()))
                    next(b for b in route_page.button if b.label=="Save" and "answer_address_proof_type" in b.key).click().run()
                    break
                skip=next(b for b in route_page.button if b.key and (b.key.startswith(("skip_","defer_"))))
                skip.click().run()
            else:
                pytest.fail("Address pathway was never offered")
        if kind=="ikamet_application_form" and not missing_stamp_date:
            practice=run_page()
            widget(practice.date_input,"Today's date (change it to test deadlines)").set_value(date(2026,12,5)).run()
            practice.radio(key="applied_demo-user").set_value("No").run()
            practice.radio(key="route_demo-user").set_value("Practice application").run()
            for w in practice.text_input:
                if w.key and w.key.startswith("practice_demo-user_") and not w.value:
                    w.input("Synthetic")
            for w in practice.date_input:
                if w.key and w.key.startswith("practice_demo-user_") and not w.value:
                    w.set_value(date(2027,2,1) if "requested_permit_end_date" in w.key else date(2026,1,1))
            for w in practice.radio:
                if w.key and w.key.startswith("practice_demo-user_"):
                    w.set_value("yes")
            next(w for w in practice.checkbox if w.key and w.key.startswith("ack_")).check()
            widget(practice.button,"Save and check practice application").click().run()
            widget(practice.button,"Approve").click().run()
            with TwinStore(page_env) as store:
                pdf=next(p for p in store.list_proposals("demo-user") if p.tool=="fill_pdf")
                assert Path(pdf.artifact_path).is_file()
                assert "online_application_completed" not in service.twin_view(store,IKAMET,"demo-user",date.today()).values
        page = run_page("documents")
        content = kind
        if kind=="ikamet_application_form":
            content += "\nDeclaration for Short Term Residence Permit Registration Form\nKayıt Tarihi\n(Date of Registration)\n17.10.2026"
        page.file_uploader[0].upload("synthetic.txt",content.encode(),"text/plain")
        widget(page.button,"Upload and read").click().run()
        assert not page.exception
        if kind in ("student_enrollment_certificate","ikamet_application_form"):
            widget(page.button,"Confirm all values").click().run()
        if kind=="utility_bill":
            page=run_page()
            editor=widget(page.text_input,"Utility bill address")
            editor.input("Sample Mah. Park Sk. No:14/3 34956")
            widget(page.button,"Save utility bill address").click().run()
            widget(page.button,"I checked both documents: these are the same address").click().run()
            with TwinStore(page_env) as store:
                view=service.twin_view(store,IKAMET,"demo-user",date.today())
                assert view.values["off_campus_addresses_match"] is True
    page=run_page()
    if missing_stamp_date:
        assert any("Step 1 of 4" in m.value for m in page.markdown)
        with TwinStore(page_env) as store:
            v = service.twin_view(store,IKAMET,"demo-user",date.today())
            verdicts = {r.rule_id:r.status for r in app.evaluate_rules(IKAMET,v.fact_map())}
            assert v.values["online_application_completed"] and v.values["entry_stamp_present"]
            assert verdicts["R004"] == verdicts["R015"] == "unknown" and verdicts["R031"] == "fail"
            insurance = next(d for d in store.list_documents("demo-user") if d.doc_type=="health_insurance_certificate")
        documents = run_page("documents")
        documents.date_input(key="edit_"+insurance.doc_id+"_insurance_start_date").set_value(date(2026,9,1))
        documents.form(key="edit_"+insurance.doc_id).button[0].click().run()
        with TwinStore(page_env) as store:
            v = service.twin_view(store,IKAMET,"demo-user",date.today())
            assert next(r.status for r in app.evaluate_rules(IKAMET,v.fact_map()) if r.rule_id=="R031")=="pass"
            assert v.values["insurance_end_date"] == date(2027,7,31)
            assert any(f["value"]=="2026-09-02" for f in insurance.observation["facts"])
        page=run_page()
        page.container(key="next_task").date_input(key="answer_value_latest_entry_date").set_value(date(2026,10,10))
        page.form(key="answer_latest_entry_date").button[0].click().run()
    assert not any(b.key=="answer_online_application_completed_0" for b in page.button)
    assert any("Step 2 of 4" in m.value for m in page.markdown)
    with TwinStore(page_env) as store:
        view=service.twin_view(store,IKAMET,"demo-user",date.today())
        assert view.values["application_date"]==date(2026,10,17)
        assert view.values["application_form_generated"] is True
        assert "fingerprint_step_completed" not in view.values
    page.button(key="answer_application_form_signed_0").click().run()
    page.button(key="answer_fingerprint_step_completed_0").click().run()
    assert any("Step 3 of 4" in m.value for m in page.markdown)
    page.button(key="answer_scans_sent_to_iro_1").click().run()
    widget(page.container(key="next_task").button,"Prepare an e-mail with my documents").click().run()
    assert page.multiselect and page.text_area(key="iro_draft_demo-user_ikamet_first_scans_body").value
    assert len(page.multiselect[0].value) == 9
    widget(page.button,"Review draft for approval").click().run()
    widget(page.button,"Edit draft").click().run()
    assert len(page.multiselect[0].value) == 9
    widget(page.text_area,"Message").input("Dear IRO, please review the enclosed documents for my first short-term residence permit.")
    widget(page.button,"Review draft for approval").click().run()
    widget(page.button,"Approve").click().run()
    with TwinStore(page_env) as store:
        assert service.twin_view(store,IKAMET,"demo-user",date.today()).values["scans_sent_to_iro"] is False
        from email import policy
        from email.parser import BytesParser
        email = next(p for p in store.list_proposals("demo-user") if p.tool == "draft_email" and p.status == "executed")
        parsed = BytesParser(policy=policy.default).parsebytes(Path(email.artifact_path).read_bytes())
        assert len(list(parsed.iter_attachments())) == 9
        assert b"turkiye_entry_stamp" in [part.get_payload(decode=True) for part in parsed.iter_attachments()]
        assert "please review the enclosed documents" in parsed.get_body().get_content()
    page.button(key="answer_scans_sent_to_iro_0").click().run()
    page.button(key="answer_iro_preverification_confirmed_1").click().run()
    assert widget(page.button,"Prepare an e-mail to IRO")
    assert any("Step 3 of 4" in m.value for m in page.markdown)
    page.button(key="answer_iro_preverification_confirmed_2").click().run()
    assert widget(page.button,"Review documents requested by IRO")
    page.button(key="answer_iro_preverification_confirmed_0").click().run()
    assert any("Step 4 of 4" in m.value for m in page.markdown)
    warnings = " ".join(w.value for w in page.warning)
    assert "GI number" in warnings and "current IRO submission notice" in warnings
    assert "window IRO currently accepts" in warnings and "R023" not in warnings
    page.button(key="answer_submission_arranged_1").click().run()
    assert widget(page.button,"Prepare an e-mail to IRO")
    page.button(key="answer_submission_arranged_0").click().run()
    widget(page.date_input,"Agreed appointment date (optional)").set_value(date.today())
    widget(page.button,"Save appointment date").click().run()
    next(b for b in page.button if b.key and "submission_appointment_date" in b.key and b.key.endswith("_add")).click().run()
    widget(page.button,"Approve").click().run()
    assert not any(b.key and "submission_appointment_date" in b.key and b.key.endswith("_add") for b in page.button)
    from datetime import timedelta
    widget(page.date_input,"Agreed appointment date (optional)").set_value(date.today()+timedelta(days=1))
    widget(page.button,"Save appointment date").click().run()
    next(b for b in page.button if b.key and "submission_appointment_date" in b.key and b.key.endswith("_hide")).click().run()
    page=run_page()
    assert not any(b.key and "submission_appointment_date" in b.key and b.key.endswith("_add") for b in page.button)
    page.button(key="answer_submitted_to_iro_0").click().run()
    page.button(key="answer_permit_received_1").click().run()
    assert any("waiting for your residence permit" in t.value for t in page.title)
    page.button(key="answer_permit_received_0").click().run()
    assert any("residence permit received" in t.value for t in page.title)
    with TwinStore(page_env) as store:
        assert service.twin_view(store,IKAMET,"demo-user",date.today()).values["permit_received"] is True


def test_bulk_confirmation_withholds_invalid_and_conflicting_candidates():
    from src.twin.models import Fact
    from src.twin.facts import FactView
    doc = TwinDocument(doc_id="id",file_path="certificate.pdf",doc_type="student_enrollment_certificate",
                       status="analyzed",observation={"found_by":"title"})
    def fact(name,value,source="id"):
        return Fact(user_id="demo",procedure_id=IKAMET.id,field=name,value=value,
                    provenance="document",source_ref=source,confirmed=False)
    visible = [fact("holder_name","Example Student"),fact("student_certificate_issue_date","invalid"),
               fact("student_id","SYN001")]
    view = FactView(unconfirmed=visible+[fact("holder_name","Other Student","other")])
    assert app.bulk_candidates(IKAMET,view,doc,visible)==[visible[-1]]
    doc.observation["ambiguous_fields"]=["student_id"]
    assert not app.bulk_candidates(IKAMET,view,doc,visible)
