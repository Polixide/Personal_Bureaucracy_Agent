"""The journey (2026-11-30): official steps the user moves through, to-dos, deductions, office checks, no gates.

User feedback: "the steps never move on as I complete documents; questions like 'did you need a visa?' or 'did you pay
the fee?' are asked although they are obvious; the rules are too blocking". Synthetic data only.
"""
from datetime import date

from agent_helpers import USER, d, seed
from fakes import ScriptedBackend
from src.agent.briefing import build_briefing
from src.agent.chat import run_chat
from src.agent.journey import current_step, journey
from src.pack import load_all_packs, load_pack, validate_pack
from src.rules import evaluate_rules
from src.twin import service

TODAY = date(2026, 11, 28)
PACKS = load_all_packs()
PACK = PACKS["ikamet_first"]
DOCUMENT_VALUES = {"nationality": "Italian", "passport_expiry_date": "2031-05-01", "passport_id_page_present": True,
                   "latest_entry_date": "2026-09-10", "entry_stamp_present": True, "turkey_entry_page_present": True,
                   "exchange_student": True, "program_start_date": "2026-09-20", "program_end_date": "2027-02-10"}


def briefing_of(store, pack=PACK, today=TODAY):
    view = service.twin_view(store, pack, USER, today)
    return build_briefing(pack, store.list_documents(USER), store.list_proposals(USER), view,
                          evaluate_rules(pack, view.fact_map()))


def states(briefing) -> list[str]:
    return [step.state for step in briefing.journey]


# ----------------------------------------------------------------- steps --
def test_answering_questions_never_marks_an_official_step_as_done(store):
    """Before: four answers marked the online application, the fingerprints and the IRO check as done."""
    seed(store, DOCUMENT_VALUES | {"is_in_turkiye": True, "application_date": "2026-12-01",
                                   "application_channel": "https://e-ikamet.goc.gov.tr/",
                                   "application_form_signed": True})
    assert states(briefing_of(store)) == ["now", "later", "later", "later"]


def test_i_did_it_moves_on_and_records_the_day_and_what_the_step_shows(store):
    seed(store, DOCUMENT_VALUES)
    service.mark_stage_done(store, PACK, USER, "official_application", date(2026, 11, 20))
    briefing = briefing_of(store)
    assert states(briefing) == ["done", "now", "later", "later"]
    view = service.twin_view(store, PACK, USER, TODAY)
    assert view.values["application_date"] == date(2026, 11, 20)
    assert view.values["application_channel"] == "https://e-ikamet.goc.gov.tr/"     # on_done: applied online
    assert briefing.where.startswith("Step 2 of 4: Fingerprint / GI step")


def test_a_step_that_is_not_ready_can_still_be_done(store):
    seed(store, {})                                              # nothing known: never a gate
    service.mark_stage_done(store, PACK, USER, "official_application", TODAY)
    assert states(briefing_of(store))[0] == "done"


def test_not_done_yet_puts_the_step_back_without_a_conflict(store):
    seed(store, DOCUMENT_VALUES)
    service.mark_stage_done(store, PACK, USER, "official_application", TODAY)
    service.undo_stage(store, PACK, USER, "official_application")
    view = service.twin_view(store, PACK, USER, TODAY)
    assert view.conflicts == {} and view.values["online_application_completed"] is False
    assert states(briefing_of(store))[0] == "now"


def test_the_current_step_shows_its_deadline_and_how_it_is_done(store):
    seed(store, DOCUMENT_VALUES)
    current = briefing_of(store).current
    assert current.deadline == date(2026, 12, 9)                 # entry date + 90 visa-free days
    assert "e-ikamet.goc.gov.tr" in current.how
    assert briefing_of(store).steps[-1].kind == "do"             # the step itself closes the plan


def test_a_step_is_ready_when_only_what_doing_it_records_is_missing(store):
    seed(store, DOCUMENT_VALUES | {"is_in_turkiye": True, "requested_end_date": "2027-02-10",    # deductions confirmed
                                   "turkey_address": "Orta Mah. Universite Cad. 27, Tuzla, Istanbul",   # the online
                                   "turkey_phone": "+90 500 000 00 00", "contact_email": "student@example.org"})  # form
    current = briefing_of(store).current
    assert current.ready and current.open_rules == []           # the official channel is recorded by "I did it"


def test_an_older_pack_step_without_done_when_is_done_when_its_rules_pass():
    pack = load_pack("ikamet_first").model_copy(deep=True)
    for stage in pack.procedure.stages:
        stage.done_when = []
    facts = {"exchange_student": True, "planned_stay_months": 6}
    assert journey(pack, facts, evaluate_rules(pack, facts))[0].state == "now"


# ----------------------------------------------------------- deductions --
def test_a_deduction_waits_for_one_click(store):
    seed(store, {"entry_stamp_present": True, "latest_entry_date": "2026-09-10"})
    view = service.twin_view(store, PACK, USER, TODAY)
    assert view.implied["is_in_turkiye"] is True and "is_in_turkiye" not in view.values   # not used by the rules
    assert any(item.field == "is_in_turkiye" and item.origin.startswith("deduced") for item in briefing_of(store).to_check)
    service.record_app_value(store, PACK, USER, "is_in_turkiye", True)                     # the user's yes
    view = service.twin_view(store, PACK, USER, TODAY)
    assert view.values["is_in_turkiye"] is True and "is_in_turkiye" not in view.implied


def test_values_that_follow_from_documents_are_not_asked(store):
    seed(store, DOCUMENT_VALUES)
    briefing = briefing_of(store)
    asked = {q.field for q in briefing.questions if not q.upload_instead}
    assert not asked & {"is_in_turkiye", "permit_type", "application_date", "application_channel",
                        "requested_permit_end_date"}
    assert service.twin_view(store, PACK, USER, TODAY).values["permit_type"] == "short_term"


# --------------------------------------------------------------- to-dos --
def test_to_dos_replace_yes_no_questions_and_one_click_ticks_them(store):
    seed(store, DOCUMENT_VALUES)
    briefing = briefing_of(store)
    assert {todo.todo_id for todo in briefing.todos} == {"photo", "financial_means"}       # step 1 only
    asked = {q.field for q in briefing.questions}
    assert not asked & PACK.todo_fields()
    service.record_todo(store, PACK, USER, "photo", 0, {"photo_taken_date": "2026-10-01"})
    view = service.twin_view(store, PACK, USER, TODAY)
    assert view.values["photo_age_months"] == 1 and view.values["biometric_photo"] is True
    assert "photo" not in {todo.todo_id for todo in briefing_of(store).todos}


def test_a_to_do_with_another_outcome_is_done_too(store):
    seed(store, DOCUMENT_VALUES)
    for stage_id in ("official_application", "fingerprint"):
        service.mark_stage_done(store, PACK, USER, stage_id, TODAY)
    assert "card_fee" in {todo.todo_id for todo in briefing_of(store).todos}
    service.record_todo(store, PACK, USER, "card_fee", 1)                    # "I don't have to pay it"
    assert "card_fee" not in {todo.todo_id for todo in briefing_of(store).todos}


# -------------------------------------------------------- office checks --
def test_what_only_the_office_knows_is_a_check_never_a_question(store):
    seed(store, DOCUMENT_VALUES)
    for stage_id in ("official_application", "fingerprint", "iro_preverification"):
        service.mark_stage_done(store, PACK, USER, stage_id, TODAY)
    briefing = briefing_of(store)
    assert {"R024", "R025"} <= {check.rule_id for check in briefing.checks}
    assert any(step.kind == "check" for step in briefing.steps)
    assert not {q.field for q in briefing.questions} & {"iro_window_start", "iro_window_end", "current_iro_window_id"}


# -------------------------------------------------- documents of a step --
def test_a_document_a_step_produces_is_asked_only_after_that_step(store):
    seed(store, DOCUMENT_VALUES)
    uploads = lambda: {step.ref for step in briefing_of(store).steps if step.kind == "upload"}
    assert "ikamet_application_form" not in uploads()            # e-İkamet generates it in step 1
    service.mark_stage_done(store, PACK, USER, "official_application", TODAY)
    assert "ikamet_application_form" in uploads()


def test_the_application_day_is_today_until_the_step_is_done(store):
    seed(store, DOCUMENT_VALUES | {"is_in_turkiye": True})
    status = lambda day: next(r.status for r in evaluate_rules(PACK, service.twin_view(store, PACK, USER, day).fact_map())
                              if r.rule_id == "R004")
    assert status(TODAY) == "pass"                     # still in time today
    assert status(date(2026, 12, 15)) == "fail"         # too late after the legal stay ends
    service.mark_stage_done(store, PACK, USER, "official_application", date(2026, 12, 1))
    assert status(date(2026, 12, 15)) == "pass"         # applied in time: the day it was done counts


# ------------------------------------------------------ the other packs --
def test_every_pack_has_steps_the_user_can_mark_done():
    for pack in PACKS.values():
        assert validate_pack(pack) == [], pack.id
        assert all(stage.done_when for stage in pack.procedure.stages), pack.id


def test_kimlik_photo_and_appointment_are_to_dos_with_their_date(store):
    renewal = PACKS["tc_kimlik_renewal"]
    seed(store, {"is_turkish_citizen": True, "renewal_reason": "expired", "birth_date": "1990-01-01"},
         procedure_id="tc_kimlik_renewal")
    briefing = briefing_of(store, renewal)
    assert {"photo", "fee", "appointment"} <= {todo.todo_id for todo in briefing.todos}
    assert not {q.field for q in briefing.questions} & {"photo_date", "appointment_booked", "application_date"}


# ------------------------------------------------- the agent's deductions --
def chat_with(store, replies, message="What should I do next?"):
    return run_chat(message, store, PACKS, USER, TODAY, ScriptedBackend(replies), all_tools=True, review=False)


def test_the_assistant_may_propose_a_value_that_follows_from_known_facts(store):
    seed(store, {"latest_entry_date": "2026-09-10", "entry_stamp_present": True})
    reply = chat_with(store, [d("record_fact", {"field": "is_in_turkiye", "value": True,
                                                "from_fields": ["latest_entry_date"]}),
                              d("final_answer", {"summary": "Your entry stamp shows you are in Türkiye: please confirm."})])
    assert reply.status == "answered"
    view = service.twin_view(store, PACK, USER, TODAY)
    [fact] = [f for f in view.unconfirmed if f.field == "is_in_turkiye"]
    assert fact.value is True and fact.note.startswith("deduced by the assistant from latest_entry_date")


def test_a_deduction_from_facts_the_twin_does_not_have_is_refused(store):
    seed(store, {})
    reply = chat_with(store, [d("record_fact", {"field": "is_in_turkiye", "value": True,
                                                "from_fields": ["latest_entry_date"]}),
                              d("final_answer", {"summary": "Upload your entry stamp, please."})])
    assert reply.status == "answered"
    assert not service.twin_view(store, PACK, USER, TODAY).unconfirmed
    assert any(step["action"] == "record_fact" and not step["ok"] for step in reply.steps)


# ------------------------------------------------------------ validation --
def test_pack_validation_checks_the_journey_and_the_to_dos():
    pack = load_pack("ikamet_first").model_copy(deep=True)
    pack.procedure.stages[0].done_when = ["no_such_field"]
    pack.procedure.stages[1].deadline = "online_application_completed"        # not a date
    pack.procedure.todos[0].options[0].sets = {"biometric_photo": "maybe"}
    codes = {issue.code for issue in validate_pack(pack)}
    assert {"UNKNOWN_FIELD", "WRONG_FIELD_TYPE", "BAD_VALUE"} <= codes
