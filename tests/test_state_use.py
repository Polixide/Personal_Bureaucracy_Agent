"""The agent works from the Digital Twin: computed deadlines, pack tables with quotes, values in the model's STATE.

Seen live (2026-11-28): asked "until what date can I apply?", the assistant asked for the end of the legal stay
although the entry stamp was uploaded and the passport gives the nationality; the model never saw those values,
and code could not compute entry date + visa-free days.
"""
from datetime import date

import pytest

from src.agent.briefing import askable_fields, build_briefing, document_types_for, state_for_model
from src.models import TableEntry
from src.pack import load_pack, validate_pack
from src.rules import evaluate_rules
from src.tools.common import ToolContext
from src.twin import service
from src.twin.facts import add_days, table_value
from src.twin.store import TwinStore

PACK = load_pack("ikamet_first")
TODAY = date(2026, 11, 28)


def state_of(facts: dict, unconfirmed: dict | None = None) -> dict:
    with TwinStore(":memory:") as store:
        store.set_active_procedure("u", PACK.id)
        for field, value in facts.items():
            service.record_app_value(store, PACK, "u", field, value)
        for field, value in (unconfirmed or {}).items():
            service.record_statement(store, PACK, "u", field, value, confirmed=False)
        ctx = ToolContext(store=store, packs={PACK.id: PACK}, user_id="u", today=TODAY, procedure_id=PACK.id)
        view = ctx.view()
        briefing = build_briefing(PACK, [], [], view, evaluate_rules(PACK, view.fact_map()))
        return state_for_model(briefing) | {"_values": dict(view.values)}


# ------------------------------------------------------------ engine --
def test_add_days_and_lookup_are_computed_by_code():
    assert add_days(date(2026, 9, 10), 90) == date(2026, 12, 9)
    assert add_days(date(2026, 9, 10), True) is None and add_days("2026-09-10", 90) is None
    for spelling in ("Italian", "ITA", " italy ", "Itàly"):
        assert table_value(PACK, "visa_free_days", spelling) == 90
    assert table_value(PACK, "visa_free_days", "D") == 90                     # German passports: MRZ code "D"
    assert table_value(PACK, "visa_free_days", "Mexico") is None              # not in the table: stays unknown


def test_the_deadline_comes_from_the_entry_date_and_the_nationality():
    state = state_of({"latest_entry_date": "2026-09-10", "nationality": "Italian", "application_date": "2026-11-28"})
    assert state["known_facts"]["legal_stay_expiry_date"] == "2026-12-09"
    assert "legal_stay_expiry_date" in state["computed_by_code"] and state["rule_status"]["R004"] == "pass"


def test_a_stated_end_of_legal_stay_wins_over_the_computation():
    state = state_of({"latest_entry_date": "2026-09-10", "nationality": "Italian",
                      "legal_stay_expiry_date": "2027-01-31"})                    # a visa holder states the visa end
    assert state["known_facts"]["legal_stay_expiry_date"] == "2027-01-31"
    assert "legal_stay_expiry_date" not in state["computed_by_code"]


def test_a_deadline_from_a_value_waiting_for_the_check_is_provisional():
    state = state_of({"nationality": "Italian"}, unconfirmed={"latest_entry_date": "2026-09-10"})
    assert "legal_stay_expiry_date" not in state["known_facts"]
    assert state["computed_if_checked_values_are_right"] == {"legal_stay_expiry_date": "2026-12-09"}
    assert "legal_stay_expiry_date" not in state["_values"]                  # the rules never use it


# ------------------------------------------------------------ asking --
def test_a_missing_deadline_asks_for_the_facts_it_is_computed_from():
    asked = askable_fields(PACK, ["legal_stay_expiry_date"])
    assert asked.index("nationality") < asked.index("legal_stay_expiry_date")     # inputs first, then direct
    assert "turkiye_entry_stamp" in document_types_for(PACK, ["legal_stay_expiry_date"])
    assert "passport_identity_page" in document_types_for(PACK, ["legal_stay_expiry_date"])  # gives the nationality


def test_the_model_sees_the_users_values():
    state = state_of({"passport_expiry_date": "2027-07-15", "nationality": "Italian"})
    assert state["known_facts"]["passport_expiry_date"] == "2027-07-15" and state["known_facts"]["visa_free_days"] == "90"
    assert "current_date" not in state["known_facts"]


# -------------------------------------------------------- validation --
def test_every_table_quote_is_in_the_source_and_holds_the_value():
    assert validate_pack(PACK) == []
    bad = PACK.model_copy(deep=True)
    bad.procedure.tables["visa_free_days"].append(
        TableEntry(key="Atlantis", value=90, source_id="GOV_MFA_VISA_INFO", quote="Atlantis : no visa for 90 days."))
    bad.procedure.tables["visa_free_days"].append(
        TableEntry(key="Italy2", value=30, source_id="GOV_MFA_VISA_INFO",
                   quote="Italy : Ordinary and official passport holders are exempt from visa for their travels up to 90 days."))
    codes = {issue.code for issue in validate_pack(bad)}
    assert {"QUOTE_NOT_IN_SOURCE", "VALUE_NOT_IN_QUOTE"} <= codes


@pytest.mark.parametrize("country", ["Italy", "Germany", "Spain", "United States", "South Korea", "China"])
def test_common_exchange_nationalities_are_in_the_table(country):
    assert table_value(PACK, "visa_free_days", country) == 90


def test_gate1_reads_dates_written_in_words():
    """A date in words used to pass Gate 1 unchecked; now it is checked too.

    Changed 2026-11-30 (the user asked for no hard-coded vocabularies): code no longer knows month names, so a written
    date is read as its day and year, in any language, and must match a known date's day and year. Without month
    names code cannot tell that February has no 31st; such a date is still refused unless a known date has day 31
    in that year.
    """
    from src.agent.gate1 import GateContext, check_dates, written_dates
    assert written_dates("Your visa-free stay ends on 9 December 2026.") == [(9, 2026)]
    assert sorted(written_dates("Apply before December 9, 2026 or Sept 1st, 2026")) == [(1, 2026), (9, 2026)]
    assert written_dates("in May 2026") == []
    known = GateContext(pack=None, values={"legal_stay_expiry_date": date(2026, 12, 9)})
    assert check_dates("Your visa-free stay ends on 9 December 2026.", known) == []
    assert [issue.code for issue in check_dates("Apply before 31 February 2026.", known)] == ["UNSUPPORTED_DATE"]


@pytest.mark.parametrize("procedure_id", ["ikamet_first", "ikamet_extension"])
def test_the_latest_permit_end_the_passport_allows_is_computed(procedure_id):
    """Passport valid 60 days beyond the permit (R006, EXT004): code gives the latest end date it allows."""
    pack = load_pack(procedure_id)
    with TwinStore(":memory:") as store:
        service.record_app_value(store, pack, "u", "passport_expiry_date", "2027-07-15")
        ctx = ToolContext(store=store, packs={pack.id: pack}, user_id="u", today=TODAY, procedure_id=pack.id)
        assert ctx.view().values["latest_permit_end_for_passport"] == date(2027, 5, 16)


# ------------------------------------------- ask only what no document gives --
def briefing_with(facts: dict, read: list[str]):
    from src.twin.models import TwinDocument
    documents = [TwinDocument(doc_id=f"d{i}", file_path=f"{doc_type}.pdf", status="analyzed", doc_type=doc_type)
                 for i, doc_type in enumerate(read)]
    with TwinStore(":memory:") as store:
        store.set_active_procedure("u", PACK.id)
        for field, value in facts.items():
            service.record_app_value(store, PACK, "u", field, value)
        ctx = ToolContext(store=store, packs={PACK.id: PACK}, user_id="u", today=TODAY, procedure_id=PACK.id)
        view = ctx.view()
        return build_briefing(PACK, documents, [], view, evaluate_rules(PACK, view.fact_map()))


def test_a_value_a_document_would_give_is_not_asked_before_that_document_is_read():
    """User feedback (2026-11-28): the agent asked for values its documents should give, so the case was slow."""
    briefing = briefing_with({}, [])
    asked = [q for q in briefing.questions if not q.upload_instead]
    assert all(not q.documents for q in asked)                      # only what no document gives
    assert "nationality" not in [q.field for q in asked] and "passport_expiry_date" not in [q.field for q in asked]
    upload = state_for_model(briefing)["upload_first"]
    assert any("nationality" in fields for fields in upload.values())
    kinds = [step.kind for step in briefing.steps]
    # uploads come before questions (since 2026-11-30 step 1 of an empty file has no question left at all)
    assert "answer" not in kinds or kinds.index("upload") < kinds.index("answer")


def test_a_value_the_read_document_did_not_give_is_asked():
    briefing = briefing_with({}, ["passport_identity_page"])           # read, but the nationality was not found
    asked = {q.field for q in briefing.questions if not q.upload_instead}
    assert "nationality" in asked and "passport_expiry_date" in asked


def test_answers_implied_by_documents_are_not_asked():
    state = state_of({"entry_stamp_present": True, "nationality": "Italian"})
    assert state["known_facts"]["entered_with_passport"] == "True"      # the stamp is in the passport
    assert state["known_facts"]["visa_required"] == "False"             # 90 visa-free days for this nationality
    assert {"entered_with_passport", "visa_required"} <= set(state["computed_by_code"])


# ------------------------------------------------------------ the plan asks only what nothing else gives --
# User feedback (2026-11-28): "the plan asks when my visa-free period ends, but it should know it from the documents
# and the state". Four causes, each tested below.
ITALIAN_PASSPORT = {"nationality": "Italian", "passport_expiry_date": "2030-05-01", "passport_id_page_present": True}
ENTRY_STAMP = {"latest_entry_date": "2026-09-10", "turkey_entry_page_present": True, "entry_stamp_present": True}
BOTH = ["passport_identity_page", "turkiye_entry_stamp"]


def asked_now(briefing) -> set[str]:
    return {q.field for q in briefing.questions if not q.upload_instead}


def test_a_value_the_twin_has_is_not_asked_as_the_input_of_a_missing_date():
    """Cause 1: with the passport read, a missing end of legal stay asked the nationality again."""
    briefing = briefing_with(ITALIAN_PASSPORT, ["passport_identity_page"])
    assert "nationality" not in {q.field for q in briefing.questions}


def test_a_computed_date_waits_for_every_document_it_comes_from():
    """Cause 2: one of the two documents read was enough to ask the end of the legal stay."""
    for facts, read, still_to_read in ((ITALIAN_PASSPORT, ["passport_identity_page"], "turkiye_entry_stamp"),
                                       (ENTRY_STAMP, ["turkiye_entry_stamp"], "passport_identity_page")):
        briefing = briefing_with(facts, read)
        assert "legal_stay_expiry_date" not in asked_now(briefing)
        waiting = {q.field: q.waits_for for q in briefing.questions}
        assert still_to_read in waiting["legal_stay_expiry_date"]
    assert "legal_stay_expiry_date" not in asked_now(briefing_with(ITALIAN_PASSPORT | ENTRY_STAMP, BOTH))


def test_inputs_are_asked_before_the_value_computed_from_them():
    """The nationality was not read: ask it, not also the dates and the visa computed from it."""
    briefing = briefing_with({"passport_id_page_present": True} | ENTRY_STAMP, BOTH)
    asked = asked_now(briefing)
    assert "nationality" in asked
    assert not {"legal_stay_expiry_date", "visa_required", "visa_page_present"} & asked


def test_a_nationality_not_in_the_table_asks_the_visa_and_the_end_of_stay_once():
    briefing = briefing_with(ITALIAN_PASSPORT | ENTRY_STAMP | {"nationality": "Mexican"}, BOTH)
    asked = asked_now(briefing)
    # the end of the legal stay is needed for step 1 (the online application); the visa page for the IRO file, so
    # "Did you need a visa?" comes with that later step (2026-11-30)
    assert "legal_stay_expiry_date" in asked and "nationality" not in asked
    assert "visa_required" in {q.field for q in briefing.later}
    assert "visa_page_present" not in asked        # only after "Did you need a visa?" says yes


def test_a_question_an_exemption_makes_unnecessary_is_not_asked():
    """Cause 3: "do you have the visa page?" was asked of an Italian (no visa needed) and before the passport."""
    assert "visa_page_present" not in asked_now(briefing_with({}, []))                       # the passport decides
    italian = briefing_with(ITALIAN_PASSPORT, ["passport_identity_page"])         # entry stamp not read yet
    assert "visa_page_present" not in {q.field for q in italian.questions}           # not needed at all
    # the card fee is a to-do since 2026-11-30 ("Pay the card fee": paid, or "I don't have to pay it")
    assert "fee_payment_required" in PACK.todo_fields() and "fee_payment_required" not in asked_now(briefing_with({}, []))


@pytest.mark.parametrize("printed", ["ITALIANA", "Repubblica Italiana", "DEUTSCH", "FRANÇAISE", "ESPAÑOLA",
                                     "BRITISH CITIZEN", "NEDERLANDSE"])
def test_the_nationality_as_passports_print_it_finds_the_visa_free_days(printed):
    """Cause 4: an Italian passport prints "ITALIANA"; the table knew only Italian / Italy / ITA."""
    assert table_value(PACK, "visa_free_days", printed) == 90
    state = state_of(ENTRY_STAMP | {"nationality": printed})
    assert state["known_facts"]["legal_stay_expiry_date"] == "2026-12-09"
