"""Fixes of 2026-11-30 (synthetic data only).

  - a document uploaded in the Now card keeps its own type: the asked-for type is only a fallback;
  - printed hyphens and spaces of PDF text layers (soft hyphen, non-breaking space) are read as "-" and " ";
  - a value the typed reader found ambiguous gets a second reading instead of staying unread;
  - a corrected value replaces the unsure reading on screen and in the state the assistant sees.
"""
from datetime import date

from fakes import ScriptedBackend
from src.document_processing.extractor import extract_pages
from src.document_processing.schemas import HealthInsurance, SourceEvidence
from src.pack import load_pack
from src.tools.extract_document import extract_file
from src.twin import service
from src.twin.facts import source_values
from src.twin.models import Fact, TwinDocument
from src.twin.store import TwinStore

IKAMET = load_pack("ikamet_first")
RENEWAL = load_pack("tc_kimlik_renewal")
TODAY = date(2026, 11, 30)


# ------------------------------------------------- the Now card's document --
def test_another_document_uploaded_in_the_now_card_keeps_its_own_type(tmp_path):
    path = tmp_path / "card.txt"
    path.write_text("REPUBLIC OF TÜRKİYE IDENTITY CARD\nValid until: 14.03.2027", encoding="utf-8")
    backend = ScriptedBackend([{"fields": [{"field": "expiry_date", "value": "14.03.2027", "page": 1,
                                            "quote": "Valid until: 14.03.2027"}]}])
    [card] = extract_file(path, RENEWAL, backend=backend, expected="id_card_fee_receipt").observations
    assert card.doc_type == "tc_kimlik_karti"          # before: stored as the fee receipt the card had asked for


def test_the_asked_for_document_is_used_only_when_the_file_says_nothing(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("Lorem ipsum dolor sit amet", encoding="utf-8")
    [unknown] = extract_file(path, RENEWAL, backend=None).observations
    [fallback] = extract_file(path, RENEWAL, backend=None, expected="tc_kimlik_karti").observations
    assert unknown.doc_type == "unknown"
    assert fallback.doc_type == "tc_kimlik_karti" and fallback.found_by == "user"


def test_an_unknown_asked_for_type_is_ignored(tmp_path):
    path = tmp_path / "x.txt"
    path.write_text("Lorem ipsum dolor sit amet", encoding="utf-8")
    [observation] = extract_file(path, RENEWAL, backend=None, expected="no_such_document").observations
    assert observation.doc_type == "unknown"


def test_the_model_does_not_see_the_app_only_argument():
    from src.tools.registry import build_registry, describe_tools
    described = {item["name"]: item for item in describe_tools(build_registry())}
    assert "expected_type" not in described["extract_document"]["args"]


# ------------------------------------------------------ printed characters --
def test_printed_hyphens_and_spaces_are_read_as_plain_characters(tmp_path):
    path = tmp_path / "policy.txt"
    path.write_text("Policy number: POL­SYN–77881", encoding="utf-8")
    [page] = extract_pages(path)
    assert page.text == "Policy number: POL-SYN-77881"


# ------------------------------------------------------ ambiguous values --
def evidence(field, raw, value, snippet):
    return SourceEvidence(field=field, original_value=raw, normalized_value=value, snippet=snippet,
                          line_number=1, page_number=1)


def test_a_value_the_typed_reader_found_ambiguous_gets_a_second_reading(tmp_path):
    info = HealthInsurance(holder_name="Alex Example", ambiguous_fields=["coverage_end_date"],
                           source_pages={"holder_name": 1}, source_snippets={"holder_name": "Insured person: Alex Example"},
                           source_evidence=[evidence("holder_name", "Alex Example", "Alex Example",
                                                     "Insured person: Alex Example")])
    path = tmp_path / "policy.txt"
    path.write_text("Insured person: Alex Example\nCoverage end: 30.06.2027", encoding="utf-8")
    backend = ScriptedBackend([{"fields": [{"field": "coverage_end_date", "value": "30.06.2027", "page": 1,
                                            "quote": "Coverage end: 30.06.2027"}]}])
    result = extract_file(path, IKAMET, backend=backend, processor=lambda *args, **kwargs: info,
                          bundle=lambda p, i: [i])
    facts = {fact.field: fact for fact in result.observations[0].facts}
    assert facts["insurance_end_date"].value == date(2027, 6, 30)
    assert facts["insurance_end_date"].requires_confirmation       # the typed reader's checks did not accept it
    asked = backend.calls[0]["schema"]["$defs"]["ProposedField"]["properties"]["field"]["enum"]
    assert "coverage_end_date" in asked


# -------------------------------------------------------- corrected values --
def stamp_with_reading(store: TwinStore, value: date, confirmed: bool) -> None:
    store.set_active_procedure("u", IKAMET.id)
    store.save_document("u", TwinDocument(doc_id="d1", file_path="stamp.pdf", status="analyzed",
                                          doc_type="turkiye_entry_stamp"))
    store.add_fact(Fact(user_id="u", procedure_id=IKAMET.id, field="latest_entry_date", value=value,
                        provenance="document", source_ref="d1", confirmed=confirmed))


def test_a_corrected_value_replaces_the_unsure_reading_everywhere():
    with TwinStore(":memory:") as store:
        stamp_with_reading(store, date(2026, 9, 1), confirmed=False)
        service.correct_document_field(store, IKAMET, "u", "d1", "latest_entry_date", "2026-09-10")
        view = service.twin_view(store, IKAMET, "u", TODAY)
        assert view.unconfirmed == []                                   # no "please check" with the old value
        assert view.values["latest_entry_date"] == date(2026, 9, 10)
        assert source_values(view, "d1") == {"latest_entry_date": date(2026, 9, 10)}


def test_a_document_card_shows_one_value_per_field_after_a_correction():
    with TwinStore(":memory:") as store:
        stamp_with_reading(store, date(2026, 9, 1), confirmed=True)
        service.correct_document_field(store, IKAMET, "u", "d1", "latest_entry_date", "2026-09-10")
        view = service.twin_view(store, IKAMET, "u", TODAY)
        assert len(view.sources["latest_entry_date"]) == 2               # the reading is kept in the history
        assert source_values(view, "d1") == {"latest_entry_date": date(2026, 9, 10)}


def test_an_unsure_reading_corrected_before_this_fix_is_hidden_too():
    with TwinStore(":memory:") as store:
        stamp_with_reading(store, date(2026, 9, 1), confirmed=False)
        service.record_statement(store, IKAMET, "u", "latest_entry_date", "2026-09-10", confirmed=True,
                                 source_ref="d1")                        # a correction that did not close the reading
        view = service.twin_view(store, IKAMET, "u", TODAY)
        assert view.unconfirmed == []
        assert view.values["latest_entry_date"] == date(2026, 9, 10)


# ------------------------------------------------- who decides what is read --
def test_a_cloud_reader_also_returns_other_facts_of_the_procedure_the_document_shows(tmp_path):
    """2026-11-30: the pack lists what a document must give; a cloud reader may also return other facts of the
    procedure written on it (here a phone number on an address proof). Code checks the quote; the user confirms."""
    path = tmp_path / "dorm.txt"
    path.write_text("DORMITORY CERTIFICATE\nAddress: Orta Mah. Universite Cad. 27, Tuzla, Istanbul\n"
                    "Phone: +90 500 000 00 00", encoding="utf-8")
    reply = {"fields": [{"field": "turkey_address", "value": "Orta Mah. Universite Cad. 27, Tuzla, Istanbul",
                         "page": 1, "quote": "Address: Orta Mah. Universite Cad. 27, Tuzla, Istanbul"},
                        {"field": "turkey_phone", "value": "+90 500 000 00 00", "page": 1,
                         "quote": "Phone: +90 500 000 00 00"},
                        {"field": "contact_email", "value": "x@example.org", "page": 1, "quote": "x@example.org"}]}
    cloud = ScriptedBackend([reply, reply])
    cloud.cloud = True
    [document] = extract_file(path, IKAMET, doc_type="address_proof_document", backend=cloud).observations
    facts = {fact.field: fact for fact in document.facts}
    assert facts["turkey_phone"].value == "+90 500 000 00 00" and facts["turkey_phone"].requires_confirmation
    assert "contact_email" not in facts                       # not written on the page: refused by code
    assert any("Also read" in note and "turkey phone" in note for note in document.notes)
    local = ScriptedBackend([reply, reply])
    [document] = extract_file(path, IKAMET, doc_type="address_proof_document", backend=local).observations
    assert "turkey_phone" not in {fact.field for fact in document.facts}    # a local model keeps the pack's list
