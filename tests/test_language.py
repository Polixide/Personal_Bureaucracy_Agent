"""The user's language (2026-11-30): Gate 1 reads negations and conditions, facts and dates in other languages.

Before: "Nothing is sent until you approve it" was refused as a completion claim, "TR123" as an invented rule id,
and "Sono entrato il 3 settembre 2026" / "Sì, sono in Turchia" as facts the user did not state.
"""
from datetime import date

import pytest

from src.agent import gate1
from src.agent.chat import asks_to_prepare
from src.agent.stated import message_dates, stated_in, states_something
from src.pack import load_pack

PACK = load_pack("ikamet_first")
GATE = gate1.GateContext(pack=PACK)


def codes(text: str) -> list[str]:
    return [issue.code for issue in gate1.verify_text(text, GATE)]


@pytest.mark.parametrize("text", [
    "Nothing is sent until you approve it.",
    "Once your application is submitted, you get a GI number.",
    "After the fee is paid, keep the receipt.",
    "If you already paid, upload the receipt.",
    "The e-mail is not sent: you send it yourself.",
    "La domanda non è stata ancora inviata.",
    "Quando la domanda è stata inviata, riceverai un numero.",
])
def test_negated_or_conditional_completion_is_not_a_claim(text):
    assert "COMPLETION_CLAIM" not in codes(text)


@pytest.mark.parametrize("text", [
    "Your application has been submitted.",
    "No problem, your form has been submitted.",
    "La tua domanda è stata inviata.",
    "Ho pagato la tassa per te.",
])
def test_a_real_completion_claim_is_still_refused(text):
    assert "COMPLETION_CLAIM" in codes(text)


def test_only_this_procedures_rule_prefixes_count_as_rule_ids():
    assert codes("Check the TR123 code on the receipt.") == []
    assert codes("See R999.") == ["INVENTED_RULE_ID"]


def test_written_dates_are_checked_in_other_languages():
    assert codes("Fai la domanda entro il 9 dicembre 2026.") == ["UNSUPPORTED_DATE"]
    assert gate1.dates_in("le 3 février 2027") == [date(2027, 2, 3)]


def test_a_date_written_in_italian_is_a_fact_the_user_stated():
    message = "Sono entrato in Turchia il 3 settembre 2026"
    assert states_something(message)
    assert message_dates(message) == {date(2026, 9, 3)}
    assert stated_in(message, PACK, "latest_entry_date", "2026-09-03")


def test_a_yes_in_another_language_answers_a_question_the_plan_asks():
    message = "Sì, sono già in Turchia"
    assert stated_in(message, PACK, "is_in_turkiye", True, asked={"is_in_turkiye"})
    assert not stated_in(message, PACK, "is_in_turkiye", False, asked={"is_in_turkiye"})   # yes is not "no"
    assert not stated_in(message, PACK, "is_in_turkiye", True)       # a question nobody asked needs its own words
    assert not stated_in("Sì e no", PACK, "is_in_turkiye", True, asked={"is_in_turkiye"})


def test_requests_to_prepare_something_are_understood_in_other_languages():
    assert asks_to_prepare("Puoi prepararmi un promemoria?")
    assert asks_to_prepare("Scrivi una bozza di email per l'IRO")
    assert not asks_to_prepare("Ciao, a che punto sono?")


def test_code_names_the_language_of_the_message_for_the_model():
    """A small local model answered an Italian message in English: code now names the reply language."""
    from src.language import message_language
    assert message_language("Ciao! A che punto sono e cosa devo fare adesso?") == "Italian"
    assert message_language("What should I do now?") == "English"
    assert message_language("Bonjour, je dois faire quoi ?") == "French"
    assert message_language("ok") is None                       # not clear: the model decides


def test_the_chat_prompt_says_which_language_to_answer_in(tmp_path):
    from agent_helpers import USER, seed
    from fakes import ScriptedBackend
    from src.agent.chat import run_chat
    from src.pack import load_all_packs
    from src.twin.store import TwinStore
    with TwinStore(tmp_path / "twin.sqlite") as store:
        seed(store, {})
        backend = ScriptedBackend([{"thought": "Answer.", "action": "final_answer",
                                    "args": {"summary": "Sei al passo 1: carica il passaporto."}}])
        run_chat("Ciao, cosa devo fare adesso?", store, load_all_packs(), USER, date(2026, 11, 30), backend,
                 review=False)
    assert "REPLY LANGUAGE: Italian" in backend.calls[0]["messages"][1]["content"]
