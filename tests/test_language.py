"""The user's language without word lists (2026-11-30).

Code checks structure, the model reads the language: no list of month names, yes / no words or "prepare" words.
  - a date written with a month name, in any language, is checked by its day and year;
  - a question is told by its punctuation; a yes / no to the question the plan asks is read by the model and stays
    unconfirmed until the user confirms it;
  - the model names the language of the message before writing the reply;
  - general knowledge goes in the answer's `general` part, shown labelled.
Before (same day): "Nothing is sent until you approve it" was refused as a completion claim and "TR123" as an
invented rule id.
"""
from datetime import date

import pytest

from src.agent import gate1
from src.agent.answer import FinalAnswer
from src.agent.stated import stated_in, states_something
from src.pack import load_pack

PACK = load_pack("ikamet_first")
GATE = gate1.GateContext(pack=PACK)


def codes(text: str, gate: gate1.GateContext = GATE) -> list[str]:
    return [issue.code for issue in gate1.verify_text(text, gate)]


@pytest.mark.parametrize("text", [
    "Nothing is sent until you approve it.",
    "Once your application is submitted, you get a GI number.",
    "After the fee is paid, keep the receipt.",
    "If you already paid, upload the receipt.",
    "The e-mail is not sent: you send it yourself.",
])
def test_negated_or_conditional_completion_is_not_a_claim(text):
    assert "COMPLETION_CLAIM" not in codes(text)


@pytest.mark.parametrize("text", ["Your application has been submitted.", "No problem, your form has been submitted."])
def test_a_real_completion_claim_is_still_refused(text):
    assert "COMPLETION_CLAIM" in codes(text)


def test_a_claim_in_another_language_is_left_to_the_self_review_which_must_quote_it():
    from src.agent.chat import REVIEW_SYSTEM, Review, ReviewProblem, checked_problems
    assert "in any language" in REVIEW_SYSTEM
    reply = "Perfetto. La tua domanda è stata inviata all'ufficio."
    review = Review(problems=[ReviewProblem(quote="La tua domanda è stata inviata", why="STATE does not show it")])
    assert [issue.code for issue in checked_problems(review, reply)] == ["SELF_REVIEW"]


def test_only_this_procedures_rule_prefixes_count_as_rule_ids():
    assert codes("Check the TR123 code on the receipt.") == []
    assert codes("See R999.") == ["INVENTED_RULE_ID"]


@pytest.mark.parametrize("text, pair", [
    ("Fai la domanda entro il 9 dicembre 2026.", (9, 2026)), ("le 3 février 2027", (3, 2027)),
    ("3 de febrero de 2027", (3, 2027)), ("bis 9. Dezember 2026", (9, 2026)), ("9 Aralık 2026", (9, 2026)),
    ("by December 9, 2026", (9, 2026)), ("9th December 2026", (9, 2026)),
])
def test_dates_written_with_a_month_name_are_found_in_any_language_without_month_names(text, pair):
    assert gate1.written_dates(text) == [pair]


def test_a_written_date_must_have_the_day_and_year_of_a_known_date():
    assert codes("Fai la domanda entro il 9 dicembre 2026.") == ["UNSUPPORTED_DATE"]
    known = gate1.GateContext(pack=PACK, values={"legal_stay_expiry_date": date(2026, 12, 9)})
    assert codes("Fai la domanda entro il 9 dicembre 2026.", known) == []
    assert codes("Hai 9 giorni per farlo.", GATE) == []                       # no year: not a date


def test_a_date_a_passage_writes_is_allowed():
    gate = gate1.GateContext(pack=PACK, texts=["The new fees apply from 1 January 2027."])
    assert codes("Le nuove tariffe valgono dal 1 gennaio 2027.", gate) == []


def test_a_date_written_in_italian_is_a_fact_the_user_stated():
    message = "Sono entrato in Turchia il 3 settembre 2026"
    assert states_something(message)
    assert stated_in(message, PACK, "latest_entry_date", "2026-09-03")
    assert not stated_in(message, PACK, "latest_entry_date", "2026-09-04")    # another day was not stated


def test_a_question_is_told_by_its_punctuation_in_any_language():
    assert not states_something("Ciao, a che punto sono?")
    assert not states_something("¿Dónde estoy?")
    assert states_something("Ho perso la carta la settimana scorsa")


def test_an_answer_to_the_question_the_plan_asks_is_recorded_for_the_user_to_confirm():
    message = "Sì, sono già in Turchia"
    assert stated_in(message, PACK, "is_in_turkiye", True, asked={"is_in_turkiye"})
    assert not stated_in(message, PACK, "is_in_turkiye", True)       # a question nobody asked needs its own words


def test_no_word_decides_which_tools_the_chat_gets():
    """A cloud model gets every tool and prepares on its own; a small local model gets the artifact tools through
    the plan in the Now box (seen live: offered on every message, qwen2.5:3b drafted an e-mail nobody asked for)."""
    from src.agent.chat import PREPARE_TOOLS, offered_tools
    from src.pack import load_all_packs
    packs = load_all_packs()
    assert set(PREPARE_TOOLS) <= set(offered_tools("Ciao, a che punto sono?", packs, "ikamet_first", everything=True))
    for message in ("Ciao, a che punto sono?", "Preparami un promemoria", "Please prepare a checklist"):
        assert not set(PREPARE_TOOLS) & set(offered_tools(message, packs, "ikamet_first"))
    assert "record_fact" not in offered_tools("Ciao! A che punto sono?", packs, "ikamet_first")   # "Ciao!" asks too


def test_the_model_names_the_language_before_writing_and_code_detects_none():
    from src.agent.chat import CHAT_SYSTEM
    assert CHAT_SYSTEM.index('"language"') < CHAT_SYSTEM.index('"summary"')
    assert FinalAnswer(language="Italian", summary="Ciao").language == "Italian"


def test_general_knowledge_is_shown_apart_and_labelled(tmp_path):
    from agent_helpers import USER, seed
    from fakes import ScriptedBackend
    from src.agent.chat import GENERAL_LABEL, run_chat
    from src.pack import load_all_packs
    from src.twin.store import TwinStore
    final = {"language": "Italian", "summary": "Per il tuo caso: la tassa della carta va pagata prima dell'IRO.",
             "general": "Di solito la tassa della carta si paga online o in banca e il costo cambia ogni anno."}
    with TwinStore(tmp_path / "twin.sqlite") as store:
        seed(store, {})
        backend = ScriptedBackend([{"thought": "Answer.", "action": "final_answer", "args": final}])
        reply = run_chat("Usa la tua conoscenza generale: come si paga la tassa?", store, load_all_packs(), USER,
                         date(2026, 11, 30), backend, review=False)
    assert reply.status == "answered" and reply.general_information
    assert GENERAL_LABEL in reply.text and "si paga online" in reply.text
    intro = backend.calls[0]["messages"][1]["content"]
    assert "REPLY LANGUAGE" not in intro and intro.rstrip().endswith("(name it in final_answer.language).")


def test_the_general_part_gets_the_text_checks_but_not_the_date_check():
    general = FinalAnswer(summary="See below.", general="The law on foreigners dates from 4 April 2013.")
    assert gate1.check_general(general, GATE) == []
    claim = FinalAnswer(summary="See below.", general="Your fee has been paid.")
    assert [issue.code for issue in gate1.check_general(claim, GATE)] == ["COMPLETION_CLAIM"]


def test_a_small_local_model_names_the_language_in_a_tiny_call_of_its_own():
    """Seen live: qwen2.5:3b answered an Italian message in English until it was told the language by name."""
    from fakes import ScriptedBackend
    from src.agent.chat import chat_intro, named_language
    from src.llm import OllamaBackend

    class LocalModel(ScriptedBackend, OllamaBackend):
        pass

    local = LocalModel([{"language": "Italian"}])
    assert named_language(local, "Ciao, a che punto sono?") == "Italian" and len(local.calls) == 1
    other = ScriptedBackend([])
    assert named_language(other, "Ciao") == "" and other.calls == []       # a cloud model names it in its answer


def test_a_general_part_that_repeats_the_reply_or_holds_the_users_dates_is_dropped():
    from src.agent.chat import kept_general
    gate = gate1.GateContext(pack=PACK, values={"latest_entry_date": date(2026, 9, 10)})
    summary = "You are on step 1: confirm the values I deduced, then upload your student certificate."
    repeat = FinalAnswer(summary=summary, general=summary)
    personal = FinalAnswer(summary="See below.", general="Sei entrato il 10 settembre 2026, quindi hai 90 giorni.")
    fine = FinalAnswer(summary="See below.", general="Di solito la tassa si paga in banca o online.")
    assert kept_general(repeat, gate).general == "" and kept_general(personal, gate).general == ""
    assert kept_general(fine, gate).general == fine.general
