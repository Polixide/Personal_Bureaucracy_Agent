"""Did the user really say it? Code checks every fact the chat assistant wants to record.

Seen live with qwen2.5:3b (2026-11-20): asked "Explain where I am", it recorded "exchange student: yes" and a stay
end date of 2026-12-31; told "I lost my ID card last week", it also recorded "loss reported: yes". Recorded chat
facts stay unconfirmed, but they must still come from the user's words. A fact is accepted only when the message
shows it:
  - a date: the same day written in the message with digits (31.12.2026, 2026-12-31), or written with a month name
    in any language with the same day and year ("31 December 2026", "31 dicembre 2026", "December 31, 2026");
  - a number: its digits are in the message;
  - yes/no: the plan is asking that question right now and the message is not only a question (the model reads the
    answer, in any language), or the message uses a word of the field's name or question ("reported" for
    loss_reported);
  - text: a word of the value is in the message ("lost" for "lost (or stolen)").
Otherwise the call is refused and the model is told to ask the user. What the model reads in the message (yes or no,
which month) is the model's job: code keeps no word lists of the user's language (removed 2026-11-30, the user asked
for no hard-coded vocabularies). A recorded value stays unconfirmed until the user confirms it with one click.
"""
import re
from datetime import date

from src.document_processing.evidence import normalized
from src.agent.gate1 import written_dates
from src.document_processing.vision import dates_in
from src.models import Pack

QUESTION_END = ("?", "\uff1f", "\u061f")      # ?, full-width ?, Arabic ?: punctuation, not words
STOPWORDS = {"have", "has", "will", "your", "you", "with", "from", "that", "this", "when", "what", "where", "which",
             "there", "they", "their", "would", "should", "could", "does", "date", "please", "about", "into", "than"}
MIN_WORD = 4


def words(text: str) -> set[str]:
    """Lower-case words without accents, at least MIN_WORD letters, without filler words."""
    return {word for word in re.findall(r"[a-z0-9]+", normalized(text)) if len(word) >= MIN_WORD and word not in STOPWORDS}


def message_dates(message: str) -> set[date]:
    """Every date written in the message with digits (31.12.2026, 2026-12-31)."""
    return {day for day, _ in dates_in(message)}


def as_date(value) -> date | None:
    if isinstance(value, date):
        return value
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        days = dates_in(text)
        return days[0][0] if days else None


def shares_word(message: str, text: str) -> bool:
    """A word of `text` (or a word starting with the same five letters) appears in the message."""
    said = words(message)
    for word in words(text):
        if word in said or any(len(word) >= 5 and other.startswith(word[:5]) for other in said):
            return True
    return False


def states_something(message: str) -> bool:
    """The message tells something (a date, or no question at all), not only asks.

    Seen live: asked "Do I need an appointment?", a small model recorded an invented field. A message with a question
    gets no record_fact tool unless it writes a date ("Ciao! A che punto sono?" asks: seen live 2026-11-30, counted
    as a statement because of "Ciao!", a small model recorded facts); "I lost my card last week", "Sì" or "My
    passport ends on 15.07.2027" do. A question is told by its punctuation, so this works in any language.
    """
    if message_dates(message) or written_dates(message):
        return True
    sentences = [part.strip() for part in re.split(r"(?<=[.!?\uff1f\u061f;])\s+|\n+", message) if part.strip()]
    asks = any(sentence.endswith(QUESTION_END) or sentence.startswith("\u00bf") for sentence in sentences)
    return bool(sentences) and not asks


def stated_in(message: str, pack: Pack, field: str, value, asked: set[str] | None = None) -> bool:
    """True when the message shows this value for this field (see the module docstring).

    `asked`: the fields the plan is asking right now; the model reads the user's yes or no to one of them.
    """
    spec = pack.field(field)
    if spec is None:
        return True                      # the tool itself refuses unknown fields
    if spec.type == "date":
        day = as_date(value)
        return day is not None and (day in message_dates(message) or (day.day, day.year) in written_dates(message))
    if spec.type == "int":
        digits = re.sub(r"\D", "", str(value))
        return bool(digits) and digits in re.sub(r"\D", " ", message).split()
    if spec.type == "bool":
        if field in (asked or set()) and states_something(message):     # an answer, not only a question
            return True
        return shares_word(message, f"{field.replace('_', ' ')} {spec.question}")
    return shares_word(message, str(value))
