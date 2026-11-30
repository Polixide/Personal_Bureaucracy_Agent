"""Words in the languages users write in: month names, yes / no, first-person openings, negations.

The chat assistant answers in the user's language, and code checks what the user wrote and what the model wrote
(src/agent/stated.py, src/agent/gate1.py). Those checks used English (and Turkish month names) only, so an Italian
"Sono entrato il 3 settembre 2026" or "Sì, sono in Turchia" was refused as "not stated by the user" (seen
2026-11-30). Words are compared without accents and in lower case (src/document_processing/evidence.normalized).
"""

import re
import unicodedata


def plain_lower(text: str) -> str:
    """Lower case without accents ("Sì" -> "si", "Février" -> "fevrier", "ı" -> "i"): how words are compared."""
    text = text.casefold().replace("\u0131", "i")
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


def words_of(text: str) -> set[str]:
    """The words of a text, compared without accents and case."""
    return set(re.findall(r"[a-z0-9']+", plain_lower(text)))


# Month names (and common abbreviations) in English, Turkish, Italian, Spanish, French, German and Portuguese.
MONTH_NAMES: dict[str, int] = {}
for _number, _names in enumerate([
        ("january", "jan", "ocak", "gennaio", "gen", "enero", "ene", "janvier", "janv", "januar", "janeiro"),
        ("february", "feb", "subat", "febbraio", "febrero", "fevrier", "fevr", "februar", "fevereiro", "fev"),
        ("march", "mar", "mart", "marzo", "mars", "marz", "marco"),
        ("april", "apr", "nisan", "aprile", "abril", "abr", "avril", "avr"),
        ("may", "mayis", "maggio", "mag", "mayo", "mai", "maio"),
        ("june", "jun", "haziran", "giugno", "giu", "junio", "juin", "juni", "junho"),
        ("july", "jul", "temmuz", "luglio", "lug", "julio", "juillet", "juil", "juli", "julho"),
        ("august", "aug", "agustos", "agosto", "ago", "aout"),
        ("september", "sep", "sept", "eylul", "settembre", "set", "septiembre", "setiembre", "septembre", "setembro"),
        ("october", "oct", "ekim", "ottobre", "ott", "octubre", "octobre", "oktober", "okt", "outubro", "out"),
        ("november", "nov", "kasim", "novembre", "noviembre", "novembro"),
        ("december", "dec", "aralik", "dicembre", "dic", "diciembre", "decembre", "dezember", "dez", "dezembro")],
        start=1):
    for _name in _names:
        MONTH_NAMES[_name] = _number

YES_WORDS = {"yes", "yeah", "yep", "evet", "si", "sì", "certo", "esatto", "oui", "ja", "sim", "claro", "correct",
             "right", "exactly"}
NO_WORDS = {"no", "nope", "not", "hayir", "non", "nein", "nao", "never", "mai"}

# Words a statement about oneself starts with ("I lost my card", "Sono entrato il...", "Mi pasaporte...").
STATEMENT_STARTS = {
    "i", "i'm", "im", "i've", "my", "we", "our", "it", "yes", "no",                      # English
    "evet", "hayir", "ben", "benim",                                                     # Turkish
    "io", "sono", "ho", "mi", "il", "la", "lo", "le", "mio", "mia", "si", "sì", "non", "abbiamo", "siamo",   # Italian
    "yo", "soy", "estoy", "tengo", "mis", "nosotros",                                    # Spanish
    "je", "j'ai", "j", "mon", "ma", "mes", "oui", "nous",                                # French
    "ich", "mein", "meine", "ja", "nein", "wir",                                         # German
    "eu", "meu", "minha", "sim", "nao",                                                  # Portuguese
}

# Frequent short words of each language: code names the language of a message, so even a small local model is told
# explicitly which language to answer in (seen 2026-11-30: qwen2.5:3b answered an Italian message in English).
LANGUAGE_WORDS = {
    "English": {"the", "is", "what", "how", "my", "do", "where", "when", "please", "hello", "hi", "thanks", "need",
                "should", "can", "have", "am", "are"},
    "Italian": {"ciao", "che", "sono", "cosa", "devo", "il", "di", "per", "non", "come", "punto", "adesso", "grazie",
                "ho", "mi", "una", "del", "della", "quando", "dove", "perche", "posso", "mio", "mia", "buongiorno"},
    "Spanish": {"hola", "que", "soy", "estoy", "como", "para", "por", "los", "las", "tengo", "donde", "cuando",
                "gracias", "necesito", "puedo", "mi", "es"},
    "French": {"bonjour", "je", "suis", "est", "pour", "les", "des", "une", "comment", "merci", "quand", "ou", "dois",
               "mon", "ma", "peux", "avec"},
    "German": {"hallo", "ich", "bin", "ist", "und", "die", "der", "das", "wie", "was", "wann", "danke", "muss",
               "mein", "meine", "kann"},
    "Turkish": {"merhaba", "ben", "ne", "nasil", "icin", "bir", "ve", "var", "yok", "tesekkurler", "nerede", "neden"},
    "Portuguese": {"ola", "eu", "sou", "estou", "nao", "obrigado", "obrigada", "onde", "preciso", "posso", "meu",
                   "minha"},
}


def message_language(message: str) -> str | None:
    """The language most of the message's frequent words belong to, or None when it is not clear (a tie, no hit)."""
    found = words_of(message)
    scores = {language: len(found & words) for language, words in LANGUAGE_WORDS.items()}
    best = max(scores.values())
    leaders = [language for language, score in scores.items() if score == best]
    return leaders[0] if best > 0 and len(leaders) == 1 else None


# Words that, just before "submitted / paid / sent", mean it did NOT happen or is a condition ("nothing is sent",
# "once your application is submitted", "non è stato inviato", "dopo che hai pagato").
NOT_DONE_WORDS = {
    "not", "never", "nothing", "no", "none", "nobody", "yet", "once", "after", "when", "whenever", "until", "before",
    "if", "unless", "soon", "will", "would", "can", "could", "must", "should", "might", "need", "needs", "to",
    "non", "mai", "niente", "nulla", "nessuno", "ancora", "quando", "dopo", "appena", "se", "finche", "prima",
    "dovrai", "devi", "puoi", "sara", "saranno",
}
