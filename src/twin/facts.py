"""From stored facts to the values the rule engine may use. Deterministic and pack-driven.

Rules (the provenance guarantees of milestone 1, now generic):
  1. Only confirmed facts count. Unconfirmed chat statements and observations that need
     confirmation are listed separately and never reach the rules.
  2. A resolution (the user's explicit choice) wins over every other value of that field.
  3. Within one source, the user's correction wins over the document's observation.
  4. If different sources disagree, the value is withheld (unknown) and the conflict is reported.
  5. Derived fields (procedure.json `derived`) are computed by code from the resulting values,
     unless the field already has an explicit value.
  6. A derivation marked `confirm` is a deduction ("you are in Türkiye: your entry stamp says so"): its value is
     kept apart in `implied`, shown to the user as a value to check, and counts only once the user confirms it.
"""
import hashlib
import json
import unicodedata
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field

from src.models import DerivedField, FactMap, FactValue, Pack
from src.pack import coerce_value
from src.twin.models import RESOLUTION_REF, Fact, TwinDocument


class FactView(BaseModel):
    """What the Twin currently knows, ready for evaluation and display."""
    values: dict[str, FactValue] = Field(default_factory=dict)
    sources: dict[str, list[Fact]] = Field(default_factory=dict)
    conflicts: dict[str, list[FactValue]] = Field(default_factory=dict)
    unconfirmed: list[Fact] = Field(default_factory=list)
    derived: dict[str, FactValue] = Field(default_factory=dict)
    implied: dict[str, FactValue] = Field(default_factory=dict)     # deductions waiting for the user's yes (rule 6)

    def fact_map(self) -> FactMap:
        """Values for src.rules (unknown fields are simply absent)."""
        return dict(self.values)


def comparison_key(value: Any) -> Any:
    """Equal-for-conflict form: text is NFKC-casefolded with punctuation-insensitive spacing."""
    if not isinstance(value, str):
        return value
    text = unicodedata.normalize("NFKC", value).casefold().replace(",", " ")
    return " ".join(text.split())


def _value_of_source(facts: list[Fact]) -> Fact:
    """One source's current value: a user correction beats the document; otherwise the newest."""
    corrections = [fact for fact in facts if fact.provenance == "user_stated"]
    chosen = corrections or facts
    return max(chosen, key=lambda fact: fact.fact_id or 0)


def _superseded(fact: Fact, confirmed: list[Fact]) -> bool:
    """An unsure reading the user later corrected for the same document (only the corrected value is current)."""
    return any(other.field == fact.field and other.source_ref == fact.source_ref and other.provenance == "user_stated"
               and (other.fact_id or 0) > (fact.fact_id or 0) for other in confirmed)


def source_values(view: "FactView", source_ref: str) -> dict[str, FactValue]:
    """The value each field has from one source now (a document): the user's correction beats the reading."""
    found: dict[str, FactValue] = {}
    for field, facts in view.sources.items():
        mine = [fact for fact in facts if fact.source_ref == source_ref]
        if mine:
            found[field] = _value_of_source(mine).value
    return found


def _resolve_field(facts: list[Fact]) -> tuple[FactValue | None, list[FactValue]]:
    """Value of one field and, if sources disagree, the competing values."""
    resolutions = [fact for fact in facts if fact.source_ref == RESOLUTION_REF]
    if resolutions:
        return max(resolutions, key=lambda fact: fact.fact_id or 0).value, []
    by_source: dict[str, list[Fact]] = {}
    for fact in facts:
        by_source.setdefault(fact.source_ref, []).append(fact)
    candidates = [_value_of_source(group).value for group in by_source.values()]
    candidates = [value for value in candidates if value is not None]
    distinct: dict[Any, FactValue] = {}
    for value in candidates:
        distinct.setdefault(comparison_key(value), value)
    if len(distinct) == 1:
        return next(iter(distinct.values())), []
    return None, list(distinct.values())


def months_between(start: date, end: date) -> int | None:
    """Whole calendar months from start to end (minus one if the end day is earlier)."""
    if not isinstance(start, date) or not isinstance(end, date) or end < start:
        return None
    return (end.year - start.year) * 12 + end.month - start.month - (1 if end.day < start.day else 0)


def _document_fields_present(pack: Pack, document: TwinDocument, confirmed: list[Fact]) -> set[str]:
    """Document fields backed by evidence, plus fields the user corrected for that document."""
    observation = document.observation or {}
    present = set((observation.get("grounded") or {}).keys())
    spec = pack.document(document.doc_type or "")
    corrected = {fact.field for fact in confirmed if fact.source_ref == document.doc_id}
    if spec is not None:
        present |= {extract.source_field() for extract in spec.extracts if extract.field in corrected}
    return present


def _derive(pack: Pack, rule: DerivedField, values: dict[str, FactValue], documents: list[TwinDocument],
            confirmed: list[Fact], today: date) -> FactValue | None:
    if rule.op == "today":
        return today
    if rule.op == "months_between":
        start, end = (values.get(name) for name in rule.args)
        return months_between(start, end) if start is not None and end is not None else None
    if rule.op in ("true_if_all", "false_if_all"):
        args = [values.get(name) for name in rule.args]
        if all(arg is not None and arg is not False for arg in args):
            return rule.op == "true_if_all"
        return None
    if rule.op == "document_complete":
        for document in documents:
            if document.status == "analyzed" and document.doc_type == rule.doc_type:
                if set(rule.required) <= _document_fields_present(pack, document, confirmed):
                    return True
        return None
    if rule.op in ("missing_documents", "documents_complete"):
        return _document_count(rule, documents)
    if rule.op == "add_days":
        start, days = values.get(rule.args[0]), day_count(rule.args[1], values)
        return add_days(start, days)
    if rule.op == "lookup":
        return table_value(pack, rule.table, values.get(rule.args[0]))
    if rule.op == "value_if_all":
        args = [values.get(name) for name in rule.args]
        if all(arg is not None and arg is not False for arg in args):
            return coerce_value(pack.field(rule.field), rule.value)
        return None
    raise ValueError(f"Unknown derivation {rule.op!r}")


def day_count(arg: str, values: dict[str, FactValue]) -> FactValue | None:
    """add_days' second argument: a whole number written in the pack ("-60") or a field holding one."""
    text = arg.strip()
    if text.lstrip("-").isdigit():
        return int(text)
    return values.get(arg)


def add_days(start: Any, days: Any) -> date | None:
    """start + days, when start is a date and days a whole number (never a bool)."""
    if not isinstance(start, date) or not isinstance(days, int) or isinstance(days, bool):
        return None
    return start + timedelta(days=days)


def fold_key(text: Any) -> str:
    """'Italy ', 'ITALY', 'Itàly' -> 'italy': letters and digits only, lower case, no accents."""
    plain = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    return "".join(character for character in plain.lower() if character.isalnum())


def table_value(pack: Pack, table: str, key: Any) -> FactValue | None:
    """The value of the table row whose key or alias equals `key` (folded); None when nothing matches."""
    if key is None or not fold_key(key):
        return None
    wanted = fold_key(key)
    for entry in pack.procedure.tables.get(table, []):
        if wanted in {fold_key(name) for name in [entry.key, *entry.aliases]}:
            return entry.value
    return None


def _document_count(rule: DerivedField, documents: list[TwinDocument]) -> FactValue | None:
    """missing_documents: how many of rule.doc_types are not read yet; documents_complete: none is missing.

    Unknown before the first document is read: an empty file is "not started", not "incomplete".
    """
    read = {document.doc_type for document in documents if document.status == "analyzed"}
    if not read:
        return None
    missing = sum(doc_type not in read for doc_type in rule.doc_types)
    return missing if rule.op == "missing_documents" else missing == 0


def build_view(pack: Pack, facts: list[Fact], documents: list[TwinDocument], today: date) -> FactView:
    """Apply the provenance rules (module docstring) to the current facts of one procedure."""
    view = FactView()
    confirmed = [fact for fact in facts if fact.confirmed and fact.valid_to is None]
    view.unconfirmed = [fact for fact in facts if not fact.confirmed and fact.valid_to is None
                        and not _superseded(fact, confirmed)]
    by_field: dict[str, list[Fact]] = {}
    for fact in confirmed:
        by_field.setdefault(fact.field, []).append(fact)
    for field, field_facts in by_field.items():
        value, competing = _resolve_field(field_facts)
        view.sources[field] = field_facts
        if competing:
            view.conflicts[field] = competing
        elif value is not None:
            view.values[field] = value
    for rule in pack.procedure.derived:
        if rule.field in view.values or rule.field in view.conflicts:
            continue
        value = _derive(pack, rule, view.values, documents, confirmed, today)
        if value is None:
            continue
        if rule.confirm:
            if rule.field not in {fact.field for fact in view.unconfirmed}:
                view.implied[rule.field] = value
            continue
        view.values[rule.field] = value
        view.derived[rule.field] = value
    return view


def provisional_values(pack: Pack, view: FactView, documents: list[TwinDocument]) -> dict[str, FactValue]:
    """What code would compute if the values waiting for the user's check were right (never used by the rules).

    An entry date read from a stamp photo waits for confirmation; until then the deadline it gives is shown as
    "if this date is right" instead of being unknown.
    """
    merged: dict[str, FactValue] = dict(view.values)
    for fact in view.unconfirmed:
        if fact.field not in merged and fact.value is not None:
            merged[fact.field] = fact.value
    if len(merged) == len(view.values):
        return {}
    today = view.values.get("current_date") if isinstance(view.values.get("current_date"), date) else date.today()
    provisional: dict[str, FactValue] = {}
    for rule in pack.procedure.derived:
        if rule.field in view.values or rule.op == "today" or rule.confirm:
            continue
        value = _derive(pack, rule, merged, documents, [], today)
        if value is not None:
            merged[rule.field] = value
            provisional[rule.field] = value
    return provisional


def facts_hash(values: FactMap) -> str:
    """Stable fingerprint of a fact map (sandbox results are tied to it)."""
    text = json.dumps({key: values[key] for key in sorted(values)}, default=str, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
