"""From stored facts to the values the rule engine may use. Deterministic and pack-driven.

Rules (the provenance guarantees of milestone 1, now generic):
  1. Only confirmed facts count. Unconfirmed chat statements and observations that need
     confirmation are listed separately and never reach the rules.
  2. A resolution (the user's explicit choice) wins over every other value of that field.
  3. Within one source, the user's correction wins over the document's observation.
  4. If different sources disagree, the value is withheld (unknown) and the conflict is reported.
  5. Derived fields (procedure.json `derived`) are computed by code from the resulting values,
     unless the field already has an explicit value.
"""
import hashlib
import json
import re
import unicodedata
from datetime import date, timedelta
from typing import Any

from pydantic import BaseModel, Field

from src.models import DerivedField, FactMap, FactValue, Pack
from src.twin.models import RESOLUTION_REF, Fact, TwinDocument


class FactView(BaseModel):
    """What the Twin currently knows, ready for evaluation and display."""
    values: dict[str, FactValue] = Field(default_factory=dict)
    sources: dict[str, list[Fact]] = Field(default_factory=dict)
    conflicts: dict[str, list[FactValue]] = Field(default_factory=dict)
    unconfirmed: list[Fact] = Field(default_factory=list)
    derived: dict[str, FactValue] = Field(default_factory=dict)

    def fact_map(self) -> FactMap:
        """Values for src.rules (unknown fields are simply absent)."""
        return dict(self.values)


def comparison_key(value: Any, field: str = "") -> Any:
    """Equal-for-conflict form: text is NFKC-casefolded with punctuation-insensitive spacing."""
    if not isinstance(value, str):
        return value
    text = unicodedata.normalize("NFKC", value).casefold().replace(",", " ")
    if field in {"holder_name", "given_names", "family_name"}:
        text = re.sub(r"(?<=\w)[’\x27‐‑-](?=\w)", "", text)
    if field == "turkey_address":
        text = "".join(c for c in unicodedata.normalize("NFKD", text.replace("ı", "i")) if not unicodedata.combining(c))
        aliases = {"mahallesi":"mah","mah":"mah","caddesi":"cad","cadde":"cad",
                   "sokagi":"sok","sokak":"sok","sk":"sok","numara":"no","dairesi":"daire"}
        # Sort labelled components only; preserve the roles of street, building and flat numbers.
        text = re.sub(r"\b(no|daire)\s*[:.]\s*(?=\d)", r"\1 ", text)
        words = [aliases.get(w,w) for w in re.findall(r"\w+|[/\-]", text)]
        # Split at the end of named streets/neighbourhoods and before unit labels.
        # Never sort individual words or exchange building and apartment numbers.
        joined = " ".join(words)
        joined = re.sub(r"\bno (\d+) / (\d+)\b", r"no \1 daire \2", joined)
        parts = re.split(r"(?<=\bmah) |(?<=\bcad) |(?<=\bsok) | (?=(?:no|daire) \d)", joined)
        return tuple(sorted(part for part in parts if part))
    return " ".join(text.split())


def address_equivalence_token(keys):
    """Allow explicit review when only one rendering includes a postal code."""
    if len(keys) != 2:
        return None
    first, second = sorted(keys)
    def split(parts):
        text = " ".join(parts)
        codes = re.findall(r"(?<!\S)\d{5}(?!\S)", text)
        # A labelled building or apartment number remains material.
        if re.search(r"\b(?:no|daire) \d{5}\b", text):
            return text, []
        without_code = sorted(" ".join(re.sub(r"(?<!\S)\d{5}(?!\S)", "", part).split()) for part in parts)
        return " ".join(p for p in without_code if p), codes
    a, ac = split(first)
    b, bc = split(second)
    if a and a == b and (len(ac),len(bc)) in {(0,1),(1,0)}:
        return facts_hash({"addresses":sorted(keys)})
    return None


def _value_of_source(facts: list[Fact]) -> Fact:
    """One source's current value: a user correction beats the document; otherwise the newest."""
    corrections = [fact for fact in facts if fact.provenance == "user_stated"]
    chosen = corrections or facts
    return max(chosen, key=lambda fact: fact.fact_id or 0)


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
        distinct.setdefault(comparison_key(value, facts[0].field), value)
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


def needs_type_review(document):
    observation = document.observation or {}
    return observation.get("found_by") in {"user", "vision"} and not observation.get("type_confirmed")


def _derive(pack: Pack, rule: DerivedField, values: dict[str, FactValue], documents: list[TwinDocument],
            confirmed: list[Fact], today: date) -> FactValue | None:
    if rule.skip_if_true and values.get(rule.skip_if_true) is True:
        return None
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
    if rule.op == "matching_document_values":
        groups = []
        for kind in rule.doc_types:
            names = {d.doc_id for d in documents if d.status == "analyzed" and d.doc_type == kind}
            rows = [[f for f in confirmed if f.field == rule.args[0] and f.source_ref == name] for name in names]
            keys = {comparison_key(_value_of_source(row).value, rule.args[0]) for row in rows if row}
            if not keys:
                return None
            groups.append(keys)
        keys = set.union(*groups) if groups else set()
        if len(keys) == 2 and rule.args == ["turkey_address"]:
            token = address_equivalence_token(keys)
            return bool(token and any(f.field == "confirmed_address_pair" and f.value == token
                                      and f.provenance == "user_stated" and f.source_ref == "address_review"
                                      for f in confirmed))
        return len(keys) == 1 if keys else None
    if rule.op == "document_complete":
        for document in documents:
            if document.status == "analyzed" and document.doc_type == rule.doc_type:
                observation = document.observation or {}
                if not rule.required and (document.processing_error or needs_type_review(document)
                                          or not observation):
                    continue
                present = _document_fields_present(pack, document, confirmed)
                if set(rule.required) <= present:
                    return True
                if (rule.alternative_required and observation.get("found_by") not in {None, "", "user", "vision"}
                        and all(any(f.source_ref == document.doc_id and f.field == field and f.value == values.get(field)
                                    for f in confirmed) for field in rule.alternative_required)):
                    return True
        return None
    if rule.op in ("missing_documents", "documents_complete"):
        return _document_count(rule, documents, values)
    if rule.op == "add_days":
        start, days = values.get(rule.args[0]), day_count(rule.args[1], values)
        return add_days(start, days)
    if rule.op == "lookup":
        return table_value(pack, rule.table, values.get(rule.args[0]))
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


def _document_count(rule: DerivedField, documents: list[TwinDocument], values: FactMap) -> FactValue | None:
    """missing_documents: how many of rule.doc_types are not read yet; documents_complete: none is missing.

    Unknown before the first document is read: an empty file is "not started", not "incomplete".
    """
    read = {document.doc_type for document in documents if document.status == "analyzed"}
    if not read:
        return None
    required = set(rule.doc_types)
    for field, choices in rule.extra_doc_by_choice.items():
        if values.get(field) in choices:
            required.add(choices[values[field]])
    missing = len(required - read)
    return missing if rule.op == "missing_documents" else missing == 0


def build_view(pack: Pack, facts: list[Fact], documents: list[TwinDocument], today: date) -> FactView:
    """Apply the provenance rules (module docstring) to the current facts of one procedure."""
    view = FactView()
    presence = {r.field: r.doc_type for r in pack.procedure.derived if r.op == "document_complete" and not r.required}
    inventory = {d.doc_id: d for d in documents}
    # Historical, document-scoped manual corrections remain auditable after
    # reclassification. They cannot establish possession of the old type.
    facts = [f for f in facts if f.field not in presence or f.source_ref not in inventory or
             (inventory[f.source_ref].status == "analyzed" and not inventory[f.source_ref].processing_error
              and inventory[f.source_ref].doc_type == presence[f.field])]
    confirmed = [fact for fact in facts if fact.confirmed and fact.valid_to is None]
    corrected = {(f.field, f.source_ref) for f in confirmed if f.provenance == "user_stated"}
    view.unconfirmed = [fact for fact in facts if not fact.confirmed and fact.valid_to is None
                        and (fact.provenance == "user_stated" or (fact.field, fact.source_ref) not in corrected)]
    by_field: dict[str, list[Fact]] = {}
    for fact in confirmed:
        by_field.setdefault(fact.field, []).append(fact)
    for doc in documents:
        if doc.status != "analyzed" or doc.doc_type != "passport_identity_page":
            continue
        components = [[f for f in by_field.get(name, []) if f.source_ref == doc.doc_id]
                      for name in ("given_names", "family_name")]
        if all(components):
            parts = [_value_of_source(group) for group in components]
            name = " ".join(str(part.value).strip() for part in parts)
            projected = parts[0].model_copy(update={"field":"holder_name", "value":name, "provenance":"derived"})
            by_field["holder_name"] = [f for f in by_field.get("holder_name", []) if f.source_ref != doc.doc_id] + [projected]
            view.unconfirmed = [f for f in view.unconfirmed if (f.source_ref,f.field) != (doc.doc_id,"holder_name")]
    for field, field_facts in by_field.items():
        value, competing = _resolve_field(field_facts)
        view.sources[field] = field_facts
        if competing:
            view.conflicts[field] = competing
        elif value is not None:
            if field=="holder_name":
                passports = {d.doc_id for d in documents if d.status=="analyzed" and d.doc_type=="passport_identity_page"}
                for passport_fact in field_facts:
                    if passport_fact.source_ref in passports and comparison_key(passport_fact.value,field)==comparison_key(value,field):
                        value = passport_fact.value
                        break
            view.values[field] = value
    for rule in pack.procedure.derived:
        if rule.op == "matching_document_values":
            view.values.pop(rule.field, None)
            view.conflicts.pop(rule.field, None)
        if rule.field in view.values or rule.field in view.conflicts or rule.skip_if_true in view.conflicts:
            continue
        value = _derive(pack, rule, view.values, documents, confirmed, today)
        if value is not None:
            view.values[rule.field] = value
            view.derived[rule.field] = value
    # An accepted registration date and official channel must belong to the same recognized form.
    if pack.field("online_application_completed") and "online_application_completed" not in view.sources:
        for doc in documents:
            if doc.doc_type != "ikamet_application_form" or doc.status != "analyzed" or doc.processing_error:
                continue
            if (doc.observation or {}).get("found_by") not in {"title","model","keywords"}:
                continue
            local = source_values(view, doc.doc_id)
            registration = any(f.source_ref == doc.doc_id and f.provenance == "document"
                               and f.value == view.values.get("application_date")
                               and re.search(r"registration|kayıt tarihi|kayit tarihi", f.snippet or "", re.I)
                               for f in confirmed if f.field == "application_date")
            if (registration and local.get("application_date") == view.values.get("application_date") and local.get("application_channel") == view.values.get("application_channel")
                    == "https://e-ikamet.goc.gov.tr/"):
                view.values["online_application_completed"] = view.derived["online_application_completed"] = True
    # Presence belongs to the inventory. A second positive reading is never a separate
    # confirmation, even if an earlier reading already supplied the effective value.
    present_sources = {(d.doc_id, field) for d in documents if d.status == "analyzed" and not d.processing_error
                       for field, kind in presence.items() if d.doc_type == kind}
    view.unconfirmed = [f for f in view.unconfirmed if not (
        str(f.value).casefold() == "true" and f.provenance == "document" and (f.source_ref, f.field) in present_sources)]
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
        if rule.field in view.values or rule.op == "today":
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
