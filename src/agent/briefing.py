"""Where the user is and what to do next, computed by code from the Twin (no model).

The briefing gathers what the app's views show one by one (documents, requirements, open questions,
values to confirm, actions waiting for approval) into one ordered plan:
  1. decide   actions the agent prepared and the user must approve or deny;
  2. fix      blocking requirements that fail;
  3. confirm  values read or stated that wait for the user's check, and documents that disagree;
  4. upload   documents that would answer open questions;
  5. answer   the remaining questions;
  6. improve  advisory requirements that are not met;
  7. try      when nothing blocks: the official step in the sandbox.
What the pack marks as later (sections about steps after the application, fields asked "later") is kept apart in
`later`, and fields the pack never asks (computed, read from documents only, published by an office) are not
questions. A question that a document not read yet would answer ("Do you have a copy of your passport page?", the
nationality, a deadline computed from the entry stamp) or make unnecessary (the visa page, when the passport may show
no visa is needed) becomes an upload step instead; values the Twin already has are never asked again.
The assistant (src/agent/chat.py) explains this plan in plain words and answers questions about it. Without
the model, `briefing_markdown` is the answer, so the user always has the plan.
"""
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from src.models import Condition, Pack, Rule, RuleResult, Section
from src.twin.facts import FactView, provisional_values
from src.twin.models import ProposedAction, TwinDocument

OPEN_PROPOSALS = ("proposed", "blocked")
ORIGIN_WORDS = {"document": "a document", "user_stated": "you", "tool": "a tool", "derived": "computed"}
NOTE_CHARS = 220          # how much of a rule's source quote the model sees

StepKind = Literal["decide", "fix", "confirm", "upload", "answer", "improve", "try"]


# ------------------------------------------------------- shared helpers --
def readable(name: str) -> str:
    """'passport_expiry_date' -> 'passport expiry date'."""
    return name.replace("_", " ")


def plain_words(text: str, pack: Pack | None) -> str:
    """The pack's field names written as words ('program_start_date' -> 'program start date') in a model's text."""
    if pack is None:
        return text
    for spec in sorted(pack.procedure.fields, key=lambda s: -len(s.name)):     # longest first
        if "_" in spec.name:
            text = re.sub(r"`?\b" + re.escape(spec.name) + r"\b`?", readable(spec.name), text)
    return text


def field_question(pack: Pack, field: str) -> str:
    """The pack's question for a field, or its name as a short question when the pack has none."""
    spec = pack.field(field)
    if spec is not None and spec.question:
        return spec.question
    label = readable(field).capitalize()
    return f"{label}?" if spec is not None and spec.type == "bool" else label


def user_sections(pack: Pack) -> list[Section]:
    """Sections about the user's file, in order. Sections with delegate=false are the agent's guardrails."""
    ordered = sorted(pack.procedure.sections, key=lambda section: section.order)
    return [section for section in ordered if section.delegate]


def now_results(pack: Pack, results: list[RuleResult]) -> list[RuleResult]:
    """Verdicts of the user sections that are about today (not the later steps)."""
    wanted = {section.id for section in user_sections(pack) if not section.later}
    return [result for result in results if result.section in wanted]


def later_results(pack: Pack, results: list[RuleResult]) -> list[RuleResult]:
    """Verdicts of the user sections about steps after the application."""
    wanted = {section.id for section in user_sections(pack) if section.later}
    return [result for result in results if result.section in wanted]


def in_section(results: list[RuleResult], section_id: str) -> list[RuleResult]:
    return [result for result in results if result.section == section_id]


def user_results(pack: Pack, results: list[RuleResult]) -> list[RuleResult]:
    """Verdicts of the user sections only."""
    wanted = {section.id for section in user_sections(pack)}
    return [result for result in results if result.section in wanted]


def count_status(results: list[RuleResult]) -> dict[str, int]:
    return {status: sum(result.status == status for result in results) for status in ("pass", "fail", "unknown")}


def missing_fields(results: list[RuleResult]) -> list[str]:
    """Fields that unknown rules still need (their verdict can change), without duplicates, in rule order."""
    fields: list[str] = []
    for result in results:
        if result.status != "unknown":
            continue
        for field in result.needed_fields:
            if field not in fields:
                fields.append(field)
    return fields


# Derived values the user may also state when code cannot compute them (a visa holder states the end of the visa,
# someone from a nationality not in the table says whether a visa was needed). They are asked only once the documents
# that give their inputs are read (upload_instead), so a document answers them first.
STATABLE_OPS = ("add_days", "true_if_all", "false_if_all")


def derived_inputs(pack: Pack, field: str, seen: set[str] | None = None) -> list[str]:
    """The fields a derived field is computed from, followed down chains (legal stay end <- entry date and
    visa-free days <- nationality); [field] for a field that is not derived."""
    derived = {spec.field: spec for spec in pack.procedure.derived}
    seen = set() if seen is None else seen
    if field not in derived or field in seen or derived[field].op == "document_complete":
        return [field]
    seen.add(field)
    inputs: list[str] = []
    for name in derived[field].args:
        inputs += [leaf for leaf in derived_inputs(pack, name, seen) if leaf not in inputs]
    return inputs


def askable_fields(pack: Pack, missing: list[str], when: str = "now", have: set[str] | None = None) -> list[str]:
    """Fields the user can answer now (or `when`="later"). A derived field is replaced by the fields it comes from;
    a computed date (STATABLE_OPS) with its own question may also be answered directly, after its inputs.

    Fields the pack marks ask="never" (computed, read from documents only, published by an office) are left out, and
    so are the inputs the Twin already has (`have`): with the nationality read, a missing end of legal stay waits
    for the entry date only (seen live, 2026-11-28: the nationality was asked again).
    """
    derived = {spec.field: spec for spec in pack.procedure.derived}
    have = have or set()
    asked: list[str] = []
    for field in missing:
        statable = field in derived and derived[field].op in STATABLE_OPS
        for name in derived_inputs(pack, field) + ([field] if statable else []):
            if name in have:
                continue
            spec = pack.field(name)
            direct = name not in derived or (name == field and (statable or derived[name].op == "document_complete")
                                             and bool(spec and spec.question))
            if name not in asked and direct and spec is not None and spec.ask == when:
                asked.append(name)
    return asked


def field_label(field: str) -> str:
    """'passport_id_page_present' -> 'passport id page' (what a document gives, in words)."""
    return readable(field).removesuffix(" present")


def documents_for(pack: Pack, missing: list[str]) -> list[str]:
    """Descriptions of the documents whose upload would fill some of the missing fields."""
    return [pack.document(doc_type).description for doc_type in document_types_for(pack, missing)]


def document_types_for(pack: Pack, missing: list[str]) -> list[str]:
    """Document types whose upload would fill some of the missing fields (directly or via a derived field)."""
    derived = {spec.field: spec for spec in pack.procedure.derived}
    wanted, doc_types = set(missing), set()
    for field in missing:
        if field in derived:
            wanted.update(derived_inputs(pack, field))
            for name in [field, *derived_inputs(pack, field)]:
                if name in derived and derived[name].doc_type:
                    doc_types.add(derived[name].doc_type)
    return [document.doc_type for document in pack.procedure.documents
            if document.doc_type in doc_types or {extract.field for extract in document.extracts} & wanted]


def document_status(pack: Pack, documents: list[TwinDocument], view: FactView, doc_type: str) -> str:
    """complete / needs confirmation / missing / ambiguous, for one document type of the pack."""
    mine = [document for document in documents if document.doc_type == doc_type]
    analyzed = [document for document in mine if document.status == "analyzed" and not document.processing_error]
    if not mine:
        return "missing"
    if not analyzed:
        return "ambiguous"
    ids = {document.doc_id for document in analyzed}
    fields = {extract.field for extract in pack.document(doc_type).extracts}
    waiting = any(fact.source_ref in ids for fact in view.unconfirmed) or bool(fields & set(view.conflicts))
    missing = any(field not in view.values for field in pack.document(doc_type).review_fields)
    return "needs confirmation" if waiting or missing else "complete"


def checklist_rows(pack: Pack, documents: list[TwinDocument], view: FactView) -> list[dict]:
    """One row per document of the pack: its label, status, and whether it is needed only in some cases."""
    return [{"doc_type": spec.doc_type, "label": spec.description, "optional": spec.optional,
             "status": document_status(pack, documents, view, spec.doc_type)} for spec in pack.procedure.documents]


def optional_only_fields(pack: Pack) -> set[str]:
    """Fields that only optional documents give (e.g. utility_bill_present)."""
    required = {e.field for spec in pack.procedure.documents if not spec.optional for e in spec.extracts}
    return {e.field for spec in pack.procedure.documents if spec.optional for e in spec.extracts} - required


def wanted_fields(pack: Pack, results: list[RuleResult]) -> list[str]:
    """What these rules wait for, for the upload steps.

    A field that only optional documents give counts only when its rule waits for nothing else (the utility bill
    is suggested once you said you live in your own property, not to everybody).
    """
    optional = optional_only_fields(pack)
    fields: list[str] = []
    for result in results:
        if result.status != "unknown":
            continue
        for field in result.needed_fields:
            routed = pack.rule(result.rule_id).route_field
            only_optional = field in optional and not routed and not set(result.needed_fields) <= optional
            if not only_optional and field not in fields:
                fields.append(field)
    return fields


# -------------------------------------------------------------- models --
class DocumentLine(BaseModel):
    doc_type: str
    label: str
    status: str
    optional: bool = False


class SectionLine(BaseModel):
    section_id: str
    title: str
    passed: int
    failed: int
    unknown: int


class Requirement(BaseModel):
    """A requirement that is not met, with where it comes from."""
    rule_id: str
    description: str
    severity: str
    verified: bool
    source_ids: list[str]
    quote: str = ""


class Question(BaseModel):
    field: str
    question: str
    rule_ids: list[str]
    documents: list[str] = Field(default_factory=list)   # doc types whose upload answers it
    # Not asked now: a document not read yet would give it or make it unnecessary (waits_for), or a value it is
    # computed from waits for the user's check. The plan asks for the upload (or the check) instead of the value.
    upload_instead: bool = False
    waits_for: list[str] = Field(default_factory=list)   # doc types not read yet that would give or decide it
    choices: dict[str, str] = Field(default_factory=dict)   # text shown -> value stored


class ValueToCheck(BaseModel):
    field: str
    value: str
    origin: str
    fact_id: int | None = None


class Step(BaseModel):
    """One thing to do, in plan order. `ref` points at what it is about (rule, field, document, action, stage)."""
    kind: StepKind
    title: str
    ref: str
    detail: str = ""
    source_document: str = ""
    stage_required: bool = False
    why: str = ""        # the agent's reason for this step now (src/agent/planner.py); "" when code ordered it
    say: str = ""        # the agent's words to start the step
    by: str = "code"     # who put the step in this position: "agent" or "code"


class Briefing(BaseModel):
    """Everything the user needs to know right now about one procedure."""
    procedure_id: str
    title: str
    unverified: bool
    where: str
    checks_passed: int
    checks_total: int
    documents_ready: int
    documents_total: int
    documents: list[DocumentLine]
    sections: list[SectionLine]
    problems: list[Requirement]
    advice: list[Requirement]
    questions: list[Question]
    to_check: list[ValueToCheck]
    conflicts: dict[str, list[str]]
    pending: list[dict]
    steps: list[Step]
    official_stage: str = ""
    stage_requirements: list[str] = Field(default_factory=list)
    coverage_checks: dict[str, dict] = Field(default_factory=dict)
    practice_status: str = ""
    rule_status: dict[str, str] = Field(default_factory=dict)   # every user rule id -> pass / fail / unknown
    later: list[Question] = Field(default_factory=list)   # questions about steps after the application
    known: dict[str, str] = Field(default_factory=dict)      # the Twin's values: confirmed facts and computed ones
    computed: list[str] = Field(default_factory=list)        # which of `known` code computed (deadlines, counts)
    provisional: dict[str, str] = Field(default_factory=dict)   # computed from values still waiting for the check

    def refs(self) -> set[str]:
        """Ids an answer about this briefing may point to."""
        return {step.ref for step in self.steps} | {q.field for q in self.questions} | {d.doc_type for d in self.documents}


# ------------------------------------------------------------- build --
def academic_coverage_guidance(values: dict) -> str:
    """Explain a known shortfall using the dates already accepted by the Twin."""
    start, end = values.get("program_start_date"), values.get("program_end_date")
    if start and end and start > end:
        return "Check the academic start and end dates against the student certificate."
    gaps = []
    if start and values.get("insurance_start_date") and values["insurance_start_date"] > start:
        gaps.append(f"The policy starts on {values['insurance_start_date']}, after the exchange starts on {start}.")
    if end and values.get("insurance_end_date") and values["insurance_end_date"] < end:
        gaps.append(f"The policy ends on {values['insurance_end_date']}, before the exchange ends on {end}.")
    if gaps:
        gaps.append("Check the dates against both documents. Correct any misread date in Documents. "
                    "If the dates are accurate, ask your insurer or IRO about coverage for the uncovered period.")
    return " ".join(gaps)


def requirement(pack: Pack, result: RuleResult) -> Requirement:
    rule = pack.rule(result.rule_id)
    quote = (rule.notes or "")[:NOTE_CHARS] if rule is not None else ""
    return Requirement(rule_id=result.rule_id, description=result.description, severity=result.severity,
                       verified=result.rule_status != "unverified", source_ids=result.source_ids, quote=quote)


def open_questions(pack: Pack, results: list[RuleResult], waiting: set[str] | None = None,
                   documents: list[TwinDocument] | None = None, when: str = "now",
                   known: set[str] | None = None) -> list[Question]:
    """One question per askable field, with the rules waiting for it and the documents that would answer it.

    when="now": today's sections; when="later": fields asked later, and today's fields of the later sections.
    known: the fields the Twin has a value for (never asked again, also not as inputs of a computed value).
    """
    waiting = waiting or set()
    have = (known or set()) | waiting
    if when == "now":
        mine = now_results(pack, results)
        fields = askable_fields(pack, missing_fields(mine), have=have)
    else:
        mine = user_results(pack, results)
        fields = askable_fields(pack, missing_fields(mine), "later", have)
        fields += [f for f in askable_fields(pack, missing_fields(later_results(pack, results)), have=have)
                   if f not in fields]
    read = {document.doc_type for document in documents or [] if document.status == "analyzed"}
    return [question_for(pack, field, mine, have, waiting, read) for field in fields if field not in waiting]


def question_for(pack: Pack, field: str, mine: list[RuleResult], have: set[str], waiting: set[str],
                 read: set[str]) -> Question:
    """The question of one field, asked now only when no document still to read would give or decide it."""
    rule_ids = [r.rule_id for r in mine if r.status == "unknown"
                and any(field == name or field in derived_inputs(pack, name) for name in r.needed_fields)]
    pending = unread_documents(pack, field, have, read)
    deciding = exemption_documents(pack, [pack.rule(rule_id) for rule_id in rule_ids], field, have, read)
    later = inputs_to_learn(pack, field, have) or deciding is None
    return Question(field=field, question=field_question(pack, field), rule_ids=rule_ids,
                    documents=document_types_for(pack, [field]), choices=pack.field(field).choices,
                    upload_instead=bool(pending or deciding or later),
                    waits_for=pending + [doc_type for doc_type in deciding or [] if doc_type not in pending])


def learnable(pack: Pack, field: str) -> bool:
    """A value the Twin can still get: a document gives it, or the user can be asked for it."""
    spec = pack.field(field)
    return bool(document_types_for(pack, [field])) or (spec is not None and spec.ask != "never" and bool(spec.question))


def inputs_to_learn(pack: Pack, field: str, have: set[str]) -> bool:
    """A computed value (a date the user may also state) whose inputs are not all known yet: ask or read the inputs
    first, and the value itself only if code still cannot compute it (a nationality not in the visa table).

    Without this, an unread nationality asked both the nationality and the end of the legal stay computed from it.
    A value waiting for the user's check is in `have`: the check comes first, then code computes.
    """
    inputs = derived_inputs(pack, field)
    return inputs != [field] and any(name not in have and learnable(pack, name) for name in inputs)


def unread_documents(pack: Pack, field: str, have: set[str], read: set[str]) -> list[str]:
    """Documents not read yet that would give a missing input of `field` (the field itself when it is not derived).

    A computed date waits for every document it comes from: with only the passport read, the end of the legal stay
    is not asked, because the entry stamp still to upload lets code compute it.
    """
    pending: list[str] = []
    for name in derived_inputs(pack, field):
        doc_types = document_types_for(pack, [name])
        if name not in have and doc_types and not read & set(doc_types):
            pending += [doc_type for doc_type in doc_types if doc_type not in pending]
    return pending


def exemption_documents(pack: Pack, rules: list[Rule | None], field: str, have: set[str],
                        read: set[str]) -> list[str] | None:
    """What may still make the question unnecessary, in every rule that waits for it: [] when nothing does.

    In an "any" group, the field sits beside an exemption (`visa_required` equals false) whose value is not known yet:
    the passport tells whether a visa was needed, so "do you have the visa page?" waits for it. Returns the documents
    not read yet that would decide (the passport), or None when the deciding value is a question to answer first
    ("Did you need a visa?"). A question that itself decides whether a document is needed ("do you have to pay the
    fee?") is not held back.
    """
    found: list[str] = []
    rules = [rule for rule in rules if rule is not None]
    if not rules:
        return []
    for rule in rules:
        exemptions = [name for group in any_groups(rule.condition)
                      if any(field in condition_fields(child) for child in group.args)
                      for name in [exemption_field(child) for child in group.args]
                      if name is not None and name != field and name not in have and learnable_value(pack, name)]
        if not exemptions:
            return []                  # this rule needs the answer whatever comes later
        for name in exemptions:
            found += [doc_type for doc_type in unread_documents(pack, name, have, read) if doc_type not in found]
    return found or None


def learnable_value(pack: Pack, field: str) -> bool:
    """A field (computed or not) the Twin can still learn: itself or one of the fields it comes from is learnable."""
    return learnable(pack, field) or any(learnable(pack, name) for name in derived_inputs(pack, field) if name != field)


def any_groups(condition: Condition) -> list[Condition]:
    """The "any" nodes of a condition tree."""
    groups = [condition] if condition.op == "any" else []
    for child in condition.args + ([condition.arg] if condition.arg is not None else []):
        groups += any_groups(child)
    return groups


def condition_fields(condition: Condition) -> set[str]:
    """Every field a condition tree reads."""
    names = {name for name in (condition.field, condition.other_field) if name}
    for child in condition.args + ([condition.arg] if condition.arg is not None else []):
        names |= condition_fields(child)
    return names


def exemption_field(condition: Condition) -> str | None:
    """The field of a test that holds when something is NOT needed (`x` equals false, or not `x`)."""
    if condition.op == "eq" and condition.value is False:
        return condition.field
    if condition.op == "not" and condition.arg is not None and condition.arg.op == "is_true":
        return condition.arg.field
    return None


def values_to_check(view: FactView) -> list[ValueToCheck]:
    return [ValueToCheck(field=fact.field, value=str(fact.value), origin=ORIGIN_WORDS.get(fact.provenance, fact.provenance),
                         fact_id=fact.fact_id) for fact in view.unconfirmed]


def where_label(problems: list, pending: list, questions: list, to_check: list, conflicts: dict) -> str:
    """The user's position in one sentence."""
    if pending:
        return "Waiting for your decision on actions the assistant prepared"
    if problems:
        return "Some requirements are not met yet"
    if questions:
        return "Collecting documents and information"
    if to_check or conflicts:
        return "Almost there: a few values need your check"
    return "Ready for the official step (nothing blocking right now)"


def build_briefing(pack: Pack, documents: list[TwinDocument], proposals: list[ProposedAction], view: FactView,
                   results: list[RuleResult]) -> Briefing:
    """The briefing of one procedure from the Twin's current state (pure: no store, no model)."""
    mine = user_results(pack, results)
    today = now_results(pack, results)
    counts = count_status(mine)
    rows = [DocumentLine(**row) for row in checklist_rows(pack, documents, view)]
    problems = [requirement(pack, r) for r in today if r.status == "fail" and r.severity == "blocking"]
    advice = [requirement(pack, r) for r in today if r.status == "fail" and r.severity != "blocking"]
    waiting = {fact.field for fact in view.unconfirmed}
    known = set(view.values) | set(view.conflicts)
    questions = open_questions(pack, results, waiting, documents, known=known)
    later = open_questions(pack, results, waiting, documents, "later", known)
    if pack.field("permit_received"):
        # Keep optional case questions out of unsolicited planning and chat suggestions.
        routine = {"fee_payment_required", "single_entry_visa_fee_required", "financial_capacity_declared"}
        questions = [q for q in questions if q.field not in routine]
        later = [q for q in later if q.field not in routine]
    read = {d.doc_type for d in documents if d.status == "analyzed"}
    # Presence questions duplicate the upload. Signature and validity stay independent.
    for doc in documents:
        spec = pack.document(doc.doc_type or "")
        if doc.status == "analyzed" and spec:
            present = {e.field for e in spec.extracts if e.field.endswith("_present")}
            questions = [q for q in questions if q.field not in present]
    questions = [q for q in questions if (not pack.field(q.field).ask_after or view.values.get(pack.field(q.field).ask_after) is True)
                 and (pack.field(q.field).alternative_document not in read or
                      any(r.needed_fields == [q.field] and r.rule_id in q.rule_ids for r in today))]
    if pack.document("ikamet_application_form") and any(s.required_fields for s in pack.procedure.stages):
        official = "ikamet_application_form" in read or view.values.get("online_application_completed") is True
        if not official:
            questions = [q for q in questions if q.field not in {"application_date", "application_channel"}]
    to_check = values_to_check(view)
    conflicts = {field: [str(v) for v in values] for field, values in view.conflicts.items()}
    from src.twin.facts import facts_hash
    snapshot = facts_hash(view.values)
    current_forms = {p.payload.get("form_id") for p in proposals if p.procedure_id == pack.id
                     and p.tool == "fill_pdf" and p.status != "denied" and p.payload.get("facts_hash") == snapshot}
    pending = [{"action_id": p.action_id, "title": p.title, "tool": p.tool} for p in proposals
               if p.status in OPEN_PROPOSALS and p.procedure_id == pack.id
               and not (p.tool == "fill_pdf" and p.payload.get("form_id") in current_forms
                        and p.payload.get("facts_hash", snapshot) != snapshot)]
    sections = [SectionLine(section_id=s.id, title=s.title, passed=c["pass"], failed=c["fail"], unknown=c["unknown"])
                for s in user_sections(pack) for c in [count_status(in_section(results, s.id))]]
    briefing = Briefing(
        procedure_id=pack.id, title=pack.procedure.title,
        unverified=pack.procedure.status == "unverified" or any(r.rule_status == "unverified" for r in mine),
        where=where_label(problems, pending, questions, to_check, conflicts), checks_passed=counts["pass"],
        checks_total=len(mine), documents_ready=sum(row.status == "complete" for row in rows if not row.optional),
        documents_total=sum(not row.optional for row in rows),
        documents=rows, sections=sections, problems=problems, advice=advice, questions=questions, to_check=to_check,
        conflicts=conflicts, pending=pending, steps=[], rule_status={r.rule_id: r.status for r in mine},
        later=later,
        known=known_values(pack, view),
        computed=[name for name in view.derived if name in view.values and name not in HIDDEN_VALUES],
        provisional={name: shown_text(value) for name, value in provisional_values(pack, view, documents).items()
                     if name not in HIDDEN_VALUES})
    for result in mine:
        rule = pack.rule(result.rule_id)
        if rule.category == "insurance":
            briefing.coverage_checks[result.rule_id] = {
                "check": rule.description, "verdict": result.status, "missing": result.needed_fields,
                "inputs": {f: shown_text(view.values[f]) for f in rule.condition.leaf_fields() if f in view.values}}
            if rule.name == "exchange_enrollment_insurance_period" and result.status == "fail":
                briefing.coverage_checks[result.rule_id]["guidance"] = academic_coverage_guidance(view.values)
    steps = plan_steps(pack, briefing, wanted_fields(pack, today))
    reviews = []
    for doc in documents:
        spec = pack.document(doc.doc_type or "")
        if doc.status != "analyzed" or spec is None:
            continue
        for field in spec.review_fields:
            if field in view.values or field in view.conflicts or field in waiting:
                continue
            if any(r.ref == field for r in reviews):
                continue
            reviews.append(Step(kind="answer", ref=field, source_document=doc.doc_id,
                                title=f"Check the {readable(field)} on your {spec.description}"))
    briefing.steps = reviews + [s for s in steps if not any(s.kind == "answer" and s.ref == r.ref for r in reviews)]
    if pack.document("ikamet_application_form") and any(s.required_fields for s in pack.procedure.stages):
        # Prioritize the selected route and offer application preparation after passport intake.
        priority = {"decide": 0, "fix": 1, "confirm": 2}
        def rank(step):
            if step.kind in priority:
                return priority[step.kind]
            if step.source_document:
                return 3
            if step.ref == "address_proof_type" and "passport_identity_page" in read:
                return 5
            if step.ref == "utility_bill" and view.values.get("address_proof_type") == "off_campus_statement":
                return 4
            if step.ref == "ikamet_application_form" and "passport_identity_page" in read:
                return 5
            return 6
        if "address_proof_type" not in known | waiting and not any(s.ref == "address_proof_type" for s in briefing.steps):
            briefing.steps.append(Step(kind="answer",ref="address_proof_type",title=pack.field("address_proof_type").question))
        if "passport_identity_page" not in read and not view.values.get("passport_or_foreign_id"):
            briefing.steps = [s for s in briefing.steps if s.ref != "ikamet_application_form"]
        if "passport_identity_page" in read and "ikamet_application_form" not in read and not any(s.ref == "ikamet_application_form" for s in briefing.steps):
            briefing.steps.append(Step(kind="upload", ref="ikamet_application_form", title="Prepare or upload your application"))
        if "address_proof_type" not in known and "address_proof_document" not in read:
            briefing.steps = [s for s in briefing.steps if s.ref != "address_proof_document"]
        if view.values.get("off_campus_addresses_match") is False:
            briefing.steps = [s for s in briefing.steps if not (s.kind=="confirm" and s.ref=="turkey_address")]
        route = view.values.get("address_proof_type")
        if route and "address_proof_document" not in read:
            if route == "off_campus_statement":
                briefing.steps = [s for s in briefing.steps if s.ref != "utility_bill"]
            if not any(s.ref=="address_proof_document" for s in briefing.steps):
                briefing.steps.append(Step(kind="upload",ref="address_proof_document",title="Upload your selected address proof"))
        briefing.steps.sort(key=lambda step: (step.ref == "declaration_control_document" and step.kind=="upload", rank(step)))
        official_stages = [stage for stage in pack.procedure.stages if stage.completion_fact]
        for index, stage in enumerate(official_stages):
            ready = all(briefing.rule_status.get(r) == "pass" for r in stage.requires)
            if ready and view.values.get(stage.completion_fact) is True:
                continue
            briefing.official_stage = stage.title
            briefing.stage_requirements = stage.requires
            if briefing.where.startswith("Ready for the official step"):
                briefing.where = (f"Ready to report completion of {stage.title}" if ready
                                  else f"Still preparing for {stage.title}")
            if ready and stage.completion_fact not in waiting | set(view.conflicts):
                if index or official:
                    action = Step(kind="answer", ref=stage.completion_fact,
                                  title=pack.field(stage.completion_fact).question)
                    briefing.steps = [action] + [s for s in briefing.steps if s.ref != action.ref]
            elif index or official:
                failed = [r for r in results if r.rule_id in stage.requires and r.status == "fail"]
                for question in reversed([*briefing.questions, *briefing.later]):
                    if (set(question.rule_ids).intersection(stage.requires) and not question.upload_instead
                            and question.field not in view.values):
                        briefing.steps = [Step(kind="answer", ref=question.field, title=question.question)] + [
                            s for s in briefing.steps if s.ref != question.field]
                # A recognized document can lack a date even when its inventory row is ready.
                # Recover missing operands directly from the current stage's actual verdicts.
                for result in results:
                    if result.rule_id not in stage.requires or result.status != "unknown":
                        continue
                    for missing in result.needed_fields:
                        derived = next((r for r in pack.procedure.derived if r.field == missing), None)
                        inputs = derived_inputs(pack, missing)
                        if derived and view.values.get(derived.skip_if_true) is True:
                            inputs = []
                        for field in dict.fromkeys([*inputs, missing]):
                            spec = pack.field(field)
                            if field in known | waiting or not spec or not spec.question:
                                continue
                            sources = [d for d in documents if d.status == "analyzed" and not d.processing_error
                                       and pack.document(d.doc_type or "") and any(
                                           e.field == field for e in pack.document(d.doc_type).extracts)]
                            if not sources and (field != missing or spec.ask == "never"):
                                continue
                            if not sources and any(s.ref in document_types_for(pack,[field]) and s.kind == "upload" for s in briefing.steps):
                                continue
                            task = Step(kind="answer", ref=field, title=spec.question, stage_required=True,
                                        source_document=sources[0].doc_id if len(sources)==1 else "")
                            briefing.steps = [task] + [s for s in briefing.steps if s.ref != field]
                            break
                for r in reversed(failed):
                    briefing.steps = [Step(kind="fix", ref=r.rule_id, title=r.description)] + [
                        s for s in briefing.steps if s.ref != r.rule_id]
            if not briefing.steps:
                # For a partially populated or legacy Twin, keep an unresolved
                # stage navigable even when normal collection filters have no candidate.
                for result in results:
                    if result.rule_id not in stage.requires or result.status == "pass":
                        continue
                    fields = result.needed_fields
                    kinds = document_types_for(pack, fields)
                    if kinds:
                        briefing.steps.append(Step(kind="upload", ref=kinds[0],
                            title="Review the document for " + result.description))
                    else:
                        briefing.steps.append(Step(kind="improve" if result.status=="unknown" else "fix",
                            ref=result.rule_id, title=result.description))
                    break
                if not briefing.steps and ready:
                    if not index and not official:
                        briefing.steps.append(Step(kind="upload", ref="ikamet_application_form", title="Prepare or upload your application"))
                    else:
                        briefing.steps.append(Step(kind="answer", ref=stage.completion_fact,
                                                   title=field_question(pack, stage.completion_fact)))
            break
        if pack.field("permit_received"):
            guided = None
            if view.values.get("submitted_to_iro") is True:
                if view.values.get("permit_received") is True:
                    briefing.where = "Procedure completed · residence permit received"
                    briefing.steps = [s for s in briefing.steps if s.kind=="decide"]
                    briefing.official_stage = "Completed"
                else:
                    briefing.where = "File submitted · waiting for your residence permit"
                    briefing.official_stage = "Permit delivery"
                    guided = "permit_received"
            elif briefing.official_stage == pack.stage("iro_preverification").title:
                guided = ("scans_sent_to_iro" if view.values.get("scans_sent_to_iro") is not True
                          else "iro_preverification_confirmed")
            elif briefing.official_stage == pack.stage("iro_submission").title:
                guided = ("submission_arranged" if view.values.get("submission_arranged") is not True
                          else "submitted_to_iro")
            if guided:
                task = Step(kind="answer",ref=guided,title=field_question(pack,guided))
                briefing.steps = [s for s in briefing.steps if s.kind=="decide"] + [task] + [
                    s for s in briefing.steps if s.kind!="decide" and s.ref not in {"scans_sent_to_iro","iro_preverification_confirmed","submission_arranged","submitted_to_iro","permit_received"}]
        for stage in pack.procedure.stages:
            if not official and stage.approved_practice_form and any(
                p.procedure_id == pack.id and p.status == "executed" and p.tool == "fill_pdf"
                and p.payload.get("form_id") == stage.approved_practice_form
                and p.payload.get("facts_hash") == snapshot for p in proposals
            ):
                briefing.steps.insert(0, Step(kind="try",ref=stage.id,title=stage.title))
    if pack.field("scans_sent_to_iro") and pack.field("permit_received"):
        from src.twin.facts import needs_type_review
        for document in documents:
            if document.status == "analyzed" and pack.document(document.doc_type or "") and needs_type_review(document):
                briefing.steps.insert(0, Step(kind="confirm", ref="type:" + document.doc_id,
                    title="Check the document type: " + pack.document(document.doc_type).description))
    return briefing


def known_values(pack: Pack, view: FactView) -> dict[str, str]:
    """The Twin's values in the pack's field order: what the agent knows about the user (dates as YYYY-MM-DD).

    Without them the model saw only which rules pass and which questions are open, never the user's own data: it
    asked for a deadline the entry stamp and the nationality already gave (seen live, 2026-11-28).
    """
    order = [spec.name for spec in pack.procedure.fields]
    names = sorted(view.values, key=lambda name: order.index(name) if name in order else len(order))
    shown = [name for name in names if name not in HIDDEN_VALUES]
    return {name: shown_text(view.values[name]) for name in shown}


def shown_text(value) -> str:
    """A value as the model reads it: dates as YYYY-MM-DD."""
    return value.isoformat() if isinstance(value, date) else str(value)


# -------------------------------------------------------------- plan --
def plan_steps(pack: Pack, briefing: Briefing, missing: list[str] | None = None) -> list[Step]:
    """The ordered plan (see the module docstring). `missing`: what today's rules wait for (for the uploads)."""
    steps = [Step(kind="decide", title=f"Approve or deny: {item['title']}", ref=item["action_id"]) for item in briefing.pending]
    steps += [Step(kind="fix", title=f"Fix: {p.description}", ref=p.rule_id, detail=_source_note(p)) for p in briefing.problems]
    steps += [Step(kind="confirm", title=f"Check the {readable(v.field)}: {v.value} (from {v.origin})", ref=v.field)
              for v in briefing.to_check]
    steps += [Step(kind="confirm", title=f"Your documents disagree on the {readable(field)}: choose the right value", ref=field)
              for field in briefing.conflicts]
    steps += upload_steps(pack, briefing, missing)
    covered = {question.field for step in steps if step.kind == "upload" for question in briefing.questions
               if step.ref in question.documents}
    steps += [Step(kind="answer", title=q.question, ref=q.field) for q in briefing.questions
              if q.field not in covered and not q.upload_instead]
    steps += [Step(kind="improve", title=f"Recommended: {a.description}", ref=a.rule_id, detail=_source_note(a))
              for a in briefing.advice]
    if (not any(s.completion_fact for s in pack.procedure.stages) and not briefing.problems
            and not briefing.questions and not briefing.conflicts and not briefing.to_check):
        steps += [Step(kind="try", title=f"Try '{stage.title}' in the sandbox, then do it at the official office",
                       ref=stage.id) for stage in pack.procedure.stages[:1]]
    return steps


def upload_steps(pack: Pack, briefing: Briefing, missing: list[str] | None = None) -> list[Step]:
    """Documents not uploaded yet that give what today's rules wait for, the most useful first.

    `missing` covers every field the rules wait for, also those never asked as questions (read from documents
    only); without it, the open questions are used.
    """
    status = {line.doc_type: line.status for line in briefing.documents}
    fields = missing if missing is not None else [question.field for question in briefing.questions]
    answered: dict[str, list[str]] = {}
    optional_only = optional_only_fields(pack)
    for field in fields:
        for doc_type in document_types_for(pack, [field]):
            if pack.document(doc_type).optional and field not in optional_only:
                continue      # a required document gives this field too: no need for the optional one
            if status.get(doc_type) in ("missing", "ambiguous") and field_label(field) not in answered.get(doc_type, []):
                answered.setdefault(doc_type, []).append(field_label(field))
    ordered = sorted(answered, key=lambda doc_type: -len(answered[doc_type]))
    return [Step(kind="upload", title=f"Upload, if you have it: {pack.document(doc_type).description}", ref=doc_type,
                 detail="It gives: " + short_list(answered[doc_type])) for doc_type in ordered]


def short_list(items: list[str], shown: int = 3) -> str:
    """'a, b, c and 2 more'."""
    more = len(items) - shown
    return ", ".join(items[:shown]) + (f" and {more} more" if more > 0 else "")


def _source_note(requirement_: Requirement) -> str:
    sources = ", ".join(requirement_.source_ids)
    label = "" if requirement_.verified else " (unverified rule)"
    return f"Source: {sources}{label}" if sources else label.strip()


# ------------------------------------------------------------- render --
STEP_ICONS = {"decide": "🗳️", "fix": "❌", "confirm": "🔎", "upload": "📄", "answer": "✍️", "improve": "💡", "try": "🧪"}


def briefing_markdown(briefing: Briefing, limit: int = 8) -> str:
    """The plan in plain words: the answer when the model cannot be used, and the chat's first message."""
    lines = [f"**{briefing.title}** · {briefing.where}.",
             f"{briefing.checks_passed} of {briefing.checks_total} requirements are met; "
             f"{briefing.documents_ready} of {briefing.documents_total} documents are ready."]
    if briefing.steps:
        lines.append("")
        lines.append("**What to do next:**")
        for number, step in enumerate(briefing.steps[:limit], start=1):
            detail = f" — {step.detail}" if step.detail else ""
            lines.append(f"{number}. {STEP_ICONS[step.kind]} {step.title}{detail}")
        if len(briefing.steps) > limit:
            lines.append(f"…and {len(briefing.steps) - limit} more (see the other tabs).")
    if briefing.unverified:
        lines.append("")
        lines.append("_Some rules of this procedure are unverified: check every result with the official office._")
    return "\n".join(lines)


MODEL_STEPS = 10        # plan steps the model sees (the rest are in the app's tabs)
MODEL_KNOWN = 40        # Twin values the model sees
HIDDEN_VALUES = {"current_date"}   # TODAY is given apart
MODEL_QUESTIONS = 10
MODEL_QUOTE_CHARS = 160
MODEL_LATER = 6         # questions about later steps the model sees


def upload_first(briefing: Briefing) -> dict[str, list[str]]:
    """Documents not read yet and the open questions each would answer: ask for these uploads, not the values."""
    labels = {line.doc_type: line.label for line in briefing.documents}
    found: dict[str, list[str]] = {}
    for question in briefing.questions:
        if question.upload_instead:
            for doc_type in question.waits_for:
                found.setdefault(labels.get(doc_type, doc_type), []).append(question.field)
    return found


def state_for_model(briefing: Briefing) -> dict:
    """The briefing as short data for the model's prompt, without empty parts.

    Short on purpose: a 4,600-token prompt made the first chat call take about a minute on the 4 GB GPU.
    """
    data = {
        "procedure": briefing.title, "procedure_id": briefing.procedure_id, "where": briefing.where,
        "rules_unverified": briefing.unverified,
        "official_stage": briefing.official_stage, "practice_status": briefing.practice_status,
        "progress": f"{briefing.checks_passed} of {briefing.checks_total} requirements met; "
                    f"{briefing.documents_ready} of {briefing.documents_total} documents ready",
        "documents": {line.label: line.status if not (line.optional and line.status == "missing") else "only if needed"
                      for line in briefing.documents},
        "sections": [{"id": s.section_id, "title": s.title,
                      "status": f"{s.passed} met, {s.failed} not met, {s.unknown} waiting for information"}
                     for s in briefing.sections],
        "rule_status": briefing.rule_status,
        "current_stage_requirements": briefing.stage_requirements,
        "insurance_checks": briefing.coverage_checks,
        "known_facts": briefing.known,
        "computed_by_code": briefing.computed,
        "computed_if_checked_values_are_right": briefing.provisional,
        "not_met": [{"rule_id": p.rule_id, "requirement": p.description, "severity": p.severity,
                     "sources": p.source_ids, "quote": p.quote[:MODEL_QUOTE_CHARS]} for p in briefing.problems + briefing.advice],
        "questions": [{"field": q.field, "question": q.question} | ({"choices": q.choices} if q.choices else {})
                      for q in [q for q in briefing.questions if not q.upload_instead][:MODEL_QUESTIONS]],
        "upload_first": upload_first(briefing),
        "later_steps": [q.question for q in briefing.later[:MODEL_LATER]],
        "values_to_check": [f"{v.field} = {v.value} (from {v.origin})" for v in briefing.to_check],
        "conflicts": briefing.conflicts, "waiting_for_approval": [item["title"] for item in briefing.pending],
        "steps": [{"do": step.title + (f" ({step.detail})" if step.detail else ""), "kind": step.kind, "ref": step.ref}
                  for step in briefing.steps[:MODEL_STEPS]],
    }
    if len(briefing.questions) > MODEL_QUESTIONS:
        data["more_questions"] = len(briefing.questions) - MODEL_QUESTIONS
    return {key: value for key, value in data.items() if value not in ([], {}, "")}
