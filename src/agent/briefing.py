"""Where the user is and what to do next, computed by code from the Twin (no model).

The plan follows the official steps of the procedure (src/agent/journey.py): it works on the CURRENT step, the first
one the user has not done yet, and keeps the next steps for later. Nothing in it is a gate: a requirement that is not
met is a problem to solve or something to prepare, and the user can always say "I did it". The steps of the plan:
  1. decide   actions the agent prepared and the user must approve or deny;
  2. fix      requirements of this step that fail (a problem to solve);
  3. confirm  values read, stated or deduced by code that wait for the user's check, and documents that disagree;
  4. upload   documents that would answer what this step needs;
  5. todo     things to prepare or do (pack `todos`: "Sign the printed form"), ticked with one click;
  6. answer   the remaining questions;
  7. check    what only the office knows (a published submission window): the user checks it, it is never asked;
  8. improve  advisory requirements that are not met;
  9. do       the official step itself, with its deadline: "I did it" moves the journey on.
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

from src.agent.journey import StepState, current_step, done_stages, focus_rules, journey, looks_done
from src.models import Condition, Pack, Rule, RuleResult, Section, Todo
from src.pack import coerce_fact
from src.twin.facts import FactView, provisional_values
from src.twin.models import ProposedAction, TwinDocument

OPEN_PROPOSALS = ("proposed", "blocked")
ORIGIN_WORDS = {"document": "a document", "user_stated": "you", "tool": "a tool", "derived": "computed",
                "deduced": "deduced by code"}
NOTE_CHARS = 220          # how much of a rule's source quote the model sees

StepKind = Literal["decide", "fix", "confirm", "upload", "todo", "answer", "check", "improve", "do", "try"]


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


def now_results(pack: Pack, results: list[RuleResult], focus: set[str] | None = None) -> list[RuleResult]:
    """Verdicts the plan works on now: the current step's (`focus`), or, for a pack without steps, the user
    sections that are about today (not the later steps)."""
    if focus is not None:
        return [result for result in user_results(pack, results) if result.rule_id in focus]
    wanted = {section.id for section in user_sections(pack) if not section.later}
    return [result for result in results if result.section in wanted]


def journey_fields(pack: Pack) -> set[str]:
    """Fields the official steps fill when the user says "I did it": never asked as questions."""
    names: set[str] = set()
    for stage in pack.procedure.stages:
        names |= set(stage.done_when) | set(stage.on_done) | ({stage.done_date} if stage.done_date else set())
    return names


def not_questions(pack: Pack) -> set[str]:
    """Fields a to-do or an official step fills instead of a question."""
    return pack.todo_fields() | journey_fields(pack)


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
    if field not in derived or field in seen:
        return [field]
    seen.add(field)
    inputs: list[str] = []
    for name in derived[field].args:
        inputs += [leaf for leaf in derived_inputs(pack, name, seen) if leaf not in inputs]
    return inputs


def derived_sources(pack: Pack, field: str) -> set[str]:
    """Every field a derived field is computed from, the intermediate ones too (permit end <- requested end <-
    programme end); empty for a field that is not derived."""
    derived = {spec.field: spec for spec in pack.procedure.derived}
    found: set[str] = set()
    pending = [field]
    while pending:
        name = pending.pop()
        for arg in derived[name].args if name in derived else []:
            if arg not in found and arg != field and not arg.strip().lstrip("-").isdigit():
                found.add(arg)
                pending.append(arg)
    return found


def askable_fields(pack: Pack, missing: list[str], when: str = "now", have: set[str] | None = None) -> list[str]:
    """Fields the user can answer now (or `when`="later"). A derived field is replaced by the fields it comes from;
    a computed date (STATABLE_OPS) with its own question may also be answered directly, after its inputs.

    Fields the pack marks ask="never" (computed, read from documents only, published by an office) are left out, and
    so are the inputs the Twin already has (`have`): with the nationality read, a missing end of legal stay waits
    for the entry date only (seen live, 2026-11-28: the nationality was asked again).
    """
    derived = {spec.field: spec for spec in pack.procedure.derived}
    have = (have or set()) | not_questions(pack)
    asked: list[str] = []
    for field in missing:
        statable = field in derived and derived[field].op in STATABLE_OPS
        for name in derived_inputs(pack, field) + ([field] if statable else []):
            if name in have:
                continue
            spec = pack.field(name)
            direct = name not in derived or (name == field and statable and bool(spec and spec.question))
            if name not in asked and direct and spec is not None and spec.ask == when:
                asked.append(name)
    return asked


def display_value(pack: Pack | None, field: str, value) -> str:
    """A value as the user knows it: yes / no, the label of a choice instead of its code, dates as YYYY-MM-DD."""
    if isinstance(value, bool) or str(value) in ("True", "False"):
        return "yes" if str(value) == "True" else "no"
    spec = pack.field(field) if pack is not None else None
    labels = {stored: label for label, stored in spec.choices.items()} if spec is not None else {}
    return labels.get(str(value), shown_text(value))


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
    return "needs confirmation" if waiting else "complete"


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
            only_optional = field in optional and not set(result.needed_fields) <= optional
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


class TodoLine(BaseModel):
    """An open to-do of the current step, as the plan shows it."""
    todo_id: str
    title: str
    detail: str = ""
    options: list[str] = Field(default_factory=list)
    input: str = ""
    source_ids: list[str] = Field(default_factory=list)


class Step(BaseModel):
    """One thing to do, in plan order. `ref` points at what it is about (rule, field, document, action, stage)."""
    kind: StepKind
    title: str
    ref: str
    detail: str = ""
    why: str = ""        # the agent's reason for this step now (src/agent/planner.py); "" when code ordered it
    say: str = ""        # the agent's words to start the step
    by: str = "code"     # who put the step in this position: "agent" or "code"
    tool: str = ""       # the tool the agent would use for this step now (create_ics, draft_email, fill_pdf, ...)
    tool_label: str = ""                              # what that tool would prepare ("Calendar: deadline ...")
    tool_args: dict = Field(default_factory=dict)     # its arguments, built by code (src/agent/actions.py)
    tool_ask: str = ""   # draft_email: the request the chat sends to the assistant, who writes the text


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
    rule_status: dict[str, str] = Field(default_factory=dict)   # every user rule id -> pass / fail / unknown
    later: list[Question] = Field(default_factory=list)   # questions about steps after the application
    known: dict[str, str] = Field(default_factory=dict)      # the Twin's values: confirmed facts and computed ones
    computed: list[str] = Field(default_factory=list)        # which of `known` code computed (deadlines, counts)
    provisional: dict[str, str] = Field(default_factory=dict)   # computed from values still waiting for the check
    journey: list[StepState] = Field(default_factory=list)       # the official steps: done / now / later
    current: StepState | None = None                              # the step the plan works on
    todos: list[TodoLine] = Field(default_factory=list)           # things to prepare for the current step
    checks: list[Requirement] = Field(default_factory=list)       # what only the office knows: the user checks it
    coming_up: list[str] = Field(default_factory=list)            # what the next steps will need
    maybe_done: dict[str, list[str]] = Field(default_factory=dict)  # steps the file suggests are done: evidence

    def refs(self) -> set[str]:
        """Ids an answer about this briefing may point to."""
        return ({step.ref for step in self.steps} | {q.field for q in self.questions} | {d.doc_type for d in self.documents}
                | {step.stage_id for step in self.journey} | {todo.todo_id for todo in self.todos})


# ------------------------------------------------------------- build --
def requirement(pack: Pack, result: RuleResult) -> Requirement:
    rule = pack.rule(result.rule_id)
    quote = (rule.notes or "")[:NOTE_CHARS] if rule is not None else ""
    return Requirement(rule_id=result.rule_id, description=result.description, severity=result.severity,
                       verified=result.rule_status != "unverified", source_ids=result.source_ids, quote=quote)


def open_questions(pack: Pack, results: list[RuleResult], waiting: set[str] | None = None,
                   documents: list[TwinDocument] | None = None, when: str = "now",
                   known: set[str] | None = None, focus: set[str] | None = None) -> list[Question]:
    """One question per askable field, with the rules waiting for it and the documents that would answer it.

    when="now": the current step's rules (`focus`; today's sections for a pack without steps); when="later": fields
    asked later, and the fields of the next steps. known: the fields the Twin has a value for (never asked again, also
    not as inputs of a computed value).
    """
    waiting = waiting or set()
    have = (known or set()) | waiting
    if when == "now":
        mine = now_results(pack, results, focus)
        fields = askable_fields(pack, missing_fields(mine), have=have)
    else:
        mine = user_results(pack, results)
        upcoming = later_results(pack, results) if focus is None else [r for r in mine if r.rule_id not in focus]
        fields = askable_fields(pack, missing_fields(mine), "later", have)
        fields += [f for f in askable_fields(pack, missing_fields(upcoming), have=have) if f not in fields]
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
    # computed from a value waiting for the user's check (a deduction to confirm): the check comes first
    checking = bool(derived_sources(pack, field) & waiting)
    return Question(field=field, question=field_question(pack, field), rule_ids=rule_ids,
                    documents=document_types_for(pack, [field]), choices=pack.field(field).choices,
                    upload_instead=bool(pending or deciding or later or checking),
                    waits_for=pending + [doc_type for doc_type in deciding or [] if doc_type not in pending])


def learnable(pack: Pack, field: str) -> bool:
    """A value the Twin can still get: a document gives it, a to-do or an official step fills it, or the user can be
    asked for it."""
    spec = pack.field(field)
    if field in not_questions(pack) or document_types_for(pack, [field]):
        return True
    return spec is not None and spec.ask != "never" and bool(spec.question)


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


def values_to_check(view: FactView, pack: Pack | None = None) -> list[ValueToCheck]:
    """Values waiting for the user's yes: unsure readings, chat statements, and deductions of code (`implied`)."""
    found = [ValueToCheck(field=fact.field, value=str(fact.value), origin=ORIGIN_WORDS.get(fact.provenance, fact.provenance),
                          fact_id=fact.fact_id) for fact in view.unconfirmed]
    for field, value in view.implied.items():
        found.append(ValueToCheck(field=field, value=shown_text(value), origin=deduced_from(pack, field)))
    return found


def deduced_from(pack: Pack | None, field: str) -> str:
    """'deduced from your latest entry date' (the fields the deduction reads)."""
    spec = next((d for d in pack.procedure.derived if d.field == field), None) if pack is not None else None
    if spec is None or not spec.args:
        return ORIGIN_WORDS["deduced"]
    names = [field_label(name) for name in spec.args if not name.strip().lstrip("-").isdigit()]
    return "deduced from your " + " and ".join(names) if names else ORIGIN_WORDS["deduced"]


def todo_done(pack: Pack, todo: Todo, values: dict) -> bool:
    """One of the to-do's outcomes holds (the receipt is there, or no fee is due), with its input known."""
    if todo.input and values.get(todo.input) is None:
        return False
    for option in todo.options:
        if all(values.get(name) == coerce_fact(pack, name, raw) for name, raw in option.sets.items()):
            return True
    return any(all(values.get(name) is not None for name in option.sets) for option in todo.options)


def open_todos(pack: Pack, values: dict, mine: list[RuleResult], current: StepState | None) -> list[TodoLine]:
    """To-dos of the current step not done yet; a to-do of no step shows when a rule of this step needs it."""
    needed = {name for result in mine if result.status == "unknown" for name in result.needed_fields}
    needed |= {source for name in list(needed) for source in derived_sources(pack, name)}   # photo age <- photo date
    found = []
    for todo in pack.procedure.todos:
        if todo_done(pack, todo, values):
            continue
        own_step = current is not None and todo.stage == current.stage_id
        if own_step or (not todo.stage and needed & set(todo.fields())):
            found.append(TodoLine(todo_id=todo.id, title=todo.title, detail=todo.detail, input=todo.input,
                                  options=[option.label for option in todo.options], source_ids=todo.source_ids))
    return found


def office_checks(pack: Pack, mine: list[RuleResult]) -> list[Requirement]:
    """Rules of this step only the office can settle (every field they wait for is published by it, never asked).

    Before 2026-11-30 they stayed "unknown" for ever and the last step could never be ready; now the user is told to
    check them (a published submission window), and they never block anything.
    """
    return [requirement(pack, result) for result in mine if result.status == "unknown" and result.needed_fields
            and not any(learnable_value(pack, name) for name in result.needed_fields)]


def upcoming_needs(pack: Pack, results: list[RuleResult], steps: list[StepState]) -> list[str]:
    """What the next steps will need, in a few words each ("Physical file submission at IRO: 3 requirements")."""
    lines = []
    for step in steps:
        if step.state == "later":
            open_count = len(step.open_rules)
            lines.append(f"{step.title}: " + (f"{open_count} requirement{'s' if open_count != 1 else ''} to prepare"
                                              if open_count else "nothing missing so far"))
    return lines


def step_progress(steps: list[StepState]) -> tuple[int, int]:
    """(requirements of the current step already fine, requirements of the step); every step done: (n, n)."""
    current = current_step(steps)
    if current is None:
        total = sum(step.total for step in steps)
        return total, total
    return current.total - len(current.open_rules), current.total


def journey_label(steps: list[StepState], pending: list) -> str | None:
    """Where the user is on the official steps, or None for a procedure without steps."""
    if not steps:
        return None
    current = current_step(steps)
    if pending:
        return "Waiting for your decision on what the assistant prepared"
    if current is None:
        return "Every official step is done"
    by = f", by {current.deadline.strftime('%d %B %Y').lstrip('0')}" if current.deadline else ""
    state = "ready to do it" if current.ready else "preparing it"
    return f"Step {current.number} of {len(steps)}: {current.title} ({state}{by})"


def where_label(problems: list, pending: list, questions: list, to_check: list, conflicts: dict) -> str:
    """The user's position in one sentence (a procedure without official steps)."""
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
    steps = journey(pack, view.values, results)
    focus = focus_rules(pack, steps)
    mine = user_results(pack, results)
    today = now_results(pack, results, focus)
    counts = count_status(mine)
    rows = [DocumentLine(**row) for row in checklist_rows(pack, documents, view)]
    problems = [requirement(pack, r) for r in today if r.status == "fail" and r.severity == "blocking"]
    advice = [requirement(pack, r) for r in today if r.status == "fail" and r.severity != "blocking"]
    waiting = {fact.field for fact in view.unconfirmed} | set(view.implied)
    known = set(view.values) | set(view.conflicts)
    questions = open_questions(pack, results, waiting, documents, known=known, focus=focus)
    to_check = values_to_check(view, pack)
    conflicts = {field: [str(v) for v in values] for field, values in view.conflicts.items()}
    pending = [{"action_id": p.action_id, "title": p.title, "tool": p.tool} for p in proposals
               if p.status in OPEN_PROPOSALS and p.procedure_id == pack.id]
    sections = [SectionLine(section_id=s.id, title=s.title, passed=c["pass"], failed=c["fail"], unknown=c["unknown"])
                for s in user_sections(pack) for c in [count_status(in_section(results, s.id))]]
    briefing = Briefing(
        procedure_id=pack.id, title=pack.procedure.title,
        unverified=pack.procedure.status == "unverified" or any(r.rule_status == "unverified" for r in mine),
        where=journey_label(steps, pending) or where_label(problems, pending, questions, to_check, conflicts),
        checks_passed=step_progress(steps)[0] if steps else counts["pass"],
        checks_total=step_progress(steps)[1] if steps else len(mine),
        documents_ready=sum(row.status == "complete" for row in rows if not row.optional),
        documents_total=sum(not row.optional for row in rows),
        documents=rows, sections=sections, problems=problems, advice=advice, questions=questions, to_check=to_check,
        conflicts=conflicts, pending=pending, steps=[], rule_status={r.rule_id: r.status for r in mine},
        later=open_questions(pack, results, waiting, documents, "later", known, focus),
        known=known_values(pack, view),
        computed=[name for name in view.derived if name in view.values and name not in HIDDEN_VALUES],
        provisional={name: shown_text(value) for name, value in provisional_values(pack, view, documents).items()
                     if name not in HIDDEN_VALUES},
        journey=steps, current=current_step(steps), todos=open_todos(pack, view.values, today, current_step(steps)),
        checks=office_checks(pack, today), coming_up=upcoming_needs(pack, results, steps),
        maybe_done=looks_done(pack, view.values, read_types(documents), steps))
    briefing.steps = plan_steps(pack, briefing, wanted_fields(pack, today))
    return briefing


def read_types(documents: list[TwinDocument]) -> set[str]:
    """The document types read so far."""
    return {document.doc_type for document in documents if document.status == "analyzed" and document.doc_type}


def known_values(pack: Pack, view: FactView) -> dict[str, str]:
    """The Twin's values in the pack's field order: what the agent knows about the user (dates as YYYY-MM-DD).

    Without them the model saw only which rules pass and which questions are open, never the user's own data: it
    asked for a deadline the entry stamp and the nationality already gave (seen live, 2026-11-28).
    """
    order = [spec.name for spec in pack.procedure.fields]
    names = sorted(view.values, key=lambda name: order.index(name) if name in order else len(order))
    shown = [name for name in names if name not in HIDDEN_VALUES][:MODEL_KNOWN]
    return {name: shown_text(view.values[name]) for name in shown}


def shown_text(value) -> str:
    """A value as the model reads it: dates as YYYY-MM-DD."""
    return value.isoformat() if isinstance(value, date) else str(value)


# -------------------------------------------------------------- plan --
def plan_steps(pack: Pack, briefing: Briefing, missing: list[str] | None = None) -> list[Step]:
    """The ordered plan (see the module docstring). `missing`: what today's rules wait for (for the uploads)."""
    steps = [Step(kind="decide", title=f"Approve or deny: {item['title']}", ref=item["action_id"]) for item in briefing.pending]
    steps += [Step(kind="fix", title=f"To solve: {p.description}", ref=p.rule_id, detail=_source_note(p))
              for p in briefing.problems]
    steps += [Step(kind="confirm", title=confirm_title(pack, v), ref=v.field) for v in briefing.to_check]
    steps += [Step(kind="confirm", title=f"Your documents disagree on the {readable(field)}: choose the right value", ref=field)
              for field in briefing.conflicts]
    steps += upload_steps(pack, briefing, missing)
    steps += [Step(kind="todo", title=todo.title, ref=todo.todo_id, detail=todo.detail) for todo in briefing.todos]
    covered = {question.field for step in steps if step.kind == "upload" for question in briefing.questions
               if step.ref in question.documents}
    steps += [Step(kind="answer", title=q.question, ref=q.field) for q in briefing.questions
              if q.field not in covered and not q.upload_instead]
    steps += [Step(kind="check", title=f"Check with the office: {c.description}", ref=c.rule_id, detail=_source_note(c))
              for c in briefing.checks]
    steps += [Step(kind="improve", title=f"Recommended: {a.description}", ref=a.rule_id, detail=_source_note(a))
              for a in briefing.advice]
    if briefing.current is not None:
        steps.append(do_step(briefing.current))
    elif not briefing.journey and not briefing.problems and not briefing.questions:
        steps += [Step(kind="try", title=f"Try '{stage.title}' in the sandbox, then do it at the official office",
                       ref=stage.id) for stage in pack.procedure.stages[:1]]
    return steps


def confirm_title(pack: Pack, value: "ValueToCheck") -> str:
    """'Check: is in turkiye = yes (deduced from your entry stamp)' / '... (from a document)'."""
    origin = value.origin if value.origin.startswith("deduced") else f"from {value.origin}"
    return f"Check: {readable(value.field)} = {display_value(pack, value.field, value.value)} ({origin})"


def do_step(current: StepState) -> Step:
    """The official step itself: do it (by its deadline), then say "I did it"."""
    by = f"Do it by {current.deadline.isoformat()}. " if current.deadline else ""
    return Step(kind="do", title=f"Do it: {current.title}", ref=current.stage_id, detail=(by + current.how).strip())


def upload_steps(pack: Pack, briefing: Briefing, missing: list[str] | None = None) -> list[Step]:
    """Documents not uploaded yet that give what today's rules wait for, the most useful first.

    `missing` covers every field the rules wait for, also those never asked as questions (read from documents
    only); without it, the open questions are used.
    """
    status = {line.doc_type: line.status for line in briefing.documents}
    fields = missing if missing is not None else [question.field for question in briefing.questions]
    answered: dict[str, list[str]] = {}
    optional_only = optional_only_fields(pack)
    done = done_stages(briefing.journey)
    for field in fields:
        for doc_type in document_types_for(pack, [field]):
            if pack.document(doc_type).optional and field not in optional_only:
                continue      # a required document gives this field too: no need for the optional one
            if pack.document(doc_type).after and pack.document(doc_type).after not in done:
                continue      # a step still to do produces it (the form e-İkamet generates)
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
STEP_ICONS = {"decide": "🗳️", "fix": "❌", "confirm": "🔎", "upload": "📄", "todo": "☑️", "answer": "✍️",
              "check": "🏢", "improve": "💡", "do": "🚶", "try": "🧪"}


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


def current_for_model(briefing: Briefing) -> dict:
    """The current official step for the model: what it is, its deadline, how it is done, whether it is ready."""
    current = briefing.current
    if current is None:
        return {}
    data = {"step": current.title, "ref": current.stage_id, "how": current.how,
            "ready": current.ready, "not_ready_is_not_a_block": "the user may do it anyway; say what is still open"}
    if current.deadline:
        data["deadline"] = current.deadline.isoformat()
    return {key: value for key, value in data.items() if value not in ("", None)}


def state_for_model(briefing: Briefing) -> dict:
    """The briefing as short data for the model's prompt, without empty parts.

    Short on purpose: a 4,600-token prompt made the first chat call take about a minute on the 4 GB GPU.
    """
    data = {
        "procedure": briefing.title, "procedure_id": briefing.procedure_id, "where": briefing.where,
        "rules_unverified": briefing.unverified,
        "progress": f"{briefing.checks_passed} of {briefing.checks_total} requirements met; "
                    f"{briefing.documents_ready} of {briefing.documents_total} documents ready",
        "documents": {line.label: line.status if not (line.optional and line.status == "missing") else "only if needed"
                      for line in briefing.documents},
        "sections": [{"id": s.section_id, "title": s.title,
                      "status": f"{s.passed} met, {s.failed} not met, {s.unknown} waiting for information"}
                     for s in briefing.sections],
        "rule_status": briefing.rule_status,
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
        "journey": [f"{s.number}. {s.title}: {s.state}" + (f" (deadline {s.deadline.isoformat()})" if s.deadline else "")
                    for s in briefing.journey],
        "current_step": current_for_model(briefing),
        "todos": [todo.title + (f" ({todo.detail})" if todo.detail else "") for todo in briefing.todos],
        "office_checks": [check.description for check in briefing.checks],
        "next_steps_need": briefing.coming_up,
        "steps_that_look_done": [{"step": step.title, "evidence": briefing.maybe_done[step.stage_id]}
                                 for step in briefing.journey if step.stage_id in briefing.maybe_done],
    }
    if len(briefing.questions) > MODEL_QUESTIONS:
        data["more_questions"] = len(briefing.questions) - MODEL_QUESTIONS
    return {key: value for key, value in data.items() if value not in ([], {}, "")}
