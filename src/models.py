"""Pydantic models that cross module boundaries: Procedure Packs, rule results and issues.

A Procedure Pack is data (procedures/<id>/*.json). These models are its contract: the engine
reads only these fields, so adding a procedure never changes engine code.
"""
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FieldType = Literal["bool", "int", "str", "date"]
FactValue = bool | int | date | str
RuleStatus = Literal["pass", "fail", "unknown"]
Severity = Literal["blocking", "guardrail", "advisory"]
VerificationStatus = Literal["verified", "unverified"]
Operator = Literal["all", "any", "not", "eq", "in", "lt", "lte", "gt", "gte", "is_true"]
GROUP_OPS = ("all", "any")
COMPARISON_OPS = ("eq", "in", "lt", "lte", "gt", "gte")


class StrictModel(BaseModel):
    """Base for pack files: unknown keys are errors, so typos are caught by validation."""
    model_config = ConfigDict(extra="forbid")


class Issue(StrictModel):
    """A structured error: machine-readable code, short message, affected item."""
    code: str
    message: str
    item: str | None = None


# ------------------------------------------------------------- procedure --
class FieldSpec(StrictModel):
    """One fact the procedure knows about. `aliases` map typed-in text to a canonical value.

    `ask` says when the user is asked for it: "now" (default), "later" (a step after the application, such as the
    fingerprint appointment: shown under later steps, never in today's plan) or "never" (computed by code, read only
    from documents, or published by an office: never asked as a question). `choices` are the answers the user picks
    from for a text field (text shown -> value stored), so nobody has to type a code such as "short_term".
    """
    name: str
    type: FieldType
    question: str = ""
    aliases: dict[str, str] = Field(default_factory=dict)
    ask: Literal["now", "later", "never"] = "now"
    choices: dict[str, str] = Field(default_factory=dict)


class ExtractSpec(StrictModel):
    """A document field that becomes a fact. `from_field` is the document's own field name.

    `lines`: how many lines the value may take on the page (an address: 3). Code adds the lines that follow the
    model's quote on the page, so a value written over several lines is read whole, and only text really there.
    """
    field: str
    from_field: str = ""
    requires_confirmation: bool = False
    lines: int = 1

    def source_field(self) -> str:
        """The document field to read (defaults to the fact name)."""
        return self.from_field or self.field


class DocumentSpec(StrictModel):
    """A document the user can upload and the facts it provides."""
    doc_type: str
    description: str
    extracts: list[ExtractSpec]
    # Phrases printed on this document (any language, compared without accents or case), read by code to tell
    # which pages of an upload are which document (src/document_processing/segment.py).
    # `titles`: printed at the top of its first page; a page with one of them on top starts this document.
    # `keywords`: found anywhere in it; they name a document that has no title.
    titles: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)
    # "passport" or "id_card" when the document has a machine-readable zone (read and checked by code).
    mrz: Literal["passport", "id_card"] | None = None
    # Needed only in some cases (the description says when, e.g. a utility bill with a title deed): not counted in
    # the documents to collect, and suggested only when a rule waits for nothing but what it gives.
    optional: bool = False
    # The official step (stages[].id) that produces this document (the form e-İkamet generates): it is asked for only
    # once that step is done, never before it can exist.
    after: str = ""

    @field_validator("extracts", mode="before")
    @classmethod
    def accept_plain_names(cls, value: Any) -> Any:
        """Allow `"holder_name"` as a short form of `{"field": "holder_name"}`."""
        if not isinstance(value, list):
            return value
        return [{"field": item} if isinstance(item, str) else item for item in value]


class Section(StrictModel):
    """A group of rules; the orchestrator delegates one section to one worker.

    `later`: the section is about steps after the application (submission, fingerprints): its rules are shown
    under "later steps" and never as problems to fix today.
    """
    id: str
    title: str
    order: int = 0
    delegate: bool = True
    later: bool = False
    stage: str = ""          # the official step (stages[].id) its rules prepare; "" = every step


class Stage(StrictModel):
    """An official step the user does outside (an online application, an appointment, a submission).

    requires   rules that should pass first. The sandbox tries them; they never stop the user ("ready" or not);
    done_when  yes/no fields that say the step really happened: the user presses "I did it" and they become true;
    done_date  a date field set to the day the user says the step was done (the application date);
    on_done    other values the step itself shows ("I applied online" = the official channel was used);
    deadline   a date field shown as "do it by" while the step is ahead (the end of the legal stay);
    how        where and how the step is done, in one or two sentences for the user; `source_ids` back it.
    A step without done_when counts as done when its rules pass (packs written before 2026-11-30).
    """
    id: str
    title: str
    requires: list[str] = Field(default_factory=list)
    done_when: list[str] = Field(default_factory=list)
    done_date: str = ""
    on_done: dict[str, Any] = Field(default_factory=dict)
    deadline: str = ""
    how: str = ""
    source_ids: list[str] = Field(default_factory=list)


class TodoOption(StrictModel):
    """One answer of a to-do ("Paid, I have the receipt"): the values it records as the user's confirmed facts."""
    label: str
    sets: dict[str, Any]


class Todo(StrictModel):
    """Something the user prepares or does, shown as a to-do instead of a yes/no question.

    "Have you signed the form?" becomes "Sign the printed application form" with a button. `options` are the possible
    outcomes (the first is the usual one); `input` is a field asked in the same card (when the photo was taken);
    `stage` is the official step it prepares (shown with that step only).
    """
    id: str
    title: str
    detail: str = ""
    options: list[TodoOption] = Field(min_length=1)
    input: str = ""
    stage: str = ""
    source_ids: list[str] = Field(default_factory=list)

    def fields(self) -> list[str]:
        """Every field this to-do can fill."""
        names = [name for option in self.options for name in option.sets]
        return list(dict.fromkeys(names + ([self.input] if self.input else [])))


class DerivedField(StrictModel):
    """A fact computed by code from other facts (never by the LLM).

    ops: months_between(start, end), true_if_all(fields...), false_if_all(fields...) (False when every field is
    known and true: "no visa needed" once the visa-free days are known), document_complete(doc_type, required),
    today() (the evaluation date), missing_documents(doc_types) (how many of these documents are not read yet) and
    documents_complete(doc_types) (all of them are read). The last two stay unknown until a first document is read.
    add_days(date_field, days): a date plus a number of days, given as a field or as a number written in the pack
    ("-60"): a deadline such as entry date + visa-free days, or passport expiry - 60 days.
    lookup(key_field) with `table`: the value of the pack table row whose key or alias equals the field's value
    (case, accents and punctuation ignored); unknown when no row matches.
    value_if_all(fields...) with `value`: that value once every field is known and true (an exchange student asks
    for the short-term permit).
    An explicit value of the field (a document, an answer) always wins over the derivation.

    `confirm`: the result is a deduction, not a computation ("you are in Türkiye: your entry stamp says so"). It is
    shown to the user as a value to check and counts only once the user confirms it (one click).
    """
    field: str
    op: Literal["months_between", "true_if_all", "false_if_all", "document_complete", "today", "missing_documents",
                "documents_complete", "add_days", "lookup", "value_if_all"]
    args: list[str] = Field(default_factory=list)
    doc_type: str = ""
    required: list[str] = Field(default_factory=list)
    doc_types: list[str] = Field(default_factory=list)
    table: str = ""
    value: Any = None
    confirm: bool = False


class TableEntry(StrictModel):
    """One row of a pack table (procedure.json `tables`): a value for a key, quoted from an official source.

    Pack validation checks that the quote is in the source's saved text and that the value is in the quote.
    """
    key: str
    aliases: list[str] = Field(default_factory=list)      # other spellings: adjective, passport code ("italian", "ita")
    value: FactValue
    source_id: str
    quote: str


class Contact(StrictModel):
    """Who the user may write to. `email` stays None unless a source gives it."""
    role: str
    name: str
    email: str | None = None


class FormSpec(StrictModel):
    """A fillable PDF template in the pack: PDF field name -> fact name."""
    form_id: str
    title: str
    template: str
    fields: dict[str, str]
    stage_id: str = ""


class Condition(StrictModel):
    """A JSON condition tree node, evaluated with three-valued logic by src/rules.py."""
    op: Operator
    args: list["Condition"] = Field(default_factory=list)
    arg: "Condition | None" = None
    field: str | None = None
    value: Any = None
    other_field: str | None = None
    offset_days: int = 0

    @model_validator(mode="after")
    def check_shape(self) -> "Condition":
        """Each operator needs a specific shape; reject anything else early."""
        if self.op in GROUP_OPS and not self.args:
            raise ValueError(f"'{self.op}' needs a non-empty 'args' list")
        if self.op == "not" and self.arg is None:
            raise ValueError("'not' needs 'arg'")
        if self.op in COMPARISON_OPS + ("is_true",) and not self.field:
            raise ValueError(f"'{self.op}' needs 'field'")
        if self.op in COMPARISON_OPS:
            has_value = "value" in self.model_fields_set
            if has_value == (self.other_field is not None):
                raise ValueError(f"'{self.op}' needs exactly one of 'value' or 'other_field'")
        if self.op == "in" and not isinstance(self.value, list):
            raise ValueError("'in' needs a list 'value'")
        return self

    def nodes(self) -> list["Condition"]:
        """This node and every node below it."""
        found = [self]
        for child in list(self.args) + ([self.arg] if self.arg else []):
            found.extend(child.nodes())
        return found

    def leaf_fields(self) -> list[str]:
        """Every field name this condition reads (used by validation and workers)."""
        names: list[str] = []
        if self.field:
            names.append(self.field)
        if self.other_field:
            names.append(self.other_field)
        children = list(self.args) + ([self.arg] if self.arg else [])
        for child in children:
            names.extend(child.leaf_fields())
        return names


class Rule(StrictModel):
    """One requirement with its sources. `status: unverified` must be disclosed in answers."""
    rule_id: str
    section: str
    description: str
    severity: Severity
    condition: Condition
    depends_on: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    version: str
    status: VerificationStatus
    name: str = ""
    category: str = ""
    volatility: str = ""
    notes: str = ""
    legacy_condition: str = ""


class Source(StrictModel):
    """An official page a rule is based on. URLs and dates are never invented."""
    source_id: str
    title: str
    url: str
    retrieved_at: str
    authority: str
    organization: str = ""
    notes: str = ""
    # Hash of the saved text in sources_text/ (written by `python -m src.rag fetch`); "" = never fetched.
    content_sha256: str = ""


class Procedure(StrictModel):
    """procedure.json: what the procedure is, its sections, fields, documents and stages."""
    id: str
    title: str
    status: VerificationStatus
    version: str = "1.0"
    aliases: list[str] = Field(default_factory=list)
    # Words that tell this pack apart from a sibling ("lost", "first", "renew"). They only add to the score
    # when an alias matched too, so "I lost my passport" does not select an ID-card pack.
    qualifiers: list[str] = Field(default_factory=list)
    scope: str
    excluded: list[str] = Field(default_factory=list)
    scope_conditions: list[Condition] = Field(default_factory=list)
    sections: list[Section]
    stages: list[Stage] = Field(default_factory=list)
    fields: list[FieldSpec]
    documents: list[DocumentSpec] = Field(default_factory=list)
    derived: list[DerivedField] = Field(default_factory=list)
    tables: dict[str, list[TableEntry]] = Field(default_factory=dict)   # data for derived "lookup" fields
    contacts: list[Contact] = Field(default_factory=list)
    forms: list[FormSpec] = Field(default_factory=list)
    todos: list[Todo] = Field(default_factory=list)


class Pack(BaseModel):
    """A loaded Procedure Pack: procedure + rules + sources, with small lookup helpers."""
    procedure: Procedure
    rules: list[Rule]
    sources: list[Source]
    root: Path

    @property
    def id(self) -> str:
        return self.procedure.id

    def field(self, name: str) -> FieldSpec | None:
        """The field spec called `name`, or None."""
        return next((f for f in self.procedure.fields if f.name == name), None)

    def rule(self, rule_id: str) -> Rule | None:
        """The rule called `rule_id`, or None."""
        return next((r for r in self.rules if r.rule_id == rule_id), None)

    def source(self, source_id: str) -> Source | None:
        """The source called `source_id`, or None."""
        return next((s for s in self.sources if s.source_id == source_id), None)

    def section(self, section_id: str) -> Section | None:
        """The section called `section_id`, or None."""
        return next((s for s in self.procedure.sections if s.id == section_id), None)

    def stage(self, stage_id: str) -> Stage | None:
        """The stage called `stage_id`, or None."""
        return next((s for s in self.procedure.stages if s.id == stage_id), None)

    def document(self, doc_type: str) -> DocumentSpec | None:
        """The document spec for `doc_type`, or None."""
        return next((d for d in self.procedure.documents if d.doc_type == doc_type), None)

    def todo(self, todo_id: str) -> Todo | None:
        """The to-do called `todo_id`, or None."""
        return next((t for t in self.procedure.todos if t.id == todo_id), None)

    def todo_fields(self) -> set[str]:
        """Fields a to-do fills: they are never asked as questions."""
        return {name for todo in self.procedure.todos for name in todo.fields()}

    def rules_in_section(self, section_id: str) -> list[Rule]:
        """Rules of one section, in file order."""
        return [r for r in self.rules if r.section == section_id]

    def rule_ids(self) -> list[str]:
        """All rule ids, in file order."""
        return [r.rule_id for r in self.rules]


# ----------------------------------------------------------- evaluation --
class RuleResult(StrictModel):
    """The deterministic verdict of one rule on the current facts."""
    rule_id: str
    section: str
    description: str
    status: RuleStatus
    severity: Severity
    missing_fields: list[str] = Field(default_factory=list)
    # The missing fields that can still change the verdict (none inside a part already decided): what is asked.
    needed_fields: list[str] = Field(default_factory=list)
    source_ids: list[str] = Field(default_factory=list)
    rule_status: VerificationStatus
    blocked_by: list[str] = Field(default_factory=list)


FactMap = dict[str, FactValue | None]
