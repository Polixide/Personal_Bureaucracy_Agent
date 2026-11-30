"""record_fact tool: store something the user said, or a deduction from known facts, as an UNCONFIRMED value.

It never counts for the rules until the user confirms it in the app (approved design decision). `from_fields` names
the known facts a deduction follows from ("you are in Türkiye": the entry stamp); the chat checks that they are known,
and the user sees "the assistant deduced it from ..." next to the Confirm button.
"""
from pydantic import BaseModel, Field

from src.tools.common import ToolContext, ToolError, ToolSpec, require_pack
from src.twin import service


class RecordFactInput(BaseModel):
    field: str = Field(description="A procedure field name")
    value: str | int | bool = Field(description="Value as stated (dates YYYY-MM-DD)")
    note: str = Field(default="", max_length=200, description="Context of the statement")
    from_fields: list[str] = Field(default_factory=list, description="Known facts it follows from, if not stated")


class RecordFactOutput(BaseModel):
    fact_id: int
    field: str
    value: str
    confirmed: bool
    message: str


def run(args: RecordFactInput, ctx: ToolContext) -> RecordFactOutput:
    pack = require_pack(ctx)
    note = args.note
    if args.from_fields:
        note = (f"deduced by the assistant from {', '.join(args.from_fields)}" + (f": {args.note}" if args.note else ""))[:200]
    try:
        fact = service.record_statement(ctx.store, pack, ctx.user_id, args.field, args.value,
                                        confirmed=False, note=note)
    except ValueError as error:
        raise ToolError(str(error)) from error
    return RecordFactOutput(fact_id=fact.fact_id, field=fact.field, value=str(fact.value), confirmed=False,
                            message="Stored as the user's statement. It counts only after the user confirms it in the app.")


SPEC = ToolSpec(
    name="record_fact",
    description="Store a fact the user stated, or one that follows from known facts (from_fields); it stays "
                "unconfirmed until the user confirms it.",
    input_model=RecordFactInput, output_model=RecordFactOutput, fn=run, kind="read", roles=("orchestrator",))
