"""search_procedures tool: which Procedure Pack matches the user's goal.

Deterministic: a pack scores one point per word of each alias/title phrase found in the goal, plus one per
word of each qualifier phrase, but only when at least one alias matched (see score()).
A single best match becomes the active procedure; a tie means "ask the user"; no match means
"no procedure is available" (the agent must say so instead of improvising).

The ranking is a search, the choice is the agent's: the matches come back with each procedure's scope, and the
agent may choose any pack with `procedure_id` (code checks that it exists) when the ranking ties or misses the
point. Its `reason` is stored with the selection and shown to the user ("Chosen by the agent because ...").
"""
from pydantic import BaseModel, Field

from src.document_processing.evidence import normalized
from src.models import Pack
from src.tools.common import ToolContext, ToolError, ToolSpec
from src.twin.models import Event


class SearchProceduresInput(BaseModel):
    query: str = Field(min_length=2, description="The user's goal in their own words")
    procedure_id: str | None = Field(default=None, description="An id to choose yourself (e.g. on a tie)")
    reason: str = Field(default="", max_length=200, description="Why this procedure, for the user")


class ProcedureMatch(BaseModel):
    procedure_id: str
    title: str
    status: str
    score: int
    scope: str = ""            # who the procedure is for, so the agent can judge the match


class SearchProceduresOutput(BaseModel):
    matches: list[ProcedureMatch]
    selected: str | None
    message: str
    sections: list[dict] = Field(default_factory=list, description="Sections of the selected procedure, with rule ids")


def section_list(pack: Pack) -> list[dict]:
    """Delegable sections of a pack, in order, with their rule ids (what the orchestrator needs to delegate)."""
    ordered = sorted(pack.procedure.sections, key=lambda s: s.order)
    return [{"id": s.id, "title": s.title, "rules": [r.rule_id for r in pack.rules_in_section(s.id)]}
            for s in ordered if s.delegate]


def plain(text: str) -> str:
    """Lower case, no accents, Turkish dotless i folded, punctuation to spaces."""
    folded = normalized(text)
    return " ".join("".join(c if c.isalnum() else " " for c in folded).split())


def phrase_score(phrases: list[str], words: str) -> int:
    """Words of every phrase that appears whole in `words` (already plain and space-padded)."""
    return sum(len(plain(p).split()) for p in phrases if plain(p) and f" {plain(p)} " in words)


def score(pack: Pack, query: str) -> int:
    """Alias (and id) words found in the query, plus qualifier words, which count only next to an alias.

    A generic word alone ("lost", "first", "expired") must not select a procedure: it says what happened,
    not what the goal is about.
    """
    words = f" {plain(query)} "
    subject = phrase_score(pack.procedure.aliases + [pack.id.replace("_", " ")], words)
    return subject + phrase_score(pack.procedure.qualifiers, words) if subject else 0


def rank(packs: dict[str, Pack], query: str) -> list[ProcedureMatch]:
    """Matching packs, best first (ties keep id order)."""
    matches = [ProcedureMatch(procedure_id=p.id, title=p.procedure.title, status=p.procedure.status,
                              score=score(p, query), scope=p.procedure.scope[:200]) for p in packs.values()]
    return sorted([m for m in matches if m.score > 0], key=lambda m: (-m.score, m.procedure_id))


def select(ctx: ToolContext, procedure_id: str, reason: str, by: str) -> None:
    """Make a procedure active and remember who chose it and why (shown in the app)."""
    ctx.procedure_id = procedure_id
    ctx.store.set_active_procedure(ctx.user_id, procedure_id)
    ctx.store.add_event(Event(user_id=ctx.user_id, procedure_id=procedure_id, kind="procedure_selected",
                              direction="internal", payload={"reason": reason, "by": by}))


def selected_output(ctx: ToolContext, matches: list[ProcedureMatch], procedure_id: str) -> SearchProceduresOutput:
    pack = ctx.packs[procedure_id]
    note = "" if pack.procedure.status == "verified" else " Its rules are UNVERIFIED: say so in the answer."
    return SearchProceduresOutput(matches=matches, selected=procedure_id,
                                  message=f"Active procedure: {procedure_id}.{note}", sections=section_list(pack))


def run(args: SearchProceduresInput, ctx: ToolContext) -> SearchProceduresOutput:
    matches = rank(ctx.packs, args.query)
    if args.procedure_id is not None:                      # the agent's own choice, checked by code
        if args.procedure_id not in ctx.packs:
            raise ToolError(f"Unknown procedure_id {args.procedure_id!r}. Available: {', '.join(sorted(ctx.packs))}")
        select(ctx, args.procedure_id, args.reason or "chosen by the agent from your goal", "agent")
        return selected_output(ctx, matches, args.procedure_id)
    if not matches:
        return SearchProceduresOutput(matches=[], selected=None,
                                      message="No procedure matches. Say clearly that no verified procedure is available.")
    if len(matches) > 1 and matches[0].score == matches[1].score:
        return SearchProceduresOutput(matches=matches, selected=None,
                                      message="Several procedures match equally. Ask the user which one they mean, "
                                              "or choose one with procedure_id if their goal says which.")
    select(ctx, matches[0].procedure_id, args.reason or "it matches the words of your goal best", "agent")
    return selected_output(ctx, matches, matches[0].procedure_id)


SPEC = ToolSpec(
    name="search_procedures",
    description="Find and activate the procedure for the user's goal; matches come with their scope. "
                "procedure_id: choose one yourself. reason: one sentence for the user.",
    input_model=SearchProceduresInput, output_model=SearchProceduresOutput, fn=run, kind="read",
    roles=("orchestrator",))
