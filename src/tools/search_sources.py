"""search_sources tool (read): find the official text behind a requirement, to cite and explain it."""
from pydantic import BaseModel, Field

from src.llm import LLMError
from src.rag.index import Hit, search
from src.tools.common import ToolContext, ToolError, ToolSpec, require_pack

NOTE = "Sources explain and cite. They never decide a rule result: use evaluate_rules for that."


class SearchSourcesInput(BaseModel):
    query: str = Field(min_length=3, max_length=300, description="What you want to find in the official sources")
    k: int = Field(default=3, ge=1, le=5, description="How many passages")
    contains: str = Field(default="", max_length=60, description="Exact word each passage must hold (a country...)")


class SearchSourcesOutput(BaseModel):
    hits: list[Hit]
    note: str = NOTE


def run(args: SearchSourcesInput, ctx: ToolContext) -> SearchSourcesOutput:
    pack = require_pack(ctx)
    if ctx.backend is None:
        raise ToolError("No embedding model available")
    try:
        hits = search(ctx.store, pack, ctx.backend, args.query, args.k, args.contains)
    except LLMError as error:
        raise ToolError(f"Source search unavailable: {error}") from error
    ctx.found_passages.extend(hits)          # the chat cites them and its self-review accepts what they say
    return SearchSourcesOutput(hits=hits)


SPEC = ToolSpec(
    name="search_sources",
    description="Search the official texts: passages with source_id, to cite. contains: a name the passage "
                "must mention ('Italy').",
    input_model=SearchSourcesInput, output_model=SearchSourcesOutput, fn=run, kind="read")
