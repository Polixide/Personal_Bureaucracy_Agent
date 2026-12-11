"""The agent plans the next steps: code lists what can be done, the model chooses the order and says why.

LLM proposes, code verifies:
  - code lists the candidate steps from the Twin (`briefing.plan_steps`: approve, fix, check, upload, answer,
    improve, try). They are facts about the user's case, so they are never invented;
  - the model picks up to PLAN_MAX_STEPS of them, in the order the user should do them, with a short reason ("why")
    and the sentence to say to the user ("say");
  - code keeps only ids that exist, drops repeats, and checks the model's words with Gate 1's text checks (no
    "submitted / approved", no invented date or rule id). A step whose words fail keeps the code's title.
The candidates the model did not pick follow in the code's order, so nothing is lost. When the model cannot be used
the plan is the code's order, and the app says so.
"""
import hashlib
import json

from pydantic import BaseModel, Field

from config import PLAN_CANDIDATES, PLAN_MAX_STEPS
from src.agent import gate1
from src.agent.briefing import Briefing, Step, state_for_model
from src.llm import Backend, ask_structured

PLANNER_SYSTEM = """You plan the next steps of a person going through a bureaucratic procedure.
CANDIDATES are the steps code found in the person's case (each has an id). STATE is where the person is.
Choose up to {limit} candidates, in the order the person should do them now: what unblocks the most first
(for example a document that answers several questions before asking them one by one), approvals the person is
waiting for, then problems that block the application. For each, write:
- why: one short sentence explaining why this step comes now;
- say: what you would say to the person to start this step, warm and concrete (max 2 short sentences).
Also write a one-sentence summary of where the person is. Write to the person as "you". Use only the ids given.
Never say that something was
submitted, paid, booked or approved, never promise approval, and do not write dates or rule ids that are not in STATE.
Reply with JSON only."""


class PlanChoice(BaseModel):
    """One step chosen by the model."""
    id: str = Field(max_length=8)
    why: str = Field(default="", max_length=200)
    say: str = Field(default="", max_length=300)


class AgentPlan(BaseModel):
    """The model's plan: a summary and the chosen steps in order."""
    summary: str = Field(default="", max_length=300)
    steps: list[PlanChoice] = Field(min_length=1, max_length=PLAN_MAX_STEPS)


class PlanResult(BaseModel):
    """The plan the app shows: every step, the agent's picks first. by = "agent" or "code"."""
    steps: list[Step]
    summary: str = ""
    by: str = "code"
    model: str = ""
    error: str = ""


def candidate_id(index: int) -> str:
    return f"S{index + 1}"


def candidates_for_model(steps: list[Step]) -> list[dict]:
    """The first PLAN_CANDIDATES steps as short data, each with an opaque id."""
    return [{"id": candidate_id(i), "kind": step.kind, "do": step.title} | ({"detail": step.detail} if step.detail else {})
            for i, step in enumerate(steps[:PLAN_CANDIDATES])]


def plan_messages(briefing: Briefing) -> list[dict]:
    """System prompt, then the state (without the code's own step list) and the candidates."""
    state = {key: value for key, value in state_for_model(briefing).items() if key != "steps"}
    user = json.dumps({"STATE": state, "CANDIDATES": candidates_for_model(briefing.steps)}, ensure_ascii=False)
    return [{"role": "system", "content": PLANNER_SYSTEM.format(limit=PLAN_MAX_STEPS)}, {"role": "user", "content": user}]


def checked(text: str, gate: gate1.GateContext) -> str:
    """The model's words if Gate 1's text checks pass, else "" (the app then shows the code's title)."""
    text = text.strip()
    return text if text and not gate1.verify_text(text, gate) else ""


def apply_plan(plan: AgentPlan, steps: list[Step], gate: gate1.GateContext) -> list[Step]:
    """The agent's valid picks first (with its words), then the other steps in code order."""
    index_of = {candidate_id(i): i for i in range(min(len(steps), PLAN_CANDIDATES))}
    taken: list[int] = []
    for choice in plan.steps:
        index = index_of.get(choice.id)
        if index is not None and index not in taken:            # unknown ids and repeats are dropped
            taken.append(index)
    if not taken:
        return []
    words = {index_of[c.id]: c for c in plan.steps if c.id in index_of}
    chosen = [steps[i].model_copy(update={"why": checked(words[i].why, gate), "say": checked(words[i].say, gate),
                                          "by": "agent"}) for i in taken]
    ordered = chosen + [step for i, step in enumerate(steps) if i not in taken]
    # Keep the review of a recognized document actionable before requesting another upload.
    if steps and steps[0].source_document and ordered[0].kind == "upload":
        review = next(step for step in ordered if step.source_document)
        ordered.remove(review)
        ordered.insert(0, review)
    return ordered


def agent_plan(backend: Backend, briefing: Briefing, gate: gate1.GateContext, model_label: str = "") -> PlanResult:
    """Ask the model for the order of the next steps; fall back to the code's order when it cannot help."""
    if len(briefing.steps) < 2:                      # nothing to choose: one step or none
        return PlanResult(steps=briefing.steps)
    result = ask_structured(backend, plan_messages(briefing), AgentPlan, "planner")
    if not result.ok:
        return PlanResult(steps=briefing.steps, error=result.error)
    ordered = apply_plan(result.value, briefing.steps, gate)
    if not ordered:
        return PlanResult(steps=briefing.steps, error="the model chose no existing step")
    if briefing.steps[0].stage_required and not ordered[0].stage_required:
        # A model may prioritize among eligible actions but cannot bury the active stage's recovery.
        return PlanResult(steps=briefing.steps)
    return PlanResult(steps=ordered, summary=checked(result.value.summary, gate), by="agent", model=model_label)


def plan_key(briefing: Briefing, model_label: str) -> str:
    """Changes when the candidate steps or the model change: the plan is asked again only then."""
    parts = [step.model_dump() for step in briefing.steps] + [state_for_model(briefing)] + [model_label]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
