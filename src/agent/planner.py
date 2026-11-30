"""The agent plans the next steps: code lists what can be done, the model chooses the order, the tools and says why.

LLM proposes, code verifies:
  - code lists the candidate steps from the Twin (`briefing.plan_steps`: approve, fix, confirm, upload, to-do,
    answer, check, improve, do). They are facts about the user's case, so they are never invented;
  - code lists the TOOLS that can prepare something now (src/agent/actions.py: a calendar reminder of a date the Twin
    knows, a filled form, the checklist, an e-mail to a contact of the pack), each with arguments built by code;
  - code lists the official steps the file suggests are already done, with the evidence (journey.looks_done);
  - the model picks up to PLAN_MAX_STEPS steps in the order the user should do them, with a short reason ("why"),
    the sentence to say ("say") and, for each, the tool it would use to help ("tool"); it also says which steps look
    done ("looks_done");
  - code keeps only ids that exist, drops repeats, and checks the model's words with Gate 1's text checks (no
    "submitted / approved", no invented date or rule id). A step whose words fail keeps the code's title.
The candidates the model did not pick follow in the code's order, so nothing is lost. When the model cannot be used
the plan is the code's order, a deadline reminder goes with the official step and the evidence is shown as found;
the app says who planned it. The official steps themselves come from the pack (from the official sources): the
agent never invents a step of the law, it decides the path through them.
"""
import hashlib
import json

from pydantic import BaseModel, Field

from config import PLAN_CANDIDATES, PLAN_MAX_STEPS, PLAN_TOOLS
from src.agent import gate1
from src.agent.actions import Suggestion
from src.agent.briefing import Briefing, Step, state_for_model
from src.llm import Backend, ask_structured

PLANNER_SYSTEM = """You plan the next steps of a person going through a bureaucratic procedure.
CANDIDATES are the steps code found in the person's case (each has an id). STATE is where the person is.
Choose up to {limit} candidates, in the order the person should do them now. STATE.current_step is the official
step the person is preparing (with its deadline). Put first what helps the most: approvals the person is waiting for,
values to confirm with one click, a document that answers several things at once, then what to prepare (kind "todo")
and problems to solve; the official step itself (kind "do") goes first when its deadline is close or nothing else is
needed. Nothing is a gate: never say the person cannot go on. For each, write:
- why: one short sentence explaining why this step comes now;
- say: what you would say to the person to start this step, warm and concrete (max 2 short sentences);
- tool: the id of the TOOLS item you would use now to help with this step (for example a reminder of the step's
  deadline, an e-mail to the office about it, the filled form), or "" when none helps. The person approves it first.
MAYBE_DONE lists official steps the person's file suggests are already done, with the evidence: put in looks_done the
ids of those you agree look done (the person then confirms with one click).
Also write a one-sentence summary of where the person is. Write to the person as "you". Use only the ids given.
Never say that something was
submitted, paid, booked or approved, never promise approval, and do not write dates or rule ids that are not in STATE.
Reply with JSON only."""


class PlanChoice(BaseModel):
    """One step chosen by the model."""
    id: str = Field(max_length=8)
    why: str = Field(default="", max_length=200)
    say: str = Field(default="", max_length=300)
    tool: str = Field(default="", max_length=8)


class AgentPlan(BaseModel):
    """The model's plan: a summary, the chosen steps in order, the official steps that look done."""
    summary: str = Field(default="", max_length=300)
    steps: list[PlanChoice] = Field(min_length=1, max_length=PLAN_MAX_STEPS)
    looks_done: list[str] = Field(default_factory=list, max_length=6)


class PlanResult(BaseModel):
    """The plan the app shows: every step, the agent's picks first. by = "agent" or "code".

    looks_done: ids of official steps (stages) that look done, each backed by evidence code found.
    """
    steps: list[Step]
    summary: str = ""
    by: str = "code"
    model: str = ""
    error: str = ""
    looks_done: list[str] = Field(default_factory=list)


def candidate_id(index: int) -> str:
    return f"S{index + 1}"


def tool_id(index: int) -> str:
    return f"T{index + 1}"


def done_id(index: int) -> str:
    return f"D{index + 1}"


def usable_tools(tools: list[Suggestion] | None) -> list[Suggestion]:
    """What the planner may attach: suggestions not already waiting for approval, at most PLAN_TOOLS."""
    return [tool for tool in tools or [] if not tool.pending][:PLAN_TOOLS]


def candidates_for_model(steps: list[Step]) -> list[dict]:
    """The first PLAN_CANDIDATES steps as short data, each with an opaque id."""
    return [{"id": candidate_id(i), "kind": step.kind, "do": step.title} | ({"detail": step.detail} if step.detail else {})
            for i, step in enumerate(steps[:PLAN_CANDIDATES])]


def tools_for_model(tools: list[Suggestion]) -> list[dict]:
    return [{"id": tool_id(i), "tool": tool.tool, "prepares": tool.label} for i, tool in enumerate(tools)]


def maybe_done_for_model(briefing: Briefing) -> list[dict]:
    titles = {step.stage_id: step.title for step in briefing.journey}
    return [{"id": done_id(i), "step": titles.get(stage_id, stage_id), "evidence": reasons}
            for i, (stage_id, reasons) in enumerate(briefing.maybe_done.items())]


def plan_messages(briefing: Briefing, tools: list[Suggestion] | None = None) -> list[dict]:
    """System prompt, then the state (without the code's own step list), the candidates, tools and done steps."""
    state = {key: value for key, value in state_for_model(briefing).items()
             if key not in ("steps", "steps_that_look_done")}
    user = json.dumps({"STATE": state, "CANDIDATES": candidates_for_model(briefing.steps),
                       "TOOLS": tools_for_model(usable_tools(tools)), "MAYBE_DONE": maybe_done_for_model(briefing)},
                      ensure_ascii=False)
    return [{"role": "system", "content": PLANNER_SYSTEM.format(limit=PLAN_MAX_STEPS)}, {"role": "user", "content": user}]


def checked(text: str, gate: gate1.GateContext) -> str:
    """The model's words if Gate 1's text checks pass, else "" (the app then shows the code's title)."""
    text = text.strip()
    return text if text and not gate1.verify_text(text, gate) else ""


def with_tool(step: Step, tool: Suggestion | None) -> Step:
    """The step with the tool the agent would use for it (arguments always from code)."""
    if tool is None:
        return step
    return step.model_copy(update={"tool": tool.tool, "tool_label": tool.label, "tool_args": dict(tool.args),
                                   "tool_ask": tool.ask_assistant})


def apply_plan(plan: AgentPlan, steps: list[Step], gate: gate1.GateContext,
               tools: list[Suggestion] | None = None) -> list[Step]:
    """The agent's valid picks first (with its words and tool), then the other steps in code order."""
    index_of = {candidate_id(i): i for i in range(min(len(steps), PLAN_CANDIDATES))}
    tool_of = {tool_id(i): tool for i, tool in enumerate(usable_tools(tools))}
    taken: list[int] = []
    for choice in plan.steps:
        index = index_of.get(choice.id)
        if index is not None and index not in taken:            # unknown ids and repeats are dropped
            taken.append(index)
    if not taken:
        return []
    words = {index_of[c.id]: c for c in plan.steps if c.id in index_of}
    chosen = [with_tool(steps[i].model_copy(update={"why": checked(words[i].why, gate), "say": checked(words[i].say, gate),
                                                    "by": "agent"}), tool_of.get(words[i].tool)) for i in taken]
    return chosen + [step for i, step in enumerate(steps) if i not in taken]


def agreed_done(plan: AgentPlan, briefing: Briefing) -> list[str]:
    """The stage ids the model agrees look done; only steps code found evidence for."""
    ids = {done_id(i): stage_id for i, stage_id in enumerate(briefing.maybe_done)}
    return list(dict.fromkeys(ids[item] for item in plan.looks_done if item in ids))


def code_tools(briefing: Briefing, steps: list[Step], tools: list[Suggestion] | None) -> list[Step]:
    """Without the agent: a reminder of the deadline goes with the official step, an e-mail to the office with a check."""
    usable = usable_tools(tools)
    deadline = briefing.current.deadline_field if briefing.current is not None else ""
    reminder = next((t for t in usable if t.tool == "create_ics" and deadline and t.args.get("date_field") == deadline), None)
    email = next((t for t in usable if t.tool == "draft_email"), None)
    picks = {"do": reminder, "check": email}
    return [with_tool(step, picks.get(step.kind)) if not step.tool else step for step in steps]


def code_plan(briefing: Briefing, tools: list[Suggestion] | None, error: str = "") -> PlanResult:
    """The code's order, with the code's tools and every step code found evidence for."""
    return PlanResult(steps=code_tools(briefing, briefing.steps, tools), error=error, looks_done=list(briefing.maybe_done))


def agent_plan(backend: Backend, briefing: Briefing, gate: gate1.GateContext, model_label: str = "",
               tools: list[Suggestion] | None = None) -> PlanResult:
    """Ask the model for the order, the tools and the done steps; fall back to the code's plan when it cannot help."""
    if len(briefing.steps) < 2 and not usable_tools(tools) and not briefing.maybe_done:   # nothing to choose
        return code_plan(briefing, tools)
    if not briefing.steps:
        return code_plan(briefing, tools)
    result = ask_structured(backend, plan_messages(briefing, tools), AgentPlan, "planner")
    if not result.ok:
        return code_plan(briefing, tools, result.error)
    ordered = apply_plan(result.value, briefing.steps, gate, tools)
    if not ordered:
        return code_plan(briefing, tools, "the model chose no existing step")
    return PlanResult(steps=ordered, summary=checked(result.value.summary, gate), by="agent", model=model_label,
                      looks_done=agreed_done(result.value, briefing))


def plan_key(briefing: Briefing, model_label: str, tools: list[Suggestion] | None = None) -> str:
    """Changes when the candidate steps, the tools, the done evidence or the model change: only then is it asked again."""
    parts = ([(step.kind, step.ref, step.title) for step in briefing.steps] + [model_label]
             + [(tool.tool, tool.label) for tool in usable_tools(tools)] + sorted(briefing.maybe_done))
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
