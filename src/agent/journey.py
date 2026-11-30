"""The official steps of a procedure as a journey: done, now, later; what each step needs; nothing is a gate.

A step (procedure.json `stages`) is DONE when the user says it happened ("I did it": its `done_when` fields are
true), never because some rules pass: before 2026-11-30 the rail read "the rules of the step pass" as "done", so
answering four questions marked the online application, the fingerprints and the IRO check as done while nothing
had happened, and a file with every document read still stayed on step 1. A step without `done_when` (older packs)
is done when its rules pass.

The CURRENT step is the first step not done. Its rules (`requires`, their prerequisites, and the rules of sections
that point at it) say what the step needs: ready when they all pass. Being not ready never stops the user: the plan
shows what is still open and the "I did it" button is always there.
"""
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from src.models import FactMap, Pack, RuleResult, Stage
from src.rules import required_rules


class StepState(BaseModel):
    """One official step as the user sees it."""
    stage_id: str
    number: int
    title: str
    state: Literal["done", "now", "later"]
    deadline: date | None = None
    deadline_field: str = ""
    how: str = ""
    ready: bool = False
    total: int = 0                                            # rules the step needs
    open_rules: list[str] = Field(default_factory=list)       # rules of the step not passing yet
    failing: list[str] = Field(default_factory=list)          # of which: fail (a problem, not missing information)


def stage_rules(pack: Pack, stage: Stage) -> list[str]:
    """The rules a step needs: its `requires` with their prerequisites, and the rules of sections pointing at it."""
    sections = {section.id for section in pack.procedure.sections if section.stage == stage.id}
    own = list(stage.requires) + [rule.rule_id for rule in pack.rules if rule.section in sections]
    return required_rules(pack, own)


def staged_rules(pack: Pack) -> set[str]:
    """Rules that belong to some step."""
    return {rule_id for stage in pack.procedure.stages for rule_id in stage_rules(pack, stage)}


def stage_done(stage: Stage, values: FactMap, status: dict[str, str]) -> bool:
    """The user said the step happened (every done_when field is true); older packs: its rules pass."""
    if stage.done_when:
        return all(values.get(name) is True for name in stage.done_when)
    return bool(stage.requires) and all(status.get(rule_id) == "pass" for rule_id in stage.requires)


def filled_by(stage: Stage) -> set[str]:
    """Fields the step itself fills when the user says "I did it" (the official channel of an online application)."""
    return set(stage.done_when) | set(stage.on_done) | ({stage.done_date} if stage.done_date else set())


def still_open(result: RuleResult | None, filled: set[str]) -> bool:
    """A rule the step still needs: not passing, unless all it waits for is what doing the step records."""
    if result is None or result.status == "pass":
        return False
    return not (result.status == "unknown" and result.needed_fields and set(result.needed_fields) <= filled)


def journey(pack: Pack, values: FactMap, results: list[RuleResult]) -> list[StepState]:
    """Every official step in order, with done / now / later and what the step still needs."""
    status = {result.rule_id: result.status for result in results}
    by_id = {result.rule_id: result for result in results}
    steps, current_seen = [], False
    for number, stage in enumerate(pack.procedure.stages, start=1):
        done = stage_done(stage, values, status)
        state = "done" if done else ("later" if current_seen else "now")
        current_seen = current_seen or state == "now"
        rules = stage_rules(pack, stage)
        open_rules = [rule_id for rule_id in rules if still_open(by_id.get(rule_id), filled_by(stage))]
        deadline = values.get(stage.deadline) if stage.deadline else None
        steps.append(StepState(stage_id=stage.id, number=number, title=stage.title, state=state, how=stage.how,
                               deadline=deadline if isinstance(deadline, date) else None,
                               deadline_field=stage.deadline, ready=not open_rules, total=len(rules),
                               open_rules=open_rules,
                               failing=[rule_id for rule_id in open_rules if status.get(rule_id) == "fail"]))
    return steps


def done_stages(steps: list[StepState]) -> set[str]:
    """Ids of the steps the user has done."""
    return {step.stage_id for step in steps if step.state == "done"}


def current_step(steps: list[StepState]) -> StepState | None:
    """The first step not done (None when every step is done, or the procedure has no steps)."""
    return next((step for step in steps if step.state == "now"), None)


def focus_rules(pack: Pack, steps: list[StepState]) -> set[str] | None:
    """The rules the plan works on now: the current step's, plus rules of no step. None: the pack has no steps.

    Every step done: nothing left to prepare (an empty set).
    """
    if not pack.procedure.stages:
        return None
    current = current_step(steps)
    if current is None:
        return set()
    loose = {rule.rule_id for rule in pack.rules} - staged_rules(pack)
    return set(stage_rules(pack, pack.stage(current.stage_id))) | loose


def later_rules(pack: Pack, steps: list[StepState]) -> set[str]:
    """Rules of the steps after the current one (what comes up next), without those the current step needs."""
    focus = focus_rules(pack, steps) or set()
    found: set[str] = set()
    for step in steps:
        if step.state == "later":
            found |= set(stage_rules(pack, pack.stage(step.stage_id)))
    return found - focus


def looks_done(pack: Pack, values: FactMap, read_types: set[str], steps: list[StepState]) -> dict[str, list[str]]:
    """Steps not marked done that the user's file suggests are done, with the evidence (stage id -> reasons).

    Evidence is what the pack says a step leaves behind: a document the step produces was read (a document with
    `after` = the step, such as the form the online application prints), or one of the step's `done_when` facts is
    already yes. Code finds the evidence; the agent decides whether to say so (src/agent/planner.py) and the user
    confirms with "I did it". Added 2026-11-30: before, a user who uploaded the printed application form was still
    told to do the online application.
    """
    found: dict[str, list[str]] = {}
    for step in steps:
        stage = pack.stage(step.stage_id)
        if step.state == "done" or stage is None:
            continue
        reasons = [f"your {spec.description} was read" for spec in pack.procedure.documents
                   if spec.after == stage.id and spec.doc_type in read_types]
        reasons += [f"{name.replace('_', ' ')}: yes" for name in stage.done_when if values.get(name) is True]
        if reasons:
            found[stage.id] = reasons
    return found
