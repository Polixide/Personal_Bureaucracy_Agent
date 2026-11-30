# src/agent/journey.py — the official steps as a journey

## What it does
It turns the official steps of a procedure (`procedure.json` → `stages`) into a journey: which steps are **done**,
which one is **now**, which come **later**, and what the current step still needs. Nothing in it is a gate: a step that
is not ready can still be marked done.

## Where it sits in the flow
`build_briefing` (src/agent/briefing.py) calls `journey(pack, view.values, results)` and `focus_rules(...)`: the plan
then works only on the current step's rules. The app shows the result as the sidebar rail and the hero card with
"I did it"; the chat sees it in `STATE.journey` and `STATE.current_step`. "I did it" calls
`service.mark_stage_done` (src/twin/service.py), "Not done yet" calls `service.undo_stage`.

## Inputs and outputs
A step in the pack:

```json
{"id": "official_application", "title": "Online e-İkamet application",
 "requires": ["R001", "R002", "R003", "R004", "R005", "R006"],
 "done_when": ["online_application_completed"], "done_date": "application_date",
 "on_done": {"application_channel": "https://e-ikamet.goc.gov.tr/"}, "deadline": "legal_stay_expiry_date",
 "how": "Fill in the short-term residence permit application on e-ikamet.goc.gov.tr ...", "source_ids": ["..."]}
```

Output: one `StepState` per step, for example
`StepState(number=1, title="Online e-İkamet application", state="now", deadline=2026-12-09, ready=True, total=6,
open_rules=[], failing=[])`.

- **done**: every `done_when` field is true (the user pressed "I did it"). A step without `done_when` (older packs)
  is done when its rules pass.
- **what a step needs**: its `requires`, their prerequisites (`depends_on`) and the rules of sections whose `stage`
  points at it. A rule that waits only for what doing the step records (the official channel, filled by `on_done`)
  does not count as open.
- **focus**: the current step's rules plus rules of no step; empty when every step is done.

- **looks done** (`looks_done`): a step not marked done whose evidence is in the file: a document with `after` = the
  step was read (the form the online application prints), or one of its `done_when` facts is already yes. The
  planner decides whether to say so; the user confirms with "I did it".

## Why it is built this way
- Before 2026-11-30 the app read "the rules of the step pass" as "done": answering four questions marked the online
  application, the fingerprints and the IRO check as done, while a file with every document read stayed on step 1 and
  the last step (it needs office data nobody enters) could never pass. A step is something the user does outside;
  only the user can say it happened.
- "Not ready" never blocks: the plan shows what is still open, and the user decides. The sandbox stays as an optional
  try ("Try it in the sandbox first").

## How to test it
`python -m pytest tests/test_journey.py -q` (synthetic data: steps, to-dos, deductions, office checks, the agent's
deductions, pack validation).

## Known limits
- The order of the steps is the pack's order; a step done out of order is shown as done, and the current step is the
  first one not done.
- The deadline is a date field of the Twin: unknown until the documents give it (then the hero says "do it by ...").
