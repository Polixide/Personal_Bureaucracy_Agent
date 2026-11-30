# `src/agent/planner.py` — the agent plans the next steps

## What it does
The model decides the order of the user's next steps and explains each one; code makes sure every step is real. The
app's *Now* box shows the step the agent chose first, with the agent's words ("say"), its reason ("Why now") and
who planned it.

## Where it sits in the flow
```
Twin ─► briefing.plan_steps (code: candidate steps) ─► planner (model: order + why + say) ─► checks (code) ─► Now box
```
`app.current_plan` calls `agent_plan(backend, briefing, gate, model_label)` when planning is on
(`AGENT_PLANNING`: "auto" = on with a cloud model). The result is cached per profile with `plan_key`, so the model
is asked again only when the candidate steps or the model change, not on every page reload. Skipped steps still go
to the end (`remaining_steps`).

## Inputs and outputs
Input: the `Briefing` (state for the model, without the code's own order) and its candidate steps with opaque ids:
```json
{"CANDIDATES": [{"id": "S1", "kind": "fix", "do": "Fix: The passport must be valid 60 days beyond the permit"},
                {"id": "S3", "kind": "upload", "do": "Upload your Student certificate", "detail": "It gives: ..."}]}
```
Model output (`AgentPlan`, schema-constrained, one retry):
```json
{"summary": "Your passport ends too early; fix that first.",
 "steps": [{"id": "S1", "why": "It blocks the application.", "say": "Your passport must be renewed first."}]}
```
Output: `PlanResult(steps=[Step(..., why, say, by="agent"), ...rest in code order], summary, by="agent", model)`.

## Why it is built this way
- **LLM proposes, code verifies.** Candidates come from the rules and the Twin, so the model cannot invent a step,
  a document or a deadline. Unknown ids and repeats are dropped; the model's words pass Gate 1's text checks (no
  "submitted / approved", no invented date or rule id) or are replaced by the code's title.
- **Nothing is lost and nothing breaks.** Steps the model did not pick follow in the code's order. If the model
  fails (bad output, timeout, request cap), the plan is the code's order and the app says "Ordered by code".
- **Off by default with the local model.** On the 4 GB GPU one planning call takes 15-40 s; with a cloud model
  it is one short call when the case changes. `AGENT_PLANNING=1` switches it on locally.

## How to test it
```
python -m pytest -q tests/test_planner.py tests/test_app.py -k "planner or now_box or ordered_by_code"
```

## Tools and steps already done (2026-11-30)
- **TOOLS**: code lists what it can prepare now (`src/agent/actions.suggestions`: the checklist, each form, a
  reminder of each upcoming date, an e-mail to each contact), with ids T1, T2, ... and arguments built by code. The
  model names in `tool` the one it would use for a step (a reminder of the step's deadline, an e-mail to the office);
  code attaches that suggestion's arguments to the step (`Step.tool`, `tool_label`, `tool_args`, `tool_ask`) and drops
  unknown ids and proposals already waiting for approval. The Now card shows "I'd use `create_ics`: ..." with
  "Prepare it" (one click makes the proposal, which the user then approves). Without the model, the deadline reminder
  goes with the official step and an e-mail to the office with a check (`code_tools`).
- **MAYBE_DONE**: the official steps the file shows done (`journey.looks_done`: a document the step produces was read,
  such as the printed application form, or one of its `done_when` facts is already yes), with ids D1, D2, .... The
  model puts in `looks_done` those it agrees with; code keeps only ids with evidence. The hero then says "The agent
  thinks you already did this step (your Application form was read). If so, press I did it."
- **Who decides the steps.** The official steps come from the pack, written from the official sources: the agent never
  invents a step of the law. It decides the path through them: what to do now, with which tool, which step is
  already behind.

## Known limits
- The model orders at most `PLAN_MAX_STEPS` (5) of the first `PLAN_CANDIDATES` (12) candidates.
- Gate 1's completion pattern is English; dates are checked in any language by day and year.

## Which questions reach the plan (2026-11-28)
The candidate steps come from `src/agent/briefing.py`, which asks a value only when nothing else gives it: never a
value the Twin has (also not as the input of a missing date), never a value a document still to read gives (a date
computed from the passport and the entry stamp waits for both), the inputs before the value computed from them,
and not a question an exemption still to learn makes unnecessary (the visa page waits for the passport). What waits
for a document is in `STATE.upload_first`, so the model asks for the upload instead.
