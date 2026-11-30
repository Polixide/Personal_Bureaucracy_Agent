# `src/agent/chat.py` and `src/agent/briefing.py` — the assistant in the chat

## What it does
The app's main tab is a conversation. It always opens with **the plan**: where the user is and what to do next,
computed by code from the Digital Twin. The user can ask anything ("why is my passport a problem?", "how do I get
a tax number?"), tell the assistant something new ("I lost my card last week"), ask it to prepare something
("make me a checklist"), or attach a document. Each reply is a human explanation that gathers what the other
tabs show point by point — and it is checked by code before it is shown.

## The briefing (`briefing.py`, no model)
`build_briefing(pack, documents, proposals, view, results)` returns one ordered plan for the **current official
step** (src/agent/journey.py; since 2026-11-30 nothing in it is a gate):

| order | kind | what | example |
|---|---|---|---|
| 1 | decide | actions waiting for approval | Approve or deny: checklist |
| 2 | fix | requirements of this step that fail (with their source) | To solve: the passport must be valid 60 days beyond the permit |
| 3 | confirm | values to check, deductions of code, documents that disagree | Check: is in turkiye = yes (deduced from your entry stamp) |
| 4 | upload | documents that answer what the step needs (most useful first) | Upload, if you have it: the ID card — it answers: birth date |
| 5 | todo | things to prepare, ticked with one click (pack `todos`) | Get a biometric photo (with the day it was taken) |
| 6 | answer | the remaining questions | Why do you need a new card? |
| 7 | check | what only the office knows: the user checks it, never asked | Check with the office: the current IRO submission window |
| 8 | improve | advisory requirements not met | Recommended: book an appointment |
| 9 | do | the official step itself, with its deadline; "I did it" moves on | Do it: Online e-İkamet application (by 2026-12-09) |

`STATE` for the model also has `journey`, `current_step` (how, deadline, ready), `todos`, `office_checks` and
`next_steps_need`. The assistant answers in the language of the message (code names it: `REPLY LANGUAGE`), and may
propose a value that follows from known facts with `record_fact(..., from_fields=[...])`; the user confirms it.

`briefing_markdown` writes it in plain words (the chat's first message, and the reply when the model is not usable).
The app's helpers that the views share (questions, documents for a question, document status) moved here.

## The assistant (`chat.py`)
A ReAct agent built on the orchestrator's graph (`src/agent/orchestrator.py`), set up for a conversation:
- **Starts from the state**: the briefing, the last 4 exchanges (`chat_messages` in the Twin) and official passages
  retrieved for the message — 3 from the procedure's sources and up to 2 from the web corpus when they are about
  the question (`CORPUS_MIN_SCORE`). So a question usually needs **one** model call.
- **Tools, chosen per message by code** (`offered_tools`; validated like every tool). With a **cloud model**
  (the backend it gets is a cloud one: `is_cloud_backend`) every chat tool is offered and STATE lists what can be prepared now (`can_prepare`: reminder
  dates, form ids, contact roles), so the assistant may prepare an e-mail, a reminder or a form for the next step on
  its own (always a proposal). With a small local model: `search_procedures` and
  `search_sources` always; `record_fact` only when the message tells something (a date, or a sentence in the first
  person: "I lost…", "My passport…"), never for a question; the artifact tools (`build_checklist`, `create_ics`,
  `draft_email`, `fill_pdf`: proposals for approval) and `simulate_submission` only when the message asks to prepare
  or try something. Without a procedure, only `search_procedures` (the answer comes from the web passages).
  `final_answer` is the first option. No workers, and no `evaluate_rules`: facts from the chat stay unconfirmed, so
  it would change nothing. Small models used every tool they were given, unasked (seen live), hence this choice.
- **Facts must come from the user's words** (`stated.py`). A recorded fact is accepted only if the message shows it:
  the same date (digits or a month name), the digits of a number, a word of the field's question for yes/no, a word
  of the value for text. Otherwise the call is refused and the model is told to ask. It stays unconfirmed until the
  user presses *Confirm*.
- **Spelling tidied by code, meaning never**: "not met" → `fail`, "met" → `pass`, "missing" → `unknown`; a ref that
  contains exactly one valid ref ("fix: … [ref R006] …") becomes that ref; only the first 5 next actions are kept
  (the summary still lists every step). Anything else is left for Gate 1.
- **Gate 1** checks every reply like the orchestrator's answer (statuses copied from `evaluate_rules`, no completion
  or approval claims, no unknown called failure, no invented dates or rule ids, refs that exist), except
  `MISSING_FAILED_RULE` (the plan beside the chat already lists every problem). Dates in the given passages and in
  values waiting for the user's check are allowed. A section id given as a ref becomes the first plan step of that
  section (seen live).
- **General knowledge, marked (2026-11-28).** For a general question the sources do not answer ("how long can an
  Italian stay without a visa?") the model may answer from general knowledge, starting that part with "General
  information (not from the official sources I have, please verify):", then link it to the user's case (the rule
  and source that apply, the fact still needed). The user's own statuses and dates, fees, addresses, phone numbers
  and documents still come only from STATE or SOURCES, and no personal date is computed by the model (Gate 1's
  `UNSUPPORTED_DATE` still refuses it). The self-review does not flag marked general sentences; the app shows
  "part of this answer is general information" under such a reply (`ChatReply.general_information`).
- **The user's values in STATE (2026-11-28).** STATE now holds `known_facts` (the Twin's confirmed and computed
  values, in the pack's field order), `computed_by_code` (which ones code derived, e.g. the end of the legal stay)
  and `computed_if_checked_values_are_right` (provisional values). Before, the model saw which rules pass and which
  questions are open, never the user's own data, and it asked for a deadline the documents already gave. The
  prompt tells it to answer with these values and, when one is missing, to ask for the fact that unlocks it. Gate 1
  accepts provisional dates in a chat reply, and it now also reads dates written in words ("9 December 2026").
- **Reflection** (at most `CHAT_MAX_REPAIRS` = 2 rewrites):
  1. a reply Gate 1 refuses goes back to the model with the structured errors (and past lessons);
  2. a reply Gate 1 accepts is re-read once by the model against STATE and SOURCES (**self-review**,
     `REVIEW_SYSTEM`): it quotes the sentences that state something STATE does not support, change a status, invent a
     fee or date, contradict the plan or miss the question. Code keeps only quotes of 12–300 characters that really
     are in the reply, then the model rewrites. `SELF_REVIEW=auto`: on with a cloud model, off with Ollama (measured:
     `qwen2.5:3b` also criticised correct sentences, and the extra call costs about 40 s on 4 GB).
  Gate 1 keeps the last word: a reply it still refuses after the last rewrite is replaced by the plan; doubts of the
  self-review left after the last rewrite are recorded with the reply. Every round is stored (`reflections`) and
  shown under the reply and in *Technical*.
- **Labels added by code, not by the model**: "some rules are unverified" when the reply uses unverified rules;
  "general information … nothing was checked against your documents" when there is no procedure and the reply
  cites web pages.
- **Progress**: each step is shown while it runs ("Rechecking the requirements", "Checking the answer (Gate 1)").
- **Model**: `agent_backend("chat", provider, model, effort)`: the provider chosen in the sidebar (or on the
  terminal with `--provider/--model/--effort`; else `LLM_PROVIDER`), locally `CHAT_MODEL` (default
  `qwen2.5:3b`), separate from the agent team's model. Tools (documents, search) always use the local backend. Measured on the 4 GB GPU:
  one reply took 16 s with `qwen2.5:3b` (all on the GPU) and 42 s with `qwen3:4b` (45% on the CPU); a smaller
  context (4096) only brought `qwen3:4b` to 37 s. On 8 typical messages (`docs/eval_chat.md`) `qwen2.5:3b` passed
  Gate 1 on 6 in about 50 s per turn, `qwen3:4b` on 4 in about 210 s.

The full **Orchestrator-Workers** run is still one click away ("Run a full check" beside the chat): the orchestrator
delegates each section to a worker and posts its checked answer in the conversation.

## Inputs and outputs
`run_chat(message, store, packs, user_id, today, backend, embedder=..., progress=...) -> ChatReply` with
`text`, `status` (answered / fallback / needs_human_review), `sources` (id, title, url), `facts` recorded this
turn (to confirm), `proposals`, `steps`, `llm_calls`, `gate_issues`, `reflections`, `model`. Both messages are stored in the Twin and the
turn is logged in the run log (memory across sessions).

## How to test it
```
python -m pytest -q tests/test_chat.py tests/test_reflection.py
python -m eval.chat_eval --models qwen2.5:3b qwen3:4b --out docs/eval_chat.md   # live, needs Ollama
```

## Known limits
- **English replies.** Gate 1's text checks (completion claims, "unverified") are written for English, so the
  assistant answers in English.
- **One model on one small GPU.** A turn takes 15–60 s; a turn that records a fact needs 2–3 calls.
- **Facts from the chat never count until confirmed** (by design): the user presses *Confirm* under the reply.
