# Personal Bureaucracy Agent

An AI agent that helps people complete Turkish bureaucratic procedures (CS58012 Agentic AI Systems, Sabancı
University). You state a goal in plain language, for example *"I want to apply for İkamet"*. The agent then:
- identifies the procedure,
- tells you what to upload,
- reads your documents and works out where you are, what is missing and what looks wrong,
- prepares artifacts (calendar file, e-mail draft, filled PDF, checklist), with an optional try of official steps
  in a sandbox,
- guides you through the official steps one at a time: what to prepare, what to confirm with one click, the deadline,
  and "I did it" when a step is done. Nothing is a gate: a requirement not met is explained, never a block.

Nothing leaves the Digital Twin before you approve it, and the agent never acts on a real service.

**Principle: the LLM proposes, the code verifies.** Rules, dates and state are checked by deterministic
Python. Unknown facts stay unknown.

## Architecture
```
user ─► Gate 0 ─► orchestrator (ReAct: decide → act → observe) ─┬─► workers (one ReAct loop per section)
        (input)        │ tools validated with Pydantic           │
                       ▼                                          ▼
                 Digital Twin (SQLite) ◄── rule engine (pass / fail / unknown) ── Procedure Packs
                       │
                       └─► final answer ─► Gate 1 ─► (refused: reflection, at most 3) ─► user
```
- **Gate 0** (`src/agent/gate0.py`) checks what the user sends before any model call: a message must not be empty
  or too long; a file must be a supported type, not empty, not too large, really what its extension says, and a
  PDF of a reasonable length. The model's tool calls have the same kind of gate: Pydantic validation in
  `src/tools/registry.py`, and an invalid call never runs.
- **Orchestrator-Workers with ReAct** (`src/agent/`). The orchestrator (LangGraph cycle
  `decide → act → decide`) decomposes the goal into the procedure's sections, delegates each one with
  `delegate_section` to a worker (a small bounded ReAct loop with read-only tools), and synthesizes one answer.
- **Gate 1** (`src/agent/gate1.py`) checks the answer deterministically:
  - every claim equals the latest `evaluate_rules`, and failing rules are addressed;
  - nothing is said to be submitted, paid or approved;
  - every date comes from facts or rules;
  - every action cites a rule, finding or proposal;
  - unverified rules are labelled.

  Failures go back to the model at most 3 times, then the answer is flagged for human review. Two invalid
  decisions in a row switch to a deterministic workflow, so the app never dies.
- **Digital Twin as an environment** (`src/twin/`). SQLite stores facts with provenance and validity dates,
  events, proposals, simulations and episodes:
  - **real → twin:** documents, statements, confirmations, reported outcomes, rule updates;
  - **twin → real:** approved artifacts only (`src/sandbox/approval.py`); for a stage-bound artifact the mock world
    (`src/sandbox/mock_world.py`) is consulted and its finding is reported with the approval (it advises, it does
    not block).
- **Procedure Packs** (`procedures/<id>/`). A procedure is data: `procedure.json`, `rules.json` (JSON condition
  trees, three-valued logic), `sources.json`, `sources_text/` and `eval/scenarios.json`. Adding a procedure
  changes no engine code.
- **Tools** (`src/tools/`), with Pydantic-validated arguments:
  - read: `read_twin`, `search_procedures`, `evaluate_rules`, `extract_document`, `record_fact`, `search_sources`;
  - ask: `ask_user`;
  - sandbox: `simulate_submission`;
  - artifact (proposal only): `draft_email`, `create_ics`, `fill_pdf`, `build_checklist`.
- **The assistant in the chat** (`src/agent/chat.py`, `src/agent/briefing.py`): the same ReAct graph without
  workers, started from the plan that code computes from the Twin (where you are, what to do next, step by step).
  It answers questions, records what the user says (unconfirmed until confirmed), prepares proposals, and every
  reply passes Gate 1; without the model, the reply is the plan written by code.
- **Documents** (`src/document_processing/`, `src/tools/extract_document.py`): one upload may hold several
  documents (split where a title or a machine-readable zone opens one); every page is read; MRZ values are checked
  by their digits; photos and scans go through OCR, and pictures nothing else can name (a border stamp) through a
  small vision model whose values code compares with the OCR text. What code cannot check waits for the user.
- **Knowledge base and RAG** (`src/rag/`): the official pages and documents of each pack are downloaded as
  citable text (`python -m src.rag fetch`), searched by the agent (`search_sources`), checked for changes
  (`check`, which names the rules to review) and used to propose rule drafts with verified quotes
  (`draft-rules`). It cites; it never decides a rule. **Web scraping** (`python -m src.rag crawl`) collects
  official pages for procedures without a pack (robots.txt obeyed); the chat answers from them with citations and
  says that nothing was checked. **Memory**: the Twin keeps every run with its rule
  verdicts, and `src/memory/episodes.py` keeps lessons from repairs that Gate 1 accepted.

The whole project (problem, architecture, user experience, results, limits) is explained in one document:
`docs/project_overview.md`; every evaluation metric is defined in `docs/metrics.md`. Each module has a one-page explanation in `docs/modules/`. The migration from the
milestone-1 prototype is recorded in `docs/migration_plan.md`.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
ollama pull qwen3:4b              # agent team and documents (4 GB GPU); qwen3:8b or gemma4:e4b on bigger machines
ollama pull qwen2.5:3b            # the chat assistant: 16 s per reply here against 42 s for qwen3:4b (docs/eval_chat.md)
ollama pull qwen3-vl:2b-instruct  # vision model for photos and scans (docs/eval_documents.md)
ollama pull bge-m3                # embeddings, chosen by measurement (docs/eval_rag.md)
```
All settings live in `config.py`. Models can also be chosen with `OLLAMA_MODEL`, `OLLAMA_CHAT_MODEL` and
`OLLAMA_VISION_MODEL`; `VISION_ENABLED=0` switches the vision model off.

### Optional: OpenAI (or Claude) instead of the local model
Set the key in the terminal, start the app, and choose **OpenAI** under *AI model* in the sidebar (you can switch
back to *Local (Ollama)* at any time). Without the key the app says so and keeps the local model. The key stays in
your environment and is never stored in the project.
```powershell
$env:OPENAI_API_KEY = "<your key>"           # GPT (OPENAI_MODEL, default gpt-6.1-terra)
$env:OPENAI_REASONING_EFFORT = "low"         # optional: faster replies
$env:CLOUD_MAX_REQUESTS = "200"              # optional: safety cap on cloud requests while the app runs
$env:LLM_PROVIDER = "openai"                 # optional: start with OpenAI already chosen
$env:ANTHROPIC_API_KEY = "<your key>"        # optional: Claude appears as a third choice (ANTHROPIC_MODEL)
streamlit run app.py
```
Provider, model and effort can also be given in the terminal, after `--` (they win over the variables above):
```powershell
streamlit run app.py -- --provider openai --model gpt-6.1-terra --effort low
streamlit run app.py -- --provider anthropic --model claude-sonnet-5-5 --effort medium
streamlit run app.py -- --provider ollama --model qwen3:8b       # Ollama: one model for chat and team, no effort
```
`--effort` takes `none, minimal, low, medium, high, xhigh` for OpenAI and `low, medium, high` for Claude (each model
decides which it supports); the sidebar shows the model and effort in use. The evaluation scripts take the same
three options.
A cloud model receives the state computed by code (rule results, values already read, the plan), never the pages
of your documents, unless you switch on *The cloud model also reads my documents* in the sidebar
(`DOCUMENT_PROVIDER=cloud` makes that the starting choice). With a cloud model the self-review (reflection) is on
(`SELF_REVIEW=auto`) and the assistant may prepare e-mails, reminders and forms on its own initiative (always
proposals you approve). Details → How it works shows the model requests, tokens and the estimated cost.
When the cloud model reads the documents, the page images and their text are sent to the provider:
the model transcribes scans and photos, reads whole documents and is the vision model; code still checks every
value (quote on the page, MRZ check digits, your confirmation for what it cannot check). Measure it with
`python -m eval.document_eval --label "gpt-6.1-terra"` in the same terminal.

## Use
```powershell
streamlit run app.py                     # the app
python -m pytest -q                      # tests (the LLM is always mocked; real Ollama calls fail the test)
python -m eval.run_eval                  # offline evaluation -> docs/eval_results.md
python -m eval.run_eval --live           # with the local model
python -m eval.run_eval --live --provider openai --model gpt-6.1-terra --effort low --k 1   # same scenarios, GPT
python -m eval.chat_eval --provider openai --effort low  # the chat assistant on GPT (citations, reflection, cost)
python -m eval.document_eval --provider openai --label gpt-6.1-terra   # documents read by GPT (tokens, cost)
python -m eval.routing_eval              # which pack each of 38 goals selects (offline)
python -m eval.rag_compare               # BM25 vs embedding vs hybrid: hit@k, MRR, precision/recall/nDCG@5
python -m eval.speed                     # time of each part of the agent
python -m src.integrations.mcp.server    # read-only MCP server (stdio) over the packs, for other MCP clients
python -m src.pack validate ikamet_first # check a Procedure Pack
python -m src.rag check tc_kimlik_first  # did an official page change? which rules to review?
python -m src.rag fetch tc_kimlik_first  # save the current official texts
python -m src.rag draft-rules tc_kimlik_first   # rule drafts with checked quotes -> rule_drafts.json
python -m eval.rag_eval --models qwen3-embedding:0.6b bge-m3   # compare embedding models
python -m src.rag crawl                  # web scraping for procedures without a pack (knowledge/seeds.json)
python -m src.rag search-web "How do I get a tax number?"
python -m eval.document_eval             # how well uploads are read (live) -> docs/eval_documents.md with --out
python -m eval.chat_eval                 # the chat assistant on 8 typical messages (live) -> docs/eval_chat.md
```

### The app
The look comes from Marco's interface (`feature/marco-integration-review`), reproduced on our engine: the current step in a dark teal hero, the stages as a numbered rail in the sidebar, *Your next step* beside the assistant.
Since 2026-11-30 the hero is the current official step (deadline, how it is done, **I did it**, *Not done yet*), and
the Now box shows to-dos, one-click confirmations of what code deduced, and office checks (docs/modules/journey.md).
- **Sidebar.** Your profile name (the same name continues where you left off), the procedure, the **AI model**
  (Local / OpenAI) with what leaves the computer, today's date, and *Reset* (clear the conversation, or delete the
  profile).
- **Who chose the procedure.** "Chosen by the agent: <reason>" under the title, with *Not this one*; the manual
  choice is in Settings.
- **Journey.** The official steps (online application → fingerprints → scans to IRO → submission) with "you are
  here", and one progress bar.
- **Assistant.** The chat (a fixed-size window that scrolls; under each reply *How I got this answer*: a graph of
  Gate 0 → tool calls → reflection → Gate 1, with model, time, tokens and cost) and beside it the **Now** box: the
  next step **chosen by the agent**, with its words and *Why now*, and what the step needs right there (Yes / No, a
  date, upload this document, approve this draft, check this value) and *Skip for now*. Approved e-mails open in **Gmail** and reminders in **Google Calendar**, already filled in: you press Send
  or Save. *The agent can prepare* lists the checklist, the form, calendar reminders and e-mails.
- **Documents.** Upload (the type is found automatically, several documents in one PDF are fine) and what was read.
- **Details.** For examiners: every requirement with its source, the sandbox, how the agent works (Gate 0, ReAct,
  Gate 1, reflection) with the model usage and cost, the last answer step by step, history, the Twin, the
  knowledge base.
- **Evaluation.** This profile's agent numbers, a button that runs the offline evaluation on the spot, and every
  measured report with the metric definitions (`docs/metrics.md`).

One agent run or document reading per profile runs at a time; other tabs wait and refresh by themselves.
To try it without personal documents, upload the files in `data/synthetic_samples/` (for example
`health_insurance.txt`) or the public specimens in `data/reference_samples/` (see `SOURCES.md` there). To keep a
demo apart from your own Twin, set `TWIN_DATABASE` to another file:
`$env:TWIN_DATABASE = "data/demo_twin.sqlite"; streamlit run app.py`.

## Procedures
- `ikamet_first`: first short-term residence permit for Sabancı incoming exchange students. It has 29 verified
  rules, converted from the milestone-1 `knowledge/` data (that folder was removed once the pack replaced it), and
  R030 (own property: title deed with a utility bill), **unverified** until IRO confirms it.
- `ikamet_extension`: short-term residence permit extension. Its rules are **unverified** until a person checks
  them against the official text.
- `tc_kimlik_first` and `tc_kimlik_renewal`: the Turkish identity card (T.C. Kimlik Kartı) for citizens, first
  card (birth, new citizenship, old nüfus cüzdanı) and renewal (expired, lost, damaged). Their rules quote the
  NVİ pages they come from and are **unverified** until a person checks them (review lists in their README).

## Data and privacy
Synthetic data only. `data/uploads/`, `data/outbox/` and the Twin database are git-ignored and never committed.
`sources_text/` holds the text of public official pages (downloaded with `python -m src.rag fetch`, a generic
client name and no personal data). `knowledge/corpus/` holds public pages collected by `python -m src.rag crawl`.
`data/reference_samples/` holds public specimen documents (licences in its `SOURCES.md`). The document evaluation
writes its synthetic files to a temporary folder.
