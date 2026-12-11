"""Streamlit app for the Personal Bureaucracy Agent: streamlit run app.py

Designed to be simple: one thing at a time.
- On top, the journey: the official steps of the procedure, with "you are here", and one progress bar.
- Assistant (the main view): the chat with the assistant (src/agent/chat.py) in a fixed-size window that scrolls,
  and beside it the "Now" box: the ONE next step of the plan computed by code (src/agent/briefing.py), with the
  control it needs right there (Yes / No, a date, a choice, upload this document, approve this draft, check this
  value) and "Skip for now". Below: what comes next, what is ready (open it in Gmail or Google Calendar), and what
  the agent can prepare.
- Documents: upload, and each document of the procedure with what was read from it (values to check are confirmed
  there).
- Details: for examiners and developers: every requirement with its source, the sandbox, how the agent works
  (ReAct, Gate 1, reflection), the last answer step by step, history, the Twin's facts and the knowledge base.

The Twin (SQLite at config.DATABASE_PATH) is the only source of truth. Verdicts come from src.rules, never from the
model. Nothing is sent, booked, paid or submitted: an approved e-mail opens in the user's Gmail and an approved
reminder in their Google Calendar, already filled in, and the user presses Send or Save (src/tools/open_links.py).
The sidebar chooses the model: Local (Ollama) or OpenAI (Claude too when its key is set). A cloud model sees the
state, never the pages, unless the sidebar switch lets it read the documents.
"""
import argparse
import re
import sys
import threading
import time
from collections.abc import Callable
from datetime import date
from hashlib import sha256
from pathlib import Path

import streamlit as st

from config import (AGENT_PLANNING, CHAT_MAX_REPAIRS, CHAT_MAX_STEPS, CLOUD_MAX_REQUESTS, CLOUD_PRICES_AS_OF, DATABASE_PATH,
                    DOCUMENT_PROVIDER, EMBED_MODEL, LLM_PROVIDER, MAX_REPAIRS, MAX_STEPS, OUTBOX_DIR, PROJECT_ROOT,
                    PROVIDER_LABELS, UPLOAD_DIR, UPLOAD_TYPES as ALLOWED_UPLOADS, WORKER_STEPS)
from src.agent import gate0, orchestrator
from src.agent.gate1 import build_gate_context
from src.agent.planner import PlanResult, agent_plan, plan_key
from src.agent.actions import Suggestion, suggestions
from src.agent.briefing import (OPEN_PROPOSALS, ORIGIN_WORDS, Briefing, Step, academic_coverage_guidance, askable_fields, build_briefing,
                                checklist_rows, count_status, document_status, documents_for, field_question,
                                in_section, missing_fields, plain_words, readable, user_results, user_sections)
from src.agent.chat import current_briefing, review_enabled, run_chat
from src.llm import (USAGE, add_model_arguments, agent_backend, agent_model_label, chosen, document_backend,
                     document_model_label, documents_in_cloud, is_cloud, local_backend, missing_key,
                     model_argument_problem, usage_summary)
from src.models import DocumentSpec, Pack, RuleResult, Source
from src.pack import load_all_packs
from src.rag.crawl import load_corpus
from src.rag.index import pack_chunks, search
from src.rules import evaluate_rules
from src.sandbox.approval import approve_action, deny_action
from src.sandbox.mock_world import SimulationOutcome, run_simulation
from src.tools.common import ToolContext
from src.tools.open_links import open_links
from src.tools.registry import build_registry, run_tool
from src.twin import service
from src.twin.facts import FactView, source_values
from src.twin.models import ChatMessage, Event, Fact, ProposedAction, TwinDocument
from src.twin.store import TwinStore

__all__ = ["askable_fields", "checklist_rows", "document_status", "documents_for", "field_question", "missing_fields"]

AUTO_TYPE = "detect automatically"
NO_PROCEDURE = "(let the agent decide)"
NOT_ANSWERED = "not answered"
UPLOAD_TYPES = list(ALLOWED_UPLOADS)
STATUS_ICONS = {"pass": "✅", "fail": "❌", "unknown": "❔"}
TOOL_ICONS = {"create_ics": ":material/event:", "draft_email": ":material/mail:", "fill_pdf": ":material/picture_as_pdf:",
              "build_checklist": ":material/checklist:"}
VIEWS = {"assistant": ":material/space_dashboard: Overview", "documents": ":material/description: Documents",
         "details": ":material/fact_check: Checks & details", "evaluation": ":material/monitoring: Evaluation"}
# The look of Marco's interface (feature/marco-integration-review, src/ui/layout.py): a dark teal hero for the current
# step, the preparation stages as a numbered rail in the sidebar, light teal for what is selected.
THEME_CSS = """<style>
.stMainBlockContainer { max-width: 80rem; }
[data-testid="stAppDeployButton"] { display: none; }
.st-key-case_hero, .st-key-welcome_hero {
    background: linear-gradient(118deg, #142d44, #17606a); border-radius: 1.125rem;
    padding: clamp(1rem, 3vw, 2rem);
}
.st-key-case_hero :is(h1,h2,h3,p,li,span,strong), .st-key-welcome_hero :is(h1,h2,h3,p,li,span,strong) { color: #f4fbfc; }
.st-key-case_hero [data-testid="stCaptionContainer"] p, .st-key-welcome_hero [data-testid="stCaptionContainer"] p {
    color: #d2eaf0; text-transform: uppercase; letter-spacing: 0.04em; font-size: 0.78rem;
}
.st-key-case_hero h1, .st-key-welcome_hero h1 { font-size: clamp(1.6rem, 3.6vw, 2.6rem); letter-spacing: -0.03em; line-height: 1.12; }
.st-key-case_strip { background: #153b50; border-radius: 0.75rem; padding: 0.85rem 1.2rem; }
.st-key-case_strip p, .st-key-case_strip strong { color: #f4fbfc; }
.st-key-next_task { border-left: 3px solid #328980; padding-left: 0.4rem; }
[data-testid="stBaseButton-segmented_controlActive"] { background: #d7f2ee; color: #123e42; border-color: #90cbc5; }
.pba-journey { list-style: none; padding: 0; margin: 0.35rem 0 1rem; }
.pba-journey li { align-items: center; display: flex; gap: 0.65rem; padding: 0.5rem; margin: 0 0 0.2rem;
    font-size: 0.88rem; border-radius: 0.55rem; }
.pba-journey li[aria-current="step"] { background: #d7f2ee; color: #123e42; font-weight: 650; }
.pba-journey span { flex: 0 0 1.5rem; width: 1.5rem; height: 1.5rem; display: inline-grid; place-items: center;
    border: 1px solid #83a4ac; border-radius: 50%; font-size: 0.77rem; }
.pba-journey .pba-done span { background: #236a60; border-color: #236a60; color: white; }
.pba-values { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(11rem, 100%), 1fr));
    gap: 0.4rem 1rem; margin: 0.2rem 0 0.4rem; padding: 0; }
.pba-values > div { min-width: 0; }
.pba-values dt { font-size: 0.8rem; opacity: 0.8; }
.pba-values dd { margin: 0.1rem 0 0; font-weight: 620; overflow-wrap: anywhere; }
</style>"""
CHECKLIST_ICONS = {"complete": ":green[:material/check_circle:]", "needs confirmation": ":orange[:material/rate_review:]",
                   "missing": ":gray[:material/radio_button_unchecked:]", "ambiguous": ":orange[:material/help:]"}
CHECKLIST_LABELS = {"complete": "Ready", "needs confirmation": "Check the values", "missing": "Not uploaded yet",
                    "ambiguous": "Unclear"}
KIND_WORDS = {"decide": "Your approval", "fix": "A problem to fix", "confirm": "Check what I read",
              "upload": "A document", "answer": "A question", "improve": "A recommendation", "try": "Next official step"}
RUN_LABELS = {"answered": "Answer ready", "needs_user_input": "The agent asked you a question",
              "needs_human_review": "Answer needs your review", "fallback": "Answer built from the rules alone",
              "invalid_input": "Message not sent (Gate 0)"}
REPLY_NOTES = {"answered": "✓ Checked by code",
               "fallback": "Written by code from your plan (the model's answer did not pass the checks)",
               "needs_human_review": "Read with care: not every automatic check passed",
               "needs_user_input": "The agent needs an answer from you",
               "invalid_input": "Gate 0: not sent to the model"}
FOUND_BY = {"title": "recognised by its title", "mrz": "recognised by its machine-readable zone",
            "keywords": "recognised by its content", "model": "recognised by the language model",
            "vision": "recognised from the image by the vision model", "user": "read as the type you chose"}
SUGGESTIONS = ["What should I do now?", "Explain my situation in simple words",
               "Write an e-mail to IRO about my next step"]
FIRST_SUGGESTIONS = ["I want to apply for my first İkamet", "I lost my TC kimlik", "How do I get a tax number?"]
WELCOME = ("Hi! Tell me what you need — for example *I want to apply for İkamet*, *I lost my TC kimlik* or "
           "*How do I get a tax number?* — and I will guide you one step at a time.")
FULL_CHECK_GOAL = "Check my whole file section by section and tell me what to do next."
EARLIEST_DATE = date(1900, 1, 1)
LATEST_DATE = date(2100, 12, 31)
BUSY_MESSAGE = "Still processing your last action. This page updates when it finishes."
CHAT_SHOWN = 60          # messages in the scrolling window; older ones in an expander
CHAT_HEIGHT = 600        # pixels: the chat window keeps this size and scrolls
WELCOME_CHAT_HEIGHT = 340   # the first page: the welcome hero and the chat fit on one screen
COMING_UP = 3            # steps shown under "Now"
READY_SHOWN = 4
MAX_CHOICE_BUTTONS = 5
HOW_IT_WORKS = """
**0. Gate 0 checks what you send** (`src/agent/gate0.py`), before any model call: a message must not be empty or
too long; a file must be a supported type, not empty, not too large, really what its extension says, and a PDF of
a reasonable length. The model's own tool calls pass the same kind of gate: every call is validated with Pydantic
in `src/tools/registry.py` and an invalid call never runs.

**1. The state is computed by code.** Your documents are read by {reader} (the text, scans and photos); code checks
every value against the page and keeps it as a *fact* of your Digital Twin. The rule engine
(`src/rules.py`) evaluates every requirement with three-valued logic: pass, fail, or unknown (information missing).
No model decides whether a rule is met, and no model computes a date.

**2. The agent plans the next steps** (`src/agent/planner.py`). Code lists what can be done from your case
(`src/agent/briefing.py`: approve, fix, check, upload, answer, try the next official step); the agent chooses the
order, says why and how to start, and code checks that every step exists and that its words pass Gate 1. The *Now*
box shows one step at a time with the agent's reason. Without a usable model the order is the code's, and it says so.

**3. The assistant is a ReAct agent** (`src/agent/chat.py`, on the LangGraph graph of `src/agent/orchestrator.py`):
*decide* (the model picks one tool and its arguments, validated with Pydantic) → *act* (code runs the tool) →
*observe* (the result goes back to the model) → … → `final_answer`. At most {chat_steps} steps per chat turn.

**4. Gate 1 verifies every answer** (`src/agent/gate1.py`): statuses copied from the rule engine, no invented dates
or rule ids, no "submitted / approved / paid" claims, refs that exist, unverified rules labelled.

**5. Reflection.** A refused answer goes back to the model with the structured errors and is rewritten. Then the
model re-reads its own answer against the state (*self-review*: {review}); code keeps only criticisms that quote
words really in the answer. At most {chat_repairs} rewrites, then the plan written by code is shown. Document reading
has its own reflection: a value whose quote is not on the page is read a second time.

**6. Orchestrator-Workers** ("Full check by the agent team"): the orchestrator gives each section to a worker (a small
ReAct loop, at most {worker_steps} steps), reads their findings and writes one answer (at most {max_steps} steps,
{max_repairs} Gate 1 repairs).

**7. Tools that act on the real world only propose.** `build_checklist`, `fill_pdf`, `create_ics`, `draft_email`
create a *proposal*. After you approve it, an e-mail opens in your Gmail and a reminder in your Google Calendar,
already filled in: you press Send or Save. Nothing is sent, booked, paid or submitted by the agent.

**8. Official sources (RAG).** The rules cite official pages; their text is searched by meaning (`{embed}`, local), so
the assistant can quote the source of an answer and answer questions outside the rules. It never decides a rule.

**9. The same knowledge for other agents (MCP).** `python -m src.integrations.mcp.server` is a read-only Model Context
Protocol server: any MCP client can find the procedure for a goal and search the official sources of a pack.
"""


# ---------------------------------------------------------- pure helpers --
def save_upload(name: str, content: bytes, user_id: str, directory: Path = UPLOAD_DIR) -> Path:
    """Store an upload under a content/user-derived name inside the project, never a browser path."""
    refused = gate0.check_upload(name, content)          # Gate 0: type, size, real content, pages
    if refused:
        raise ValueError(refused[0].message)
    extension = Path(name).suffix.lower()
    directory = Path(directory).resolve()
    if not directory.is_relative_to(PROJECT_ROOT):
        raise ValueError("Uploads must stay inside the project.")
    directory.mkdir(parents=True, exist_ok=True)
    digest = sha256(user_id.encode() + b"\0" + content).hexdigest()
    path = directory / f"{digest}{extension}"
    path.write_bytes(content)
    return path


def doc_id_for(path: Path) -> str:
    """Stable document id for a stored upload (same file, same id)."""
    return "doc_" + sha256(str(path).encode()).hexdigest()[:12]


def friendly_error(message: str) -> str:
    """Plain-language explanation of extraction / model problems."""
    text = message.lower()
    if "ocr" in text:
        return "The scanned pages could not be read. Try a clearer scan or a text-based PDF."
    if "timed out" in text or "timeout" in text:
        return "The local model timed out. Retry when Ollama is ready, or type the values yourself."
    if "no extractable text" in text or "contains no text" in text:
        return "No readable text was found. Try a clearer scan, a text-based PDF or a TXT file."
    if "password" in text:
        return "Password-protected PDFs are not supported."
    if any(word in text for word in ("api key", "authentication", "credentials", "401")):
        return "The cloud model refused the API key. Check OPENAI_API_KEY / ANTHROPIC_API_KEY, or choose Local (Ollama)."
    if "ollama" in text:
        return "The local model is not running. Start Ollama, or type the values yourself."
    if any(word in text for word in ("claude", "openai", "connect", "unavailable")):
        return "The cloud model is not reachable. Check the internet connection, or choose Local (Ollama)."
    return "Processing could not finish. Check the document and retry."


def friendly_issue(issue: str) -> str:
    """Extraction warnings in plain words: 'insurance_end: value absent ...; discarded' -> a short sentence."""
    field, separator, reason = issue.partition(": ")
    if not separator or " " in field:
        return issue
    if any(word in reason for word in ("discarded", "absent", "not present", "not found", "does not exist")):
        return f"Could not read the {readable(field)} reliably; the assistant will ask you for it."
    if "manual review" in reason or "conflicting" in reason:
        return f"The {readable(field)} is unclear in the document; please check it."
    return f"{readable(field)}: {reason}"


def follow_up_goal(goal: str, question: str, answer: str) -> str:
    """The orchestrator keeps no chat history, so a reply to its question is sent with the original goal."""
    return f"{goal}\nYou asked: {question}\nMy answer: {answer}"


def pack_label(pack: Pack) -> str:
    """Procedure title as shown to the user, with a warning for unverified procedures."""
    if pack.procedure.status == "unverified":
        return f"{pack.procedure.title} (rules not verified yet)"
    return pack.procedure.title


def section_icon(results: list[RuleResult]) -> str:
    """✅ everything met, ❌ at least one problem, ⏳ still waiting for information."""
    counts = count_status(results)
    if counts["pass"] == len(results):
        return "✅"
    if counts["fail"]:
        return "❌"
    return "⏳"


def rule_label(result: RuleResult) -> str:
    """The requirement in plain words; unverified rules always say so (CLAUDE.md hard rule)."""
    if result.rule_status == "unverified":
        return f"{result.description} (unverified rule)"
    return result.description


def rule_line(result: RuleResult) -> str:
    """One requirement as a line of text: icon, requirement, and what is still needed to decide it."""
    line = f"{STATUS_ICONS[result.status]} {rule_label(result)}"
    if result.needed_fields:
        line += f" *(waiting for: {', '.join(readable(field) for field in result.needed_fields)})*"
    return line


def fact_origin(view: FactView, field: str) -> str:
    """Where a known value came from, in plain words."""
    if field in view.derived:
        return "computed"
    newest = max(view.sources[field], key=lambda fact: fact.fact_id or 0)
    return ORIGIN_WORDS.get(newest.provenance, newest.provenance)


def fact_rows(view: FactView) -> list[dict]:
    """Everything the Twin knows: value and where it came from."""
    return [{"fact": readable(field), "value": str(view.values[field]), "from": fact_origin(view, field)}
            for field in sorted(view.values)]


def shown_value(pack: Pack, field: str, value) -> str:
    """A value as the user knows it: the label of a choice ("Rental agreement in my name") instead of its code."""
    spec = pack.field(field)
    labels = {stored: label for label, stored in spec.choices.items()} if spec is not None else {}
    return labels.get(value, str(value))


def open_item_count(briefing: Briefing) -> int:
    """What is still open for the user: the steps of the plan (approve, fix, confirm, upload, answer...)."""
    return len(briefing.steps)


def step_key(step: Step) -> str:
    base = f"{step.kind}:{step.ref}"
    return f"{base}:{step.source_document}" if step.source_document else base


def remaining_steps(steps: list[Step], skipped: list[str]) -> list[Step]:
    """The plan without the steps the user skipped for now (skipped ones come back at the end)."""
    kept = [step for step in steps if step_key(step) not in skipped]
    return kept + [step for step in steps if step_key(step) in skipped]


def journey(pack: Pack, results: list[RuleResult], values=None) -> list[tuple[str, str]]:
    """The official steps in order with done / now / later (a step is done when its rules pass and so did the one
    before it)."""
    status = {result.rule_id: result.status for result in results}
    states, current_seen = [], False
    for stage in pack.procedure.stages:
        passed = all(status.get(rule_id) == "pass" for rule_id in stage.requires)
        if stage.required_fields:
            continue
        if values is not None and stage.completion_fact:
            passed = values.get(stage.completion_fact) is True and (passed or stage.completion_fact=="submitted_to_iro")
        if passed and not current_seen:
            states.append((stage.title, "done"))
        elif not current_seen:
            states.append((stage.title, "now"))
            current_seen = True
        else:
            states.append((stage.title, "later"))
    return states


def sandbox_lines(pack: Pack, outcome: SimulationOutcome) -> list[str]:
    """Why the mock portal refused a step, in plain words."""
    lines = [f"Problem: {rule_label_by_id(pack, rule_id)}" for rule_id in outcome.failing]
    for rule_id, fields in outcome.unknown.items():
        lines.append(f"Missing for '{rule_label_by_id(pack, rule_id)}': {', '.join(readable(f) for f in fields)}")
    return lines


def rule_label_by_id(pack: Pack, rule_id: str) -> str:
    rule = pack.rule(rule_id)
    return rule.description if rule is not None else rule_id


def document_title(pack: Pack, document: TwinDocument) -> str:
    spec = pack.document(document.doc_type) if document.doc_type else None
    return spec.description if spec is not None else (document.doc_type or "Document of unknown type")


def stage_title(pack: Pack | None, stage_id: str) -> str:
    stage = pack.stage(stage_id) if pack is not None else None
    return stage.title if stage is not None else stage_id


def run_label(status: str | None) -> str:
    """The agent's last status in plain words."""
    return RUN_LABELS.get(status or "", "Not started")


def step_rows(result: dict) -> list[dict]:
    """The agent's steps: what it thought, which tool it called, whether the call worked.

    Small models often leave the thought empty; the column is shown only when there is something in it.
    """
    steps = result.get("steps", [])
    show_thoughts = any(step["thought"] for step in steps)
    rows = []
    for step in steps:
        row = {"step": step["step"]}
        if show_thoughts:
            row["thought"] = step["thought"]
        row["tool"] = step["action"]
        row["ok"] = "✅" if step["ok"] else f"❌ {step.get('error') or ''}"
        rows.append(row)
    return rows


def reflection_summary(rounds: list[dict]) -> str:
    """'Gate 1 found 1 problem → rewritten; self-review: nothing to correct' (one line under a reply)."""
    parts = []
    for item in rounds:
        found = len(item.get("issues", []))
        if not found:
            parts.append(f"{item['by']}: nothing to correct")
        elif "not corrected" in item["by"]:
            parts.append(f"{item['by']}: {found} doubt{'' if found == 1 else 's'}")
        else:
            parts.append(f"{item['by']} found {found} problem{'' if found == 1 else 's'} → rewritten")
    return "; ".join(parts)


def pages_text(pages: list[int]) -> str:
    """[1, 2, 3] -> 'pages 1-3'; [2] -> 'page 2'."""
    if not pages:
        return ""
    if len(pages) == 1:
        return f"page {pages[0]}"
    if pages == list(range(pages[0], pages[-1] + 1)):
        return f"pages {pages[0]}–{pages[-1]}"
    return "pages " + ", ".join(str(page) for page in pages)


def reading_summary(pack: Pack, name: str, documents: list[TwinDocument]) -> str:
    """What one upload gave, in plain words (shown in the chat after a document is attached)."""
    if not documents:
        return f"I could not read **{name}**."
    if len(documents) == 1 and documents[0].status == "rejected":
        return f"I could not read **{name}**: {friendly_error(documents[0].processing_error or '')}"
    lines = [f"I read **{name}**" + (f" and found {len(documents)} documents in it:" if len(documents) > 1 else ":")]
    for document in documents:
        lines.append("- " + document_line(pack, document))
    lines.append("")
    lines.append("Your plan is updated.")
    return "\n".join(lines)


def document_line(pack: Pack, document: TwinDocument) -> str:
    """One document of an upload: type, pages, how it was recognised, values read and to confirm."""
    observation = document.observation or {}
    where = pages_text(observation.get("pages", []))
    if document.doc_type in (None, "unknown"):
        return f"❔ {where or 'This file'}: I could not tell which document this is. Choose its type in Documents."
    facts = observation.get("facts", [])
    waiting = sum(1 for fact in facts if fact.get("requires_confirmation"))
    how = FOUND_BY.get(observation.get("found_by", ""), "")
    details = ", ".join(part for part in (where, how) if part)
    line = f"📄 **{document_title(pack, document)}**" + (f" ({details})" if details else "")
    line += f": {len(facts)} value{'' if len(facts) == 1 else 's'} read" + (f", {waiting} to confirm" if waiting else "")
    return line + "."


def proposal_preview(proposal: ProposedAction) -> str:
    """What approving this proposal would write, in Markdown (so the user knows what they approve)."""
    payload = proposal.payload or {}
    if proposal.tool == "draft_email":
        return (f"**To:** {payload.get('to_name', '')} <{payload.get('to_email', '')}>  \n"
                f"**Subject:** {payload.get('subject', '')}\n\n{payload.get('body', '')}"
                + ("\n\nAttachments: " + ", ".join(f"{a['name']} ({a['size']:,} bytes)" for a in payload["attachments"])
                   if payload.get("attachments") else ""))
    if proposal.tool == "create_ics":
        return f"**Calendar event:** {proposal.title}  \n**Date:** {payload.get('date', '')} (all day)"
    if proposal.tool == "fill_pdf":
        values = "\n".join(f"- {name}: {value}" for name, value in (payload.get("values") or {}).items())
        missing = ", ".join(readable(name) for name in payload.get("missing") or []) or "none"
        return f"**Form fields filled:**\n{values or '- none yet'}\n\n**Left empty (not known yet):** {missing}"
    if proposal.tool == "build_checklist":
        return "\n".join((payload.get("markdown") or "").splitlines()[:40])
    return proposal.title


# ------------------------------------------------- one run per profile --
@st.cache_resource
def _run_locks() -> dict:
    """One lock per profile, shared by every browser tab and device using this server.

    There is one local model: overlapping runs for a profile queue on it and get slower and slower,
    so a profile runs one agent turn or document reading at a time (Neda's guard).
    """
    return {"guard": threading.Lock(), "profiles": {}}


def profile_lock(user_id: str) -> threading.Lock:
    locks = _run_locks()
    with locks["guard"]:
        return locks["profiles"].setdefault(user_id, threading.Lock())


def run_locked(user_id: str, message: str, work: Callable[[], None]) -> bool:
    """Run `work` with the profile's lock. False when another run holds it or the work failed."""
    lock = profile_lock(user_id)
    if not lock.acquire(blocking=False):
        st.info(BUSY_MESSAGE, icon=":material/hourglass_top:")
        return False
    try:
        with st.spinner(message):
            work()
    except Exception as error:   # UI boundary: what was saved before the failure stays saved
        show_error(error)
        return False
    finally:
        lock.release()
    return True


@st.fragment(run_every=2)
def wait_for_run(user_id: str) -> None:
    """Shown instead of the views while another tab or device is running this profile."""
    if profile_lock(user_id).locked():
        st.info(BUSY_MESSAGE, icon=":material/hourglass_top:")
    else:
        st.rerun()


# ------------------------------------------------------- page messages --
FLASH_STYLES = {"success": st.success, "warning": st.warning, "error": st.error, "info": st.info}


def flash(message: str, kind: str = "info") -> None:
    """Keep a message across the rerun that follows a button click."""
    st.session_state.setdefault("flash", []).append((kind, message))


def show_flash() -> None:
    for kind, message in st.session_state.pop("flash", []):
        FLASH_STYLES[kind](message)


def show_error(error: Exception | str) -> None:
    st.error(friendly_error(str(error)))
    with st.expander("Error details"):
        st.code(str(error))


def ask_in_chat(prompt: str) -> None:
    """Button callback: open the assistant and send it this message."""
    st.session_state["view"] = "assistant"
    st.session_state["pending_prompt"] = prompt


def skip_step(key: str) -> None:
    """Button callback: put a step at the end of the plan for now."""
    skipped = st.session_state.setdefault("skipped", [])
    if key not in skipped:
        skipped.append(key)


# --------------------------------------------------------------- sidebar --
def sidebar(store: TwinStore, packs: dict[str, Pack]) -> tuple[str, date]:
    """Who you are, your preparation (the procedure page fills `rail`), the AI model and the settings.

    Returns (user id, today).
    """
    st.sidebar.markdown("### :material/badge: Personal Bureaucracy Agent")
    st.sidebar.caption("Your assistant for Turkish paperwork, one step at a time.")
    user_id = st.sidebar.text_input("Your profile name", value="demo-user",
                                    help="Use the same name next time to continue where you left off.").strip()
    if gate0.check_profile(user_id):                       # Gate 0: an empty or endless name
        st.sidebar.caption("Profile names have 1 to 60 characters: using demo-user.")
        user_id = "demo-user"
    st.session_state["rail"] = st.sidebar.container()      # "Your preparation", filled by the procedure page
    model_choice()
    with st.sidebar.expander("Settings", icon=":material/settings:"):
        choose_procedure(store, packs, user_id)
        today = st.date_input("Today's date (change it to test deadlines)", value=date.today())
        if st.button("Refresh", icon=":material/refresh:"):
            st.rerun()
        reset_box(store, user_id)
    return user_id, today


def terminal_options() -> argparse.Namespace:
    """Options after "--": `streamlit run app.py -- --provider openai --model gpt-6.1-terra --effort low`.

    An invalid value is reported in the sidebar and ignored (the app still starts with config.py's settings).
    """
    parser = argparse.ArgumentParser(prog="streamlit run app.py --", allow_abbrev=False, add_help=False)
    add_model_arguments(parser)
    try:
        options, _ = parser.parse_known_args(sys.argv[1:])
    except SystemExit:
        return argparse.Namespace(provider=None, model=None, effort=None, invalid=True)
    options.invalid = bool(model_argument_problem(options.provider, options.effort))
    return options


def chosen_model() -> tuple[str | None, str | None]:
    """(model, effort) from the terminal, for the provider they were given with; (None, None) = config.py's."""
    options = terminal_options()
    if options.invalid or chosen(options.provider) != provider():
        return None, None
    return options.model, options.effort


def provider() -> str:
    """The provider chosen in the sidebar and usable now (a cloud provider without its key falls back to Ollama)."""
    return st.session_state.get("provider_in_use", "ollama")


def documents_cloud() -> bool:
    """The sidebar switch: the cloud model reads the documents (only with a cloud provider)."""
    return bool(st.session_state.get("docs_cloud", False))


def provider_options() -> list[str]:
    """Ollama and OpenAI always; Claude only when it is configured (its key, or LLM_PROVIDER=anthropic)."""
    options = ["ollama", "openai"]
    if "anthropic" in (LLM_PROVIDER, terminal_options().provider) or not missing_key("anthropic"):
        options.append("anthropic")
    return options


def model_choice() -> None:
    """Sidebar: which model runs the assistant and the agent team, and what leaves the computer."""
    options = provider_options()
    terminal = terminal_options()
    if terminal.invalid:
        st.sidebar.warning("The terminal options (--provider, --model, --effort) were not valid; "
                           "the settings of config.py are used.")
    wanted = terminal.provider or LLM_PROVIDER
    start = wanted if wanted in options else "ollama"
    chosen = st.sidebar.segmented_control("AI model", options, default=start, format_func=PROVIDER_LABELS.get,
                                          key="provider") or start
    problem = missing_key(chosen)
    if problem:
        st.sidebar.warning(f"{PROVIDER_LABELS[chosen]} is not ready. {problem} The local model answers meanwhile.")
        chosen = "ollama"
    st.session_state["provider_in_use"] = chosen
    if is_cloud(chosen):
        if "docs_cloud" not in st.session_state:
            st.session_state["docs_cloud"] = DOCUMENT_PROVIDER == "cloud"
        st.sidebar.toggle("The cloud model also reads my documents", key="docs_cloud",
                          help="Page images and text are sent to the provider; its OCR replaces the local one. "
                               "Code still checks every value against the page.")
    models_note()


def models_note() -> None:
    """Which models do what, and what leaves the computer."""
    st.sidebar.caption(f"Assistant: {agent_model_label('chat', provider(), *chosen_model())} · Agent team: "
                       f"{agent_model_label('team', provider(), *chosen_model())} · Documents: "
                       f"{document_model_label(provider(), documents_cloud(), *chosen_model())}.")
    if documents_in_cloud(provider(), documents_cloud()):
        st.sidebar.caption("Your documents are read in the cloud: their page images and text are sent to the provider.")
    elif is_cloud(provider()):
        st.sidebar.caption("The assistant runs in the cloud: it receives your state (requirements, values already "
                           "read), never the pages of your documents.")


def choose_procedure(store: TwinStore, packs: dict[str, Pack], user_id: str) -> None:
    """Manual override, folded into Settings: normally the agent chooses the procedure from the user's goal."""
    active = store.active_procedure(user_id)
    labels = {NO_PROCEDURE: NO_PROCEDURE}
    for procedure_id in sorted(packs):
        labels[procedure_id] = pack_label(packs[procedure_id])
    choices = list(labels)
    index = choices.index(active) if active in packs else 0
    chosen = st.selectbox("Procedure (manual choice)", choices, index=index, format_func=labels.get,
                          help="Normally the agent chooses it from what you write in the chat.")
    if chosen != NO_PROCEDURE and chosen != active:
        store.set_active_procedure(user_id, chosen)
        store.add_event(Event(user_id=user_id, procedure_id=chosen, kind="procedure_selected", direction="internal",
                              payload={"reason": "you chose it in Settings", "by": "user"}))


CHOSEN_BY = {"agent": ":material/smart_toy: **Chosen by the agent**", "code": ":material/rule: **Chosen by code**",
             "user": ":material/person: **Chosen by you**"}


def procedure_banner(store: TwinStore, user_id: str, pack: Pack) -> None:
    """Who chose this procedure and why, with a way out when it is the wrong one."""
    events = [e for e in store.list_events(user_id, kind="procedure_selected", limit=20) if e.procedure_id == pack.id]
    payload = events[0].payload if events else {}
    text, change = st.columns([5, 1])
    who = CHOSEN_BY.get(payload.get("by", ""), ":material/smart_toy: **Chosen by the agent**")
    reason = payload.get("reason") or "it matches your goal"
    text.caption(f"{who}: {reason}.")
    if change.button("Not this one", key="not_this_procedure", help="Go back and tell the agent what you need"):
        store.set_active_procedure(user_id, None)
        st.rerun()


def document_sources(pack: Pack, spec: DocumentSpec) -> list[Source]:
    """The official sources behind a document: those of the rules that use what the document gives."""
    fields = {extract.field for extract in spec.extracts}
    ids = {source_id for rule in pack.rules if fields & set(rule.condition.leaf_fields()) for source_id in rule.source_ids}
    return [source for source in pack.sources if source.source_id in ids]


def reset_box(store: TwinStore, user_id: str) -> None:
    """Forget the conversation, or delete this profile's Twin after the user types the profile name."""
    if st.button("Clear the conversation", disabled=profile_lock(user_id).locked()):
        store.clear_chat(user_id)
        st.rerun()
    typed = st.text_input("Type the profile name to delete it", key="reset")
    if st.button("Delete this profile", type="primary", disabled=typed != user_id or profile_lock(user_id).locked()):
        store.delete_user(user_id)
        st.session_state.pop("results", None)
        st.rerun()


# ------------------------------------------------------------- journey --
def preparation_rail(pack: Pack, results: list[RuleResult], values=None) -> None:
    """Sidebar: the official stages as a numbered rail (done, here, later) and the three shortcuts."""
    rail = st.session_state.get("rail") or st.sidebar
    rows = []
    for number, (title, state) in enumerate(journey(pack, results, values), start=1):
        attributes = ' aria-current="step"' if state == "now" else ' class="pba-done"' if state == "done" else ""
        mark = "✓" if state == "done" else str(number)
        rows.append(f'<li{attributes}><span aria-hidden="true">{mark}</span>{html_text(title)}</li>')
    if rows:
        rail.markdown("**Your preparation**")
        rail.html('<ol class="pba-journey" aria-label="Preparation stages">' + "".join(rows) + "</ol>")
    rail.button("Open current step", icon=":material/arrow_forward:", on_click=go_to, args=("assistant",))
    rail.button("Ask about this step", icon=":material/chat:", on_click=go_to, args=("assistant",))
    rail.button("Checks and warnings", icon=":material/fact_check:", on_click=go_to, args=("details",))


def go_to(view: str) -> None:
    """A sidebar shortcut: show this view on the next run."""
    st.session_state["view"] = view


def html_text(text: str) -> str:
    """Text made safe for an HTML fragment."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def case_hero(pack: Pack, results: list[RuleResult], briefing: Briefing, compact: bool = False) -> None:
    """The current official step in a dark teal hero: step n of m, where you are, one progress bar.

    compact: one strip (the other views), so their content starts higher.
    """
    states = journey(pack, results, {k: v == "True" for k, v in briefing.known.items()})
    current = next(((number, title) for number, (title, state) in enumerate(states, start=1) if state == "now"), None)
    progress = (f"{briefing.documents_ready} of {briefing.documents_total} documents ready · "
                f"{briefing.checks_passed} of {briefing.checks_total} requirements met")
    if compact:
        with st.container(key="case_strip"):
            step = f"Step {current[0]} of {len(states)} · {current[1]} · " if current is not None else ""
            st.markdown(f"**{step}{briefing.where}** · {progress}")
        return
    with st.container(key="case_hero"):
        st.caption(pack.procedure.title)
        if current is not None:
            st.markdown(f"**Step {current[0]} of {len(states)} · {current[1]}** · you are here")
        st.title(briefing.where[:1].upper() + briefing.where[1:] if current is not None or briefing.official_stage in {"Permit delivery","Completed"}
                 else "Every official step is ready")
        total = max(briefing.documents_total, 1)
        st.progress(briefing.documents_ready / total,
                    text=f"{briefing.documents_ready} of {briefing.documents_total} documents ready · "
                         f"{briefing.checks_passed} of {briefing.checks_total} requirements met")


# --------------------------------------------------------- view: assistant --
def view_assistant(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, briefing: Briefing) -> None:
    """Your next step (planned by the agent) beside the assistant, then what is ready and what it can prepare."""
    plan_side, chat_side = st.columns([2, 3], gap="large")
    with plan_side:
        plan = current_plan(ctx, briefing)
        scope = (ctx.user_id, pack.id)
        if st.session_state.get("skip_scope") != scope:
            st.session_state.update(skip_scope=scope, skipped=[], resumed_step=None)
        skipped = st.session_state.setdefault("skipped", [])
        steps = [step for step in plan.steps if step_key(step) not in skipped]
        if briefing.practice_status:
            st.success(briefing.practice_status + " Official steps are tracked separately.")
        resumed = st.session_state.get("resumed_step")
        if resumed:
            if resumed[1] == plan_key(briefing, "") and any(step_key(item) == resumed[0] for item in steps):
                steps.sort(key=lambda item: step_key(item) != resumed[0])
            else:
                st.session_state.pop("resumed_step", None)
        deferred = [step for step in plan.steps if step_key(step) in skipped]
        if deferred:
            with st.expander("Deferred steps", expanded=not steps):
                for item in deferred:
                    if st.button("Resume: " + item.title, key="resume_" + step_key(item)):
                        skipped.remove(step_key(item))
                        st.session_state["resumed_step"] = (step_key(item), plan_key(briefing, ""))
                        st.rerun()
        with st.container(border=True, key="next_task"):
            now_box(store, ctx, pack, view, steps, plan)
            guided_tools(store, ctx, pack, view, briefing)
        coming_up(steps)
        with st.expander("Review and edit your information"):
            case_editor(store, ctx, pack, view, list(view.sources), "case")
        ready_box(store, ctx.user_id)
        for form in pack.procedure.forms:
            if form.stage_id and pack.stage(form.stage_id).required_fields and not (steps and steps[0].ref == "ikamet_application_form"):
                with st.expander(form.title, expanded=bool(steps and steps[0].ref == "ikamet_application_form")):
                    practice_form(store, ctx, pack, view, form)
        prepare_box(store, ctx, pack, view)
    with chat_side:
        st.markdown("#### :material/chat: Ask about this step")
        chat_panel(store, ctx, view, opening_message(briefing), SUGGESTIONS)


def opening_message(briefing: Briefing) -> str:
    """The assistant's first message: where you are, and how to use it."""
    return (f"Hi! I'm your assistant for **{briefing.title}**. {briefing.where}.\n\n"
            "The **Now** box on the right always shows the one thing to do next. You can also ask me anything, "
            "tell me something new, ask me to write an e-mail or set a reminder, or attach a document with **+**.")


def chat_panel(store: TwinStore, ctx: ToolContext, view: FactView | None, opening: str, suggestions_: list[str],
               height: int = CHAT_HEIGHT) -> None:
    """The conversation in a scrolling window of fixed size, then the suggestions and the message box."""
    history = store.list_chat(ctx.user_id)
    unconfirmed = {fact.fact_id for fact in view.unconfirmed} if view is not None else set()
    if len(history) > CHAT_SHOWN:
        with st.expander(f"Earlier messages ({len(history) - CHAT_SHOWN})"):
            for message in history[:-CHAT_SHOWN]:
                st.markdown(f"**{'You' if message.role == 'user' else 'Assistant'}:** {message.content}")
    with st.container(height=height, border=True, autoscroll=True):
        with st.chat_message("assistant", avatar=":material/support_agent:"):
            st.markdown(opening)
        for message in history[-CHAT_SHOWN:]:
            chat_bubble(store, ctx.user_id, message, unconfirmed)
    suggestion_buttons(suggestions_)
    chosen = st.session_state.pop("pending_prompt", None)
    prompt = st.chat_input("Ask, tell me something, or attach a document", key="chat_input",
                           accept_file=True, file_type=UPLOAD_TYPES)
    if chosen:
        ask_assistant(store, ctx, chosen)
    elif prompt:
        handle_prompt(store, ctx, ctx.pack(), prompt)


def suggestion_buttons(suggestions_: list[str]) -> str | None:
    """One-click questions; returns the clicked one."""
    row = st.container(horizontal=True)
    for number, text in enumerate(suggestions_):
        row.button(text, key=f"suggest_{number}", type="tertiary", icon=":material/chat_bubble:",
                   on_click=ask_in_chat, args=(text,))
    return None


def chat_bubble(store: TwinStore, user_id: str, message: ChatMessage, unconfirmed: set[int]) -> None:
    """One message; an assistant reply also shows facts to confirm, sources, and how it was checked."""
    avatar = ":material/person:" if message.role == "user" else ":material/support_agent:"
    with st.chat_message(message.role, avatar=avatar):
        st.markdown(message.content)
        if message.role != "assistant":
            return
        details = message.details or {}
        for fact in details.get("facts", []):
            if fact.get("fact_id") in unconfirmed:
                fact_to_confirm(store, user_id, message, fact)
        if details.get("proposals"):
            st.caption(":material/gavel: Prepared for you: approve it in the **Now** box.")
        reply_footer(details)


def fact_to_confirm(store: TwinStore, user_id: str, message: ChatMessage, fact: dict) -> None:
    """A fact the assistant recorded from the user's words: it counts only after this Confirm."""
    text, button = st.columns([4, 1])
    text.markdown(f":orange[:material/rate_review:] {readable(fact['field'])}: **{fact['value']}** "
                  "(from you, not counted until you confirm it)")
    if button.button("Confirm", key=f"chat_confirm_{message.message_id}_{fact['fact_id']}"):
        store.confirm_fact(user_id, fact["fact_id"])
        st.rerun()


def reply_footer(details: dict) -> None:
    """Sources, then "How I got this answer": the check by code, the agent's path as a graph, time and cost."""
    sources = details.get("sources", [])
    if sources:
        st.caption("Sources: " + " · ".join(f"[{s['title']}]({s['url']})" if s.get("url") else s["title"]
                                            for s in sources))
    rounds = details.get("reflections") or []
    if details.get("general_information"):
        st.caption(":material/info: Part of this answer is general information, not from the official sources: "
                   "check it with the office.")
    parts = [REPLY_NOTES.get(details.get("status", ""), ""), details.get("model", ""), usage_line(details),
             f"reflection: {reflection_summary(rounds)}" if rounds else ""]
    title = " · ".join(part for part in parts if part)
    if not (details.get("steps") or details.get("findings") or rounds):
        if title:
            st.caption(title)
        return
    with st.expander(f"How I got this answer · {title}", icon=":material/account_tree:"):
        st.graphviz_chart(team_graph(details) if details.get("findings") else turn_graph(details))
        for line in issue_digest(rounds):
            st.markdown(line)


ISSUES_SHOWN = 3


def issue_digest(rounds: list[dict]) -> list[str]:
    """What each correction round found: the first few problems, then how many more (a weak model can make 20)."""
    lines = []
    for item in rounds:
        issues = item.get("issues", [])
        lines += [f"- *{item['by']}*: {issue}" for issue in issues[:ISSUES_SHOWN]]
        if len(issues) > ISSUES_SHOWN:
            lines.append(f"- *{item['by']}*: … and {len(issues) - ISSUES_SHOWN} more of the same kind")
    return lines


def usage_line(details: dict) -> str:
    """'4.2 s · 1,234 tokens · $0.0021' for one reply (only the parts that are known)."""
    parts = []
    if details.get("seconds"):
        parts.append(f"{details['seconds']:.1f} s")
    if details.get("tokens") is not None:
        parts.append(f"{details['tokens']:,} tokens")
    if details.get("cost_usd") is not None:
        parts.append(f"${details['cost_usd']:.4f}")
    return " · ".join(parts)


GRAPH_COLORS = {"ok": "#e6f4ea", "bad": "#fce8e6", "warn": "#fef7e0", "info": "#e8f0fe"}


def dot_chain(nodes: list[tuple[str, str, str]], edges: list[tuple[str, str]] | None = None) -> str:
    """A left-to-right Graphviz graph; nodes (id, label, color key) are chained in order unless edges are given."""
    lines = ['digraph { rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", '
             'fontname="Helvetica", fontsize=10, color="#9aa0a6"]; edge [color="#9aa0a6"];']
    for node_id, label, color in nodes:
        safe = label.replace('"', "'")
        lines.append(f'{node_id} [label="{safe}", fillcolor="{GRAPH_COLORS[color]}", fontcolor="#202124"];')
    pairs = edges if edges is not None else list(zip([n[0] for n in nodes], [n[0] for n in nodes][1:]))
    lines += [f"{a} -> {b};" for a, b in pairs]
    return "\n".join(lines + ["}"])


def turn_graph(details: dict) -> str:
    """One chat turn: Gate 0 → the agent's decisions (tools, drafts) → reflection rounds → Gate 1 → the reply."""
    nodes = [("g0", "Gate 0\\ninput checked", "ok")]
    for step in details.get("steps", []):
        name = "draft answer" if step["action"] == "final_answer" else step["action"]
        label = f"{step['step']}. {name}" + ("" if step["ok"] else "\\nrefused, model told why")
        nodes.append((f"s{step['step']}", label, "ok" if step["ok"] else "bad"))
    for number, item in enumerate(details.get("reflections") or [], start=1):
        found = len(item.get("issues", []))
        label = f"{item['by']}\\n" + (f"{found} problem(s) → rewritten" if found else "nothing to correct")
        nodes.append((f"r{number}", label, "warn" if found else "ok"))
    issues = details.get("gate_issues") or []
    nodes.append(("g1", "Gate 1\\n" + ("passed" if not issues else f"{len(issues)} issue(s) left"), "warn" if issues else "ok"))
    nodes.append(("out", RUN_LABELS.get(details.get("status", ""), "Reply"), "info"))
    return dot_chain(nodes)


def team_graph(details: dict) -> str:
    """The full check: the orchestrator delegates sections to workers, then Gate 1 checks the synthesized answer."""
    nodes = [("orch", "Orchestrator\\n(plans, delegates, synthesizes)", "info")]
    edges = []
    for number, finding in enumerate(details.get("findings", []), start=1):
        label = (f"Worker: {finding['section']}\\n{finding['passed']} met · {finding['failed']} not met · "
                 f"{finding['unknown']} unknown")
        nodes.append((f"w{number}", label, "bad" if finding["failed"] else ("warn" if finding["unknown"] else "ok")))
        edges += [("orch", f"w{number}"), (f"w{number}", "g1")]
    issues = details.get("gate_issues") or []
    nodes.append(("g1", "Gate 1\\n" + ("passed" if not issues else f"{len(issues)} issue(s) left"), "warn" if issues else "ok"))
    nodes.append(("out", RUN_LABELS.get(details.get("status", ""), "Answer"), "info"))
    return dot_chain(nodes, (edges or [("orch", "g1")]) + [("g1", "out")])


def handle_prompt(store: TwinStore, ctx: ToolContext, pack: Pack | None, prompt) -> None:
    """A message from the chat box: attached files are read first, then the text goes to the assistant."""
    files = list(getattr(prompt, "files", None) or [])
    text = (getattr(prompt, "text", None) or (prompt if isinstance(prompt, str) else "") or "").strip()
    if files and pack is None:
        flash("Tell me first which procedure this is for (or choose it in the sidebar), so I know what to look for.",
              "warning")
        files = []

    def work() -> None:
        for upload in files:
            read_in_chat(store, ctx, pack, upload.name, upload.getvalue())
        if text:
            chat_turn(store, ctx, text)

    if (files or text) and run_locked(ctx.user_id, "Working on it...", work):
        st.rerun()
    elif not files and not text:
        st.rerun()


def ask_assistant(store: TwinStore, ctx: ToolContext, message: str) -> None:
    """One chat turn under the profile lock, then a page reload."""
    if run_locked(ctx.user_id, "The assistant is working...", lambda: chat_turn(store, ctx, message)):
        st.rerun()


def chat_turn(store: TwinStore, ctx: ToolContext, message: str) -> None:
    """Run the assistant on one message, showing what it does while it works."""
    with st.status("The assistant is working...", expanded=True) as status:
        reply = run_chat(message, store, ctx.packs, ctx.user_id, ctx.today, agent_backend("chat", provider(), *chosen_model()),
                         outbox_dir=OUTBOX_DIR, embedder=local_backend(), progress=status.write,
                         model_label=agent_model_label("chat", provider(), *chosen_model()))
        status.update(label="Answer ready", state="complete", expanded=False)
    if reply.status == "invalid_input":              # Gate 0 refused it: nothing reached the model or the Twin
        flash(f"Gate 0: {reply.text}", "warning")
        return
    st.session_state.setdefault("results", {})[ctx.user_id] = {"goal": message, "result": reply.model_dump(mode="json")}


def read_in_chat(store: TwinStore, ctx: ToolContext, pack: Pack, name: str, content: bytes) -> None:
    """A document attached in the chat: read it, then say in the chat what it gave."""
    store.add_chat_message(ChatMessage(user_id=ctx.user_id, role="user", content=f"📎 {name}", procedure_id=pack.id))
    message = recognized_practice_message(store, ctx, pack, name, content)
    if not message:
        documents = read_document(store, ctx, pack, name, content, AUTO_TYPE)
        message = reading_summary(pack, name, documents)
    store.add_chat_message(ChatMessage(user_id=ctx.user_id, role="assistant", procedure_id=pack.id,
                                       content=message))


# ------------------------------------------------------------- now box --
def planning_enabled() -> bool:
    """AGENT_PLANNING: "1" on, "0" off, "auto" on with a cloud model (with Ollama it costs 15-40 s per change)."""
    return AGENT_PLANNING == "1" or (AGENT_PLANNING == "auto" and is_cloud(provider()))


def current_plan(ctx: ToolContext, briefing: Briefing) -> PlanResult:
    """The steps in the order the agent chose. Asked again only when the case or the model changes."""
    if not planning_enabled():
        return PlanResult(steps=briefing.steps)
    label = agent_model_label("chat", provider(), *chosen_model())
    key = plan_key(briefing, label)
    cached = st.session_state.setdefault("plans", {}).get(ctx.user_id)
    if cached is not None and cached[0] == key:
        return cached[1]
    with st.spinner("The agent is planning your next steps..."):
        plan = agent_plan(agent_backend("chat", provider(), *chosen_model()), briefing, build_gate_context(ctx), label)
    st.session_state["plans"][ctx.user_id] = (key, plan)
    return plan


def plan_note(plan: PlanResult) -> str:
    """Who ordered the plan, for the Now box."""
    if plan.by == "agent":
        return f":material/smart_toy: Planned by the agent ({plan.model}), checked by code"
    if plan.error:
        return ":material/rule: Ordered by code: the agent could not plan this time"
    if not planning_enabled():
        return ":material/rule: Ordered by code (with a cloud model the agent plans; AGENT_PLANNING=1 for the local one)"
    return ":material/rule: Ordered by code"


def now_box(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, steps: list[Step],
            plan: PlanResult | None = None) -> None:
    """The ONE next step of the plan, with the control it needs right here, and the agent's reason for it."""
    st.markdown("#### :material/bolt: Now: your next step")
    if plan is not None and plan.summary:
        st.markdown(f"*{plan.summary}*")
    if not steps and plan and any(step_key(s) in st.session_state.get("skipped", []) for s in plan.steps):
        st.info("Review the deferred steps above to continue.")
        return
    if not steps and plan and pack.field("permit_received") and view.values.get("permit_received") is True:
        st.success("Your residence permit has been received.")
        return
    if not steps:
        st.success("Nothing to do right now. Ask the assistant what comes next, or wait for the office.")
        return
    step = steps[0]
    st.caption(f"{KIND_WORDS[step.kind]} · {len(steps)} step{'' if len(steps) == 1 else 's'} left")
    if step.say:
        st.markdown(f":material/smart_toy: {step.say}")
    STEP_VIEWS[step.kind](store, ctx, pack, view, step)
    if step.kind == "confirm":
        st.button("Review later", key="defer_" + step_key(step), on_click=skip_step, args=(step_key(step),))
    if step.why:
        st.caption(f"Why now: {step.why}")
    if plan is not None:
        st.caption(plan_note(plan))


def decide_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """The agent prepared something: read it, then approve or deny."""
    proposal = store.get_proposal(step.ref)
    if proposal is None:
        return
    st.markdown(f"{TOOL_ICONS.get(proposal.tool, ':material/task:')} **{proposal.title}**")
    with st.container(height=220, border=True):
        st.markdown(proposal_preview(proposal))
    buttons = st.container(horizontal=True)
    if buttons.button("Approve", key=f"approve_{proposal.action_id}", type="primary", icon=":material/check:"):
        result = approve_action(store, ctx.packs, ctx.user_id, proposal.action_id, ctx.today, OUTBOX_DIR)
        flash(result.message + (" Open it from 'Ready for you'." if result.status == "executed" else ""),
              "success" if result.status == "executed" else "warning")
        st.rerun()
    if proposal.tool == "draft_email" and proposal.payload.get("purpose") and buttons.button("Edit draft", key="edit_"+proposal.action_id):
        token = f"iro_draft_{ctx.user_id}_{pack.id}_{proposal.payload['purpose']}"
        st.session_state[token] = True
        st.session_state[token+"_subject"] = proposal.payload["subject"]
        st.session_state[token+"_body"] = proposal.payload["body"]
        st.session_state[token+"_edited_files"] = [a["id"] for a in proposal.payload.get("attachments", [])]
        deny_action(store, ctx.user_id, proposal.action_id)
        st.rerun()
    if buttons.button("Deny", key=f"deny_{proposal.action_id}"):
        flash(deny_action(store, ctx.user_id, proposal.action_id).message)
        st.rerun()
    if proposal.requires_stage:
        last = store.latest_simulation(ctx.user_id, pack.id, proposal.requires_stage)
        if last:
            from src.twin.facts import facts_hash
            if last.facts_hash != facts_hash(view.values) or proposal.payload.get("facts_hash", last.facts_hash) != last.facts_hash:
                st.warning("The case has changed. Create a fresh draft and check it before approval.")
                if proposal.tool == "fill_pdf" and buttons.button("Check and prepare a fresh draft", key=f"refresh_{proposal.action_id}"):
                    check = run_tool(build_registry(), "simulate_submission", {"stage_id":proposal.requires_stage}, ctx, "orchestrator")
                    if check.ok and check.output.get("accepted"):
                        fresh = run_tool(build_registry(), "fill_pdf", {"form_id":proposal.payload["form_id"]}, ctx, "orchestrator")
                        flash("Fresh draft ready for approval." if fresh.ok else fresh.error, "success" if fresh.ok else "warning")
                    else:
                        flash(check.output["message"] if check.ok else check.error, "warning")
                    st.rerun()
            elif last.accepted:
                st.success("All required preparation fields passed validation. Approve to generate the practice PDF.")
            else:
                st.warning(last.result.get("message", "The sandbox check found unresolved prerequisites."))
    if proposal.requires_stage and proposal.payload.get("form_id") != "practice_application" and buttons.button("Check in sandbox", key=f"check_{proposal.action_id}"):
        try_stage(store, pack, ctx.user_id, ctx.today, proposal.requires_stage)


def confirm_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """A value a model was not sure about (or documents that disagree): the user decides."""
    if step.ref.startswith("type:"):
        doc = store.get_document(ctx.user_id, step.ref[5:])
        if doc and doc.status == "analyzed":
            st.write("Is this document your " + pack.document(doc.doc_type).description + "?")
            if st.button("Confirm document type", key="confirm_type_" + doc.doc_id):
                with store.transaction():
                    store.save_document(ctx.user_id, doc.model_copy(update={
                        "observation": {**doc.observation, "type_confirmed": True}}))
                    store.add_event(Event(user_id=ctx.user_id, procedure_id=pack.id, kind="document_type_confirmed",
                                          direction="real_to_twin", payload={"doc_id":doc.doc_id, "doc_type":doc.doc_type}))
                st.rerun()
            st.button("Review or change document type", on_click=go_to, args=("documents",))
        return
    if step.ref in view.conflicts:
        if step.ref == "turkey_address" and view.values.get("address_proof_type") == "off_campus_statement":
            from src.twin.facts import comparison_key, address_equivalence_token
            token = address_equivalence_token({comparison_key(v,step.ref) for v in view.conflicts[step.ref]})
            if token and st.button("Confirm both documents describe the same address"):
                service.record_statement(store, pack, ctx.user_id, "confirmed_address_pair", token, confirmed=True,
                                         source_ref="address_review", note="user reviewed equivalent postal formats")
                service.resolve_conflict(store, pack, ctx.user_id, step.ref, view.conflicts[step.ref][0])
                st.rerun()
        choice = st.radio(f"Your documents disagree on the {readable(step.ref)}. Which one is right?",
                          [str(value) for value in view.conflicts[step.ref]], key=f"conflict_{step.ref}")
        if st.button("Save my choice", key=f"resolve_{step.ref}", type="primary"):
            service.resolve_conflict(store, pack, ctx.user_id, step.ref, choice)
            st.rerun()
        return
    fact = next((fact for fact in view.unconfirmed if fact.field == step.ref), None)
    if fact is not None:
        if sum(f.source_ref == fact.source_ref for f in view.unconfirmed) > 1 and store.get_document(ctx.user_id, fact.source_ref):
            st.button("Review these document values together", key="review_group_" + fact.source_ref,
                      on_click=st.session_state.update, kwargs={"view":"documents", "review_doc":fact.source_ref})
        value_check(store, pack, ctx.user_id, fact)
        if store.get_document(ctx.user_id, fact.source_ref):
            st.button("Review this document", key="review_pending_" + str(fact.fact_id),
                      on_click=st.session_state.update, kwargs={"view":"documents", "review_doc":fact.source_ref})


def value_check(store: TwinStore, pack: Pack, user_id: str, fact: Fact) -> None:
    """One value to check: what it is, where it comes from, Yes / Change."""
    document = store.get_document(user_id, fact.source_ref or "") if fact.source_ref else None
    if fact.field == "holder_name" and document and document.doc_type != "passport_identity_page":
        for passport in store.list_documents(user_id):
            if passport.status=="analyzed" and passport.doc_type=="passport_identity_page":
                reference = source_values(service.twin_view(store,pack,user_id,date.today()), passport.doc_id).get("holder_name")
                if reference:
                    st.write("Accepted passport name", reference)
                    st.caption("Compare the reading below with your passport. Change the secondary document if it was misread.")
                    break
    origin = f"read from your {document_title(pack, document)}" if document else "you told me in the chat"
    st.markdown(f"{field_question(pack, fact.field)}  \n### {shown_value(pack, fact.field, fact.value)}")
    st.caption(origin + (f" · “{fact.snippet}”" if fact.snippet else ""))
    buttons = st.container(horizontal=True)
    if buttons.button("Yes, that's right", key=f"confirm_{fact.fact_id}", type="primary", icon=":material/check:"):
        store.confirm_fact(user_id, fact.fact_id)
        st.rerun()
    with buttons.popover("Change it", icon=":material/edit:"):
        with st.form(f"correct_{fact.fact_id}", border=False):
            new = value_input(pack, fact.field, fact.value, f"correct_value_{fact.fact_id}")
            if st.form_submit_button("Save") and new is not None:
                save_correction(store, pack, user_id, fact, new)


def save_correction(store: TwinStore, pack: Pack, user_id: str, fact: Fact, value) -> None:
    """The corrected value counts; the unsure one is closed."""
    raw = value.isoformat() if isinstance(value, date) else value
    try:
        service.correct_unconfirmed(store, pack, user_id, fact.fact_id, raw)
        flash(f"Saved: {readable(fact.field)} = {raw}.", "success")
    except ValueError as error:
        flash(f"Not saved: {error}", "error")
    st.rerun()


def case_editor(store, ctx, pack, view, fields, key):
    # Edit the contributing source. An independent document can still disagree.
    options = {}
    for field in fields:
        for fact in view.sources.get(field, []):
            if not pack.field(field) or fact.provenance == "derived" or field == "confirmed_address_pair":
                continue
            document = store.get_document(ctx.user_id, fact.source_ref)
            origin = document_title(pack, document) if document else fact.source_ref
            label = f"{readable(field)} ({origin}, {fact.source_ref})"
            options[label] = fact
    if not options:
        return
    pick = st.selectbox("Information to correct", list(options), key=f"pick_{key}_{ctx.user_id}_{pack.id}")
    fact = options[pick]
    value = source_values(view, fact.source_ref)[fact.field]
    token = f"{key}_{ctx.user_id}_{pack.id}_{fact.fact_id}"
    with st.form("case_edit_" + token):
        updated = value_input(pack, fact.field, value, "case_value_" + token)
        if st.form_submit_button("Save correction") and updated is not None:
            try:
                if store.get_document(ctx.user_id, fact.source_ref):
                    service.correct_document_field(store, pack, ctx.user_id, fact.source_ref, fact.field, updated)
                else:
                    service.record_statement(store, pack, ctx.user_id, fact.field, updated,
                                             confirmed=True, source_ref=fact.source_ref, note="explicit correction")
            except ValueError as error:
                st.error(str(error))
            else:
                st.rerun()


def fix_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """A requirement that fails (or a recommendation): what it is, its source, and the assistant to ask how."""
    rule = pack.rule(step.ref)
    text = rule_label_by_id(pack, step.ref) + (" (unverified rule)" if rule and rule.status == "unverified" else "")
    st.markdown(f":red[:material/error:] {text}" if step.kind == "fix" else f":orange[:material/lightbulb:] {text}")
    if rule is not None:
        if rule.name == "exchange_enrollment_insurance_period":
            st.caption(academic_coverage_guidance(view.values))
        with st.expander("Source for this requirement"):
            st.caption(source_links(pack, rule.source_ids))
        if "off_campus_addresses_match" in rule.condition.leaf_fields() and view.values.get("off_campus_addresses_match") is False:
            from src.twin.facts import comparison_key, address_equivalence_token
            for doc in store.list_documents(ctx.user_id):
                if doc.status != "analyzed" or doc.doc_type not in {"address_proof_document", "utility_bill"}:
                    continue
                value = source_values(view, doc.doc_id).get("turkey_address")
                if not value:
                    continue
                label = "Statement address" if doc.doc_type == "address_proof_document" else "Utility bill address"
                with st.form("address_review_" + doc.doc_id):
                    updated = st.text_input(label, value=str(value), key=f"address_{doc.doc_id}_{value}")
                    if st.form_submit_button("Save " + label.lower()) and updated.strip():
                        service.correct_document_field(store, pack, ctx.user_id, doc.doc_id, "turkey_address", updated.strip())
                        st.rerun()
                with st.popover("Replace " + label.removesuffix(" address").lower(), icon=":material/upload:"):
                    upload = st.file_uploader("Choose the replacement", type=UPLOAD_TYPES, key="replacement_" + doc.doc_id)
                    if upload and st.button("Read and replace", key="replace_" + doc.doc_id):
                        def replace():
                            # Roll back the intake if it is the same file or a different document type.
                            with store.transaction():
                                rows = read_document(store, ctx, pack, upload.name, upload.getvalue(), AUTO_TYPE)
                                if any(row.doc_id == doc.doc_id for row in rows):
                                    raise ValueError("Choose a different file to replace this document.")
                                if not any(row.status == "analyzed" and row.doc_type == doc.doc_type for row in rows):
                                    raise ValueError("The replacement could not be recognized. Your original document is still active.")
                                service.delete_document(store, ctx.user_id, pack.id, doc.doc_id)
                            flash("Replacement saved. Review any values that need confirmation.", "success")
                        if run_locked(ctx.user_id, "Reading the replacement...", replace):
                            st.rerun()
            keys = {comparison_key(source_values(view,d.doc_id)["turkey_address"], "turkey_address")
                    for d in store.list_documents(ctx.user_id)
                    if d.status == "analyzed" and d.doc_type in {"address_proof_document","utility_bill"}
                    and "turkey_address" in source_values(view,d.doc_id)}
            token = address_equivalence_token(keys)
            if token and st.button("I checked both documents: these are the same address"):
                service.record_statement(store, pack, ctx.user_id, "confirmed_address_pair", token, confirmed=True,
                                         source_ref="address_review", note="user compared both documentary addresses")
                if view.conflicts.get("turkey_address"):
                    service.resolve_conflict(store,pack,ctx.user_id,"turkey_address",view.conflicts["turkey_address"][0])
                st.rerun()
            st.caption("Compare the address on the statement and the utility bill. Correct a misreading on its own document. If the printed addresses differ, provide matching evidence.")
        with st.expander("Correct information for this requirement"):
            from src.agent.briefing import derived_inputs
            fields = rule.condition.leaf_fields()
            inputs = [name for field in fields for name in derived_inputs(pack, field)]
            case_editor(store, ctx, pack, view, list(dict.fromkeys([*fields, *inputs])), step.ref)
    buttons = st.container(horizontal=True)
    buttons.button("Ask the assistant how", key=f"how_{step.ref}", type="primary", on_click=ask_in_chat,
                   args=(f"How do I fix this: {text}?",))
    buttons.button("Skip for now", key=f"skip_{step_key(step)}", on_click=skip_step, args=(step_key(step),))


def source_links(pack: Pack, source_ids: list[str]) -> str:
    links = []
    for source_id in source_ids:
        source = pack.source(source_id)
        links.append(f"[{source.title}]({source.url})" if source is not None else source_id)
    return " · ".join(links) or "none"


def upload_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """A document to upload, right here (or with + in the chat)."""
    if step.ref == "ikamet_application_form":
        form = next((f for f in pack.procedure.forms if f.form_id == "practice_application"), None)
        if form:
            practice_form(store, ctx, pack, view, form)
            st.button("Skip for now", key="defer_application", on_click=skip_step, args=(step_key(step),))
            return
    spec = pack.document(step.ref)
    label = spec.description
    if step.ref == "address_proof_document" and view.values.get("address_proof_type"):
        label = shown_value(pack, "address_proof_type", view.values["address_proof_type"])
    st.markdown(f"**Upload your {label}**")
    st.caption(step.detail.replace("It gives:", "It tells me:"))
    uploaded = st.file_uploader("File", type=UPLOAD_TYPES, key=f"upload_{step.ref}", label_visibility="collapsed")
    buttons = st.container(horizontal=True)
    if uploaded is not None and buttons.button("Read it", key=f"read_{step.ref}", type="primary"):
        read_upload(store, ctx, pack, uploaded.name, uploaded.getvalue(), step.ref)
    buttons.button("I don't have it yet", key=f"skip_{step_key(step)}", on_click=skip_step, args=(step_key(step),))


def answer_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """One question, with the input that fits it: Yes / No buttons, choice buttons, a date, a number or text."""
    spec = pack.field(step.ref)
    if step.source_document:
        fields = pack.document(store.get_document(ctx.user_id, step.source_document).doc_type).review_fields
        missing = [readable(field) for field in dict.fromkeys([step.ref, *fields]) if field not in view.values]
        st.caption("Check the printed values on this document: " + ", ".join(missing))
        st.button("Review this document", key="review_" + step.source_document,
                  on_click=st.session_state.update, kwargs={"view": "documents", "review_doc": step.source_document})
    if step.ref == "scans_sent_to_iro" and view.values.get(step.ref) is False:
        st.caption("Prepare your scans here, or send them yourself and return when ready.")
        if st.button("I have now sent the scans", key="answer_scans_sent_to_iro_0"):
            save_answers(store, pack, ctx.user_id, {step.ref: True})
        return
    st.markdown(f"**{field_question(pack, step.ref)}**")
    if spec.type == "bool" or (spec.choices and len(spec.choices) <= MAX_CHOICE_BUTTONS):
        options = {"Yes": "yes", "No": "no"} if spec.type == "bool" else spec.choices
        if step.ref == "iro_preverification_confirmed":
            options = {"IRO confirmed my documents":"yes", "Still waiting":"no", "IRO requested corrections":"corrections"}
        for number, (label, value) in enumerate(options.items()):
            if st.button(label, key=f"answer_{step.ref}_{number}", width="stretch"):
                if step.ref == "iro_preverification_confirmed":
                    save_answers(store,pack,ctx.user_id,{"iro_preverification_confirmed":value=="yes",
                                                         "iro_requested_corrections":value=="corrections"})
                if step.source_document:
                    service.correct_document_field(store, pack, ctx.user_id, step.source_document, step.ref, value)
                    st.rerun()
                save_answers(store, pack, ctx.user_id, {step.ref: value})
    else:
        with st.form(f"answer_{step.ref}", border=False):
            value = field_input(pack, step.ref, f"answer_value_{step.ref}", label_visibility="collapsed")
            if st.form_submit_button("Save", type="primary") and value is not None:
                if step.source_document:
                    service.correct_document_field(store, pack, ctx.user_id, step.source_document, step.ref, value)
                    st.rerun()
                else:
                    save_answers(store, pack, ctx.user_id, {step.ref: value})
    st.button("I don't know yet", key=f"skip_{step_key(step)}", on_click=skip_step, args=(step_key(step),),
              type="tertiary")


def try_step(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, step: Step) -> None:
    """Nothing blocks: try the official step in the mock portal first."""
    if pack.stage(step.ref).approved_practice_form:
        st.caption("Practice application · simulation step 2 of 2")
    st.markdown(f"**{stage_title(pack, step.ref)}**")
    st.caption("Run this check locally. Real-world steps require separate evidence.")
    if st.button("Try it in the sandbox", key=f"try_{step.ref}", type="primary", icon=":material/science:"):
        try_stage(store, pack, ctx.user_id, ctx.today, step.ref)


STEP_VIEWS = {"decide": decide_step, "fix": fix_step, "improve": fix_step, "confirm": confirm_step,
              "upload": upload_step, "answer": answer_step, "try": try_step}


def coming_up(steps: list[Step]) -> None:
    """The next few steps after Now (read only), and the whole plan folded away."""
    if len(steps) <= 1:
        return
    st.markdown("**Then:** " + " · ".join(short_step(step) for step in steps[1:1 + COMING_UP]))
    with st.expander(f"The whole plan ({len(steps)} steps)"):
        for number, step in enumerate(steps, start=1):
            st.markdown(f"{number}. {step.title}")
        st.caption("Computed by code from your documents and answers; it updates by itself.")


def short_step(step: Step) -> str:
    title = step.title.removeprefix("Upload, if you have it: ").removeprefix("Fix: ").removeprefix("Recommended: ")
    return title if len(title) <= 60 else title[:57] + "…"


def ready_box(store: TwinStore, user_id: str) -> None:
    """Approved items: open them in Gmail / Google Calendar (already filled in), or download the file."""
    done = [p for p in store.list_proposals(user_id) if p.status == "executed"][-READY_SHOWN:]
    if not done:
        return
    with st.container(border=True):
        st.markdown("##### :material/inventory_2: Ready for you")
        for proposal in reversed(done):
            st.markdown(f"{TOOL_ICONS.get(proposal.tool, ':material/task:')} {proposal.title}")
            row = st.container(horizontal=True)
            for number, (label, url) in enumerate(open_links(proposal)):
                row.link_button(label, url, type="primary" if number == 0 else "secondary")
            path = Path(proposal.artifact_path) if proposal.artifact_path else None
            if path is not None and path.is_file():
                data = path.read_bytes()
                row.download_button("Download", data, file_name=path.name, key=f"dl_{proposal.action_id}")
                if proposal.tool == "draft_email":
                    st.caption("The .eml is a portable email file. Gmail opens the message text only. Attach files yourself before sending in Gmail.")
                    if proposal.payload.get("attachments"):
                        from email import policy
                        from email.parser import BytesParser
                        from io import BytesIO
                        from zipfile import ZipFile
                        archive = BytesIO()
                        with ZipFile(archive, "w") as bundle:
                            for part in BytesParser(policy=policy.default).parsebytes(data).iter_attachments():
                                bundle.writestr(part.get_filename(), part.get_payload(decode=True))
                        row.download_button("Download approved attachments", archive.getvalue(),
                                            file_name="iro-documents.zip", key="zip_"+proposal.action_id)
        st.caption("Gmail and Google Calendar open already filled in: you press Send or Save. The agent never sends.")


def practice_form(store, ctx, pack, view, form):
    if any(d.status == "analyzed" and d.doc_type == "ikamet_application_form" for d in store.list_documents(ctx.user_id)):
        st.write("Your official application form is already in Documents.")
        return
    choice = st.radio("Have you already completed the online application?", ["Yes", "No"], index=None,
                      key=f"applied_{ctx.user_id}")
    if choice == "Yes":
        upload = st.file_uploader("Upload the official application form", type=UPLOAD_TYPES)
        if upload and st.button("Read official form"):
            read_upload(store, ctx, pack, upload.name, upload.getvalue(), "ikamet_application_form")
        return
    if choice is None:
        return
    route = st.radio("How would you like to continue?", ["Official website", "Practice application", "Later"],
                     index=None, key=f"route_{ctx.user_id}")
    if route == "Later":
        planned = None
        deadline = view.values.get("legal_stay_expiry_date")
        if deadline and not view.values.get("application_date"):
            planned = st.date_input("Planned application date (optional)", view.values.get("planned_application_date"),
                                    key=f"planned_{ctx.user_id}")
            if planned and planned > deadline:
                st.warning(f"Your planned date is after the recorded legal-stay deadline of {deadline}.")
        if st.button("Continue with other documents", key=f"later_{ctx.user_id}"):
            if planned:
                service.record_app_value(store, pack, ctx.user_id, "planned_application_date", planned)
            skip_step("upload:ikamet_application_form")
            st.rerun()
        return
    if route != "Practice application":
        if route == "Official website":
            st.link_button("Open the official application website", "https://e-ikamet.goc.gov.tr/")
            st.caption("Return here with the completed form and choose Yes.")
        return
    st.caption("Practice application · simulation step 1 of 2")
    st.caption("Prepare a practice PDF here. Only you can approve the export.")
    stage = pack.stage(form.stage_id)
    # Include the inputs of unresolved prerequisites so a refused check is actionable here.
    from src.agent.briefing import askable_fields
    from src.sandbox.mock_world import simulate
    assessment = simulate(pack, view.values, stage.id)
    needed = [name for key, names in assessment.unknown.items() if key != "preparation fields" for name in names]
    failed_inputs = [field for code in assessment.failing if pack.rule(code)
                     for field in pack.rule(code).condition.leaf_fields()]
    for start, end in stage.date_order.items():
        if f"{start} must be on or before {end}" in assessment.failing:
            failed_inputs.extend([start, end])
    fields = list(dict.fromkeys([*form.fields.values(), *stage.date_order.values(), *(k for k in stage.date_order if k == "practice_application_date"), *askable_fields(pack, needed, have=set(view.values)),
                                *askable_fields(pack, failed_inputs)]))
    from src.twin.facts import facts_hash
    signature = facts_hash({name:view.values.get(name) for name in fields})
    with st.form(f"practice_{ctx.user_id}"):
        edits = {}
        for name in fields:
            if name == "holder_name":
                continue
            if name == "practice_acknowledged":
                checked = st.checkbox(pack.field(name).question, value=view.values.get(name) is True,
                                      key=f"ack_{ctx.user_id}_{signature}")
                if checked != view.values.get(name):
                    edits[name] = checked
                continue
            current = view.values.get(name)
            if name == "practice_application_date" and current is None:
                current = ctx.today
            if name == "legal_stay_expiry_date" and name in view.derived:
                st.caption("Calculated from the recorded entry and exemption allowance. Correct this date if prior stays or visa conditions change your remaining time.")
            if name == "legal_stay_expiry_date" and current is None:
                from src.agent.briefing import derived_inputs
                missing = [readable(n) for n in derived_inputs(pack,name) if n not in view.values]
                st.caption("Confirm the legal-stay deadline from your visa or exemption evidence."
                           + (" Missing inputs: " + ", ".join(missing) if missing else ""))
            if current is None and name == "permit_type" and name not in view.conflicts:
                st.caption("Suggested for this practice application: short-term. Check before saving.")
                current = "short_term"
            value = value_input(pack, name, current, f"practice_{ctx.user_id}_{name}_{signature}")
            if value is not None and value != view.values.get(name):
                edits[name] = value
        save = st.form_submit_button("Save and check practice application")
    if save:
        try:
            given = edits.get("given_names",view.values.get("given_names"))
            family = edits.get("family_name",view.values.get("family_name"))
            prior_name = view.sources.get("holder_name", [])
            if (given and family and "holder_name" not in view.conflicts
                    and all(f.source_ref == "app" for f in prior_name)):
                edits["holder_name"] = f"{given} {family}"
            with store.transaction():
                for name, value in edits.items():
                    service.record_app_value(store, pack, ctx.user_id, name, value)
            check = run_tool(build_registry(), "simulate_submission", {"stage_id":stage.id}, ctx, "orchestrator")
            if not check.ok:
                raise ValueError(check.error)
            outcome = simulate(pack, ctx.view().values, stage.id)
            if outcome.accepted:
                result = run_tool(build_registry(), "fill_pdf", {"form_id":form.form_id}, ctx, "orchestrator")
                flash("Practice application ready for your approval." if result.ok else result.error,
                      "success" if result.ok else "error")
            else:
                flash("Check the following before retrying:\n" + "\n".join(sandbox_lines(pack, outcome)), "warning")
        except ValueError as error:
            flash(str(error), "warning")
        st.rerun()


def iro_draft_controls(store, ctx, pack, view, purpose, proposals):
    from src.tools.draft_email import attachment_inventory, iro_message
    token = f"iro_draft_{ctx.user_id}_{pack.id}_{purpose}"
    matches = [p for p in proposals if p.tool == "draft_email" and p.payload.get("purpose") == purpose]
    if any(p.status in OPEN_PROPOSALS for p in matches):
        return
    label = "Prepare an e-mail with my documents" if purpose == "scans" else "Prepare an e-mail to IRO"
    if not st.session_state.get(token):
        if any(p.status == "executed" for p in matches):
            st.caption("Your approved e-mail is available in Ready for you.")
            label = "Prepare a revised e-mail"
        st.button(label, key=token+"_open", type="primary" if purpose=="scans" else "secondary",
                  on_click=st.session_state.update, kwargs={token: True})
        return
    contact = next(c for c in pack.procedure.contacts if c.role == "IRO")
    subject, body = iro_message(purpose, view.values)
    if purpose == "clarification":
        subject = "Clarification about my first residence permit file"
        body = body.replace("whether any corrections or additional documents are required for my file",
                            "how to resolve the outstanding requirement in my file")
    st.write(f"To: {contact.name} <{contact.email}>")
    subject = st.text_input("Subject", subject, key=token+"_subject")
    body = st.text_area("Message", body, key=token+"_body")
    selected = []
    if purpose == "scans":
        choices, kinds, problems = attachment_inventory(store, pack, ctx.user_id, view.values)
        items = {item["id"]: item for item in choices}
        selected = st.multiselect("Original files to include", list(items), default=[i for i in st.session_state.get(token+"_edited_files", items) if i in items],
            format_func=lambda i: items[i]["name"], key=token+"_files")
        included = {kind for i in selected for kind in items[i]["types"]}
        st.caption(f"{len(selected)} attachments · {sum(items[i]['size'] for i in selected):,} bytes")
        missing = [label for kind, label in kinds.items() if kind not in included]
        if missing:
            st.warning("Missing from this draft: " + ", ".join(missing))
        for problem in problems:
            st.warning(problem)
        st.button("Manage or replace uploaded documents", on_click=go_to, args=("documents",))
    if st.button("Review draft for approval", key=token+"_review"):
        result = run_tool(build_registry(), "draft_email", {"to_role": "IRO", "purpose": purpose, "subject": subject,
                          "body": body, "attachment_ids": selected}, ctx, "orchestrator")
        if result.ok:
            st.session_state.pop(token, None)
            st.rerun()
        st.warning(result.error)
    if st.button("Cancel draft", key=token+"_cancel"):
        st.session_state.pop(token, None)
        st.rerun()


def guided_tools(store, ctx, pack, view, briefing):
    if not pack.field("permit_received"):
        return
    values = view.values
    proposals = [p for p in store.list_proposals(ctx.user_id) if p.procedure_id == pack.id]
    if briefing.official_stage == "Completed":
        st.success("You reported physical submission and receipt of your permit.")
        outstanding = briefing.problems + briefing.advice
        if outstanding:
            st.caption("Outstanding checks: " + "; ".join(item.description for item in outstanding[:3]))
        st.caption("The full assessment remains available in Checks & details.")
        return
    step = briefing.official_stage
    purpose = None
    checklist = ", ".join(d.label for d in briefing.documents if not d.optional or d.status == "complete")
    if step == pack.stage("iro_preverification").title:
        if not values.get("scans_sent_to_iro"):
            if values.get("scans_sent_to_iro") is False:
                purpose = "scans"
        else:
            purpose = "review"
            if values.get("iro_requested_corrections"):
                st.button("Review documents requested by IRO", on_click=go_to, args=("documents",))
    elif step == pack.stage("iro_submission").title:
        unresolved = [r for r in pack.stage("iro_submission").requires if briefing.rule_status.get(r)!="pass"]
        if unresolved:
            checks = {"R023": "Check the GI number, online registration, IRO confirmation and complete document file.",
                      "R024": "Check today against the start and end dates in the current IRO submission notice.",
                      "R025": "Check that the printed form belongs to the submission window IRO currently accepts.",
                      "R026": "Review the missing documents in your file."}
            if "R023" in unresolved:
                items = {"online_application_completed":"online registration", "iro_preverification_confirmed":"IRO confirmation",
                         "gi_number_present":"the GI number on your form", "all_core_documents_present":"your core document file"}
                unchecked = [items[f] for f in pack.rule("R023").condition.leaf_fields()
                             if f in items and values.get(f) is not True]
                if unchecked:
                    checks["R023"] = "Check " + ", ".join(unchecked) + "."
            for rule_id in unresolved:
                st.warning(("Still to verify: " if briefing.rule_status.get(rule_id) == "unknown" else "Needs correction: ")
                           + checks.get(rule_id, pack.rule(rule_id).description))
            with st.expander("Review submission information"):
                for field in ("gi_number_present", "iro_window_start", "iro_window_end",
                              "application_form_window_id", "current_iro_window_id"):
                    if not any(field in pack.rule(r).condition.leaf_fields() for r in unresolved):
                        continue
                    with st.form("submission_check_" + field):
                        value = field_input(pack, field, "submission_input_" + field)
                        if st.form_submit_button("Save " + readable(field)) and value is not None:
                            save_answers(store, pack, ctx.user_id, {field: value})
                st.caption("Use the current IRO notice for window information. Report physical handover only after it happens.")
        if not values.get("submission_arranged"):
            purpose = "appointment"
        st.link_button("Book the IRO submission appointment", "https://calendly.com/irolegalsabanci/legal-procedures")
        if values.get("submission_arranged"):
            st.caption("Bring your physical file on the agreed date: " + checklist + ". Follow IRO’s instructions about originals.")
            with st.form("appointment_date"):
                day = st.date_input("Agreed appointment date (optional)", values.get("submission_appointment_date"))
                if st.form_submit_button("Save appointment date") and day:
                    save_answers(store,pack,ctx.user_id,{"submission_appointment_date":day})
    elif step == "Permit delivery":
        purpose = "delivery"
        st.link_button("Check official application status","https://e-ikamet.goc.gov.tr/Ikamet/DevamEdenBasvuruGiris")
    elif briefing.problems:
        purpose = "clarification"
    if purpose:
        iro_draft_controls(store, ctx, pack, view, purpose, proposals)
    dismissed = {(event.payload.get("field"), event.payload.get("date"))
                 for event in store.list_events(ctx.user_id, kind="reminder_dismissed")
                 if event.procedure_id == pack.id}
    for field in ("legal_stay_expiry_date","submission_appointment_date"):
        day = values.get(field)
        if not isinstance(day,date) or day < ctx.today:
            continue
        marker = f"reminder_{ctx.user_id}_{pack.id}_{field}_{day}"
        if (field, day.isoformat()) in dismissed or any(p.tool=="create_ics" and p.payload.get("date_field")==field
                and p.payload.get("date")==day.isoformat() and p.status in {"proposed","executed","denied"} for p in proposals):
            continue
        title = "Legal stay deadline" if field=="legal_stay_expiry_date" else "IRO submission appointment"
        st.caption(f"{title}: {day} · " + ("calculated from your accepted case inputs" if field in view.derived else "recorded in your case"))
        if st.button("Prepare calendar reminder",key=marker+"_add"):
            result=run_tool(build_registry(),"create_ics",{"date_field":field,"title":title,"description":title},ctx,"orchestrator")
            flash("Calendar proposal ready for review." if result.ok else result.error)
            st.rerun()
        if st.button("Dismiss reminder suggestion", key=marker+"_hide"):
            store.add_event(Event(user_id=ctx.user_id, procedure_id=pack.id, kind="reminder_dismissed",
                                  direction="internal", payload={"field": field, "date": day.isoformat()}))
            st.rerun()


def prepare_box(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView) -> None:
    """What the agent can prepare now (each one is a proposal to approve), and the full check by the agent team."""
    with st.expander("The agent can prepare: checklist, form, calendar, e-mail", icon=":material/construction:"):
        found = suggestions(pack, view, ctx.today, store.list_proposals(ctx.user_id))
        for number, suggestion in enumerate(found):
            action_button(store, ctx, suggestion, f"action_{number}")
        st.caption("E-mails open in Gmail and reminders in Google Calendar after you approve them.")
    with st.expander("Full check by the agent team", icon=":material/groups:"):
        full_check_box(store, ctx)


def action_button(store: TwinStore, ctx: ToolContext, suggestion: Suggestion, key: str) -> None:
    """One suggestion as a button: run the tool (a proposal), or ask the assistant to write an e-mail."""
    icon = TOOL_ICONS.get(suggestion.tool, ":material/task:")
    if suggestion.pending:
        st.button(f"{suggestion.label} · waiting for your approval", key=key, icon=icon, disabled=True)
    elif suggestion.ask_assistant:
        st.button(suggestion.label, key=key, icon=icon, help=suggestion.why, on_click=ask_in_chat,
                  args=(suggestion.ask_assistant,))
    elif st.button(suggestion.label, key=key, icon=icon, help=suggestion.why):
        observation = run_tool(build_registry(), suggestion.tool, suggestion.args, ctx, "orchestrator")
        flash("Prepared: approve it in the Now box." if observation.ok else str(observation.error),
              "success" if observation.ok else "warning")
        st.rerun()


def full_check_box(store: TwinStore, ctx: ToolContext) -> None:
    """The orchestrator with its workers checks every section; the answer is posted in the chat."""
    st.caption("The chat is one agent that answers your message. The full check is the multi-agent pattern: the "
               "orchestrator plans which sections to check and gives each to a worker agent (its own ReAct loop and "
               "tools); then it synthesizes one answer, verified by Gate 1. Slower and more thorough; the team's graph "
               "appears under the answer.")
    if st.button("Run a full check", icon=":material/groups:"):
        if run_locked(ctx.user_id, "The agent team is checking your file...", lambda: full_check(store, ctx)):
            st.rerun()


def full_check(store: TwinStore, ctx: ToolContext) -> None:
    """The orchestrator and its workers check every section; the answer and the team's graph go to the chat."""
    store.add_chat_message(ChatMessage(user_id=ctx.user_id, role="user", content="🔍 Full check by the agent team",
                                       procedure_id=ctx.procedure_id))
    mark, clock = USAGE.mark(), time.perf_counter()
    result = orchestrator.run_agent(FULL_CHECK_GOAL, store, ctx.packs, ctx.user_id, ctx.today,
                                    agent_backend("team", provider(), *chosen_model()), outbox_dir=OUTBOX_DIR,
                                    tool_backend=document_backend(provider(), documents_cloud(), *chosen_model()))
    st.session_state.setdefault("results", {})[ctx.user_id] = {"goal": FULL_CHECK_GOAL,
                                                               "result": result.model_dump(mode="json")}
    text = plain_words((result.question or "") if result.status == "needs_user_input" else agent_text(result),
                       ctx.pack())
    usage = usage_summary(USAGE.since(mark))
    details = {"status": result.status, "proposals": result.proposals, "reflections": result.reflections,
               "model": agent_model_label("team", provider(), *chosen_model()), "llm_calls": result.llm_calls,
               "gate_issues": [issue.model_dump() for issue in result.gate_issues],
               "findings": finding_rows(ctx.pack(), result.findings), "seconds": round(time.perf_counter() - clock, 1),
               "tokens": usage["input_tokens"] + usage["output_tokens"]
               if usage["requests"] and usage["input_tokens"] is not None else None,
               "cost_usd": usage["cost_usd"] if usage["cloud_requests"] else None}
    store.add_chat_message(ChatMessage(user_id=ctx.user_id, role="assistant", content=text,
                                       procedure_id=result.procedure_id, trace_id=result.trace_id, details=details))


def finding_rows(pack: Pack | None, findings: list) -> list[dict]:
    """One row per worker: its section and how many of the section's rules are met, not met, unknown."""
    titles = {section.id: section.title for section in pack.procedure.sections} if pack else {}
    return [{"section": titles.get(f.section_id, f.section_id),
             **{key: sum(r.status == status for r in f.rule_results)
                for key, status in (("passed", "pass"), ("failed", "fail"), ("unknown", "unknown"))}}
            for f in findings]


def agent_text(result) -> str:
    """The orchestrator's answer as chat text: summary, then numbered next actions."""
    answer = result.answer
    if answer is None:
        return "The agent team could not finish. Try again when the model is ready."
    lines = [answer.summary]
    lines += [f"{number}. {action.title}" for number, action in enumerate(answer.next_actions, start=1)]
    return "\n".join(lines)


def field_input(pack: Pack, field: str, key: str, label_visibility: str = "visible"):
    """One input widget that fits the field (yes/no, date, number, a choice, text). None when left empty."""
    spec = pack.field(field)
    label = field_question(pack, field)
    if spec.type == "bool":
        choice = st.radio(label, [NOT_ANSWERED, "yes", "no"], horizontal=True, key=key, label_visibility=label_visibility)
        return None if choice == NOT_ANSWERED else choice
    if spec.type == "date":
        return st.date_input(label, value=None, min_value=EARLIEST_DATE, max_value=LATEST_DATE, key=key,
                             label_visibility=label_visibility)
    if spec.type == "int":
        return st.number_input(label, value=None, step=1, key=key, label_visibility=label_visibility)
    if spec.choices:
        choice = st.radio(label, [NOT_ANSWERED] + list(spec.choices), key=key, label_visibility=label_visibility)
        return None if choice == NOT_ANSWERED else spec.choices[choice]
    return st.text_input(label, key=key, label_visibility=label_visibility).strip() or None


def save_answers(store: TwinStore, pack: Pack, user_id: str, values: dict) -> None:
    """Answers given with a click or typed in the app are explicit, so they are stored as confirmed facts."""
    saved, errors = 0, []
    for field, value in values.items():
        if value is None:
            continue
        raw = value.isoformat() if isinstance(value, date) else value
        try:
            service.record_app_value(store, pack, user_id, field, raw)
            saved += 1
        except ValueError as error:
            errors.append(f"{readable(field)}: {error}")
    if errors:
        flash("Not saved: " + "; ".join(errors), "error")
    if saved:
        flash("Saved. Your plan is updated.", "success")
    st.rerun()


# -------------------------------------------------------- view: documents --
def view_documents(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView) -> None:
    """Left: upload, and every document read with its values (editable). Right: what this procedure requires."""
    documents = [document for document in store.list_documents(ctx.user_id) if document.status != "deleted"]
    specs = [s for s in pack.procedure.documents if not s.optional] + [s for s in pack.procedure.documents if s.optional]
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown("#### Upload or review a document")
        upload_form(store, ctx, pack)
        focus = st.session_state.get("review_doc")
        for spec in sorted(specs, key=lambda s: not any(d.doc_id == focus and d.doc_type == s.doc_type for d in documents)):
            mine = [d for d in documents if d.doc_type == spec.doc_type]
            if mine:
                document_row(store, ctx, pack, view, spec, mine)
        for document in [d for d in documents if d.doc_type in (None, "unknown") or pack.document(d.doc_type) is None]:
            with st.container(border=True):
                st.markdown(f"❔ **{Path(document.file_path).name}** · I could not tell which document this is.")
                document_tools(store, ctx, pack, document)
    with right:
        required_list(pack, view, documents, specs)


def required_list(pack: Pack, view: FactView, documents: list[TwinDocument], specs: list[DocumentSpec]) -> None:
    """Every document of the procedure with its status and the official source that asks for it."""
    with st.container(border=True):
        st.markdown("#### Required for this procedure")
        for spec in specs:
            status = document_status(pack, documents, view, spec.doc_type)
            label = "Only if needed" if spec.optional and status == "missing" else CHECKLIST_LABELS[status]
            st.markdown(f"{CHECKLIST_ICONS[status]} {spec.description} · :gray[{label}]")
        st.caption("Ready means the document was read; values to check are confirmed in its card, with the "
                   "official source that asks for it.")


def upload_form(store: TwinStore, ctx: ToolContext, pack: Pack) -> None:
    """Real -> twin: a document is read, and its values become facts of the Twin."""
    with st.form("upload", clear_on_submit=True, border=True):
        uploaded = st.file_uploader("Add a document (PDF, TXT or a photo). One PDF may hold several documents; "
                                    "I find out which is which.", type=UPLOAD_TYPES)
        submitted = st.form_submit_button("Upload and read", type="primary")
    if submitted:
        if uploaded is None:
            st.warning("Choose a file first.")
        else:
            read_upload(store, ctx, pack, uploaded.name, uploaded.getvalue(), AUTO_TYPE)


def document_row(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, spec: DocumentSpec,
                 documents: list[TwinDocument]) -> None:
    """One document of the procedure: its status, the values read, the values to check (confirm them here)."""
    status = document_status(pack, documents, view, spec.doc_type)
    label = "Only if needed" if spec.optional and status == "missing" else CHECKLIST_LABELS[status]
    with st.container(border=True):
        st.markdown(f"{CHECKLIST_ICONS[status]} **{spec.description}** · :gray[{label}]")
        sources = document_sources(pack, spec)[:2]
        if sources:
            st.caption("Asked for by: " + " · ".join(f"[{source.title}]({source.url})" for source in sources))
        for document in documents:
            document_body(store, ctx, pack, view, document)


def document_body(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, document: TwinDocument) -> None:
    """What one uploaded document gave: values, values to check (with Confirm), notes; tools folded away."""
    observation = document.observation or {}
    st.caption(" · ".join(part for part in (file_label(document.file_path), pages_text(observation.get("pages", [])),
                                            FOUND_BY.get(observation.get("found_by", ""), "")) if part))
    if document.processing_error:
        st.error(friendly_error(document.processing_error))
    editable = document_values(pack, view, document)
    known = [(readable(field).capitalize(), shown_value(pack, field, value))
             for field, value in sorted(source_values(view, document.doc_id).items()) if field in editable]
    if known:
        st.html('<dl class="pba-values">' + "".join(f"<div><dt>{html_text(name)}</dt><dd>{html_text(str(value))}</dd></div>"
                                                     for name, value in known) + "</dl>")
    pending = [fact for fact in view.unconfirmed if fact.source_ref == document.doc_id and (
            fact.field in editable or (fact.field.endswith("_present") and fact.value is not True))]
    for fact in pending:
        text, button = st.columns([4, 1], vertical_alignment="center")
        text.markdown(f":orange[:material/rate_review:] {readable(fact.field)}: "
                      f"**{shown_value(pack, fact.field, fact.value)}** (please check)")
        if button.button("Confirm", key=f"confirm_doc_{fact.fact_id}"):
            store.confirm_fact(ctx.user_id, fact.fact_id)
            st.rerun()
    eligible = bulk_candidates(pack, view, document, pending)
    if eligible:
        # Key the acknowledgement to the exact set displayed on this render.
        ids = tuple(f.fact_id for f in eligible)
        if st.button("Confirm all values", key=f"bulk_{document.doc_id}_{ids}",
                     help="Confirm the eligible displayed values together. Conflicting values need individual review."):
            with store.transaction():
                fresh = ctx.view()
                current = [f for f in fresh.unconfirmed if f.fact_id in ids]
                if {f.fact_id for f in bulk_candidates(pack, fresh, document, current)} == set(ids):
                    for fact_id in ids:
                        store.confirm_fact(ctx.user_id, fact_id)
            st.rerun()
    for note in observation.get("notes", [])[:2] + [friendly_issue(i) for i in observation.get("issues", [])[:2]]:
        st.caption(f":material/info: {note}")
    edit_values_box(store, ctx, pack, view, document)
    document_tools(store, ctx, pack, document)


def bulk_candidates(pack, view, document, displayed):
    from src.twin.facts import comparison_key
    observation = document.observation or {}
    if (document.status != "analyzed" or document.processing_error or observation.get("issues")
            or observation.get("ambiguous_fields") or observation.get("found_by") in {"user", "vision", "", None}):
        return []
    eligible = []
    from src.pack import coerce_fact
    for fact in displayed:
        if fact.source_ref != document.doc_id or fact.provenance != "document":
            continue
        try:
            typed = coerce_fact(pack, fact.field, fact.value)
        except (TypeError, ValueError):
            continue
        if typed != fact.value:
            continue
        others = [*view.sources.get(fact.field, []), *(f for f in view.unconfirmed if f.field == fact.field)]
        if (fact.value is not None and str(fact.value).strip() and fact.field not in view.conflicts
                and all(comparison_key(f.value, fact.field) == comparison_key(fact.value, fact.field)
                        for f in others)):
            eligible.append(fact)
    return eligible


def file_label(file_path: str) -> str:
    """The file's name, or "uploaded file" for the content-hash names save_upload gives (they mean nothing)."""
    name = Path(file_path).name
    return "uploaded file" if re.fullmatch(r"[0-9a-f]{64}\.\w+", name) else name


def document_values(pack: Pack, view: FactView, document: TwinDocument) -> dict[str, object]:
    """field -> the value this document gives now (the user's correction, else what was read; None = not read)."""
    spec = pack.document(document.doc_type or "")
    current: dict[str, object] = {extract.field: None for extract in spec.extracts} if spec else {}
    current.update({k: v for k, v in source_values(view, document.doc_id).items() if k in current})
    for fact in view.unconfirmed:
        if fact.source_ref == document.doc_id and fact.field in current and current[fact.field] is None:
            current[fact.field] = fact.value
    for field in list(current):
        if field.endswith("_present") or (field == "passport_or_foreign_id" and document.doc_type == "health_insurance_certificate"):
            current.pop(field)
    if document.doc_type == "passport_identity_page" and current.get("given_names") and current.get("family_name"):
        current.pop("holder_name", None)
    return current


def edit_values_box(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, document: TwinDocument) -> None:
    """Every value this document gives, editable by hand: a wrong or missing reading is corrected here.

    A correction is stored for this document (the user's value wins over the reading, the reading is kept).
    """
    current = document_values(pack, view, document)
    if not current:
        return
    version_key = f"edit_version_{document.doc_id}"
    version = (ctx.user_id, repr(current))
    if st.session_state.get(version_key) != version:
        for field in current:
            st.session_state.pop(f"edit_{document.doc_id}_{field}", None)
        st.session_state[version_key] = version
    with st.expander("Edit the values of this document", expanded=st.session_state.get("review_doc") == document.doc_id, icon=":material/edit:"):
        with st.form(f"edit_{document.doc_id}", border=False):
            typed = {field: value_input(pack, field, value, f"edit_{document.doc_id}_{field}")
                     for field, value in current.items()}
            if st.form_submit_button("Save my corrections", type="primary"):
                save_document_corrections(store, pack, ctx.user_id, document.doc_id, current, typed)


def value_input(pack: Pack, field: str, value, key: str):
    """An input that shows the current value and returns the (possibly corrected) one; None when left empty."""
    spec = pack.field(field)
    label = readable(field).capitalize()
    if spec is None:
        return value
    if spec.type == "bool":
        options = [NOT_ANSWERED, "yes", "no"]
        index = 0 if value is None else (1 if value is True else 2)
        choice = st.radio(label, options, index=index, horizontal=True, key=key)
        return None if choice == NOT_ANSWERED else choice == "yes"
    if spec.type == "date":
        return st.date_input(label, value=value if isinstance(value, date) else None, min_value=EARLIEST_DATE,
                             max_value=LATEST_DATE, key=key)
    if spec.type == "int":
        return st.number_input(label, value=value if isinstance(value, int) else None, step=1, key=key)
    return st.text_input(label, value="" if value is None else str(value), key=key).strip() or None


def save_document_corrections(store: TwinStore, pack: Pack, user_id: str, doc_id: str, current: dict,
                              typed: dict) -> None:
    """Store a correction for each value the user changed or filled in; unchanged values are left alone."""
    changed, errors = 0, []
    for field, value in typed.items():
        if value is None or value == current.get(field):
            continue
        raw = value.isoformat() if isinstance(value, date) else ("yes" if value is True else "no" if value is False else value)
        try:
            service.correct_document_field(store, pack, user_id, doc_id, field, raw)
            changed += 1
        except ValueError as error:
            errors.append(f"{readable(field)}: {error}")
    if errors:
        flash("Not saved: " + "; ".join(errors), "error")
    flash(f"Saved {changed} correction{'' if changed == 1 else 's'}. Your plan is updated." if changed
          else "Nothing changed.", "success" if changed else "info")
    st.rerun()


def document_tools(store: TwinStore, ctx: ToolContext, pack: Pack, document: TwinDocument) -> None:
    """Wrong type? Read it again as another document. Or delete it."""
    with st.popover("Wrong document? / Delete", icon=":material/more_horiz:"):
        labels = {spec.doc_type: spec.description for spec in pack.procedure.documents}
        chosen = st.selectbox("Read it again as", list(labels), format_func=labels.get, key=f"again_{document.doc_id}")
        if st.button("Read again", key=f"again_button_{document.doc_id}"):
            pages = (document.observation or {}).get("pages") or None

            def work() -> None:
                flash(reading_summary(pack, Path(document.file_path).name,
                                      run_extraction(store, ctx, document.doc_id, chosen, pages)), "success")

            if run_locked(ctx.user_id, "Reading the document again...", work):
                st.rerun()
        if st.button("Delete this document", key=f"delete_{document.doc_id}"):
            service.delete_document(store, ctx.user_id, pack.id, document.doc_id)
            st.rerun()


def recognized_practice_message(store, ctx, pack, name, content):
    if Path(name).suffix.casefold() != ".pdf":
        return None
    for proposal in store.list_proposals(ctx.user_id):
        if (proposal.procedure_id != pack.id or proposal.status != "executed" or
                proposal.payload.get("form_id") != "practice_application" or not proposal.artifact_path):
            continue
        artifact = Path(proposal.artifact_path)
        if artifact.is_file() and artifact.stat().st_size == len(content) and artifact.read_bytes() == content:
            refused = gate0.check_upload(name, content)
            if refused:
                raise ValueError(refused[0].message)
            return "Recognized your approved practice PDF. It is available in Ready for you. The official application still needs separate evidence."
    return None


def read_upload(store: TwinStore, ctx: ToolContext, pack: Pack, name: str, content: bytes, doc_type: str) -> None:
    """Read an upload under the profile lock and say what it gave."""
    def work() -> None:
        message = recognized_practice_message(store, ctx, pack, name, content)
        if message:
            flash(message)
            return
        documents = read_document(store, ctx, pack, name, content, AUTO_TYPE)
        rejected = [document for document in documents if document.status == "rejected"]
        message = reading_summary(pack, name, documents)
        if pack.document(doc_type) and not any(d.doc_type == doc_type and d.status == "analyzed" for d in documents):
            flash(message + " The requested document is still needed.", "warning")
        else:
            flash(message, "error" if rejected else "success")

    if run_locked(ctx.user_id, "Reading the document...", work):
        st.rerun()


def read_document(store: TwinStore, ctx: ToolContext, pack: Pack, name: str, content: bytes, doc_type: str,
                  pages: list[int] | None = None) -> list[TwinDocument]:
    """Save the upload, register it in the Twin, run extract_document; returns the documents found in it."""
    path = save_upload(name, content, ctx.user_id)
    doc_id = doc_id_for(path)
    service.register_upload(store, ctx.user_id, doc_id, str(path), pack.id)
    return run_extraction(store, ctx, doc_id, doc_type, pages)


def run_extraction(store: TwinStore, ctx: ToolContext, doc_id: str, doc_type: str,
                   pages: list[int] | None = None) -> list[TwinDocument]:
    args: dict = {"doc_id": doc_id}
    if doc_type != AUTO_TYPE:
        args["doc_type"] = doc_type
    if pages:
        args["pages"] = pages
    observation = run_tool(build_registry(), "extract_document", args, ctx, "orchestrator")
    if not observation.ok:
        raise ValueError(observation.error or "The document could not be read")
    ids = [row["doc_id"] for row in observation.output["documents"]]
    return [document for document in (store.get_document(ctx.user_id, i) for i in ids) if document is not None]


# ------------------------------------------------------- view: evaluation --
MEASURED_REPORTS = [
    ("Agent vs baselines, live with GPT (gpt-6.1-terra, effort low)", "docs/eval_results_openai.md"),
    ("The chat assistant, live with GPT", "docs/eval_chat_openai.md"),
    ("Agent vs baselines, offline pipeline check (A static checklist, B single LLM, D our agent)", "docs/eval_results.md"),
    ("Retrieval: keyword vs embedding vs hybrid", "docs/eval_rag_compare.md"),
    ("Live agent on the Kimlik packs (qwen3:4b)", "docs/eval_live_tc_kimlik_first.md"),
    ("The chat assistant on 8 typical messages", "docs/eval_chat.md"),
    ("Reading documents (13 files with known values)", "docs/eval_documents.md"),
    ("Procedure routing (38 goals)", "docs/eval_routing.md"),
    ("Speed of each part", "docs/eval_speed.md"),
    ("Definition of every metric", "docs/metrics.md")]


def view_evaluation(store: TwinStore, ctx: ToolContext) -> None:
    """For the examiner: this session's numbers, an evaluation run on the spot, and the measured reports."""
    st.markdown("#### This session")
    session_scorecard(store, ctx.user_id)
    st.markdown("#### Run the evaluation now")
    offline_evaluation_box(ctx)
    st.markdown("#### Measured results")
    for title, path in MEASURED_REPORTS:
        file = PROJECT_ROOT / path
        if file.is_file():
            with st.expander(title):
                st.markdown(file.read_text(encoding="utf-8"))
    st.caption("With a key, measure the cloud model on the same cases: `python -m eval.run_eval --live --provider "
               "openai --k 1`, `python -m eval.chat_eval --provider openai`, `python -m eval.document_eval "
               "--provider openai` (see docs/metrics.md).")


def session_scorecard(store: TwinStore, user_id: str) -> None:
    """This profile's agent runs (from the Twin's run log) and the model usage since the app started."""
    runs = store.list_runs(user_id)
    if not runs:
        st.caption("No agent run in this profile yet: ask the assistant something, or run the full check.")
        return
    answered = [r for r in runs if r.status == "answered"]
    first_try = sum(r.repairs == 0 for r in answered)
    seconds = [(r.finished_at - r.started_at).total_seconds() for r in runs]
    row1, row2 = st.columns(4), st.columns(4)
    row1[0].metric("Agent answers", len(runs))
    row1[1].metric("Passed Gate 1 at the first try", f"{first_try}/{len(runs)}")
    row1[2].metric("Repaired by reflection", sum(r.repairs > 0 for r in answered))
    row1[3].metric("Plan written by code (fallback)", sum(r.fallback_used for r in runs))
    row2[0].metric("Model calls per answer", f"{sum(r.llm_calls for r in runs) / len(runs):.1f}")
    row2[1].metric("Seconds per answer", f"{sum(seconds) / len(seconds):.1f}")
    usage = usage_summary(USAGE.since(0))
    row2[2].metric("Tokens (since the app started)", "n/a" if usage["input_tokens"] is None
                   else f"{usage['input_tokens'] + usage['output_tokens']:,}")
    row2[3].metric("Estimated cloud cost", "n/a" if usage["cost_usd"] is None else f"${usage['cost_usd']:.4f}")


def offline_evaluation_box(ctx: ToolContext) -> None:
    """Every pack scenario through the static checklist (A) and the agent's pipeline (D), here and now."""
    st.caption("Offline: the agent's pipeline (tools, rules, Gate 1, Twin) runs with a scripted rule-following "
               "policy instead of a model, so it takes seconds and costs nothing. It measures the system, not the "
               "model; the live results are below.")
    if st.button("Run the offline evaluation", icon=":material/play_arrow:", key="run_offline_eval"):
        with st.spinner("Running every scenario of every procedure..."):
            st.session_state["offline_eval"] = offline_evaluation(ctx.packs)
    outcome = st.session_state.get("offline_eval")
    if outcome is None:
        return
    st.dataframe(outcome["systems"], hide_index=True)
    st.dataframe([outcome["behaviour"]], hide_index=True)
    st.caption(f"Procedure identification: {outcome['identified']} · memory across sessions: {outcome['memory']}")


def offline_evaluation(packs: dict[str, Pack]) -> dict:
    """eval.run_eval with k = 1 and the scripted policy, as small tables for the page."""
    from eval.metrics import agent_behaviour, system_row
    from eval.policy import RuleFollowingPolicy
    from eval.run_eval import evaluate
    outcome = evaluate(packs, RuleFollowingPolicy(), k=1, live=False)
    runs = outcome["runs"]
    identified = outcome["identification"]
    memory = outcome["memory"]
    return {"systems": [system_row(name, [r for r in runs if r.system == name]) for name in ("A", "D")],
            "behaviour": agent_behaviour([r for r in runs if r.system == "D"]),
            "identified": f"{sum(item['ok'] for item in identified)}/{len(identified)} goals",
            "memory": f"{sum(check.ok for check in memory)}/{len(memory)} checks"}


# ---------------------------------------------------------- view: details --
def view_details(store: TwinStore, ctx: ToolContext, pack: Pack, view: FactView, results: list[RuleResult]) -> None:
    """For examiners and developers: requirements, sandbox, how it works, the last answer, history, Twin, sources."""
    tabs = st.tabs(["Requirements", "Sandbox", "How it works", "Last answer", "History", "Twin", "Knowledge base"])
    with tabs[0]:
        requirements_overview(pack, results, view)
    with tabs[1]:
        sandbox_box(store, pack, ctx.user_id, ctx.today)
        outcome_box(store, pack, ctx.user_id)
        done_list(store, ctx.user_id)
    with tabs[2]:
        st.markdown(HOW_IT_WORKS.format(chat_steps=CHAT_MAX_STEPS, chat_repairs=CHAT_MAX_REPAIRS,
                                        review="on" if review_enabled(is_cloud(provider()))
                                        else "off with a local model (switch on with SELF_REVIEW=1)",
                                        worker_steps=WORKER_STEPS, max_steps=MAX_STEPS, max_repairs=MAX_REPAIRS,
                                        embed=EMBED_MODEL, reader=document_model_label(provider(), documents_cloud(), *chosen_model())))
        st.caption(f"Models: assistant {agent_model_label('chat', provider(), *chosen_model())}; agent team "
                   f"{agent_model_label('team', provider(), *chosen_model())}; documents "
                   f"{document_model_label(provider(), documents_cloud(), *chosen_model())}.")
        usage_box()
    with tabs[3]:
        last_answer(st.session_state.get("results", {}).get(ctx.user_id))
    with tabs[4]:
        run_history(store, pack, ctx.user_id)
    with tabs[5]:
        st.dataframe(fact_rows(view), hide_index=True)
        with st.expander("All rule results (raw)"):
            st.json([result.model_dump() for result in results])
    with tabs[6]:
        knowledge_box(store, pack)


def requirements_overview(pack: Pack, results: list[RuleResult], view: FactView) -> None:
    """Every requirement per section, with its status, what it waits for and the official sources."""
    mine = user_results(pack, results)
    counts = count_status(mine)
    st.caption(f"{counts['pass']} met, {counts['fail']} not met, {counts['unknown']} waiting for information. "
               "Computed by the rule engine; the assistant never decides them.")
    for section in user_sections(pack):
        section_results = in_section(results, section.id)
        met = count_status(section_results)["pass"]
        st.markdown(f"**{section_icon(section_results)} {section.title} · {met}/{len(section_results)}**"
                    + (" · :gray[later step]" if section.later else ""))
        for result in section_results:
            st.markdown(rule_line(result))
            if result.status == "fail" and pack.rule(result.rule_id).name == "exchange_enrollment_insurance_period":
                st.caption(academic_coverage_guidance(view.values))
    st.markdown("**Official sources**")
    for source in pack.sources:
        st.markdown(f"- [{source.title}]({source.url}) :gray[· {source.organization or source.authority} · "
                    f"retrieved {source.retrieved_at or 'never'}]")


def sandbox_box(store: TwinStore, pack: Pack, user_id: str, today: date) -> None:
    """The mock world: applies the step's rules to what the Twin knows. Nothing is submitted."""
    labels = {stage.id: stage.title for stage in pack.procedure.stages if not stage.required_fields}
    if not labels:
        st.caption("This procedure has no official step to try.")
        return
    st.caption("Optional readiness check against your real case. Official evidence may still be missing after practice. This check does not advance your procedure.")
    stage_id = st.selectbox("Step", list(labels), format_func=labels.get, label_visibility="collapsed")
    if st.button("Check official readiness", icon=":material/science:"):
        try_stage(store, pack, user_id, today, stage_id)


def try_stage(store: TwinStore, pack: Pack, user_id: str, today: date, stage_id: str) -> None:
    """Run one official step in the mock portal and explain the result after the rerun."""
    outcome, _ = run_simulation(store, pack, user_id, today, stage_id)
    title = stage_title(pack, stage_id)
    if outcome.accepted:
        flash(f"The mock portal would accept '{title}'.", "success")
    else:
        flash(f"The mock portal would refuse '{title}'.\n\n- " + "\n- ".join(sandbox_lines(pack, outcome)), "warning")
    st.rerun()


def outcome_box(store: TwinStore, pack: Pack, user_id: str) -> None:
    """Real -> twin: what happened outside (an office answer, a corrected value) updates the Twin."""
    with st.expander("Something happened outside, or a value is wrong? Tell the Twin", icon=":material/campaign:"):
        labels = {field.name: readable(field.name) for field in pack.procedure.fields}
        with st.form("outcome", clear_on_submit=True):
            correction = st.checkbox("Correct a previously recorded case value")
            description = st.text_input("What happened?", placeholder="The office confirmed my documents")
            field = st.selectbox("Which fact changes?", list(labels), format_func=labels.get)
            raw = st.text_input("New value (dates as YYYY-MM-DD, yes or no for questions)")
            if st.form_submit_button("Save") and description.strip() and raw.strip():
                try:
                    if correction:
                        service.resolve_conflict(store, pack, user_id, field, raw.strip())
                    else:
                        service.record_outcome(store, pack, user_id, "user_report", description.strip(), {field:raw.strip()})
                except ValueError as error:
                    st.error(str(error))
                    return
                flash("Saved. The Twin and the requirements are updated.", "success")
                st.rerun()


def done_list(store: TwinStore, user_id: str) -> None:
    """Every approved or denied action."""
    done = [proposal for proposal in store.list_proposals(user_id) if proposal.status not in OPEN_PROPOSALS]
    if done:
        st.markdown("**Approved and denied actions**")
        for proposal in done:
            st.markdown(f"{TOOL_ICONS.get(proposal.tool, ':material/task:')} {proposal.title} · {proposal.status}")


def last_answer(last: dict | None) -> None:
    """The ReAct steps of the last answer in this session, its reflection rounds and Gate 1's findings."""
    if not last:
        st.caption("No agent answer in this session yet. Ask the assistant something, then come back here.")
        return
    result = last["result"]
    st.caption(f"Message: {last['goal']} · status: {result.get('status')} · model calls: {result.get('llm_calls', 0)}")
    if not result.get("findings"):                   # a chat turn: its path as a graph
        st.graphviz_chart(turn_graph(result))
    st.markdown("**ReAct steps** (decide → act → observe)")
    st.dataframe(step_rows(result), hide_index=True)
    rounds = result.get("reflections") or []
    st.markdown("**Reflection**: " + (reflection_summary(rounds) if rounds else "no correction was needed"))
    for item in rounds:
        for issue in item.get("issues", []):
            st.markdown(f"- *{item['by']}*: {issue}")
    if result.get("gate_issues"):
        st.markdown("**Gate 1 issues of the final answer**")
        st.json(result["gate_issues"])


def usage_box() -> None:
    """Model requests since the app started: how many, tokens, model time and the estimated cloud cost."""
    usage = usage_summary(USAGE.since(0))
    if not usage["requests"]:
        st.caption("No model request yet since the app started.")
        return
    tokens = ("n/a" if usage["input_tokens"] is None
              else f"{usage['input_tokens']:,} in / {usage['output_tokens']:,} out")
    cost = "n/a" if usage["cost_usd"] is None else f"${usage['cost_usd']:.4f}"
    cap = f" of {CLOUD_MAX_REQUESTS}" if CLOUD_MAX_REQUESTS else ""
    st.markdown(f"**Model usage since the app started:** {usage['requests']} requests "
                f"({usage['cloud_requests']}{cap} in the cloud, {usage['failures']} failed) · tokens {tokens} · "
                f"model time {usage['model_seconds']:.0f} s · estimated cloud cost {cost}")
    st.caption(f"Cost from the price list in config.py (as of {CLOUD_PRICES_AS_OF}); n/a when a model has no price. "
               "CLOUD_MAX_REQUESTS caps the cloud requests; past it the agent answers with the plan written by code.")


def run_history(store: TwinStore, pack: Pack, user_id: str) -> None:
    """Every run of this profile (memory across sessions) and the lessons kept from validated repairs."""
    runs = [run for run in store.list_runs(user_id) if run.procedure_id == pack.id]
    st.markdown("**Run log** (memory across sessions)")
    st.dataframe([{"when": run.started_at.strftime("%Y-%m-%d %H:%M"), "status": run.status, "steps": run.steps,
                   "llm calls": run.llm_calls, "rewrites": run.repairs, "passed": run_passed(run)}
                  for run in runs], hide_index=True)
    st.markdown("**Lessons from validated repairs** (episodic memory: shown to the model next time)")
    st.dataframe([{"failure": e.failure_type, "rule": e.rule_or_source_id, "lesson": e.corrective_action}
                  for e in store.find_episodes(pack.id, limit=20)], hide_index=True)


def knowledge_box(store: TwinStore, pack: Pack) -> None:
    """The official sources as searchable passages, with a box to test what a question retrieves."""
    st.caption(f"{len(pack_chunks(pack))} passages from {len(pack.sources)} official sources of this procedure "
               f"(embeddings: {EMBED_MODEL}, local). Web corpus for procedures without a checklist: "
               f"{len(load_corpus())} pages. Used to quote sources and answer questions the rules do not cover; "
               "never to decide a requirement (measured: docs/eval_rag.md).")
    with st.form("rag_test", border=False):
        query = st.text_input("Test a question", placeholder="Which health insurance is accepted?")
        if st.form_submit_button("Search the sources") and query.strip():
            try:
                for hit in search(store, pack, local_backend(), query.strip(), 3):
                    st.markdown(f"**{hit.title}** · similarity {hit.score:.2f}  \n{hit.text}")
            except Exception as error:   # UI boundary: the embedding model may be off
                show_error(error)


def run_passed(run) -> str:
    """'passed/total' of the rule results saved with a run ('' for runs logged before results were kept)."""
    if not run.results:
        return ""
    return f"{sum(result.status == 'pass' for result in run.results)}/{len(run.results)}"


# ------------------------------------------------------------------ page --
def tool_context(store: TwinStore, packs: dict[str, Pack], user_id: str, today: date) -> ToolContext:
    """Tools read documents with `document_backend`: the local models, or the cloud model when the sidebar says so."""
    active = store.active_procedure(user_id)
    return ToolContext(store=store, packs=packs, user_id=user_id, today=today,
                       backend=document_backend(provider(), documents_cloud(), *chosen_model()),
                       procedure_id=active if active in packs else None)


def no_procedure_page(store: TwinStore, ctx: ToolContext) -> None:
    """Before a procedure is chosen: the chat finds the procedure, or answers from the web corpus."""
    with st.container(key="welcome_hero"):
        st.caption("Personal Bureaucracy Agent")
        st.title("What do you want to do?")
        st.write("Tell me your goal in your own words: I find the procedure, tell you what to upload, read your "
                 "documents and guide you step by step.")
    for pack in ctx.packs.values():
        if st.button(pack_label(pack), key=f"home_{pack.id}"):
            store.set_active_procedure(ctx.user_id, pack.id)
            st.rerun()
    chat_panel(store, ctx, None, WELCOME, FIRST_SUGGESTIONS, height=WELCOME_CHAT_HEIGHT)
    st.caption("Procedures with a full checklist: " + "; ".join(pack_label(p) for p in ctx.packs.values())
               + ". For anything else the assistant answers from official pages, without checking your documents.")


def procedure_page(store: TwinStore, ctx: ToolContext, pack: Pack) -> None:
    """The journey on top, then the chosen view."""
    view = ctx.view()
    results = evaluate_rules(pack, view.fact_map())
    briefing = current_briefing(ctx, view, results)
    preparation_rail(pack, results, view.values)
    chosen = st.segmented_control("View", list(VIEWS), format_func=VIEWS.get, key="view",
                                  default=None if "view" in st.session_state else "assistant",
                                  label_visibility="collapsed") or "assistant"
    case_hero(pack, results, briefing, compact=chosen != "assistant")
    procedure_banner(store, ctx.user_id, pack)
    if pack.procedure.status == "unverified":
        st.warning("The rules of this procedure are not verified yet. Check every result with the official office.")
    if chosen == "assistant":
        view_assistant(store, ctx, pack, view, briefing)
    elif chosen == "documents":
        view_documents(store, ctx, pack, view)
    elif chosen == "evaluation":
        view_evaluation(store, ctx)
    else:
        view_details(store, ctx, pack, view, results)


def main() -> None:
    """Build the page: sidebar, then the waiting banner, the no-procedure page or the procedure page."""
    st.set_page_config(page_title="Personal Bureaucracy Agent", page_icon=":material/badge:", layout="wide")
    st.html(THEME_CSS)
    packs = load_all_packs()
    with TwinStore(DATABASE_PATH) as store:
        user_id, today = sidebar(store, packs)
        try:
            show_flash()
            ctx = tool_context(store, packs, user_id, today)
            pack = ctx.pack()
            if profile_lock(user_id).locked():
                st.title(pack.procedure.title if pack else "What do you want to do?")
                wait_for_run(user_id)
                return
            if pack is None:
                no_procedure_page(store, ctx)
            else:
                procedure_page(store, ctx, pack)
        except ValueError as error:
            st.error(str(error))


if __name__ == "__main__":
    main()
