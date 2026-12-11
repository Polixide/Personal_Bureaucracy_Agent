"""draft_email tool (artifact): propose an e-mail DRAFT to a contact of the procedure. Never sent.

Recipients come from procedure.json `contacts`; an address is used only if the pack has one.
The text goes through Gate 1's text checks before it can even be proposed.
"""
from hashlib import sha256
from pathlib import Path
import re
import config

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

from src.tools.common import ToolContext, ToolError, ToolSpec, require_pack
from src.tools.proposals import ProposalOutput, check_rule_ids, check_stage, check_text, propose

UNKNOWN_ADDRESS = "(address not in the procedure sources: fill it in yourself)"


# A conservative raw-byte budget leaves room for base64 and message headers.
MAX_ATTACHMENT_BYTES = 18 * 1024 * 1024


def attachment_inventory(store, pack, user_id, values):
    """Resolve local originals through this profile's latest procedure-bound analysis event."""
    from src.twin.facts import needs_type_review
    kinds = {d.doc_type: d.description for d in pack.procedure.documents if not d.optional}
    if values.get("fee_payment_required") is False:
        kinds.pop("card_fee_receipt", None)
    for rule in pack.procedure.derived:
        for field, choices in rule.extra_doc_by_choice.items():
            required = choices.get(values.get(field))
            if required and pack.document(required):
                kinds[required] = pack.document(required).description
    # A separate pack rule can require an optional document for the chosen route.
    from src.rules import evaluate_condition
    for rule in pack.rules:
        if "address_proof_type" in rule.condition.leaf_fields() and "utility_bill_present" in rule.condition.leaf_fields():
            absent = evaluate_condition(rule.condition, {**values, "utility_bill_present": False}, set())
            present = evaluate_condition(rule.condition, {**values, "utility_bill_present": True}, set())
            if absent is False and present is True:
                kinds["utility_bill"] = pack.document("utility_bill").description
    owners = {e.payload.get("doc_id"): e.procedure_id for e in store.list_events(user_id, "document_analyzed", limit=-1)}
    documents = store.list_documents(user_id, include_deleted=True)
    files = {}
    problems = []
    root = config.UPLOAD_DIR.resolve()
    for doc in documents:
        if owners.get(doc.doc_id) != pack.id or doc.doc_type not in kinds or doc.status != "analyzed" or doc.processing_error or needs_type_review(doc):
            continue
        path = Path(doc.file_path).resolve()
        # save_upload names originals with a profile-bound content hash. Never export arbitrary paths.
        if path.parent != root or not re.fullmatch(r"[0-9a-f]{64}", path.stem) or not path.is_file():
            problems.append(kinds[doc.doc_type] + ": original unavailable")
            continue
        if any(d.file_path == doc.file_path and (d.status != "analyzed" or d.doc_type not in kinds or
               owners.get(d.doc_id) != pack.id or needs_type_review(d)) for d in documents):
            problems.append(kinds[doc.doc_type] + ": upload the relevant pages separately")
            continue
        size = path.stat().st_size
        if size > MAX_ATTACHMENT_BYTES:
            problems.append(kinds[doc.doc_type] + ": file exceeds the attachment limit")
            continue
        item = files.setdefault(path, {"id": doc.doc_id, "name": doc.doc_type + "-" + path.stem[:8] + path.suffix,
                                      "size": size, "types": [], "path": path})
        item["types"].append(doc.doc_type)
    sizes = {item["size"] for item in files.values() if item["path"].suffix.lower() == ".pdf"}
    practice_hashes = set()
    if sizes:
        for proposal in store.list_proposals(user_id):
            if proposal.payload.get("form_id") == "practice_application" and proposal.artifact_path:
                practice = Path(proposal.artifact_path)
                if practice.is_file() and practice.stat().st_size in sizes:
                    practice_hashes.add(sha256(user_id.encode() + b"\0" + practice.read_bytes()).hexdigest())
    choices = [item for path, item in files.items() if path.stem not in practice_hashes]
    return choices, kinds, problems


def reviewed_attachments(store, pack, user_id, values, ids, *, read=False):
    choices, _, _ = attachment_inventory(store, pack, user_id, values)
    selected = {item["id"]: item for item in choices}
    if len(ids) != len(set(ids)) or any(i not in selected for i in ids):
        raise ValueError("A selected document is no longer eligible. Review the attachments again.")
    if sum(selected[i]["size"] for i in ids) > MAX_ATTACHMENT_BYTES:
        raise ValueError("The selected attachments exceed 18 MiB. Select fewer files.")
    result = []
    for i in ids:
        item = selected[i]
        record = {key: item[key] for key in ("id", "name", "size")}
        record["upload_digest"] = item["path"].stem
        if read:
            with item["path"].open("rb") as handle:
                content = handle.read(item["size"] + 1)
            if len(content) != item["size"] or sha256(user_id.encode() + b"\0" + content).hexdigest() != item["path"].stem:
                raise ValueError("An original file has changed. Review the attachments again.")
            record["content"] = content
        result.append(record)
    return result


def iro_message(purpose, values):
    name = values.get("holder_name")
    student = values.get("student_id")
    intro = ([f"My name is {name}."] if name else [])
    if values.get("exchange_student") is True:
        intro.append("I am an incoming exchange student at Sabancı University.")
    if student:
        intro.append(f"My student ID is {student}.")
    intro.append("I am writing about my first short-term residence permit application.")
    if purpose == "scans":
        subject = "Residence permit documents for pre-verification"
        request = "Could you please review my scanned documents and let me know whether any information or corrections are needed before physical submission?"
    elif purpose == "appointment":
        subject = "Appointment request for physical document submission"
        request = ("My scans have been confirmed during pre-verification. " if values.get("iro_preverification_confirmed") is True else "")
        request += "Could you please advise which dates and times are available to submit my physical file, and which originals I should bring?"
    elif purpose == "delivery":
        subject = "Residence permit application status"
        request = ("I have handed in my physical file. " if values.get("submitted_to_iro") is True else "")
        request += "Could you please advise whether there is an update on my application or anything else I need to do?"
    else:
        subject = "Follow-up on residence permit document review"
        request = "Could you please advise whether any corrections or additional documents are required for my file?"
    subject = " – ".join(str(v) for v in (subject, name, student) if v)
    body = "\n\n".join(["Dear International Relations Office Team,", " ".join(intro), request,
                        "Thank you very much for your assistance.", "Best regards," + ("\n" + name if name else "")])
    return subject, body


class DraftEmailInput(BaseModel):
    to_role: str = Field(description="A contact role of the procedure (e.g. IRO)")
    subject: str = Field(min_length=3, max_length=150)
    body: str = Field(min_length=10, max_length=3000, description="Factual text, no promises")
    # The UI supplies these from the reviewed case inventory. Keep the agent's compact tool contract.
    purpose: SkipJsonSchema[str] = ""
    attachment_ids: SkipJsonSchema[list[str]] = Field(default_factory=list)
    rule_ids: list[str] = Field(default_factory=list, description="Related rule ids")
    stage_id: str | None = Field(default=None, description="Stage it starts, if any")


def run(args: DraftEmailInput, ctx: ToolContext) -> ProposalOutput:
    pack = require_pack(ctx)
    contact = next((c for c in pack.procedure.contacts if c.role.casefold() == args.to_role.casefold()), None)
    if contact is None:
        roles = ", ".join(c.role for c in pack.procedure.contacts) or "none"
        raise ToolError(f"Unknown contact role {args.to_role!r}. Contacts: {roles}")
    check_rule_ids(pack, args.rule_ids)
    check_stage(pack, args.stage_id)
    subject, body = args.subject, args.body
    student = str(ctx.view().values.get("student_id", ""))
    # Gate 1 recognizes short codes such as ABC123 as rule references. Only mask
    # the accepted ID in its two explicitly labelled identity slots for this check.
    if args.purpose and re.fullmatch(r"[A-Z]{1,4}\d{3}", student):
        if subject.endswith(" – " + student):
            subject = subject.removesuffix(" – " + student)
        body = body.replace("My student ID is " + student + ".", "My student ID is recorded.")
    check_text(ctx, f"{subject}\n{body}")
    payload = {"to_name": contact.name, "to_email": contact.email or UNKNOWN_ADDRESS,
               "subject": args.subject, "body": args.body}
    if args.purpose:
        payload["purpose"] = args.purpose
    if any(c in args.subject for c in "\r\n"):
        raise ToolError("The subject must be a single line.")
    if args.attachment_ids:
        if not pack.field("scans_sent_to_iro") or contact.role != "IRO":
            raise ToolError("Attachments are limited to the active first-permit case and IRO.")
        try:
            payload["attachments"] = reviewed_attachments(ctx.store, pack, ctx.user_id, ctx.view().values, args.attachment_ids)
        except (ValueError, OSError) as exc:
            raise ToolError(str(exc)) from exc
    return propose(ctx, pack, "draft_email", f"E-mail draft to {contact.name}: {args.subject}", payload,
                   args.rule_ids, args.stage_id, args.body)


SPEC = ToolSpec(
    name="draft_email",
    description="Propose an e-mail draft to a procedure contact (e.g. IRO). Saved as a file after approval; never sent.",
    input_model=DraftEmailInput, output_model=ProposalOutput, fn=run, kind="artifact", roles=("orchestrator",))
