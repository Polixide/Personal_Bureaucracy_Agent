"""extract_document tool: document -> grounded observations -> proposed facts in the Twin.

Typed path: the milestone-1 processor (classification, typed schema, deterministic evidence,
RapidOCR for scans) for the seven document kinds it knows. Generic path: pack document types
without a typed schema (src/document_processing/generic.py). In both paths only source-grounded
values become fact proposals; `requires_confirmation` values wait for the user.

`extract_file` is pure (no Twin). `run` is the registered tool: it stores the result in the Twin.

Who reads is `ctx.backend` (src/llm.py `document_backend`). With a cloud backend (DOCUMENT_PROVIDER=cloud) the cloud
model transcribes scans and photos instead of RapidOCR (src/document_processing/transcribe.py), the typed processor
and the generic reader run on it with a whole-document budget, and it is the vision model. The checks by code
after the model are the same in both cases.
"""
from collections.abc import Callable
from functools import partial
from pathlib import Path

from pydantic import BaseModel, Field

from config import CLOUD_DOCUMENT_MAX_INPUT_CHARS, VISION_ENABLED

from src.document_processing import processor as document_processor
from src.document_processing.extractor import TextPage, extract_pages
from src.document_processing.generic import extract_generic, mrz_grounded
from src.document_processing.grounding import GroundedValue, grounded_values
from src.document_processing.observations import DocumentObservation, ExtractionResult, FactProposal
from src.document_processing.segment import Segment, segment_pages
from src.document_processing.transcribe import CloudTranscriber
from src.document_processing.vision import read_image
from src.document_processing.schemas import DOCUMENT_SCHEMAS, DocumentInfo
from src.llm import Backend, is_cloud_backend
from src.models import Pack
from src.pack import coerce_fact
from src.tools.common import ToolContext, ToolError, ToolSpec, require_pack
from src.twin import service

__all__ = ["DocumentObservation", "ExtractionResult", "FactProposal", "extract_file", "run", "SPEC"]

PASSPORT_BUNDLE_TYPES = ("passport_identity_page", "turkiye_entry_stamp")
EXTRACTION_ERRORS = (OSError, ValueError, RuntimeError)


class ExtractDocumentInput(BaseModel):
    """Tool arguments: which uploaded document, and optionally its type if the user knows it."""
    doc_id: str = Field(description="Id of an uploaded document in the Twin")
    doc_type: str | None = Field(default=None, description="Document type from the procedure, if known")
    pages: list[int] | None = Field(default=None, description="Only these pages of the file (one part of a split file)")


class ExtractedFactRow(BaseModel):
    field: str
    value: str
    needs_confirmation: bool


class ExtractedDocumentRow(BaseModel):
    doc_id: str
    doc_type: str | None
    status: str
    facts: list[ExtractedFactRow] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class ExtractDocumentOutput(BaseModel):
    """What the agent sees: per logical document, the facts it now supports."""
    documents: list[ExtractedDocumentRow]
    error: str | None = None


def facts_from_grounded(pack: Pack, doc_type: str, grounded: dict[str, GroundedValue]) -> tuple[list[FactProposal], list[str]]:
    """Map document fields to pack facts using procedure.json `documents[].extracts`."""
    spec = pack.document(doc_type)
    if spec is None:
        return [], [f"{doc_type} is not a document of procedure {pack.id}"]
    facts, issues = [], []
    for extract in spec.extracts:
        found = grounded.get(extract.source_field())
        if found is None:
            continue
        try:
            value = coerce_fact(pack, extract.field, found.value)
        except ValueError as error:
            issues.append(f"{extract.field}: {error}")
            continue
        facts.append(FactProposal(field=extract.field, value=value, from_field=found.name, page=found.page,
                                  snippet=found.snippet, requires_confirmation=extract.requires_confirmation))
    return facts, issues


def observe_typed(pack: Pack, info: DocumentInfo) -> DocumentObservation:
    """Observation of one typed extraction."""
    grounded = grounded_values(info)
    facts, issues = ([], []) if info.document_type == "unknown" else facts_from_grounded(pack, info.document_type, grounded)
    return DocumentObservation(doc_type=info.document_type, grounded=grounded,
                               ambiguous_fields=list(info.ambiguous_fields),
                               issues=list(info.validation_issues) + issues, facts=facts,
                               info=info.model_dump(mode="json"))


def _typed_infos(path: Path, pages: list[TextPage], doc_type: str | None, processor: Callable,
                 bundle: Callable | None) -> list[DocumentInfo]:
    """The milestone-1 typed processor on these pages (its own classification when doc_type is None).

    `bundle` splits a passport PDF into identity and entry-stamp pages; it is used only when the whole file is
    read as one document (a split file already has one segment per document).
    """
    if doc_type:
        info = processor(path, pages=pages, document_type_hint=doc_type)
    else:
        info = processor(path, pages=pages)
    if bundle is not None and info.document_type in PASSPORT_BUNDLE_TYPES and path.suffix.lower() == ".pdf":
        return bundle(path, info)
    return [info]


def unknown_observation(pages: list[int], tied: list[str]) -> DocumentObservation:
    """Pages nothing could be recognised on: no facts; the user can choose the type and read them again."""
    issue = ("Could not tell which document this is" + (f" (it could be: {', '.join(tied)})" if tied else "")
             + ". Choose its type and read it again.")
    return DocumentObservation(doc_type="unknown", issues=[issue], pages=pages, found_by="none")


def generic_observation(pack: Pack, spec_type: str, pages: list[TextPage], backend: Backend | None,
                        found_by: str) -> DocumentObservation:
    """A pack document without a typed schema: MRZ and checked model proposals (src/document_processing/generic.py)."""
    generic = extract_generic(pages, pack.document(spec_type), pack, backend)
    from src.document_processing.segment import folded
    for mapping in pack.document(spec_type).extracts:
        matches = [(value, page.number, line.strip()) for label, value in mapping.heading_values.items()
                   for page in pages for line in page.text.splitlines() if folded(line) == folded(label)]
        for value, phrases in mapping.phrase_groups.items():
            for page in pages:
                if phrases and all(folded(phrase) in folded(page.text) for phrase in phrases):
                    lines = [line for line in page.text.splitlines() if any(folded(phrase) in folded(line) for phrase in phrases)]
                    if lines:
                        matches.append((value, page.number, "\n".join(lines)))
        distinct = {value for value, _, _ in matches}
        if len(distinct) > 1:
            generic.grounded.pop(mapping.source_field(), None)
            generic.issues.append(f"Conflicting printed values for {mapping.source_field()}; review the document.")
        elif len(distinct) == 1:
            value, number, quote = matches[0]
            name = mapping.source_field()
            generic.grounded[name] = GroundedValue(name=name, value=value, snippet=quote, page=number)
    facts, issues = facts_from_grounded(pack, spec_type, generic.grounded)
    if backend is None:
        issues.append("No language model available: only machine-readable values were read")
    return DocumentObservation(doc_type=spec_type, grounded=generic.grounded, issues=generic.issues + issues,
                               facts=facts, pages=sorted({page.number for page in pages}), found_by=found_by,
                               notes=generic.notes)


def read_part(path: Path, pages: list[TextPage], pack: Pack, segment: Segment, backend: Backend | None,
              processor: Callable, bundle: Callable | None, typed_pack: bool) -> list[DocumentObservation]:
    """Read one document of the upload with the right path for its type.

    `bundle` is None when the file was split: each part is then read with the type its evidence showed.
    When the whole file is one document, a typed document keeps the typed processor's own classification
    (milestone-1 behaviour, the regression oracle), unless the user chose the type.
    """
    numbers = [page.number for page in pages]
    if segment.doc_type is not None and segment.doc_type not in DOCUMENT_SCHEMAS:
        return [generic_observation(pack, segment.doc_type, pages, backend, segment.how)]
    if not typed_pack:
        return [unknown_observation(numbers, segment.tied)]
    trusted = segment.how == "user" or (bundle is None and segment.how in ("mrz", "title", "model"))
    hint = segment.doc_type if trusted else None
    observations = []
    for info in _typed_infos(path, pages, hint, processor, bundle):
        # A model citation may be wrong even when deterministic reconciliation
        # found the exact field on another page. Recheck against the actual input.
        from src.document_processing.evidence import snippet_in_source
        for field, quote in info.source_snippets.items():
            value = info.model_dump(mode="json").get(field)
            roles = {field, "name"} if field in {"holder_name", "applicant_name"} else {field}
            expected = str(value).lower() if isinstance(value, bool) else value
            verified = {e.page_number for e in info.source_evidence
                        if e.field in roles and e.normalized_value == expected and e.snippet == quote
                        and any(page.number == e.page_number and snippet_in_source(quote,page.text) for page in pages)}
            if len(verified) == 1 and value is not None and field not in info.ambiguous_fields:
                info.source_pages[field] = next(iter(verified))
                info.validation_issues = [issue for issue in info.validation_issues if issue not in {
                    f"{field}: source page could not be verified",
                    f"{field}: model source snippet not found or does not support the field; manual review needed"}]
        observation = observe_typed(pack, info)
        observation.pages = sorted(set(info.selected_pages) | {fact.page for fact in observation.facts if fact.page}) or numbers
        observation.found_by = segment.how if hint else "model"
        observations.append(complete_typed(observation, pack, pages, backend))
    return observations


def complete_typed(observation: DocumentObservation, pack: Pack, pages: list[TextPage],
                   backend: Backend | None) -> DocumentObservation:
    """Second pass for values the typed processor left out (not those it found ambiguous).

    The generic reader proposes them with a quote that code finds on the page; they are stored as values the
    user must confirm, because the typed processor's stricter label checks did not accept them.
    """
    spec = pack.document(observation.doc_type)
    if spec is None:
        return observation
    from_mrz, _ = mrz_grounded(pages, spec, pack)
    additional = {k:v for k,v in from_mrz.items() if k not in observation.grounded and k not in observation.ambiguous_fields}
    facts, issues = facts_from_grounded(pack, spec.doc_type, additional)
    observation.grounded.update(additional)
    observation.facts.extend(facts)
    observation.issues.extend(issues)
    if observation.doc_type in {"ikamet_application_form", "health_insurance_certificate"}:
        from src.document_processing.evidence import normalized, source_date
        import re
        printed = {}
        for page in pages:
            lines = [line.strip() for line in page.text.splitlines() if line.strip()]
            for index, line in enumerate(lines):
                text = " ".join(normalized(line.strip()).split())
                key = value = None
                if observation.doc_type == "ikamet_application_form":
                    if (re.search(r"(?<![a-z0-9.-])e-ikamet\.goc\.gov\.tr(?=/|\s|$)", text)
                            or re.fullmatch(r"declaration for short[ -]term residence permit registration form", text)):
                        key,value = "application_channel","https://e-ikamet.goc.gov.tr/"
                    label = r"(?:registration date|application date|date of application|basvuru tarihi|muracaat tarihi|kayit tarihi|date of registration)"
                    match = re.fullmatch(rf"\(?{label}\)?(?:\s*[/(-]\s*{label}\)?)?\s*:?\s*(.*)", text)
                    if match:
                        raw = match.group(1)
                        if not raw and index + 1 < len(lines):
                            raw = lines[index + 1]
                            line += "\n" + raw
                            if re.fullmatch(rf"\(?{label}\)?", normalized(raw)) and index + 2 < len(lines):
                                raw = lines[index + 2]
                                line += "\n" + raw
                        raw = re.sub(r"\s+\d{1,2}:\d{2}(?::\d{2})?$", "", raw.strip())
                        key,value = "application_date",source_date(raw)
                elif re.fullmatch(r"(?:private health insurance(?: policy| certificate)?|ozel saglik sigortasi(?: policesi)?)",text):
                    key,value = "insurance_evidence_type","private_health_insurance"
                if value and pack.field(key):
                    printed.setdefault(key, []).append((value, page.number, line))
        for key, matches in printed.items():
            if len({m[0] for m in matches}) == 1:
                value, number, quote = matches[0]
                observation.facts.append(FactProposal(field=key,value=coerce_fact(pack,key,value),from_field=key,page=number,
                                                      snippet=quote,requires_confirmation=True))
    if backend is None:
        return observation
    have = {fact.from_field for fact in observation.facts} | set(observation.ambiguous_fields)
    wanted = [extract.source_field() for extract in spec.extracts if extract.source_field() not in have]
    if not wanted:
        return observation
    if observation.doc_type == "health_insurance_certificate":
        wanted = [e.source_field() for e in spec.extracts if e.field in (*spec.review_fields, "holder_name") and e.source_field() in wanted]
        if not wanted:
            return observation
        chunks = document_processor.select_chunks(pages, observation.doc_type)
        # A selected chunk can start beyond the policy summary. Keep the page
        # numbers and permit both bounded batches when a field spans pages.
        generic = extract_generic(chunks, spec, pack, backend, only=wanted)
    else:
        generic = extract_generic(pages, spec, pack, backend, only=wanted)
    extra, issues = facts_from_grounded(pack, spec.doc_type, generic.grounded)
    known = {fact.field for fact in observation.facts}
    extra = [fact.model_copy(update={"requires_confirmation": True}) for fact in extra if fact.field not in known]
    if extra:
        observation.notes.append(f"{len(extra)} more values read with a quote from the page; please confirm them.")
    observation.notes += [note for note in generic.notes if note.startswith("Read again")]   # the reflection round
    observation.facts += extra
    observation.grounded.update({name: value for name, value in generic.grounded.items() if name not in observation.grounded})
    observation.issues += issues
    return observation


def vision_ready(backend: Backend | None) -> bool:
    """The vision model is switched on and the backend can show it images."""
    return VISION_ENABLED and backend is not None and hasattr(backend, "see")


def name_from_image(path: Path, pages: list[TextPage], pack: Pack, backend: Backend | None,
                    unknown: DocumentObservation) -> DocumentObservation:
    """A picture nothing printed on it could name: the vision model chooses among the pack's documents.

    Every value of a document named this way waits for the user's confirmation.
    """
    pictures = [page for page in pages if page.ocr]
    if not pictures or not vision_ready(backend):
        return unknown
    read = read_image(backend, pack, path, pictures[0], pack.procedure.documents)
    if read.doc_type is None:
        unknown.issues += read.issues
        return unknown
    facts, issues = facts_from_grounded(pack, read.doc_type, {**read.to_confirm, **read.checked})
    facts = [fact.model_copy(update={"requires_confirmation": True}) for fact in facts]
    return DocumentObservation(doc_type=read.doc_type, grounded={**read.to_confirm, **read.checked},
                               issues=read.issues + issues, facts=facts, pages=[page.number for page in pages],
                               found_by="vision",
                               notes=["Recognised from the image by the vision model: check the type and confirm the values."])


def fill_from_image(observation: DocumentObservation, path: Path, pages: list[TextPage], pack: Pack,
                    backend: Backend | None) -> DocumentObservation:
    """Values still missing on a picture: the vision model reads them, code compares them with the OCR text."""
    spec = pack.document(observation.doc_type)
    pictures = [page for page in pages if page.ocr]
    if spec is None or not pictures or not vision_ready(backend):
        return observation
    have = {fact.from_field for fact in observation.facts} | set(observation.ambiguous_fields)
    wanted = [extract.source_field() for extract in spec.extracts if extract.source_field() not in have]
    if not wanted:
        return observation
    read = read_image(backend, pack, path, pictures[0], [spec], wanted, known_type=spec.doc_type)
    checked, issues = facts_from_grounded(pack, spec.doc_type, read.checked)
    unsure, more = facts_from_grounded(pack, spec.doc_type, read.to_confirm)
    unsure = [fact.model_copy(update={"requires_confirmation": True}) for fact in unsure]
    known = {fact.field for fact in observation.facts}
    added = [fact for fact in checked + unsure if fact.field not in known]
    if added:
        observation.notes.append(f"{len(added)} values read from the image by the vision model"
                                 + (f"; {len(unsure)} to confirm." if unsure else ", matching the OCR text."))
    observation.facts += added
    observation.issues += read.issues + issues + more
    return observation


def look_at_pictures(observation: DocumentObservation, path: Path, pages: list[TextPage], pack: Pack,
                     backend: Backend | None) -> DocumentObservation:
    """The vision model's part: name an unrecognised picture, or complete a recognised one."""
    if observation.doc_type == "unknown":
        return name_from_image(path, pages, pack, backend, observation)
    return fill_from_image(observation, path, pages, pack, backend)


def find_documents(pages: list[TextPage], pack: Pack, doc_type: str | None, backend: Backend | None) -> list[Segment]:
    """The user's choice (the whole file is that document), or the documents the pages show."""
    if doc_type is not None:
        return [Segment(doc_type=doc_type, pages=[page.number for page in pages], how="user")]
    return segment_pages(pages, pack, backend)


def typed_options(backend: Backend | None) -> dict:
    """Extra arguments of the typed processor: the cloud model and a whole-document budget, or none (local)."""
    if not is_cloud_backend(backend):
        return {}
    return {"backend": backend, "max_context_chars": CLOUD_DOCUMENT_MAX_INPUT_CHARS}


def is_mrz(snippet: str | None) -> bool:
    """A machine-readable-zone line ("P<ITA...<<"): its values were checked by their check digits (mrz.py)."""
    return bool(snippet) and "<<" in snippet


def confirm_cloud_readings(observations: list[DocumentObservation], pages: list[TextPage],
                           transcriber: CloudTranscriber | None) -> None:
    """Values read from a scan or photo that the cloud model transcribed wait for the user's confirmation.

    The quote of such a value is checked against the model's own transcription, so code has no independent reading
    to compare with (seen live with GPT, 2026-11-28: "deniz" stored as the full name on an ID-card photo). MRZ values
    keep their status: code checked their digits. Pages the local OCR read (the model failed) are not affected.
    """
    if transcriber is None:
        return
    cloud_pages = {page.number for page in pages if page.ocr} - set(transcriber.failed)
    for observation in observations:
        changed = 0
        for index, fact in enumerate(observation.facts):
            on_cloud_page = fact.page in cloud_pages if fact.page is not None else bool(set(observation.pages) & cloud_pages)
            if on_cloud_page and not fact.requires_confirmation and not is_mrz(fact.snippet):
                observation.facts[index] = fact.model_copy(update={"requires_confirmation": True})
                changed += 1
        if changed:
            observation.notes.append(f"{changed} values read by the cloud model from a scan or photo: please confirm "
                                     "them (there is no second, independent reading to compare with).")


def reading_notes(observations: list[DocumentObservation], transcriber: CloudTranscriber | None) -> None:
    """Tell the user which pages the cloud model could not transcribe (the local OCR read them instead)."""
    note = transcriber.note() if transcriber else ""
    if not note:
        return
    for observation in observations:
        observation.notes.append(note)


def extract_file(path: str | Path, pack: Pack, doc_type: str | None = None, backend: Backend | None = None,
                 processor: Callable | None = None, bundle: Callable | None = None,
                 only_pages: list[int] | None = None) -> ExtractionResult:
    """Extract one file: find the documents in it, then read each one. Never raises for document or model problems."""
    path = Path(path)
    options = typed_options(backend)
    processor = processor or partial(document_processor.process_document, **options)
    typed_pack = any(spec.doc_type in DOCUMENT_SCHEMAS for spec in pack.procedure.documents)
    if doc_type is not None and pack.document(doc_type) is None:
        return ExtractionResult(error=f"Unknown document type {doc_type!r} for procedure {pack.id}")
    transcriber = CloudTranscriber(backend) if is_cloud_backend(backend) else None
    try:
        read = extract_pages(path, transcriber.read) if transcriber else extract_pages(path)
        if any("SANDBOX / DEMO" in page.text and "NOT AN OFFICIAL APPLICATION" in page.text for page in read):
            return ExtractionResult(error="This practice PDF cannot serve as official application evidence.")
        pages = [page for page in read if not only_pages or page.number in only_pages]
        if not pages:
            return ExtractionResult(error=f"The file has none of the pages {only_pages}")
        bundle = bundle or partial(document_processor.process_passport_pages, pages=pages, **options)
        segments = find_documents(pages, pack, doc_type, backend)
        split = len(segments) > 1
        observations = []
        for segment in segments:
            part = [page for page in pages if page.number in segment.pages]
            for observation in read_part(path, part, pack, segment, backend, processor, None if split else bundle, typed_pack):
                observations.append(look_at_pictures(observation, path, part, pack, backend))
    except EXTRACTION_ERRORS as error:
        return ExtractionResult(error=str(error))
    confirm_cloud_readings(observations, read, transcriber)
    reading_notes(observations, transcriber)
    return ExtractionResult(observations=observations)


def _row(document, observation: DocumentObservation | None) -> ExtractedDocumentRow:
    facts = [ExtractedFactRow(field=f.field, value=str(f.value), needs_confirmation=f.requires_confirmation)
             for f in (observation.facts if observation else [])]
    issues = (observation.issues if observation else [document.processing_error or ""])[:5]
    return ExtractedDocumentRow(doc_id=document.doc_id, doc_type=document.doc_type, status=document.status,
                                facts=facts, issues=[issue for issue in issues if issue])


def run(args: ExtractDocumentInput, ctx: ToolContext) -> ExtractDocumentOutput:
    """Registered tool: extract an uploaded document and store its observations and facts."""
    pack = require_pack(ctx)
    document = ctx.store.get_document(ctx.user_id, args.doc_id)
    if document is None or document.status == "deleted":
        raise ToolError(f"No uploaded document {args.doc_id!r}")
    result = extract_file(document.file_path, pack, args.doc_type, backend=ctx.backend, only_pages=args.pages)
    saved = service.store_extraction(ctx.store, pack, ctx.user_id, args.doc_id, result)
    observations = result.observations or [None]
    rows = [_row(doc, obs) for doc, obs in zip(saved, observations)]
    # Report the same operative pending state that Next Step sees, including
    # inventory-derived presence and previously reviewed source corrections.
    pending = {(f.source_ref, f.field) for f in ctx.view().unconfirmed}
    for row in rows:
        for fact in row.facts:
            fact.needs_confirmation = (row.doc_id, fact.field) in pending
    return ExtractDocumentOutput(documents=rows, error=result.error)


SPEC = ToolSpec(
    name="extract_document",
    description="Read an uploaded document and store the values it really shows (with page and quote) as facts. "
                "Use it for documents with status 'pending' in read_twin.",
    input_model=ExtractDocumentInput, output_model=ExtractDocumentOutput, fn=run, kind="read")
