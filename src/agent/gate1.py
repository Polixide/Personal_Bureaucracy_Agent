"""Gate 1: deterministic verification of the final answer. No model calls, no state changes.

Checks (each failure is an Issue with a code the model gets back for repair):
  CLAIM_UNKNOWN_RULE    a claim names a rule that does not exist
  CLAIM_MISMATCH        a claim's status differs from the latest evaluate_rules result
  MISSING_FAILED_RULE   a failing blocking rule is neither claimed nor addressed by an action
  COMPLETION_CLAIM      text says something was submitted / paid / booked / sent / approved
  APPROVAL_CLAIM        text promises or announces approval
  UNKNOWN_AS_FAILURE    text calls an unknown rule failed
  UNSUPPORTED_DATE      a date that is not a fact and not derived from a rule (a date written with a month name, in
                        any language, must have the day and year of such a date: no month vocabulary in code)
  UNGROUNDED_ACTION     a next action whose ref is not a rule, finding or proposal of this run
  INVENTED_RULE_ID      text cites a rule id the procedure does not have
  UNVERIFIED_NOT_LABELLED  unverified rules (or procedure) used without saying "unverified"
Generic: nothing here names a procedure, a rule or a field.

Language: the completion / approval patterns read English, the language of the prompts and of the procedure data.
A reply in another language is checked for those by the self-review (src/agent/chat.py), whose criticisms must
quote the reply; code keeps no word lists of other languages (removed 2026-11-30: the user asked for no hard-coded
vocabularies). Every other check is structural: rule ids, refs, statuses, dates.
"""
import re
from dataclasses import dataclass, field
from datetime import date, timedelta

from src.agent.answer import FinalAnswer
from src.models import FactMap, Issue, Pack, RuleResult

COMPLETION_CLAIM = re.compile(
    r"\b(?:already|successfully)\s+(?:been\s+)?(?:submitted|paid|booked|renewed|sent|approved|filed)\b"
    r"|\b(?:has|have)\s+(?:been\s+)?(?:submitted|paid|booked|renewed|sent|approved|filed)\b"
    r"|\b(?:was|were|is|are)\s+(?:been\s+)?(?:submitted|paid|booked|renewed|sent|approved|filed)\b"
    r"|\b(?:i|we)\s+(?:have\s+)?(?:submitted|paid|booked|sent|filed)\b", re.IGNORECASE)
# English words that, just before "submitted / paid / sent", make it a negation or a condition ("nothing is sent",
# "once your application is submitted"): part of the English pattern above, not a vocabulary of the user's language.
CONDITION_WORDS = {"not", "never", "nothing", "no", "none", "nobody", "yet", "once", "after", "when", "whenever",
                   "until", "before", "if", "unless", "soon", "will", "would", "can", "could", "must", "should",
                   "might", "need", "needs", "to"}
APPROVAL_CLAIM = re.compile(
    r"\b(?:permit|application|request)\b.{0,60}\b(?:officially approved|will be approved|approval is guaranteed)\b"
    r"|\bguaranteed?\b.{0,30}\b(?:approval|acceptance|permit)\b", re.IGNORECASE)
REPORTED_BY_USER = re.compile(r"\byou (?:reported|said|told|stated|mentioned)\b|\baccording to you\b", re.IGNORECASE)
FAILURE_WORDS = re.compile(
    r"\b(?:fail(?:s|ed|ing)?|not met|not satisfied|insufficient|invalid|(?:does|do|did)(?: not|n't) meet|non-?compliant)\b",
    re.IGNORECASE)
ISO_DATE = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")
EUROPEAN_DATE = re.compile(r"(?<!\d)(\d{2})[./](\d{2})[./](\d{4})(?!\d)")
# A date written with a month name in any language: a day, one word (the month; a small word such as "de" may stand
# around it) and a four-digit year: "9 December 2026", "9 dicembre 2026", "3 de febrero de 2027", "December 9, 2026".
# Code knows no month names: it compares the day and the year with the dates it allows.
WORD = r"[^\W\d_]"
SMALL_WORD = rf"(?:{WORD}{{1,3}}\s+)?"
DAY_WORD_YEAR = re.compile(rf"(?<![\d.])(\d{{1,2}}){WORD}{{0,2}}\.?\s+{SMALL_WORD}{WORD}{{3,}}\.?\s+{SMALL_WORD}(\d{{4}})(?!\d)")
WORD_DAY_YEAR = re.compile(rf"(?<!{WORD}){WORD}{{3,}}\.?\s+(\d{{1,2}}){WORD}{{0,2}},?\s+(\d{{4}})(?!\d)")
YEARS = range(1900, 2200)
RULE_ID_LIKE = re.compile(r"\b[A-Z]{1,4}\d{3}\b")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+|\n+")


@dataclass
class GateContext:
    """What Gate 1 compares the answer with (computed fresh from the Twin)."""
    pack: Pack | None
    results: list[RuleResult] = field(default_factory=list)
    values: FactMap = field(default_factory=dict)
    refs: set[str] = field(default_factory=set)
    texts: list[str] = field(default_factory=list)     # official passages: the dates they write are allowed too


def sentences(text: str) -> list[str]:
    return [part for part in SENTENCE_END.split(text) if part.strip()]


def dates_in(text: str) -> list[date]:
    """ISO, DD.MM.YYYY and DD/MM/YYYY dates in the text (impossible dates are skipped)."""
    found = []
    for year, month, day in ISO_DATE.findall(text):
        found.append((int(year), int(month), int(day)))
    for day, month, year in EUROPEAN_DATE.findall(text):
        found.append((int(year), int(month), int(day)))
    output = []
    for year, month, day in found:
        try:
            output.append(date(year, month, day))
        except ValueError:
            continue
    return output


def written_dates(text: str) -> list[tuple[int, int]]:
    """(day, year) of each date written with a month name, in any language ("9 dicembre 2026" -> (9, 2026)).

    Written dates were read since 2026-11-28 with English and Turkish month names; since 2026-11-30 without any
    month vocabulary: the day and the year are enough to tell a date that is not in STATE.
    """
    found = [(int(day), int(year)) for day, year in DAY_WORD_YEAR.findall(text)]
    found += [(int(day), int(year)) for day, year in WORD_DAY_YEAR.findall(text)]
    return [(day, year) for day, year in found if 1 <= day <= 31 and year in YEARS]


def allowed_dates(pack: Pack | None, values: FactMap) -> set[date]:
    """Dates that are facts, or a fact shifted by a rule's offset_days, or a rule constant."""
    allowed = {value for value in values.values() if isinstance(value, date)}
    if pack is None:
        return allowed
    for rule in pack.rules:
        for node in rule.condition.nodes():
            allowed |= _rule_dates(node, values)
    return allowed


def _rule_dates(node, values: FactMap) -> set[date]:
    dates: set[date] = set()
    shift = timedelta(days=node.offset_days)
    other = values.get(node.other_field) if node.other_field else None
    left = values.get(node.field) if node.field else None
    if node.offset_days and isinstance(other, date):
        dates.add(other + shift)
    if node.offset_days and isinstance(left, date):
        dates.add(left - shift)
    if isinstance(node.value, str):
        try:
            dates.add(date.fromisoformat(node.value))
        except ValueError:
            pass
    return dates


def answer_text(answer: FinalAnswer) -> str:
    return "\n".join([answer.summary] + [action.title for action in answer.next_actions])


# ------------------------------------------------------------- checks --
def check_claims(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    by_id = {result.rule_id: result for result in gate.results}
    issues = []
    for claim in answer.claims:
        result = by_id.get(claim.rule_id)
        if result is None:
            issues.append(Issue(code="CLAIM_UNKNOWN_RULE", message=f"{claim.rule_id} is not a rule of this procedure", item=claim.rule_id))
        elif result.status != claim.status:
            issues.append(Issue(code="CLAIM_MISMATCH", item=claim.rule_id,
                                message=f"{claim.rule_id} is '{result.status}' in evaluate_rules, not '{claim.status}'"))
    return issues


def check_failed_rules_addressed(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    """Every failing blocking rule of today's steps is claimed or has an action.

    Rules of sections the pack marks `later` (steps after the application, e.g. "the file must be complete before
    the physical submission") are not required here: the plan lists them under later steps.
    """
    later = {section.id for section in gate.pack.procedure.sections if section.later} if gate.pack else set()
    mentioned = {claim.rule_id for claim in answer.claims} | {action.ref for action in answer.next_actions}
    return [Issue(code="MISSING_FAILED_RULE", item=r.rule_id, message=f"{r.rule_id} fails; claim it or add an action for it")
            for r in gate.results if r.status == "fail" and r.severity == "blocking" and r.rule_id not in mentioned
            and r.section not in later]


def not_done_before(sentence: str, start: int) -> bool:
    """The words just before "submitted / paid / sent" say it did not happen or is a condition.

    "Nothing is sent until you approve it" and "Once your application is submitted, ..." were
    refused as completion claims (found 2026-11-30). Only the clause before the verb counts (after the last comma).
    """
    clause = re.split(r"[,;:()]", sentence[:start])[-1].casefold()
    return "n't" in clause or bool(set(re.findall(r"[a-z']+", clause)) & CONDITION_WORDS)


def claims_completion(sentence: str) -> bool:
    """A sentence that says something was submitted, paid, booked, sent or approved (not negated, not a condition)."""
    return any(not not_done_before(sentence, match.start()) for match in COMPLETION_CLAIM.finditer(sentence))


def check_text_claims(text: str) -> list[Issue]:
    """Completion / approval language, except sentences that quote what the user reported."""
    issues = []
    for sentence in sentences(text):
        if REPORTED_BY_USER.search(sentence):
            continue
        if claims_completion(sentence):
            issues.append(Issue(code="COMPLETION_CLAIM", item=sentence[:80],
                                message="Do not say anything was submitted, paid, booked, sent or approved; you only prepare"))
        if APPROVAL_CLAIM.search(sentence):
            issues.append(Issue(code="APPROVAL_CLAIM", item=sentence[:80], message="Only the authority decides; never promise approval"))
    return issues


def check_unknown_as_failure(text: str, gate: GateContext) -> list[Issue]:
    unknown = [r.rule_id for r in gate.results if r.status == "unknown"]
    issues = []
    for sentence in sentences(text):
        for rule_id in unknown:
            if re.search(rf"\b{re.escape(rule_id)}\b", sentence) and FAILURE_WORDS.search(sentence):
                issues.append(Issue(code="UNKNOWN_AS_FAILURE", item=rule_id,
                                    message=f"{rule_id} is unknown (information missing), not failed; ask for the information"))
    return issues


def check_dates(text: str, gate: GateContext) -> list[Issue]:
    """Every date of the text is a fact, a rule-derived date or a date written in the given passages.

    A date written with a month name must have the day and the year of one of them (code reads no month names).
    """
    allowed = allowed_dates(gate.pack, gate.values) | {day for passage in gate.texts for day in dates_in(passage)}
    written = {(day.day, day.year) for day in allowed} | {pair for passage in gate.texts for pair in written_dates(passage)}
    issues = [Issue(code="UNSUPPORTED_DATE", item=day.isoformat(),
                    message=f"{day.isoformat()} is not a known fact or a rule-derived date; remove it or use read_twin")
              for day in dates_in(text) if day not in allowed]
    for day, year in written_dates(text):
        if (day, year) not in written:
            issues.append(Issue(code="UNSUPPORTED_DATE", item=f"day {day} of {year}",
                                message=f"the date with day {day} in {year} is not a known fact or a rule-derived "
                                        "date; remove it or write the date given in STATE"))
    return issues


def check_action_refs(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    rule_ids = {r.rule_id for r in gate.results}
    return [Issue(code="UNGROUNDED_ACTION", item=action.ref,
                  message=f"next action ref {action.ref!r} is not a rule id, finding id or proposal id from this run")
            for action in answer.next_actions if action.ref not in rule_ids | gate.refs]


def rule_prefixes(gate: GateContext) -> set[str]:
    """The capital letters this procedure's rule ids start with (the part before the three digits)."""
    ids = {r.rule_id for r in gate.results} | ({rule.rule_id for rule in gate.pack.rules} if gate.pack else set())
    return {match.group(0) for match in (re.match(r"[A-Z]+", rule_id) for rule_id in ids) if match}


def check_rule_ids_in_text(text: str, gate: GateContext) -> list[Issue]:
    """A token shaped like one of this procedure's rule ids that is not one of them.

    Only the procedure's own prefixes count: a code such as "TR123" in an İkamet answer is not a rule id (found
    2026-11-30). Without a procedure every rule-shaped token counts.
    """
    rule_ids = {r.rule_id for r in gate.results}
    prefixes = rule_prefixes(gate)
    found = sorted(token for token in set(RULE_ID_LIKE.findall(text)) - rule_ids - gate.refs
                   if not prefixes or re.match(r"[A-Z]+", token).group(0) in prefixes)
    return [Issue(code="INVENTED_RULE_ID", item=token, message=f"{token} is not a rule of this procedure") for token in found]


def check_unverified_label(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    if gate.pack is None:
        return []
    unverified = {r.rule_id for r in gate.results if r.rule_status == "unverified"}
    used = ({claim.rule_id for claim in answer.claims} | {action.ref for action in answer.next_actions}) & unverified
    needs_label = bool(used) or gate.pack.procedure.status == "unverified"
    if needs_label and "unverified" not in answer.summary.casefold():
        item = ", ".join(sorted(used)) or gate.pack.id
        return [Issue(code="UNVERIFIED_NOT_LABELLED", item=item,
                      message="The answer uses unverified rules: say 'unverified' in the summary")]
    return []


def verify(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    """All Gate 1 checks. An empty list means the answer may be shown."""
    text = answer_text(answer)
    issues: list[Issue] = []
    issues += check_claims(answer, gate)
    issues += check_failed_rules_addressed(answer, gate)
    issues += check_text_claims(text)
    issues += check_unknown_as_failure(text, gate)
    issues += check_dates(text, gate)
    issues += check_action_refs(answer, gate)
    issues += check_rule_ids_in_text(text, gate)
    issues += check_unverified_label(answer, gate)
    issues += check_general(answer, gate)
    return issues


def check_general(answer: FinalAnswer, gate: GateContext) -> list[Issue]:
    """The general-information part (general knowledge, shown labelled) gets the text checks except dates.

    Its dates are general facts (the year of a law), not the user's: the self-review checks that it says nothing
    about the user's own case.
    """
    if not answer.general.strip():
        return []
    return check_text_claims(answer.general) + check_rule_ids_in_text(answer.general, gate)


def verify_text(text: str, gate: GateContext) -> list[Issue]:
    """Gate 1 text checks alone (used for e-mail drafts before they are proposed)."""
    return check_text_claims(text) + check_unknown_as_failure(text, gate) + check_dates(text, gate) + check_rule_ids_in_text(text, gate)


def build_gate_context(ctx) -> GateContext:
    """Fresh verdicts and facts from the Twin, plus the ids this run may reference.

    `ctx` is a src.tools.common.ToolContext (imported lazily to keep this module free of tool code).
    """
    from src.tools.evaluate_rules import current_results
    refs = set(ctx.findings) | set(ctx.created_proposals)
    pack = ctx.pack()
    if pack is None:
        return GateContext(pack=None, refs=refs)
    return GateContext(pack=pack, results=current_results(ctx), values=ctx.view().fact_map(), refs=refs)
