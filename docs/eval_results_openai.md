# Evaluation results (2026-11-28)

- Mode: live; models: gpt-6.1-terra, effort low (OpenAI, cloud) / bge-m3; k = 1 runs per scenario.
- A = static checklist, B = single LLM (no state/rules/tools), D = orchestrator + ReAct workers + Gate 1.
- Offline D measures the pipeline with a rule-following scripted policy, not model quality.
- pass^k: scenarios where all k runs succeed; pass@k: chance that at least one of k runs succeeds. Tokens and cost come from the providers' usage reports (n/a offline or without a price).
- reflection_recovery_rate: answers refused by Gate 1 that the model then repaired (not the fallback).
- unknown_kept_rate: expected-unknown rules still called unknown (never guessed); fail_recall: failing rules the answer reports.

| system | runs | verdict_accuracy | unknown_kept_rate | fail_recall | date_errors | invented | valid_answer_rate | pass^k | pass@k | avg_llm_calls | avg_seconds | p95_seconds | avg_tokens | cost_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 7 | 0.829 | 0.0 | 0.0 | 0 | 0 | 0.571 | 1/7 | 0.143 | 0.0 | 0.007 | 0.009 | n/a | n/a |
| B | 7 | 0.829 | 0.0 | 0.0 | 0 | 0 | 0.429 | 1/7 | 0.143 | 1.0 | 3.488 | 5.473 | 987 | $0.0111 |
| D | 7 | 0.876 | 0.133 | 1.0 | 0 | 0 | 1.0 | 6/7 | 0.857 | 7.0 | 14.37 | 35.675 | 17,794 | $0.1395 |

## Agent behaviour (D)

| valid_tool_call_rate | avg_steps | loops_detected | fallback_rate | human_review_rate | gate1_first_rejections | gate1_issues_caught | reflection_recovery_rate |
|---|---|---|---|---|---|---|---|
| 1.0 | 4.71 | 0 | 0.0 | 0.0 | 0 | 0 | n/a |

## Procedure identification (D)

| scenario_id | expected | selected | status | ok |
|---|---|---|---|---|
| G01-first-ikamet | ikamet_first | ikamet_first | needs_user_input | True |
| G02-no-procedure | None | None | answered | True |
| G03-other-wording | ikamet_first | ikamet_first | needs_user_input | True |
| G08-first-or-renewal-is-ambiguous | None | None | answered | True |

## Memory across sessions (Twin closed and reopened; offline policy)

- 10/10 checks passed

## Scenarios where D failed

- 07-unknown-information: planning (gate: passed, accuracy 0.133)
