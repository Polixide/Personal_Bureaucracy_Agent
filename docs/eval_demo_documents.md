# Demo documents check (2026-11-30)

Command: `python -m eval.demo_documents`, then `python -m eval.document_eval --label "demo check, qwen3:4b + qwen3-vl:2b, Apple M5 Pro" --out docs/eval_demo_documents.md` (local models only). Total run time 58 s.


## demo check, qwen3:4b + qwen3-vl:2b, Apple M5 Pro

| file | kind | documents | correct (to confirm) | wrong | not read | seconds |
|---|---|---|---|---|---|---|
| D01-student-text | text | 1/1 | 5 (1) | 0 | 2 | 3.7 |
| D02-policy-values-on-page-2 | text | 1/1 | 5 | 0 | 1 | 3.0 |
| D03-insurance-scan | scan | 1/1 | 6 | 0 | 0 | 6.4 |
| D04-card-fee-text | text | 1/1 | 2 | 0 | 1 | 2.4 |
| D05-student-and-insurance-in-one-pdf | multi | 2/2 | 10 (1) | 0 | 3 | 5.7 |
| D06-kimlik-card-text | text | 1/1 | 2 | 1 | 0 | 2.7 |
| D07-kimlik-card-photo | photo | 1/1 | 2 | 1 | 0 | 8.8 |
| D08-kimlik-card-and-fee-in-one-pdf | multi | 2/2 | 3 | 1 | 0 | 3.1 |
| D09-nufus-and-fee-scanned-together | multi | 2/2 | 2 | 0 | 0 | 8.9 |
| D10-passport-norway-scan | reference | 1/1 | 3 | 0 | 0 | 2.7 |
| D11-passport-germany-scan | reference | 1/1 | 3 | 0 | 0 | 1.6 |
| D12-passport-and-student-in-one-pdf | multi | 2/2 | 8 (1) | 0 | 2 | 4.3 |
| D13-entry-stamp-photo | reference | 1/1 | 0 | 0 | 2 | 3.0 |

documents found: 17/17 · values read correctly: 0.785 · of which to confirm: 3 · values read wrong: 3 · of which believed (not shown for confirmation): 0 · values not read: 11 · seconds per file: 4.3 · tokens per file: 1688 · estimated cloud cost: n/a

Values read wrong:
- D06-kimlik-card-text: holder_name: read 'ornek<<deniz', expected 'deniz ornek' (shown for confirmation)
- D07-kimlik-card-photo: holder_name: read 'deniz', expected 'deniz ornek' (shown for confirmation)
- D08-kimlik-card-and-fee-in-one-pdf: holder_name: read 'ornek<<deniz', expected 'deniz ornek' (shown for confirmation)
