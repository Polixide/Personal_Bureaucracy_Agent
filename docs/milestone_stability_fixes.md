# Milestone stability fixes

Final local verification, 1 December 2026. Branch `fix/milestone-stability`, based on `8c33aa9016570812711776e2b0c659031e13554e`. All 13 implementation tasks are complete. The previously missed Confirm button worked in the focused recheck and in the complete regression suite. This closing pass changed only this handoff.

## Task audit

| Task | Status | Root cause and implemented fix |
|---|---|---|
| 1. Select a procedure | Completed | Home relied on conversational selection. The user can now choose any installed pack explicitly. The choice persists in the Twin, chat stays available and example prompts enter the existing chat handler once. |
| 2. Read long insurance policies | Completed | Repetitive contract pages could displace the policy summary from the short context used for both the model and grounding. The first chunk is retained and deterministic insurance evidence checks cover all extracted pages, including OCR text. The model still gets bounded chunks. A targeted secondary extraction batch can recover missing important fields. The one- and 16-page synthetic policies give the same coverage dates and source page. |
| 3. Act on incomplete readings | Completed | A recognized document could look complete with important fields absent. Passport and insurance profiles now declare review fields. The briefing makes a missing field actionable against its document, ahead of unrelated uploads. Confirmations supplement the reading with a separate source-linked user fact. |
| 4. Distinguish readiness and progress | Completed | The progress rail inferred completion from passing prerequisites. The first-İkamet stages now specify real completion facts. The separate practice stage stays off the official rail. Independent preparation can continue while an external step is pending. |
| 5. Sabancı off-campus address | Completed | R017 lacked the institutional exchange-student route. It now accepts the statement with a water or gas bill for the same confirmed address. Existing alternatives remain. Derived document counts for R020/R026 include the bill on this path. R030 remains a distinct, unverified property-ownership rule. The briefing can request the outstanding document and RAG indexes the sanitized institutional source. |
| 6. Correct a document fact | Completed | The editor/card could show an earlier observation after correction and a plan cache keyed mainly on steps could retain old context. Display and review now use the effective value from that source. The planner cache includes the briefing. History and conflicts between independent sources remain available. |
| 7. Correct a manual answer | Completed | The external outcome entry lacked an explicit correction choice. Details now lets the user correct a previously recorded case value through persistent conflict resolution, alongside the existing real-world outcome mechanism. |
| 8. Use the registered tools | Completed | The chat model had tools but lacked case-specific guidance for assisted preparation. It receives the relevant stage, missing inputs and form ID. It can offer simulation and PDF preparation alongside checklist, calendar and draft-email tools. The worksheet uses the same registry and approval mechanism. Live model selection quality remains to be sampled. |
| 9. Passport issue date | Completed | The canonical field and extraction mapping were missing. A labelled issue date now flows through the passport schema, evidence, review and PDF. Ambiguous or absent readings stay unresolved. The issue/expiry chronology is checked. MRZ data can supplement supported identity fields and cannot establish the issue date. |
| 10. Guided e-İkamet practice | Completed | Official-stage prerequisites could require the outcome the user wanted to prepare. A pack-defined preparation stage checks applicable rules, required personal/contact/passport/stay fields, acknowledgement and date order. Users can upload an existing official form or prepare a prefilled worksheet. Simulation, proposal, approval and PDF export are distinct events. Changed facts invalidate a pending export. |
| 11. Classify by content and keep addresses clean | Completed | The requested upload slot could force document type. Normal uploads now use content classification and report a mismatch while retaining the outstanding request. Address/utility mappings use document evidence. Generic multiline extraction filters whole-line scanner and pagination marks while retaining the original snippet. Manual re-reading remains available. |
| 12. Optional insurance identity number | Completed | Insurance does not require a visible passport number. Its actionable review fields and secondary extraction focus on policy, insurer and coverage. Redaction alone leaves passport evidence to the passport workflow. |
| 13. Ask relevant questions | Completed | Missing rule inputs were offered even when premature or already covered. Pack-specific applicability controls defer conditional fee/declaration and exemption questions. The briefing reuses known values, recognized documents and receipt evidence. An unresolved declaration remains unresolved in the full rule check. |

## Guided workflow and safety verification

The focused pytest run covered the Streamlit Confirm control, the registered sandbox/export tools, existing address alternatives, water and gas acceptance, electricity and address mismatch rejection, missing match evidence and retrieval of the institutional email on a fresh index. **30 passed, 17 warnings in 24.51 s.** The Confirm test clicked the actual AppTest widget, reran the page and read back the confirmed fact from SQLite.

An additional scripted Streamlit AppTest used a disposable SQLite case with synthetic facts. It selected **No** for prior online completion, submitted an incomplete worksheet, saw the missing parental-name warning, supplied the value and retried. The app selected `simulate_submission` and `fill_pdf` through the existing worksheet path. Approve and Deny appeared. Clicking Approve produced a local file and one Download control. The official completion fact remained absent. This exercise used seeded facts and Streamlit's test harness. Passport extraction and model-directed chat are separate verification paths.

The sandbox integration regression also changed a fact after the proposal, checked that approval was blocked, re-simulated, checked that the old proposal was still blocked and approved a fresh proposal. Re-uploading the synthetic PDF as official evidence was refused. Template inspection found all 24 mapped widgets across three pages and the nonofficial notice on each page.

For a statement-only synthetic Twin, the rule assessment returned R017 unknown and the briefing requested only the utility bill among address documents. Selection of the off-campus route raised the required document count. The paired-document tests exercise extraction, identical addresses, Twin projection and rule evaluation together. Completeness counts record document presence. R017 independently assesses evidence suitability. The source is the Sabancı ISS communication of 1 October 2026 for off-campus exchange students. Its sanitized local snapshot has a content hash and no public URL.

## Regression and evaluation record

| Evidence | Result |
|---|---|
| Original release, complete pytest suite (user run) | 1,211 passed, 17 warnings, 170.11 s |
| Batch A / B / C targeted runs | 144 / 421 / 70 passed respectively. Suites overlap. |
| Modified workspace, complete pytest suite (user run) | **1,226 passed, 17 warnings, 151.09 s**. Fifteen additional passing cases, zero failures. Warnings are the existing LangSmith deprecations. |
| Full agent, offline scripted policy (user run) | 25/25 scenarios succeeded in each of three runs, 75 executions. Verdict accuracy, unknown retention, fail recall, valid answer rate and valid tool-call rate all 1.0. Zero date errors, inventions, loops, fallbacks or human-review escalations. Average policy calls 4.64 and steps 3.32. |
| Procedure identification and reopened Twin (scripted) | 10/10 identification checks and 10/10 persistence checks. |
| Routing evaluation (user run) | Development 26/26, held-out 9/12. Three missed held-out goals, zero wrong procedure selections and zero false starts. |

The original offline benchmark performance is preserved. No new live Ollama or cloud benchmark was run. The scripted policy calls do not measure live latency or cost. The 75 runs produced no Gate 1 rejection from which to estimate reflection recovery. Full-suite wall times are observations of two individual runs.

## Architecture and milestone materials

The original LangGraph Orchestrator–Workers and ReAct loops still execute against the registered tools. The conversational Router, Gate 0, Gate 1, bounded Reflection/Replan, circuit breaker, persistent SQLite Twin, provenance/history, episodic memory, RAG and human authorization remain in place. A declarative pack stage reuses the existing simulator and PDF proposal/export tools. Approval now checks the draft snapshot in addition to the existing simulation fingerprint. The worksheet gives a user a reliable route through those tools while the conversational route remains available. The agent never contacts the official portal in this workflow.

From `origin/release/final-test`, the implementation adapted the per-source effective-value projection and the distinctions between requested and observed document type, and between readiness and completion. It retained the release's cross-source conflict handling, sandbox promotion gate, deterministic date checks and sourced legal reasoning. No experimental branch was merged.

| Pack | Rules | Marked verified |
|---|---:|---:|
| ikamet_first | 30 | 29 |
| ikamet_extension | 8 | 0 |
| tc_kimlik_first | 15 | 0 |
| tc_kimlik_renewal | 14 | 0 |
| **Total** | **67** | **29** |

For slides/report, update the regression count to 1,226, describe the new R017 evidence alternative, manual pack selection, correction workflow and local practice PDF. The rule total stays at 67 because R017 was extended. Show the practice export as a local, human-approved artifact. Keep historical live metrics attributed to their measured revision, including the historical report baseline `c9773b7`. The new evidence supports offline correctness and the scripted workflow. No architectural diagram replacement is necessary. The PowerPoint and milestone report were left untouched.

## Files and Git state

Compared with `8c33aa9`, 26 tracked files are modified (+668/−66 lines) and three files are new/untracked. Nothing is staged. The tracked diff includes the user's regenerated offline evaluation report. Ordinary `git diff --check 8c33aa9` passes with Git's Windows line-ending notices.

| Modified files | Purpose |
|---|---|
| `app.py` | Home selection, chat interaction, effective-value editing, explicit progress, worksheet and upload feedback. |
| `procedures/ikamet_first/procedure.json` | Document mappings, applicability, stage prerequisites, completion facts and practice form definition. |
| `procedures/ikamet_first/rules.json`, `sources.json` (same folder) | Extend R017 and register its scoped institutional source. |
| `src/agent/briefing.py`, `chat.py`, `planner.py` (same package) | Document review and conditional requests, preparation tool context, plan priority and cache validity respectively. |
| `src/document_processing/evidence.py`, `generic.py`, `mrz.py`, `processor.py`, `schemas.py` | Labelled issue date, footer filtering/bounded supplemental reading, MRZ identity projection, policy evidence/provenance and typed date validation respectively. |
| `src/models.py`, `src/pack.py`, `src/rules.py` | Declarative pack fields, stage reference checks and route-aware unknown results. |
| `src/rag/knowledge.py` | Handle and check a local institutional snapshot without fetching an empty URL. |
| `src/sandbox/approval.py`, `src/sandbox/mock_world.py` | Reject stale draft values, evaluate stage inputs and date order. |
| `src/tools/extract_document.py`, `src/tools/fill_pdf.py` | Grounded supplemental readings, pack evidence and demo-document handling, snapshot-bound PDF proposals. |
| `src/twin/facts.py` | Source-specific corrections, independent address matching and conditional document counts. |
| `tests/test_app.py`, `tests/test_pack_address.py`, `tests/test_processor.py`, `tests/test_sandbox.py` | Regressions for home selection, address evidence and retrieval, insurance/passport grounding and approved practice exports. |
| `docs/eval_results.md` | The user's default evaluation command refreshed the date and timing rows. Its accuracy results are unchanged. The closing pass left it as found. |

New files are this handoff, `procedures/ikamet_first/forms/practice_application.pdf` (synthetic template), and `procedures/ikamet_first/sources_text/SAB_ISS_OFF_CAMPUS_2026.txt` (sanitized source). All changes remain local.

## Launch with Windows PowerShell

Use the existing virtual environment and local Ollama installation. Start `ollama serve` in a separate terminal if the service is stopped. Pull any missing models once:

```powershell
ollama pull qwen3:4b
ollama pull qwen2.5:3b
ollama pull qwen3-vl:2b-instruct
ollama pull bge-m3
```

```powershell
Set-Location -LiteralPath 'C:\Users\marco\Documents\POLITO - magistrale\AGENTIC AI\PROGETTO\Personal Bureaucracy Agent Final'
$env:LLM_PROVIDER = 'ollama'
$env:DOCUMENT_PROVIDER = 'local'
$env:OLLAMA_MODEL = 'qwen3:4b'
$env:OLLAMA_CHAT_MODEL = 'qwen2.5:3b'
$env:OLLAMA_VISION_MODEL = 'qwen3-vl:2b-instruct'
$env:OLLAMA_EMBED_MODEL = 'bge-m3'
$env:TWIN_DATABASE = 'data/demo_twin.sqlite'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The Twin path selects a persistent demo database. Omit that override to use the configured default. The app expects Ollama on localhost port 11434. To exercise optional model ordering of next steps on the local backend, set `$env:AGENT_PLANNING = '1'` before launch. The default auto setting on Ollama uses the grounded step ordering.

## Manual Streamlit checklist and suggested demo sequence

Use synthetic documents and a fresh demo case. These are browser/live checks for the presenter.

1. Choose first İkamet from Home, send a chat message and confirm a proposed fact. In a second case, start the same procedure by describing the goal in chat.
2. Upload a passport. Inspect issue and expiry dates, resolve a missing value, and verify the effective value after a rerun. Try a wrong upload slot and check that the actual document is recognized while the requested document remains outstanding.
3. Open **Sandbox application preparation**. The **Yes** branch accepts an actual application form. For the practice demonstration choose **No**. Inspect prefilled facts, deliberately leave one required item missing, run the check, correct it and retry. Use dates appropriate to the demo day.
4. Ask the assistant how to prepare the application. Inspect its suggested tool and stage. Demonstrate the worksheet's successful simulation, pending PDF, explicit approval and Download. Inspect the nonofficial label. The official application stage should still await real evidence. On a separate draft, change a fact before approval and verify that a fresh simulation and proposal are required.
5. Continue preparing the file. Upload a synthetic policy without a passport number, check or supply a missing coverage date, and inspect the updated steps. Use the explicitly labelled correction option for an earlier case answer. Reopen the same Twin to check both corrections.
6. Upload the off-campus exchange statement, then a water or gas bill for the same address. Inspect the interim bill request, final R017 result and source reference. In a separate case use mismatching addresses or electricity and check that the route stays unresolved or fails. Confirm receipt uploads remove redundant presence questions.
7. Run the full agent check, inspect actual remaining blockers, and show an independent next action. Record an external event only if deliberately demonstrating an explicitly user-reported outcome.

## Remaining validation

The institutional email, statement and first-application guide were available for local inspection. The long insurance regression used equivalent synthetic PDFs. Live OCR accuracy on unfamiliar scans, layout-dependent address classification, real model tool selection and explanation quality still require a representative interactive run. Conservative address matching can require a user correction where two renderings differ. A practice worksheet cannot supply portal authentication, an official signature, payment, registration or evidence of real submission. No further production change was needed in this closing pass.

## Post-milestone checkpoint, December 3

Starting point 1,226 passed with 17 existing warnings. Batch A exposes source-specific corrections from the assistant and failed rules, preloads confirmation values, and allows deferred items to be resumed. Evaluation uses isolated synthetic cases.
Batch A first run 78 passed, one editor widget-key regression. Restored stable keys and synchronize them when the saved values change. Batch B extends labelled names, bilingual dates, per-passport identity projection and bounded insurance supplementation.
Batch B and corrected A focused run: 205 passed. Batch C separates planned and actual dates, defers conditional questions, promotes the selected address route, and reuses the worksheet from the main application step. No rule verdict or source was removed.

Batch C focused address, sandbox and AppTest run: 109 passed. Batch D links an approved current draft to a separately identified biometric rehearsal, recognizes the exact local export on re-upload and exposes simulation feedback at the proposal. No real-world completion fact is written. Next: full regression, isolated runtime and evaluations.

First full post-milestone run found three regressions (1,230 passed): premature placement of address-choice questions and a pack ID in the shared briefing. Scoped the behavior by pack capabilities and restored prerequisite upload ordering. Local forensic checks found native text on every insurance page, an agency title and ambiguous contract headers, and unsupported model page claims suppressing otherwise grounded values. Student and declaration uploads in this case needed OCR; the bilingual student label and the leading colon on the value were relevant.

## Final verification of the ten post-milestone tasks — 4 December 2026

This section closes the December 3 checkpoint. The December 1 results above describe an earlier revision. The final verification used the existing checkout on `fix/milestone-stability`, the release entry point, Streamlit 1.67.0 and disposable synthetic SQLite cases and outboxes. The experimental Streamlit Agent API ran on loopback for testing only. The numbered screenshots were available in the local directory spelled `.local/schreenshots/`. The case data and screenshots stay local.

| Original task | Implemented behavior and root cause | Automated verification | Running application or other evidence |
|---|---|---|---|
| 1. Passport and identity | Printed issue dates could be dropped at normalization or vision grounding. Supported unambiguous printed dates now normalize against evidence. A passport's given and family names supply its full name. Source-specific edits update that projection. Independent documents can still disagree. | Printed and bilingual dates, ambiguous/conflicting dates, independent identity conflicts and preserved observations. | Checked reported examples against screenshots. The practice worksheet consumed accepted facts. Live recognition on a new passport remains a manual check. |
| 2. Insurance, student and declaration extraction | Short model context and unreliable page claims could conceal available evidence. Bounded extraction prioritizes the policy summary, supplements from other pages and reconciles source evidence. Student and declaration labels and scanned readings are supported. | Long and split-page policies, source pages, invalid model page claims, student labels and cloud scan handling. | Local document replay isolated the extractor from model variability. The 16-page policy yielded holder, policy number and both coverage dates. The student and declaration pages needed OCR. An agency or product header was insufficient evidence of the insurer. |
| 3. Missing document fields | Recognized documents could look ready with important fields missing. Now lists the configured review fields still needed, shows pending candidates and links to the document editor. Answers can be saved against the source document in either view. | Briefing, document editor, confirmation, SQLite and supersession tests. | Entered a missing insurance start date in Now. It disappeared from the questions. Reopened the database and verified the source-linked user correction and unchanged observation. A separate running-app check opened the target editor and saved two successive changes. |
| 4. Reversible corrections | Earlier answers were difficult to locate or widgets could reuse stale values. The case editor and failed-requirement actions expose contributing sources, including inputs of derived checks. Re-evaluation uses the effective value after a correction. | Document and manual corrections, conflict handling, persistence, approval snapshot invalidation. | Corrected the application channel in the failing R005 card. R005 passed in the same Twin. An edit after a PDF proposal invalidated that draft. |
| 5. Conditional questions | Presence, validity and signature were conflated. Presence can follow recognized evidence. Signatures, single-entry visa fee evidence and financial declarations have separate applicability and timing. Accepted inputs retire their questions. | Declaration presence with unknown signature, missing-passport upload, exemption and question ordering tests, rule oracle. | Application branches and disappearance of a resolved insurance question exercised live. Individual fee and signature branches were checked offline. |
| 6. Off-campus address | Address alternatives and formatting variations could either block the next step or mask a discrepancy. The scoped R017 route requests a water/gas bill for the statement and checks source-specific addresses. A postal-only variation can be explicitly confirmed. Changing the case's preferred address cannot repair a different printed street or unit. | Statement and bill extraction, water/gas, electricity, matching and different addresses, alternative routes, completeness, planning and fresh-index RAG retrieval. | A synthetic statement and water bill with a postal-code difference kept R017 failed until the user explicitly confirmed the two representations. R017 then passed in the same case. |
| 7. Application decision and dates | The worksheet was hidden and planned dates could be confused with actual submission. The main application step offers the official PDF, official website, Later and Practice. Planned dates are requested when the known deadline makes them relevant. Grounded official dates are typed before projection. | Typed official date, prerequisite ordering and sandbox separation. | Exercised Yes and its official uploader, the official link, Later and Resume. Official date extraction has processor coverage. The runtime walkthrough did not contact the portal. |
| 8. Practice application through biometrics | Incomplete or stale checks had poor feedback and a completed practice could lead back to the same blocker. Worksheet errors expose the missing inputs. A current successful simulation and explicit approval authorize export. The approved practice artifact enables a separate biometric rehearsal. | Sandbox gates, changed snapshots, artifact recognition and refusal of practice evidence for real completion. | Rejected an incomplete worksheet, supplied the missing parent name and acknowledgement, invalidated a draft, rejected its approval, prepared a fresh draft, checked it and approved it. Opened the generated PDF, verified the synthetic field and practice notice on every page, then ran the biometric rehearsal. Neither official online completion nor real fingerprint completion was recorded. |
| 9. Planner dependencies and deferral | The same unresolved step could monopolize Now. Deferred items remain accessible. Resume brings the selected item forward while the plan is current. A changed briefing releases that selection so approval or a new prerequisite can take its turn. | Candidate ordering, independent uploads, pack generality, resuming either of two deferred steps, new approval after resuming. | Deferred and resumed the real application decision in the test case, then reached approval and the next simulation. Deferral is scoped to the current UI session. |
| 10. Regression and end-to-end validation | The full release suite, independent oracle, scripted scenarios, routing and running UI cover different failure modes. The final UI check caught a resumed worksheet hiding a new approval despite passing the earlier focused tests. | Final results below. Existing assertions retained. | Synthetic running cases exercised the normal Streamlit rerun and approval callbacks. No new live-model benchmark was run. |

### Results and scope

- Final full suite: **1,241 passed, 17 warnings in 159.52 s**. Prior post-integration baseline: 1,226 passed, 17 warnings. Original release: 1,211 passed, 17 warnings.
- The three ordering/generality regressions from the first full run passed. Later full runs exposed a cloud raster-page regression and a missing passport upload question. The former came from an extra text-length threshold, the latter from treating document presence as a derived field with no usable question input. Both original regressions pass on the final tree.
- Separate oracle: **338 passed**, including coverage of legacy rule verdicts and unknown inputs. An intermediate address, AppTest and oracle run passed 430 checks. These counts overlap the full suite.
- Offline full agent: **25/25 scenarios succeeded on each of three runs**, 75 runs total. Verdict accuracy, unknown retention, fail recall, valid answer rate and valid tool-call rate were each 1.0. Zero date errors, invented facts, loops, fallbacks and human-review escalations. Average 4.64 scripted policy calls and 3.32 steps. Procedure identification and reopened memory each passed 10/10. No Gate 1 first rejection occurred in this evaluation, so there is no reflection recovery rate to report.
- Routing: **26/26 development, 9/12 held-out**, zero incorrect selections and zero false starts. Three held-out goals abstained on a tie. These offline outcomes match the previous benchmark. The optional live single-model baseline was not run.
- The first-İkamet pack still has 30 rules, 29 marked verified. Across the four packs there are 67 rules, 29 marked verified. Against the release, R017 gained the scoped institutional alternative described above. R030 retains its own status and source. Changes to question visibility do not manufacture passing verdicts.
- The branch still uses the milestone Router, Orchestrator–Workers, ReAct, Rules Engine, Gate 0/1, Reflection, RAG, SQLite Twin, sandbox tools and human approval. The practice controls call the established tools. The release/final-test ideas used here are the source-specific effective value, the requested-versus-observed document type distinction, and separate readiness and completion. No branch merge was needed.
- The effective regression count in milestone materials should be **1,241 passed**. Label offline policy results and historical live measurements with their own revisions. The presentation and milestone report were left as supplied.

### Changed files and review

Against `8c33aa9`, 30 tracked files differ. The tracked diff includes prior local work.

| Area | Files |
|---|---|
| Presentation and evaluation record | `app.py`, `docs/eval_results.md` (pre-existing evaluation refresh) |
| First-İkamet pack | `procedures/ikamet_first/procedure.json`, `rules.json`, `sources.json` in the same folder |
| Agent | `src/agent/briefing.py`, `src/agent/chat.py`, `src/agent/planner.py` |
| Document processing | `src/document_processing/evidence.py`, `generic.py`, `mrz.py`, `processor.py`, `schemas.py`, `vision.py` in the same package |
| Pack, retrieval and verdicts | `src/models.py`, `src/pack.py`, `src/rag/knowledge.py`, `src/rules.py` |
| Sandbox, tools and Twin | `src/sandbox/approval.py`, `src/sandbox/mock_world.py`, `src/tools/extract_document.py`, `src/tools/fill_pdf.py`, `src/twin/facts.py`, `src/twin/store.py` |
| Tests | `tests/test_app.py`, `tests/test_documents_cloud.py`, `tests/test_pack_address.py`, `tests/test_processor.py`, `tests/test_sandbox.py`, `tests/test_twin_facts.py` |

Untracked project files are this handoff, the synthetic `procedures/ikamet_first/forms/practice_application.pdf` template and `procedures/ikamet_first/sources_text/SAB_ISS_OFF_CAMPUS_2026.txt`. Final tracked diff against the baseline: 1,267 insertions, 95 deletions. `git diff --check 8c33aa9` passed. The local screenshot directory, test case files, run logs and exported test PDFs are outside the proposed change. Nothing staged, committed or pushed.

### Presenter checklist

Use the PowerShell launch commands above with a dedicated demo database and synthetic documents.

1. Select first İkamet. Read a passport and check the original issue date, corrected date, name components and projected full name.
2. Read a multi-page policy and the student and declaration documents. Confirm or correct a single missing field in Now, then open Documents and edit it again. Reopen the case and check the effective value and its source. Leave any unresolved insurer or signature visible.
3. Choose the off-campus route. Add a statement, then a matching water or gas bill. Try a genuinely different unit, inspect the R017 failure, and correct a misreading only on its source. Exercise explicit confirmation of a postal-format difference separately.
4. Defer two independent actions, resume the second one, then resume the first. Correct an earlier application-channel answer and verify the failed requirement clears without starting a new case.
5. At the application step try Yes, Official website, and Later. Resume and select Practice. Submit with one required field missing. Fill it and check the practice acknowledgement.
6. Create a draft, change a relevant case fact, and try approving the stale draft. Prepare a fresh proposal, check it and approve. Inspect the local PDF values and page notices.
7. Run the biometric rehearsal. Re-upload the approved practice PDF. Confirm it cannot satisfy official submission, signature or fingerprint requirements. Reopen the same Twin and check the saved case.

### Remaining limitations

The runtime tests used synthetic records and the installed Streamlit Agent API. Browser appearance, live-model chat/tool choices and OCR accuracy on unfamiliar layouts still need a presenter run. An insurer cannot always be identified from an agency header. Recognition of an exact approved practice export depends on the local artifact record and file; edited or foreign copies cannot confer official completion. A historical case where a planned date was entered as an actual date needs an explicit user correction. The scoped address comparison intentionally leaves materially different or uncertain addresses for review. No personal values were included in this report.

## December 4 manual regression follow-up

Batch A found that the Now card repeated the first mock stage while the banner awaited a real completion fact. Pack-driven real outcome questions and prerequisite checks now advance the visible banner. The focused AppTest clicked through Step 1 to Step 2 to Step 3 with accepted prerequisites. Official document parsing now considers bilingual and adjacent application-date labels. Next checks cover document review, prefill and fresh-case uploads.

Batch B: The eight-upload synthetic AppTest passed. It confirmed document fields together, corrected the bill separately, reviewed postal equivalence and progressed to Step 2. Typed official registration-date coverage also passed. Batch C: the worksheet includes the accepted deadline, separate simulation date, distinct birth and passport countries and structured names. UI and chat now share the same briefing after biometric rehearsal. Next: exercise live practice and mixed cases, then run the final regression and evaluations.

### Batch D — final acceptance, 4 December

The eight December 4 screenshots showed two separate decisions presented as one. The banner waited for the recorded real-world completion fact. When the current questionnaire ran out of questions, the planner offered the first generic mock check again. Its acceptance correctly wrote only a simulation. The user had no immediate way to report actual completion. The guided workflow now derives the current official step from the ordered pack stages, their requirements and their completion facts. It offers the relevant confirmation or correction. Checks & details retains the optional rehearsal. Chat receives the current stage and practice status from the shared briefing.

| Task | Implementation and verification |
|---|---|
| 1. Confirm several readings together | The document card confirms the eligible displayed candidates in one Twin transaction and one rerun. It retains individual editing and confirmation. The regression checks conflicting names, invalid typed values and an ambiguous reading. The upload walkthrough confirms a student certificate in bulk. |
| 2. Correct addresses inline | The R017 card shows both source-specific addresses and edit controls. A genuine apartment mismatch remained failed. Correcting the bill and explicitly confirming compatible postal formatting cleared the failure. A separate AppTest rejected a wrong replacement without retiring the old bill, then accepted a replacement bill and progressed to Step 4. |
| 3. Prefill practice | The worksheet uses accepted or derived legal-stay expiry and distinguishes birth country, nationality and issuing country. A reported visa requirement prevents use of the exemption deadline. The running worksheet displayed the expected countries and deadline and had no duplicate holder-name input. Users can correct the calculated date for prior stays or other visa conditions. |
| 4. Separate official and simulated progress | Official progression follows the real completion question. An approved PDF enables practice biometrics. The separate practice date defaults to the case date and is editable. A mixed case subsequently progressed using official evidence. |
| 5. Read official application date | The local form uses the registration-date label. The reader understands adjacent bilingual labels and retains the page and snippet. A synthetic PDF with different registration and appointment dates supplied only the registration date to the timing rule. |
| 6. Remove redundant channel question | A supported official header or portal citation supplies a reviewable channel observation. The upload walkthrough proceeded without a future-tense channel questionnaire. Missing or conflicting evidence still needs clarification. |
| 7. Eliminate the generic check loop | No first-stage rehearsal was needed for official progression. The banner and Now controls advanced to fingerprint, IRO pre-verification and physical IRO submission as the corresponding prerequisites and explicit reports became available. |
| 8. Simplify guided interface | Source references are secondary, document review and corrections are accessible from Now, and the practice path displays its own progress. Existing home, navigation and chat remain in place. |
| 9. Exercise the normal UI | The sequences below used isolated SQLite cases, Streamlit 1.67.0 AppTest and its loopback Agent API. No completed stage was pre-seeded to obtain a transition. |
| 10. Final regression | **1,247 passed, zero failed, 17 existing warnings in 124.25 s**, six more passing tests than the 1,241 baseline. Separate rule oracle: **338 passed**. |

**Acceptance sequence A, official.** The AppTest uploaded passport, entry stamp, student certificate, insurance, declaration, fee receipt, address statement, bill and official-form fixtures. Two initial synthetic case answers established presence in Türkiye and passport entry. Document reads for the multi-upload scenario were scripted. Reviewing the form and correcting documents left the official stage at 1. Reporting real online completion moved 1 → 2. Confirming the printed signature kept it at 2. Reporting fingerprint completion moved 2 → 3. Reporting IRO pre-verification with the file complete moved 3 → 4. Reaching stage 4 means physical submission is the next stage. A separate check exercised an actual text PDF through the UI uploader, PyMuPDF, classification, extraction, evidence review, SQLite and the running Agent API, reaching stages 2 and 3 with mocked model responses.

**B, practice.** With accepted synthetic personal inputs, the user opened the prefilled worksheet, supplied the missing parent name and acknowledged the rehearsal. Approving a freshly checked draft produced a readable PDF carrying the practice notice and exposed practice step 2. The biometric rehearsal completed. The official banner stayed at step 1 and the real online and fingerprint completion facts remained absent.

**C, mixed.** Following practice, an official-form fixture was uploaded and reviewed in the same case. The official completion control replaced the practice action. Confirming actual completion advanced the official banner from 1 to 2.

**D, blockers and recovery.** The incorrect documentary apartment, absent registration date, application date beyond the recorded deadline and stale practice proposal each required a distinct correction. A late date kept the case at 1 until the failed-rule editor corrected it and the user confirmed completion. The stale approval wrote no PDF. A fresh successful check and approval produced the export. Existing evidence was retained.

The final offline evaluation achieved 25/25 scenarios on each of three runs. Verdict accuracy, unknown retention, fail recall, valid-answer and valid-tool rates were each 1.0. There were no date errors, invented facts, loops, fallbacks or escalations. Procedure identification and reopened memory each scored 10/10. Routing remained 26/26 development and 9/12 held-out with three abstentions, no wrong selections and no false starts. These checks do not measure live-model accuracy or browser appearance.

Files changed in this follow-up: `app.py`, `procedures/ikamet_first/procedure.json`, `src/agent/briefing.py`, `src/agent/chat.py`, `src/models.py`, `src/pack.py`, `src/sandbox/mock_world.py`, `src/tools/extract_document.py`, `src/twin/facts.py`, `tests/test_app.py`, `tests/test_processor.py`, `tests/test_twin_facts.py` and this handoff. Earlier working-tree changes are inventoried above. The follow-up preserved the verified legal rules, agent graph, evidence history and approval gates. All work remains local and unstaged.

## December 5 workflow polish

Baseline 1,247 passing tests. Inspected the 15 December 5 screenshots in the local schreenshots_05_12_2026 folder. Batches A–D extend the existing evidence projection, pack fields, briefing and guided controls. Address selection precedes its upload, readable presence is reused, and same-form accepted registration evidence can establish registration. Sending scans, IRO response, arranging submission, reporting handover and receipt use distinct facts. The practice validation stays bound to the draft. Optional reminders and IRO drafts require review. Next: focused, end-to-end and complete regression verification.

Registration-date investigation found the populated native PDFs draw the date cell before its bilingual label in the PDF text stream. The reader now checks the adjacent overlapping cell, retaining page and printed label/value and excluding unrelated date columns. No private values were copied.

Focused run: 399 passed; one previous expectation required the routine fee question. Updated that assertion to the new scoped behavior while preserving its visa-exemption checks. Expanded the normal UI scenario to cover pathway selection, practice export and the complete official workflow in the same case.

### December 5 acceptance walkthrough

Streamlit AppTest exercised the actual app script, widget callbacks, tool registry, SQLite Twin, deterministic rules, sandbox and approved artifact writers in a temporary case. The test selected the first-permit pack on Home. Two eligibility inputs (in Türkiye, entered on passport) were supplied as test setup. All official stage outcomes were reached through documentary evidence or explicit controls.

| Screenshot | Observation before the fix | Current workflow |
|---|---|---|
| 1 | An address document could be requested before its route. | Choose the route first. A recognized statement supplies the route. The utility bill follows the off-campus statement. |
| 2 | Secondary extracted spelling appeared without a reliable reference. | Show the accepted passport name during secondary review and preserve its spelling across formatting-only differences. Genuine disagreements still need review. |
| 3–4 | Choosing a case address did not cure a documentary mismatch. | Review both source addresses, correct or replace the affected document, defer, or confirm a compatible pair. The rules reassess the underlying documentary facts. |
| 5–7 | Recognized scans prompted another possession question. | Recognized presence is reused. The stamp date and declaration signature retain their own evidence requirements. |
| 8 | Routine card-fee applicability interrupted collection. | The scoped exchange-student route expects a receipt, honors explicit exceptions and keeps the separate visa fee and financial declaration out of unsolicited questions. |
| 9 | Practice approval and a generic check appeared as separate operations. | Saving the worksheet validates the current draft. Approval generates the practice PDF. A changed snapshot requires fresh validation. |
| 10 | The generic portal compared practice against real completion evidence. | Checks & details offers an optional official-readiness check. Practice uses its own stages. |
| 11–12 | The actual registration date and online completion were requested even with a populated form. | Read the labelled date, including an adjacent native PDF cell. Accepted registration and official channel from the same recognized form can establish completion. |
| 13 | Progression to fingerprint/GI needed protection. | The walkthrough reached Step 2, reported the printed signature and actual fingerprint, then reached Step 3. |
| 14 | IRO confirmation was requested before sending scans. | Report sending, prepare an optional draft with a manual attachment checklist, report waiting or corrections, then record IRO confirmation. |
| 15 | Physical submission and delivery had no useful next action. | Record arrangements, optionally save an appointment and approve a calendar file, report actual handover, wait for delivery, then report receipt. Outstanding requirements remain inspectable. |

The test uploaded synthetic fixtures, bulk-confirmed fields, selected the off-campus route, corrected the utility bill in Next Step and confirmed the compatible addresses. In the same case it approved a practice PDF, checked that official completion was still absent, uploaded the representative official form and reached the later stages. Approving the IRO draft left the sending fact false. Waiting and corrections kept the case at Step 3. The appointment reminder disappeared on approval, a changed date generated a fresh suggestion, and dismissing that date persisted across a new Streamlit session. Confirming receipt finished the reported procedure. Earlier deferral, practice biometrics, and stale-approval regressions remain in the suite.

Most walkthrough document observations are deterministic fixtures. The registration text in the walkthrough uses the actual printed-field parser. A separate synthetic two-column native PDF test covers shuffled drawing order, an unrelated appointment date and preservation of page 3. Read-only native extraction also recovered the registration date on all three available populated form PDFs. No personal case was updated in these checks. AppTest does not validate browser appearance or live OCR/model accuracy.

The first-permit pack has 30 rules, 29 marked verified. This pass added procedural fields and derived facts without adding a legal rule. A reported handover or receipt records the user's account and leaves individual rule verdicts intact. Calendar exports are all-day for date-only inputs. E-mail attachments and sending remain manual. Structured cross-validation of marks on the declaration is deferred.

The existing read-only stdio MCP server exposes procedure discovery and official-source search. A future inbox experiment could use a dedicated, read-only fixture tool backed by sanitized local .eml messages. Keep its simulated origin through extraction and user review, with no automatic real-world completion. Exposing that tool through MCP would also require registering and testing its JSON-RPC invocation. No mailbox access is part of this release.

December 5 files touched: app.py, procedures/ikamet_first/procedure.json, src/agent/actions.py, src/agent/briefing.py, src/document_processing/extractor.py, src/tools/extract_document.py, src/twin/facts.py, tests/test_actions.py, tests/test_app.py, tests/test_extract_document.py, tests/test_pack_address.py, tests/test_state_use.py, tests/test_twin_facts.py and this checkpoint. Existing changes from earlier sprints remain in the worktree.

**Final verification.** The final full offline suite passed 1,248 tests with 17 existing dependency deprecation warnings in 177.88 seconds. December 5 began at 1,247 tests and 17 warnings. The focused extraction, calendar and rule-oracle run passed 358 tests, including 338 oracle checks. The walkthrough also passed separately with the IRO waiting/correction and persisted reminder-dismissal assertions. The scripted full agent passed all 25 scenarios on each of three runs (75/75), with no invented facts, date errors, loops or fallbacks. Procedure identification and reopened memory both scored 10/10. Routing scored 26/26 development and 9/12 held-out, with three abstentions, zero wrong selections and zero false starts. The Git whitespace check passed and the index was empty. All changes are local on fix/milestone-stability.

### December 5 final usability refinements

Reviewed the eight numbered screenshots in the local schreenshots_05_12_2026_final folder against the 1,248-test starting point.

| Screenshots | Result |
|---|---|
| 1–3 | An already-established value could bypass the derivation pass, leaving another document observation in the pending queue. Vision-only type suggestions could also produce separate possession questions. The Twin projects pending presence using the active inventory independently of how the effective value was established. Vision or forced readings get one type review, with a recorded confirmation. Date, identifier, signature, insurance coverage and field completeness still have their original checks. A source-specific confirmation for a different previous classification cannot establish current presence. |
| 4 | Reporting that scans are unsent opens the pre-verification action inside Next Step. The user can prepare a draft or report sending independently. Editing or approving an export never reports sending. |
| 5 | Personalization uses accepted Twin values. The user sees the pack recipient, edits the text and selects originals before reviewing the proposal. Approval writes a MIME .eml locally. Ready for you also offers a ZIP of the exact approved parts for manual attachment in Gmail. Gmail compose prepopulates the text only. |
| 6 | R023 checks the online application, IRO response, GI number and core file. R024 compares the case date to the published submission window. R025 compares the form's window identifier with IRO's current window. An appointment date or registration date alone cannot establish either window check. Step 4 explains the outstanding checks and accepts corrections. The deterministic rule definitions and reported-handover path remain intact. |
| 7–8 | Appointment and delivery drafts introduce the applicant using available facts, ask a specific question and include prior IRO confirmation or physical handover only when established. Neither automatically includes identity documents. |

Attachment eligibility uses active records, procedure-bound analysis events, pack applicability and the managed upload directory. Multiple eligible document records for one original share an attachment. Mixed known document types outside the selected pathway require separate uploads. An approved practice export cannot stand in for an official original. Approval rechecks membership, filenames, sizes and profile-bound content digests. The 18 MiB total limit reserves space for MIME encoding. Originals have descriptive type-based names because historical managed uploads have content-hash filenames. The user should review all pages of each selected original. The current pack tracks the appointment date but has no canonical actual handover date, so the delivery draft omits the date. No authenticated Gmail draft or external delivery is performed.

Synthetic verification covers the four-stage AppTest, the actual decoded MIME parts, selection isolation, prior practice artifacts, edited message content, a missing or oversized original, classification review and reclassification. Screenshots and personal records were excluded from test fixtures. Browser appearance, Gmail import and live OCR/model accuracy were not measured in this pass.

Final verification: 1,256 passed, 17 existing deprecation warnings, 130.82 seconds (baseline 1,248). The focused AppTest, Twin and sandbox run passed 52 tests. A separate loopback Streamlit Agent API session opened the personalized delivery follow-up in an isolated synthetic waiting case, with zero server tracebacks. Live-model and routing benchmarks were not rerun.

### Official registration, missing stamp date and separate insurance assessments

A read-only SQLite replay reproduced two cases at precisely 8/8 ready documents, 17/27 requirements met and zero next steps on the pre-fix pack. Registration date, channel and online completion were accepted. Five of the six online-stage requirements passed. The outstanding one was R004: the latest entry date was absent, so the visa-free duration could not produce a legal-stay expiry. The entry stamp had been recognized. Its presence could not establish the printed date. Generic collection marked the entry date as document-only and postponed the direct deadline question while a document could supply its input. No upload was requested because the stamp was already in the inventory. Recalculation reproduced the same empty plan without Streamlit caching, deferrals or a model.

The active-stage briefing now recovers missing operands from the current rule verdicts, using a document-specific correction when the matching document was read. The missing stamp date is the first action for both saved cases on read-only replay. Existing approval, failure, conflict and later-stage guards still apply. The Planner keeps the active recovery actionable. Chat receives the stage prerequisite IDs and separate named insurance assessments and checks immediate advice and explicit insurance verdicts before accepting the reply.

Insurance was independent. The old scoped implementation checked the end against either of two targets and ignored the start. The migration deliberately removed it. The saved Sabancı exchange health-insurance guide requires enrollment coverage and also advises protection from entry throughout the stay. The new first-permit-only R031 checks both dates against the certificate's enrollment interval. It is an advisory assessment separate from the existing R015 permit-period and R016 evidence checks. This adds one user-visible check. In both reproduced cases the accepted end covered the academic end, but the accepted start was after the academic start. R031 therefore fails on the saved dates. R016 passed. R015 was UNKNOWN: the ordinary coverage branch was false and the alternative exemption was unknown. The expiry edit alone cannot fix a start-date shortfall. The sole unresolved exemption can be answered explicitly. No user facts were edited or inferred for this investigation.

Tests include a second version of the normal upload-to-receipt AppTest, with a recognized undated stamp, a registered official form, and an insurance policy expiring before the requested permit end. Correcting the policy start through the document editor changes the enrollment result from FAIL to PASS while keeping the original reading and expiry. Entering the stamp date in Now advances automatically to Step 2; the scenario then visits fingerprint, IRO draft review, approval and MIME export, submission arrangements, handover and reported receipt. Scripted extraction is used for these uploads. A separate running Streamlit Agent API instance replayed the synthetic upload history at the missing-date point and verified the same date submission and Step 1 to Step 2 transition. No live model or personal-case writes were used.

Files in this repair: app.py, src/agent/briefing.py, src/agent/chat.py, src/agent/planner.py, procedures/ikamet_first/rules.json, procedures/ikamet_first/sources.json, procedures/ikamet_first/sources_text/SAB_EXCHANGE_HEALTH_INSURANCE.txt, tests/test_app.py, tests/test_rules.py, tests/test_pack.py and this checkpoint.

The follow-up source audit used read-only SQLite access. The certificate evidence identifies the two dates as the exchange period in Turkish. Month-name normalization reproduced both accepted boundaries, and an independent local RapidOCR read of the scanned certificate also found both dates. The insurance source PDF contains both dates from the labelled policy interval, in the same order as the accepted start and end. This supports a real start-of-period gap on the submitted evidence. No extraction or mapping change was warranted. The coverage explanation in Checks & details and the assistant briefing now distinguishes a late start from an early end and directs the student to correct a misread date or contact the insurer or IRO for the uncovered period.

The prior focused run passed 195 tests. The first full run exposed stale expectations for R031 in seven Gate 1 fixtures and the RAG query inventory. The seven existing synthetic cases supply no enrollment interval, so the new expected result is UNKNOWN in each. Their existing verdicts were retained. The retrieval inventory now checks all 68 rule queries. Additional files touched are procedures/ikamet_first/eval/scenarios.json and tests/test_rag_compare.py.

Final full offline regression run: 1,266 passed, 17 existing LangSmith deprecation warnings in 166.10 seconds (previous release checkpoint: 1,256 passed). All four stages were covered by the upload-based AppTest. The independent running-instance check covered the Step 1 to Step 2 interaction. Approval creates a local e-mail artifact; the tests simulate the reported external outcomes. No live-model benchmark was performed.
