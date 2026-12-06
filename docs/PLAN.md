# Roadmap and Step-by-Step Execution Guide

Revision: 2026-12-06 (WP02a strict-BF16 pilot locally reproduced; active
milestone advanced to WP05–WP07 automatic discovery & confirmation; historical
receipts keep their original dates).

**Execution state: WP02a pilot complete (`locally_reproduced`); WP05–WP07
automatic discovery ready for GPU execution.** Follow [section 4][live-queue]
for the active queue. Closed hard budgets and historical constraints remain
unchanged.

**Current milestone: WP05–WP07 controlled automatic discovery, post-cast
Frobenius norm-matched causal controls, clean preservation, and independent
confirmation on disjoint MIT GSM8K train splits.** WP00, WP01 (exact published-
artifact replay), and the prospectively budgeted WP02a 16×2 MIT GSM8K
strict-BF16 pilot (`+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits
`84.4% -> 6.25%` on NVIDIA L4; `repair_acceptance_validated: false`) pass their
declared gates. Automatic discovery, causal-control verification, independent
confirmation, and validated-repair export remain pending live GPU execution;
`export_validated_checkpoint` and CLI `run` remain disabled.

Start with the [live queue][live-queue], [2026-12-04 deep review][deep-review],
and [AGENTS.md][agent-workflow]. Technical contracts remain in
[DESIGN.md](DESIGN.md); publication findings and dated reviews remain in
[REVIEW.md](REVIEW.md). Reuse useful source/tests, but the skeleton is not a
validated method that must survive unchanged.

**How to read this plan:** package definitions describe exit gates; the live
queue below owns current priorities. Sections 5 onward retain dated execution
history, including failed attempts. Their old "next" or "continue" directions
are not current assignments or renewed authority. Pinned identities, immutable
roles, protected constraints, and closed hard budgets still apply. Read only
the historical receipt needed for a concrete current question.

## 1. Status and Working Rules

- [x] Publish the research/repository review: commit `1d000ff`, pushed to `origin/main`.
- [x] Revise the design to distinguish source replay, behavioral reproduction, automatic discovery, and conditional editor work; documentation contract checks passed.
- [x] Repair the controlled toy fixture: clean/looping paths are distinct, end-token termination is asserted, and patched clean behavior is preserved; both existing tests pass.
- [x] Establish repository-owned lint/dependency policy, restore the CPU lock, and add a separate Python 3.10 compatibility lock plus ordinary CI.
- [x] Verify clean hash-checked CPU installs, pytest, Ruff, shellcheck, offline CPU/CUDA wiring, and workflow syntax locally.
- [x] Verify hosted CPU CI on Python 3.10/3.12 at `ff80c16`; both matrix jobs and required steps succeeded.
- [x] Record fresh CPU/CUDA image-build validation at `a56d60d`; both hosted jobs and offline image checks passed.
- [x] Reproduce the exact published BF16 artifact with all original/edited hashes, stored-bit support, and 486 unaffected tensors verified.
- [ ] Establish portable profiles, datasets, and measured behavioral evaluation.
- [ ] Validate the automatic method before describing it as a working repair tool.

Checkboxes above describe actual document/delivery work, not completion of the automatic pipeline. WP00's local/hosted/image gates and WP01's exact-artifact gate pass. Hash parity proves a tensor artifact property, not useful generation or a safe automatic repair. Subsequent packages are pending unless a results artifact establishes their exit gate.

For ordinary code/bug-fix work, state the intended behavior, owning code/tests,
and focused check in the existing task entry or session. Make the smallest
testable change, immediately run that check, and run the applicable regression
gate before a source checkpoint. Do not invent a separate experiment contract,
numbered section, or evidence record for each helper edit or failed command.
Fix assistant-owned implementation defects within the same coherent slice;
they are not external research blockers.

Acquisitions, native installation/build/probes, and pretrained-model experiments
require prospective pinned inputs, rights, prerequisite gates, resource/attempt
caps, outputs, and stop/cleanup conditions under [AGENTS.md][agent-workflow] and
the design. This distinction does not renew any historical closed allowance.
Use one concise record per meaningful implementation increment, experiment,
or material blocker, not per intermediate lookup. Keep unrelated refactors out
of scope. Use Conventional Commits; APIs, fixture counts, static inventories,
and documentation volume do not establish a package's empirical exit gate.

Store local experiment products under the already ignored `.runs/<experiment_id>/` rather than committing weights or generated benchmark text. Commit compact, license-compatible summaries and source/profile manifests when a gate is met. Use safe tensor formats, checksums, and per-item IDs; do not silently overwrite previous results.

## 2. Dependency Map

| Package | Status | Depends on | Result needed to proceed |
| --- | --- | --- | --- |
| WP00 | Complete | None | Honest documentation, green focused tests, explicit CI/dependency policy, fresh CPU/CUDA image checks |
| WP01 | Complete: exact artifact parity | Pinned upstream inputs; WP00 before integrating project code | Exact published-artifact replay report |
| WP02a | Pilot complete (`locally_reproduced` 2026-12-06 on NVIDIA L4: `admit-runtime` passed, 16×2 MIT GSM8K `+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits `84.4% -> 6.25%`); full 1,319-item run optional | WP01 for edited artifact | Optional separately budgeted full 1,319-item matched GSM8K reproduction |
| WP02b | Deferred on external rights: MATH-500 source inventory complete, missing explicit card license / competition-problem clearance | WP02a runtime/runner; explicit upstream rights decision | Rights-cleared MATH-500 admission and matched behavioral reproduction |
| WP02c | Deferred on external rights: IFEval static checker inventory complete, blocked on NLTK `punkt_tab` / `langdetect` rights and checker kwargs | WP02a runtime/runner; NLP resource rights clearance | Rights-cleared official IFEval execution and cross-domain generalization report |
| WP03 | In progress: declared-pattern health, exact periodic-block admission and negative controls offline-tested; WP02a pilot showed 15/27 base cap-hits evaded exact n-gram detection | WP02a's record/profile contracts | Shared independent health observations, scaled envelopes, and safe no-loop diagnosis |
| WP04 | In progress: frozen numerical lifecycle offline-tested | WP00, WP01's artifact contract | Validated proposal/materialization and exception-safe patch lifecycle |
| WP05 | Active critical path (offline-verified + 32K `logits_to_keep=1` OOM guard; live GPU diagnostic run next) | WP02a, WP03 | Real-model diagnostic activation probing and candidate localization on disjoint MIT GSM8K train split |
| WP06 | Active critical path (post-cast Frobenius norm-matched controls offline-verified; live GPU causal-control run next) | WP02a, WP05; WP04 before persistent edits | Live GPU automatic-localization feasibility and causal-control evidence beating norm-matched random controls |
| WP07 | Active critical path (disjoint train splits, 32-item MIT clean corpus, selection & calibrated confirmation engine offline-verified; live GPU run next) | WP02a, WP03, WP04, WP06 | Live GPU utility-aware selection, clean perplexity preservation, calibrated confirmation, or principled abstention |
| WP08 | In progress: recorded-byte coverage/export fixtures; accepted-repair export disabled | WP04, WP07 | Strict provenance (closing legacy `validate_edit_manifest` gaps) and atomically validated export |
| WP09 | Conditional follow-up: recorded-byte slices/application fixtures, not accepted repair distribution | WP08 | Bit-exact distributable patch and correct-base application |
| WP10 | Conditional follow-up | WP07, WP08 | Second-model/domain generalization beyond the initial controls |
| WP11 | Deferred research | WP10 and a new scope decision | Separately validated editor/attention/quantization hypotheses |

Record definitions from WP02a can be established before full benchmarks finish, allowing WP03/WP04 groundwork without claiming empirical success. Decoupling WP02a (MIT GSM8K via NGC vLLM + locked CPU grading) from WP02b (MATH-500) and WP02c (IFEval) prevents unrelated third-party licensing questions from stalling real-model behavioral evidence. The practical sequence is WP00 -> WP01 -> WP02a (scale caps + NGC runner/admission + MIT GSM8K pilot/reproduction) -> WP05/WP06/WP07 (unification, norm-matched controls, causal discovery, confirmation on MIT train splits + clean corpus) -> WP08, with WP02b/c proceeding independently if rights are cleared.

## 3. Work Packages

### WP00 - Specification and Development Baseline

Findings: F02, F07, F14. Owner: [DESIGN.md](DESIGN.md), this roadmap, [README.md](../README.md), [test_pipeline.py](../tests/test_pipeline.py), [pyproject.toml](../pyproject.toml), [Dockerfile](../.devcontainer/Dockerfile), and [CI](../.github/workflows/ci.yml).

**Hypothesis:** we can establish a truthful, green numerical/wiring baseline without claiming the automatic method works or changing the detector to accommodate a broken fixture.

1. Align the public documentation with the revised design; remove unsupported completed/parity and fixed-compute claims. Keep [REVIEW.md](REVIEW.md) as the dated evidence record, not a live checkbox list.
2. Run the existing focused test and reproduce why the supposedly clean toy trajectory enters tokens 7/8/9. Repair the fixture to provide genuinely clean behavior; do not weaken repetition detection. Verify the remaining assertions rather than assuming they will pass.
3. Declare repository-owned Ruff rules and documented development dependencies. Address required lint failures narrowly; do not automatically rewrite all 105 historical style findings. Preserve the declared Python support range unless a separate tested support decision changes it.
4. Generate the missing Python 3.12 CPU dependency lock and a Python 3.10 compatibility lock from the existing inputs, verify the CUDA lock, and align packaging with the combinations actually tested. Interpreter-specific dependencies must not be forced into the wrong profile. Distinguish a successful running CUDA container from fresh-build reproducibility.
5. Add ordinary CI for focused pytest, the chosen Ruff policy, shellcheck, and offline tiny-model wiring. Record any unavailable image-build validation separately; CI success is not research reproduction.

**Checks:** `python -m pytest -q tests/test_pipeline.py`, `ruff check src tests .devcontainer/smoke.py`, `shellcheck .devcontainer/prepare-build.sh`, and `python .devcontainer/smoke.py` after each relevant slice. The historical test/lint commands are known to fail; the task is to make the agreed gates green, not merely list them. Lock/build checks must use the correct CPU/CUDA profile.

**Output:** focused regression tests, explicit lint/dependency/CI policy, reproducible inputs, and a compact baseline report with tool versions and executed/unavailable checks.

**Exit/stop:** no failing mandatory test or missing build input may be described as completed. If a repaired fixture exposes another defect, capture and fix that local slice before widening scope. Do not start large model downloads just to prove WP00.

### WP01 - Replay the Published Artifact

Findings: F02, F05, F12, F17. Inputs: the log snapshot and exact Qwen revision in [DESIGN.md](DESIGN.md#L24); inspect the upstream application code and licenses before running it.

**Hypothesis:** the published BF16 replacement artifact reconstructs exactly two changed tensors without needing an editor model or our estimator.

1. Inventory required files, expected hashes, total download/storage cost, licenses, and base identity. Acquire only the pinned inputs needed for replay; record versions and paths.
2. Verify original tensor dtype, shape, and SHA-256 against the source manifest. Refuse a different base instead of trying to adapt its values.
3. Reconstruct the source edit with the audited upstream exact-application utility or a tested portable equivalent. Retain the upstream artifact as the source of truth, not newly estimated directions.
4. Verify both published post-edit hashes, 130,188 bit-changed entries, intended 64-column support per matrix, and unchanged remaining tensors. Keep the untouched baseline separate.

**Checks:** raw BF16 byte fixtures and full replay checksum comparisons; no generation is required for the replay gate.

**Output:** pinned acquisition manifest and replay report; large base/edited artifacts stay outside version control.

**Exit/stop:** exact hashes establish artifact parity only. Stop on any base/post hash mismatch; do not proceed by accepting a numerically similar tensor. If inputs are inaccessible, record the blockage without claiming parity.

### WP02 - Data, Profiles, Hardware Pilot, and Behavioral Reproduction

Findings: F01, F08, F09, F13. Owners: [cli.py](../src/llm_loop_fix/cli.py), [verify.py](../src/llm_loop_fix/verify.py), and the smallest shared record/profile abstraction needed by both.

**Hypothesis:** complete matched evaluation can measure the published effect on our hardware, and explicit data boundaries prevent selection leakage.

1. Implement/version structured items, generation records, immutable dataset roles, and identity-complete joins. Add duplicate/missing/reordered sample and overlap checks before inference integration.
2. Define portable `source_reproduction` and `validated_repair` profiles exactly as specified in the design. Pin chat template, thinking, sampling, stop metadata, model/tokenizer/backend versions, and graders. Test boxed-answer/truncation/closure differences independently of model inference.
3. Prepare diagnostic/development/confirmation/final benchmark roles and a separate clean-preservation corpus. Prepare a healthy/no-loop negative control now, before automatic selection, rather than postponing it to WP10.
4. Run a bounded hardware pilot on a small identified subset with no selection use of final benchmark answers. Record memory, tokens, throughput, wall time, caching/storage, and budget-exhaustion behavior. Declare the full-run resource budget and confirmation sample-size/uncertainty procedure before automatic trials.
5. Run the pinned base and published edit under identical complete benchmark profiles, initially MATH-500; extend to GSM8K/IFEval as specified for the reproduction claim. Store all paired IDs, correctness, finishes, cap/degeneration counts, profiles, and uncertainty.

**Checks:** evaluator golden cases, complete-key joins, profile serialization/cache identity, tiny offline inference integration, then separately budgeted empirical runs. The pilot is not the full benchmark gate.

**Output:** portable profiles/evaluators, dataset manifests, hardware budget, baseline cache, complete paired evaluation records, and a reproduction report with discrepancies.

**Exit/stop:** the measured result must support a predeclared reproduction criterion under the matched protocol. Define that statistical criterion before the full run; do not tune the method against published percentages. Stop and resolve artifact/backend/profile/grader differences if reproduction fails. Positive reproduction does not validate our automatic estimator.

### WP03 - Shared Health Observations and No-Edit Diagnosis

Findings: F03, F08, F10. Owner: [detector.py](../src/llm_loop_fix/detector.py), with the callers in [probe.py](../src/llm_loop_fix/probe.py) and [verify.py](../src/llm_loop_fix/verify.py).

**Hypothesis:** calibrated independent observations distinguish repetition, healthy long reasoning, truncation, and invalid output without changing labels between stages.

1. Add shared records for actual finish reason, repetition spans/confidence/recovery, tokenizer-aware tail degeneration, thinking closure, answer usability, and independent task correctness.
2. Calibrate on legitimate list/code repetition, recovered repeated phrases, non-repetitive caps, empty/EOS-only output, malformed thinking, and whitespace before EOS.
3. Change probing/verification to consume the same recorded analysis/configuration. No caller may silently drop cap/stop/tokenizer metadata and reclassify an output.
4. Return useful clean/no-patch and insufficient-evidence reports rather than forcing a contrastive direction or throwing for every healthy dataset.

**Checks:** focused detector and call-site consistency tests; no pretrained model is needed.

**Output:** shared health schema, calibrated fixtures/thresholds, consistent diagnosis reports.

**Exit/stop:** a cap alone is not a proven loop; recovered/healthy examples are not forced into the failure spans. Reject unsupported tokenizer/record assumptions before localization.

### WP04 - Numerical Audit and Reversible Patch Lifecycle

Findings: F05, F06, F11, F15. Owner: [patch.py](../src/llm_loop_fix/patch.py) and patch lifecycle boundaries in [verify.py](../src/llm_loop_fix/verify.py).

**Hypothesis:** every proposed update can be materialized in its actual dtype, verified, and undone bit for bit even when trial evaluation fails.

1. Fix raw-dtype SHA-256 and bit-comparison semantics using BF16/FP16/FP32 fixtures. Distinguish intended support, effective stored changes, and post-cast norm perturbation.
2. Prevalidate all targets, real keys, baseline hashes, unit/finite directions, dimensions, support, alpha, matrix/layer semantics, and edit budgets before mutation. Invalid/zero/ineffective candidates fail or abstain explicitly.
3. Preserve an immutable baseline and introduce exception-safe mutation boundaries. Every trial starts from it; restore on partial mutation, generation/evaluation error, OOM, invalid metrics, and rejected candidates.
4. Inject failures before/during/after mutation and confirm exact restoration of all affected weights. Make missing targets and failed restoration explicit errors.

**Checks:** focused dtype/cast/support/no-op/rollback tests; source replay fixtures where appropriate.

**Output:** validated proposal/materialization contract and tested rollback lifecycle. This task does not yet claim utility-aware alpha selection.

**Exit/stop:** no exception path can leave an accidental live edit. A hash or rollback discrepancy blocks subsequent persistent automatic trials.

### WP05 - Explicit Text Adapter and Bounded Probing

Findings: F09, F10, F13. Owner: [probe.py](../src/llm_loop_fix/probe.py), with a small adapter boundary only where required.

**Hypothesis:** architecture-aware matched-span summaries preserve meaningful attribution without retaining all long-context activations.

1. Implement the initial Qwen text adapter with canonical state-dict keys, block order, projection orientation, hook/output semantics, dtype/device, and supported backend. Reject incompatible stacks rather than selecting the first ModuleList.
2. Test source layer/residual-output indexing and predictive versus observed-token positions on tiny Qwen2/Qwen3.5 configurations. Check bounded teacher-forced versus cached-generation behavior explicitly.
3. Collect matched original productive/repetitive contexts with prompt-balanced weights and declared confound controls. Do not pool arbitrary cap tails as proven loop examples.
4. Aggregate only required spans/layers in hooks; record memory limits and cleanup on exception. Measure a representative longer probe before scaling diagnostic requests.

**Checks:** offline adapter/name/shape/position tests, matched-summary fixtures, hook cleanup, measured CPU/GPU resource limits.

**Output:** supported-adapter table, probe specification, bounded summaries, and memory evidence.

**Exit/stop:** wrong names/positions, unstable context semantics, or exceeding the pilot envelope blocks localization claims. A config import alone never passes this gate.

### WP06 - Automatic-Localization Feasibility Study

Findings: F04, F15. Owner: [localize.py](../src/llm_loop_fix/localize.py), with the established probe/evaluation/patch contracts.

**Hypothesis:** a stable matched-context direction and positive writer selection identify a more useful intervention than norm/support-matched random controls.

1. Implement prompt-balanced direction estimates, diagnostic stability checks, signed writer scores, and explicit abstention. Declare any alternate static-alignment estimator as a separate arm, not a fallback.
2. Fix diagnostic/development choices, permitted K/alpha grids, matrices/layers, perturbation constraints, and control construction before comparison runs. Protect negatively contributing columns from undocumented removal.
3. Compare targeted, random-direction, random-column, layer-isolated, and dose-response interventions with productive/numeric controls under equal resource budgets.
4. Measure generated-answer utility as well as repetition signals; retain unsuccessful hypotheses and rejected edits. Do not look at untouched confirmation to choose the mechanism.

**Checks:** synthetic writer/protective-control fixtures; development-only causal experiments; direction stability and measured comparison reports.

**Output:** estimator specification, falsifiable control results, and a discovery-feasibility decision.

**Exit/stop:** if controls explain the apparent gain or utility does not improve, reject the current hypothesis. Retain replay/diagnostic tooling; do not silently add new edit families to manufacture a success.

### WP07 - Utility-Aware Selection, Freeze, and Confirmation

Findings: F01, F08, F11. Owner: [verify.py](../src/llm_loop_fix/verify.py).

**Hypothesis:** the selected candidate improves usable task outcomes on unseen confirmation without violating declared preservation gates.

1. Evaluate an explicit immutable zero baseline independently of grid order, with complete identity joins, finite measured metrics, and profile-keyed cached baseline outputs.
2. Track correctness rescues/losses separately from health transitions. Reject EOS-only, short-wrong, missing-output, unavailable-quality, and no-supported-gain candidates; baseline wins ties without useful improvement.
3. Apply the predeclared development rule and choose the smallest effective supported edit on ties. Freeze direction, support, alpha, constraints, and the entire evaluation profile.
4. Evaluate untouched confirmation and the prepared clean/no-loop preservation suite. Compute the predeclared problem-level paired uncertainty and enforce the design's proposed validated-repair gates. A relaxed tolerance is a new profile fixed before a new evaluation, not a retrospective exception.

**Checks:** reordered/invalid grid, empty references, incomplete samples, early EOS, correctness regression, no-op selection, and exception restoration; then the frozen empirical confirmation.

**Output:** all candidate decisions/rejection reasons, frozen patch identity, paired confirmation/preservation records, and an explicit outcome.

**Exit/stop:** positive confirmation improvement interval plus declared clean/degeneration/perplexity gates permits validated export work. Inconclusive or failed confirmation produces no patch. Revising after confirmation requires a new holdout.

### WP08 - Strict Provenance and Atomic Export

Findings: F06, F12. Owner: [manifest.py](../src/llm_loop_fix/manifest.py) and [cli.py](../src/llm_loop_fix/cli.py).

**Hypothesis:** another run can reproduce the accepted artifact from its declared baseline, and failed publication cannot masquerade as a completed repair.

1. Implement a versioned typed schema and cross-field invariants covering base/model/profile/dataset/code/environment identity, shapes/dtypes/support, effective counts, frozen choice, candidate outcomes, and actual tensor digests.
2. Ensure a recomputed self-digest cannot validate wrong section types, impossible counts, inconsistent alpha/support, or incompatible base identity.
3. Stage model/patch and manifest outputs, reload/apply to the exact baseline, and verify edited and untouched tensors. Bind the accepted evaluation to the actual materialized artifact.
4. Publish atomically only after all checks pass. Refuse accidental overwrites; expose patched/no-patch/unsupported/insufficient-evidence/validation-failed/budget-exhausted outcomes, restoring on failed export.

**Checks:** malformed and tampered manifests, actual-hash mismatch, partial-write/reload failures, fresh-load parity, and CLI lifecycle integration.

**Output:** a reload-verified artifact plus strict provenance or an honest non-patch report.

**Exit/stop:** no committed partial output and no unsupported success status. Failure restores baseline and preserves diagnostic evidence.

### WP09 - Exact Patch Distribution

Findings: F17. Conditional follow-up, after WP08 proves the export contract.

1. Define exact stored-dtype replacement slices, base binding, safe encoding, support metadata, artifact/manifest checksums, and attribution/license obligations.
2. Add export/load/apply with wrong-base refusal and explicit already-applied/refusal behavior; never compound arithmetic updates.
3. Compare with the accepted full checkpoint bit for bit and report size including metadata. For the source support, BF16 values alone are 256 KiB; FP32 values are 512 KiB.

**Checks/output:** deterministic distribution round-trip and wrong-base/repeat-application fixtures; documented license-aware application contract.

**Exit/stop:** distribution parity is an artifact property, not a new behavioral-repair claim. No approximate replacement of source exactness to achieve a size target.

### WP10 - Generalization Beyond the Initial Controls

Findings: F18. Conditional follow-up; the initial clean/no-loop negative control is already required by WP02/WP07.

1. Choose a second model/domain or independent failure setting from observed evidence; declare an explicit compatible adapter/profile and independent dataset roles.
2. Test discovery again rather than assuming source layer numbers, alpha, K, directions, or success transfer. Include healthy/no-edit and cheaper decoding comparison arms.
3. Report utility, abstention, preservation, uncertainty, and resources separately for each setting; update the support/claim matrix only from results.

**Checks/output:** independently frozen evaluation reports and an evidence-backed support matrix.

**Exit/stop:** one-model success is not universal repair. No safe edit on a healthy/non-looping model is a valid desired outcome.

### WP11 - Conditional Editor and New-Mechanism Research

Findings: F16, F18. Deferred until WP10 and an explicit scope decision.

1. For an editor arm, verify model access and define trusted, bounded inspection tools and declarative allowlisted proposals; benchmark/confirmation data remain inaccessible. Prefer no arbitrary code execution for the initial interface.
2. Compare editor assistance with the automatic method under the same measured resource budget; record model/version/prompt/proposals/rejections/approval policy.
3. Treat attention-periodicity, multidirectional, quantized/sharded, or other new mechanisms as separately motivated experiments with new adapter/numerical/preservation gates.

**Checks/output:** independent research protocol and constrained-interface/control evidence, not unconditional new MVP requirements.

**Exit/stop:** no editor-availability assumption, general capability claim, or unbounded new intervention family substitutes for a failed deterministic-discovery gate.

## 4. Immediate Implementation Queue

### Deep review and WP02a / P1-2 / P1-3 engineering increments (2026-12-04)

Following the 2026-12-04 deep review ([REVIEW.md Section 10][deep-review]), three
offline engineering increments are complete:
1. **P0-1 / P0-2 code + CI upgrades:** `BatchLimits`, streaming JSONL,
   incremental evidence hashing, opt-in GSM8K projection bridge, NGC
   `admit-runtime` / `generate-records` ([runner.py](../src/llm_loop_fix/runner.py)),
   legacy `diagnose` deprecation warning, `tests/test_runner_and_scale.py`, and
   upgraded [CI workflows](../.github/workflows/ci.yml) (Ruff NGC/hook lint,
   ShellCheck `gpu-ngc/check.sh`, and wheel/sdist `packaging` job).
2. **P0-3 prep + P1-2 + P2 manifest hardening:** deterministic MIT GSM8K pilot
   and order-invariant disjoint `main/train` split CLI builder
   (`prepare-gsm8k` in [prepare.py](../src/llm_loop_fix/prepare.py)), fail-closed
   layer discovery (`allow_fallback=False`), complement post-recovery clean
   spans and per-`item_id` balancing in [probe.py](../src/llm_loop_fix/probe.py),
   `TokenTailSpec`, `BatchLimits`, flexible `min_positive_columns`, and bounded
   multi-alpha rollback sweep (`run_recorded_alpha_sweep`) in
   [verify.py](../src/llm_loop_fix/verify.py), hardened cross-field invariants
   in legacy `validate_edit_manifest` ([manifest.py](../src/llm_loop_fix/manifest.py)),
   and unit tests in [test_prepare.py](../tests/test_prepare.py) and
   [test_p12_and_manifest.py](../tests/test_p12_and_manifest.py).
3. **P1-3 norm-matched controls + WP07 selection/confirmation engine:** post-cast
   stored-dtype Frobenius norm-matched orthogonal random-direction and
   random-column control builders (`build_norm_matched_random_direction_control`,
   `build_norm_matched_random_column_control` in
   [localize.py](../src/llm_loop_fix/localize.py)), optional `norm_rel_tol`
   certification in `audit_control_perturbations` and profile-scaled WP07
   containers in [verify.py](../src/llm_loop_fix/verify.py), pure-Python WP07
   development selection and calibrated problem-clustered confirmation
   (exact Studentized-t CI + sign-flip permutation test + `min_problems >= 16`
   guard + overlap/preservation/perplexity gating in
   [selection.py](../src/llm_loop_fix/selection.py)), recorded
   `select-development` and `confirm-repair` CLI commands in
   [cli.py](../src/llm_loop_fix/cli.py) (keeping `export_validated_checkpoint`
   and `run` disabled), and tests in
   [test_wp07_selection.py](../tests/test_wp07_selection.py) and
   [test_norm_matched_controls.py](../tests/test_norm_matched_controls.py).
4. **Two-environment CLI bridge + WP07 clean preservation prep + CI failure
   annotations:** `grade_and_observe_batch` / `grade-records` in
   [evaluation.py](../src/llm_loop_fix/evaluation.py) + [cli.py](../src/llm_loop_fix/cli.py)
   (attaching `RepetitionSpec` + optional `TokenTailSpec` health and pinned
   `math-verify@0.9.0` grading to raw NGC JSONLs before `select-development` /
   `confirm-repair`), `prepare_clean_corpus` / `prepare-clean-corpus` with the
   32-item MIT built-in clean non-math preservation corpus and run-manifest
   overlap quarantine in [prepare.py](../src/llm_loop_fix/prepare.py),
   `measure_recorded_clean_perplexity` / `measure-perplexity` in
   [verify.py](../src/llm_loop_fix/verify.py) (stored-dtype `torch_dtype="auto"`),
   GitHub Actions `::error::` annotation wrapper in
   [.github/scripts/run_with_annotations.py](../.github/scripts/run_with_annotations.py),
   and tests in [test_end_to_end_cli_bridge.py](../tests/test_end_to_end_cli_bridge.py).
5. **GPU-readiness fixes + WP06→NGC unvalidated trial candidate materializer:**
   fixed `math_qwen_boxed_v1` prompt wrapping (`build_math_prompt`) in
   [prepare.py](../src/llm_loop_fix/prepare.py) and `BatchEncoding` unwrapping
   in `prepare.py`/`runner.py`, added optional `--gpu-memory-utilization` and
   `--enforce-eager` knobs to `admit-runtime` and `generate-records` in
   [runner.py](../src/llm_loop_fix/runner.py) + [cli.py](../src/llm_loop_fix/cli.py),
   and added byte-preserving unvalidated trial checkpoint staging
   (`materialize_trial_checkpoint` in [manifest.py](../src/llm_loop_fix/manifest.py),
   `build_trial_candidate_grid` in [verify.py](../src/llm_loop_fix/verify.py),
   `localize-candidates` in [cli.py](../src/llm_loop_fix/cli.py)) that preserves
   all untouched/MTP safetensors while keeping `export_validated_checkpoint` and
   CLI `run` disabled.
6. **Turnkey WP02a 16×2 RTX A3000 pilot budget & runner kit:** added pure-Python
   lock-safe MIT GSM8K exporter (`export-gsm8k`), prospective budget contract
   writer (`write-pilot-budget`), and consolidated behavioral + RTX A3000
   feasibility summarizer (`summarize-pilot`) in [pilot.py](../src/llm_loop_fix/pilot.py)
   + [cli.py](../src/llm_loop_fix/cli.py), atomic `--output-json` on
   `admit-runtime`, receipt-chained two-environment host/NGC runner in
   [scripts/run_wp02a_pilot.sh](../scripts/run_wp02a_pilot.sh), and unit tests
   in [test_wp02a_pilot.py](../tests/test_wp02a_pilot.py).
7. **Turnkey WP05–WP07 discovery, causal control, pruning, WSL2 doctor, and
   PLAN archival:** added pure-Python [discovery.py](../src/llm_loop_fix/discovery.py)
   and CLI subcommands (`write-discovery-budget`, `assemble-dev-candidates`,
   `compare-causal-controls`, `prune-trial-checkpoint`, `summarize-discovery`),
   read-only WSL2 RTX A3000 preflight doctor
   ([scripts/wsl_gpu_doctor.sh](../scripts/wsl_gpu_doctor.sh)), staged
   two-environment WP05–WP07 runner
   ([scripts/run_wp07_discovery.sh](../scripts/run_wp07_discovery.sh)) with
   disk-safe post-grading trial `.safetensors` pruning, unit tests in
   [test_wp07_discovery.py](../tests/test_wp07_discovery.py), CI ShellCheck +
   packaging coverage, and verbatim archival of historical Sections 5+ into
   [docs/PLAN_HISTORY.md](PLAN_HISTORY.md).
8. **Colab / cloud GPU kit & pure-CPU `transformers` wiring backend:** added
   non-reproduction `transformers` generation support (`record_transformers_generations`
   + `EvaluationProfile.transformers_sampling_kwargs` in [records.py](../src/llm_loop_fix/records.py),
   lazy CPU/CUDA PyTorch/Transformers runner dispatch in [runner.py](../src/llm_loop_fix/runner.py),
   and configurable `--backend`/`--dtype`/`--max-new-tokens`/`--max-model-len` flags
   in [prepare.py](../src/llm_loop_fix/prepare.py) while keeping strict `vllm` /
   `source_reproduction` defaults untouched), container-free Colab/native CUDA/CPU
   environment doctor (`doctor-env`) and symlink-safe metadata-only Google Drive
   checkpoint mirror/hydrate helper (`sync-checkpoints`, never uploading
   `.safetensors` shards) in [cloud.py](../src/llm_loop_fix/cloud.py), container-free
   runner [scripts/run_native_gpu.sh](../scripts/run_native_gpu.sh) supporting
   `strict-bf16` (L4/A100/A3000), `t4-exploratory` (`sm_75`), and `cpu-wiring`
   modes, and full tiny-model CPU E2E wiring + unit tests in
   [test_cloud_and_cpu_e2e.py](../tests/test_cloud_and_cpu_e2e.py).

No dependency locks or experiment allowances changed.

**Verification boundary (2026-12-06):** Increments 1–9 (Dev PR 0 / #1 at
`c73273f`), PR review & Codex hardening (Dev PR 1 / #2 at `bf86aaa`),
post-PR #2 GPU-readiness hardening, and live Colab NVIDIA L4 (`strict-bf16`,
`vllm@0.34.0`, `torch@2.14.0`, `transformers@5.22.2`) runtime admission +
WP02a 16×2 MIT GSM8K behavioral pilot (`locally_reproduced`,
`repair_acceptance_validated: false`) have completed. WP05–WP07 automatic
discovery, norm-matched causal controls, independent confirmation, and
validated export remain pending GPU execution; `export_validated_checkpoint`
and CLI `run` remain disabled.

**Two-environment workflow (R06):** prepare frozen manifests via
`prepare-gsm8k` and `prepare-clean-corpus`, verify the runtime via
`admit-runtime` (with `--gpu-memory-utilization` / `--enforce-eager` if needed
for 12 GB VRAM), generate on GPU via `generate-records` (and optionally measure
stored-dtype clean perplexity via `measure-perplexity`), materialize unvalidated
diagnostic trial candidates + norm-matched controls via `localize-candidates`,
and grade/select/confirm offline via `grade-records --envelope profile`,
`diagnose-records --envelope profile`,
`compare-records --envelope profile --allow-gsm8k-projection-bridge`,
`select-development --envelope profile`, and `confirm-repair --envelope profile`.

### Active outcome and prioritized next slices

The active research outcome is now **WP05–WP07: controlled automatic
localization, post-cast Frobenius norm-matched causal controls, clean
preservation, and independent confirmation on disjoint MIT `openai/gsm8k`
train splits** (following the completed 2026-12-06 WP02a `source_reproduction`
pilot below), executed via `notebooks/colab_l4_a100_runner.ipynb`
(`EXPERIMENT_WORKFLOW="discovery"`, `strict-bf16`, `CHUNK_SIZE=16`,
`ENFORCE_EAGER=False` on Colab L4/A100) or `scripts/run_wp07_discovery.sh` on
local RTX A3000.

#### 2026-12-06 WP02a Strict-BF16 Pilot Receipt (`locally_reproduced`, `source_reproduction_pilot_only`)
- **Experiment / Run / Budget:** `wp02a-gsm8k-pilot-16x2` | `run_sha256=0ddc2c678dfe738f9ecf68467e5d7033477b5c39fa4542c32090d25a62cd16ca` | `budget_contract_sha256=8cce384c16b752698841bd073c4964ef50403e4a19bcec7a375fe0ec76b86827`
- **Runtime / Hardware:** `native:strict-bf16:vllm:0.34.0` on `NVIDIA L4` (`sm_89`, `bfloat16`, `max_new_tokens=32768`, `math-verify@0.9.0`, `admit-runtime` passed for immutable base + exact WP01 `p50c` replay; `repair_acceptance_validated: false`).
- **Behavioral outcome (16 GSM8K `main/test` items × 2 samples = 32 paired samples, `not_comparable=0`):**
  - Accuracy: `base 15.625% (5/32)` -> `wp01_replay 56.25% (18/32)` (**+40.625 pp**; `13` rescued, **`0` regressed**, `5` both correct, `14` both wrong; problem-level `11` improved, `5` tied, `0` regressed).
  - 32,768-token cap hits: `84.375% (27/32)` -> `6.25% (2/32)` (`-78.125 pp`; all `13/13` rescued samples were base cap-hits).
  - Usable boxed answer rate: `15.625% (5/32)` -> `90.625% (29/32)`; median generated tokens `32,768` -> `9,839.5` (mean delta `-14,981.4` tok/sample).
  - Throughput & feasibility: `base` at `CHUNK_SIZE=4` (`3,740.3s`, `246.8 tok/s`, `923,045` tok); `wp01_replay` resumed at `CHUNK_SIZE=16` (`463.7s`, `956.7 tok/s`, `443,640` tok — 3.88× faster, ~10.6 h extrapolated for full 1,319-item `wp01_replay` arm on L4). Observed `peak_vram_bytes=0.0` exposed vLLM v1 worker-process VRAM reporting gap (fixed via `torch.cuda.mem_get_info` in `runner.py`).
  - **WP03/WP05 diagnostic finding:** default exact n-gram repetition flagged only `12/32` (`37.5%`) of base samples vs. `27/32` (`84.4%`) real cap-hits (`15/27` non-exact/rambling/tail cap-hits missed), while `3/5` `new_loop` flags on `wp01_replay` occurred on cleanly solved answers (`2` rescued, `1` both_correct).

| Priority | Slice | Specific gap & owning code | Observable evidence to advance |
| --- | --- | --- | --- |
| **P0-1** | **Scale batch, token, and file envelopes (R01)** — *merged, CI & live L4 verified* | `BatchLimits` (widened to `max_model_len * 192` after live 32K JSON-escaped record >1 MiB), streaming JSONL, incremental SHA-256 diagnosis, `--envelope {strict,profile}`, and `--allow-gsm8k-projection-bridge` verified on live L4 32K run (`59fbc71`). | Done. |
| **P0-2** | **Qwen3.5-0.8B runtime admission check & resumable vLLM runner (R02)** — *live L4 verified* | `admit-runtime` passed on live `NVIDIA L4` (`vllm@0.34.0`, `bfloat16`) verifying exact 15-MTP parity, BF16 target dtypes, pinned Qwen3.5 `<think>` chat template, and live EOS behavior; resumable `generate-records` completed both arms with Drive checkpoint recovery. | Done. |
| **P0-3** | **WP02a bounded MIT GSM8K pilot (R03)** — *locally reproduced (2026-12-06)* | Prospectively budgeted 16×2 strict-BF16 pilot (`run_sha256=0ddc2c67...`) completed on NVIDIA L4 (`+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits `84.4% -> 6.25%`); `repair_acceptance_validated: false`. | Done (pilot gate met; full 1,319-item run remains optional/separately budgeted). |
| **P1-1** | **WP02a full GSM8K reproduction** *(optional follow-up)* | Full 1,319-item (`2,638` samples/arm) comparison under frozen `source_reproduction` (~10.6 h candidate + ~22 h base at `CHUNK_SIZE=16` on L4, or faster on A100/H100) if separately budgeted. | Complete paired GSM8K reproduction report with discrepancies vs. `source_reported` metrics and exact uncertainty. |
| **P1-2** | **Unify legacy & recorded pipelines (R04)** — *merged & CI-verified; 32K OOM guard added* | `probe.py` (`use_cache=False`, `logits_to_keep=1` preventing 16.3 GiB `lm_head` OOM on 32K traces), `localize.py`, `verify.py`, and `manifest.py` merged and tested offline. | Done offline (green GitHub Actions `pytest`). |
| **P1-3** | **Norm-matched controls & WP07 selection/confirmation engine (R05)** — *active critical path (live GPU run next)* | Post-cast Frobenius norm-matched controls (`localize.py`), norm-certified control auditing & `build_trial_candidate_grid` (`verify.py`), pure-Python selection & calibrated Studentized-t/permutation confirmation (`selection.py`), 32-item MIT clean preservation corpus (`prepare.py`), and Drive-resumable runners ready; live GPU discovery/confirmation not yet run. Note WP02a finding that 15/27 base cap-hits evaded exact n-gram detection. | Run prospectively budgeted WP05–WP07 discovery + confirmation on Colab L4/A100 (`EXPERIMENT_WORKFLOW="discovery"`) or RTX A3000 and record `wp07_discovery_summary.json` + `causal_controls_report.json` + `confirmation_report.json`. |
| **P2** | **Legacy manifest invariants & maintenance (R07, R08)** — *merged & CI-verified* | Hardened `validate_edit_manifest` and `docs/PLAN_HISTORY.md` archive merged to `main`. | Done offline (green GitHub Actions `pytest`). |

**Recent completed offline increments (retained):**
- **2026-12-05 (Increment 9 — Colab L4/A100 kit, WP01 staging & HTML dashboard):**
  added hash-pinned `Qwen/Qwen3.5-0.8B` + exact WP01 sparse BF16 staging
  ([staging.py](../src/llm_loop_fix/staging.py), `stage-wp01`), self-contained
  offline HTML + Markdown paired comparison dashboard with inline SVG charts
  and strict XSS escaping ([report.py](../src/llm_loop_fix/report.py),
  `render-report`), `.html` mirroring in `cloud.py`, runner dashboard wiring
  in `scripts/run_native_gpu.sh`, ready-to-run Colab notebook
  ([notebooks/colab_l4_a100_runner.ipynb](../notebooks/colab_l4_a100_runner.ipynb)),
  and `tests/test_colab_and_report.py` (merged via PR #1 `c73273f` and hardened
  in PR #2 `bf86aaa`).
- **2026-12-05 (Increment 8 — Colab/cloud kit & CPU backend):** passed green
  hosted CI at `440b9b8` on `venim1103-dev/llm-loop-fix` (Python 3.10/3.12 CPU
  + Wheel & Sdist packaging).
- **2026-12-04 (Sprint 3 — P1-3 controls & WP07 engine):** added post-cast
  Frobenius norm-matched orthogonal random-direction and random-column controls
  in [localize.py](../src/llm_loop_fix/localize.py), `norm_rel_tol` certification
  and profile-scaled WP07 grids in [verify.py](../src/llm_loop_fix/verify.py),
  pure-Python WP07 development selection and calibrated Studentized-t +
  sign-flip permutation confirmation in
  [selection.py](../src/llm_loop_fix/selection.py), `select-development` /
  `confirm-repair` CLI subcommands, and `test_wp07_selection.py` /
  `test_norm_matched_controls.py` (awaiting GitHub Actions CI).
- **2026-12-04 (Sprint 2 — P0-3 prep, P1-2, P2 manifest):** added `prepare.py`
  (`prepare-gsm8k` pilot + disjoint train-splits CLI), fail-closed layer
  discovery, post-recovery clean spans & per-`item_id` balancing, `TokenTailSpec`
  + flexible `min_positive_columns` + `run_recorded_alpha_sweep`, hardened
  legacy `validate_edit_manifest`, and `test_prepare.py` /
  `test_p12_and_manifest.py` (awaiting GitHub Actions CI).
- **2026-12-04 (Sprint 1 — P0-1/P0-2 code + CI):** added `BatchLimits`,
  streaming JSONL ingestion, incremental evidence hashing, opt-in GSM8K
  projection bridge, `runner.py` (`admit-runtime` / `generate-records`), legacy
  `diagnose` deprecation warning, `tests/test_runner_and_scale.py`, and
  upgraded CI workflows.
- **2026-11-19:** `run_recorded_discovery_trial` in
  [verify.py](../src/llm_loop_fix/verify.py) connected one exact baseline
  capture to diagnosis, bounded recorded-span probing, signed-writer freezing,
  and a single reversible transaction on controlled fixtures (1,461 tests
  passing on Python 3.10/3.12). None of these offline increments establish
  empirical repair.

### Outcome-checkpoint hook pilot

**Implemented, fixture-tested, unverified in the active host.**
The [repository command hook](../.github/hooks/outcome-checkpoint.json) uses
`sessionStart` and every eighth successful `postToolUse` as advisory review
triggers; it neither blocks turns nor changes permissions. Do not spend further
engineering cycles on hook host-portability unless explicitly requested; the
instruction-level review controls in [AGENTS.md][agent-workflow] remain in
force. References: [Copilot hooks][copilot-hooks], [VS Code hooks][vscode-hooks],
and [SDK hooks][sdk-hooks].

### Empirical target, NGC candidate, and unchanged external blockers

| Track / Gate | Current status & missing evidence |
| --- | --- |
| **WP02a (active): NGC vLLM + MIT GSM8K** | Opt-in [NGC `26.05-py3` profile][ngc-profile] passed isolated and in-container Podman GPU smoke on RTX A3000 (`--expect-existing-container` workaround noted for Dev Containers CLI 0.87.0 / Podman 4.9.3; fresh-launch stall cause still uninvestigated). Still requires P0-1 scale-cap fix, P0-2 live Qwen3.5 EOS/MTP check + resumable runner, and a prospectively budgeted pilot before full run. |
| **WP02b (decoupled): MATH-500** | Blocked on missing explicit dataset card license / upstream competition-problem rights and incidental PRM800K quarantine; does **not** block WP02a. |
| **WP02c (decoupled): IFEval** | Blocked on NLTK `punkt_tab` / `langdetect` rights and official checker kwargs normalization; does **not** block WP02a or math discovery. |
| **WP07 / WP08: Confirmation & Validated Export** | Blocked on WP02a behavioral evidence, P1-3 norm-matched controls & selection/confirmation implementation, disjoint MIT splits, and an independent clean non-math preservation corpus. `export_validated_checkpoint` and CLI `run` remain disabled. |

All previous hard limits and closed attempts remain in force, including native
approaches 369/373/376 (no delayed 376 probe or fourth renamed candidate), the
failed 387/389 source census, and the unread 78,235-byte system C++ `limits`
header under its unchanged 64-KiB candidate envelope. Section 392's completed
private static result is retained unintegrated; do not rerun it or open another
static-audit slice. Preserve ignored `.runs/` assets and historical failures.
Do not start full benchmarks, editor integrations, training, or
attention/quantization expansion without fresh prospective authorization.

[agent-workflow]: ../AGENTS.md
[deep-review]: REVIEW.md#10-deep-project-and-architecture-review-2026-12-04
[live-queue]: #4-immediate-implementation-queue
[ngc-profile]: ../.devcontainer/README.md#experimental-nvidia-ngc-backend
[recorded-comparison]: ../README.md#recorded-comparison
[copilot-hooks]: https://docs.github.com/en/copilot/reference/hooks-reference
[vscode-hooks]: https://code.visualstudio.com/docs/agent-customization/hooks
[sdk-hooks]: https://docs.github.com/en/copilot/how-tos/copilot-sdk/features/hooks

## 5. Archived Historical Receipts

Dated historical execution receipts (Sections 5 onward, 2026-11-06 through
2026-12-04) are preserved verbatim in [docs/PLAN_HISTORY.md](PLAN_HISTORY.md).
All closed hard budgets, failed attempts, and immutable constraints recorded
there remain in force.
