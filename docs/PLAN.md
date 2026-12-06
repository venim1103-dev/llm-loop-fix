# Roadmap and Step-by-Step Execution Guide

Revision: 2026-12-06 (WP02a strict-BF16 pilot and WP05–WP07 live NVIDIA L4
automatic discovery round 1 locally reproduced; causal-control specificity
passed (`targeted_outperforms_controls`), held-out confirmation returned
principled `no_patch` (`repair_acceptance_validated: false`); historical
receipts keep their original dates).

**Execution state: WP02a pilot and WP05–WP07 round 1 complete
(`locally_reproduced`, `overall_outcome: confirmation_no_patch`,
`repair_acceptance_validated: false`).** Follow [section 4][live-queue]
for the active queue, forensic findings, and round-2 engineering decision
options. Closed hard budgets and historical constraints remain unchanged.

**Current milestone: analyze WP05–WP07 round-1 forensic findings and decide
the bounded round-2 automatic-discovery upgrade before any new GPU budget.**
WP00, WP01 (exact published-artifact replay), WP02a 16×2 MIT GSM8K
strict-BF16 pilot (`+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits
`84.4% -> 6.25%`; `base` on `NVIDIA L4`, `wp01_replay` on `NVIDIA A100-SXM4-40GB`),
WP05 live 32K probing/localization, and WP06 post-cast Frobenius norm-matched
causal controls (`targeted_outperforms_controls`, `+34.4 pp` over random-direction
and `+25.0 pp` over random-column at `alpha=2.0` on `NVIDIA L4`) have passed
their declared gates. WP07 held-out confirmation (`+21.9 pp`, `+10/-3`,
`CI=[-0.019, +0.456]`, `p=0.0618`) and clean preservation (`PPL 0.9917x PASS`,
clean accuracy `+21.9 pp`, `+9/-2`) returned principled `no_patch` under the
frozen acceptance policy; `export_validated_checkpoint` and CLI `run` remain
disabled. Full machine-readable provenance is recorded in
[wp02a-wp07-live-l4-evidence-20261206.json](wp02a-wp07-live-l4-evidence-20261206.json).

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
- [x] Establish portable profiles, datasets, and bounded live behavioral pilot (WP02a 16×2 MIT GSM8K `locally_reproduced`; full 1,319-item run optional).
- [ ] Validate the automatic method before describing it as a working repair tool (WP06 causal specificity passed live on L4; WP07 round 1 returned principled `no_patch`).

Checkboxes above describe actual document/delivery work, not completion of the automatic pipeline. WP00's local/hosted/image gates, WP01's exact-artifact gate, WP02a's bounded pilot gate, and WP06's live causal-control specificity gate pass. Hash parity, pilot reproduction, and development causal specificity do not validate accepted repair; WP07 round 1 returned principled `no_patch` and validated export remains disabled.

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
| WP02a | Pilot complete (`locally_reproduced` 2026-12-06: `admit-runtime` passed, 16×2 MIT GSM8K `+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits `84.4% -> 6.25%`; `base` on L4, `wp01_replay` on A100-40GB); full 1,319-item run optional | WP01 for edited artifact | Optional separately budgeted full 1,319-item matched GSM8K reproduction |
| WP02b | Deferred on external rights: MATH-500 source inventory complete, missing explicit card license / competition-problem clearance | WP02a runtime/runner; explicit upstream rights decision | Rights-cleared MATH-500 admission and matched behavioral reproduction |
| WP02c | Deferred on external rights: IFEval static checker inventory complete, blocked on NLTK `punkt_tab` / `langdetect` rights and checker kwargs | WP02a runtime/runner; NLP resource rights clearance | Rights-cleared official IFEval execution and cross-domain generalization report |
| WP03 | In progress: declared-pattern health, exact periodic-block admission and negative controls offline-tested; live L4 runs confirmed exact n-gram detection misses ~half of 32K cap-hits | WP02a's record/profile contracts | Shared independent health observations, scaled envelopes, and safe no-loop diagnosis |
| WP04 | In progress: frozen numerical lifecycle offline-tested; live BF16 trial materialization + pruning verified across 9 trial arms (`14.64 GiB` reclaimed, immutable base untouched) | WP00, WP01's artifact contract | Validated proposal/materialization and exception-safe patch lifecycle |
| WP05 | Round 1 complete (`locally_reproduced` 2026-12-06 on NVIDIA L4): 32K probing succeeded without OOM (`logits_to_keep=1`); unfiltered top-2 picked `layers.23.mlp.down_proj` + `layers.15.self_attn.o_proj`, excluding `layers.19.mlp.down_proj` (#3, peak col `11` score `0.0896`, `4.6×` any edited column) | WP02a, WP03 | Optional round-2 MLP `down_proj`-only filter (`--target-family mlp_only`) to prevent `self_attn.o_proj` dilution |
| WP06 | **Passed live specificity gate (2026-12-06 on NVIDIA L4):** `overall_verdict=targeted_outperforms_controls` across post-cast Frobenius norm-matched controls (`rel_err <= 1.0e-5`): `targeted_a2` `37.5%` (+31.25 pp, +10/-0, PPL `0.9917×`) vs `ctrl_dir_a2` `3.1%` (-3.1 pp) and `ctrl_col_a2` `12.5%` (+6.25 pp) | WP02a, WP05; WP04 before persistent edits | Passed for round-1 feasibility; re-verify under any round-2 target-family/alpha change |
| WP07 | Round 1 complete (`confirmation_no_patch`, 2026-12-06 on NVIDIA L4): dev selected `targeted_a2`; untouched confirmation gained `+21.9 pp` (`+10/-3`, `CI=[-0.019, +0.456]`, `p=0.0618`) and clean corpus passed PPL (`0.9917×`) & gained `+21.9 pp` (`+9/-2`) but tripped zero-regression/CI/p gates due to stochastic 32K cap-hits | WP02a, WP03, WP04, WP06 | Round-2 edit/sample-size improvement on a **fresh** disjoint confirmation holdout (never recycling spent round-1 holdout or relaxing frozen thresholds without explicit user direction) |
| WP08 | In progress: recorded-byte coverage/export fixtures; accepted-repair export disabled | WP04, WP07 | Strict provenance (closing legacy `validate_edit_manifest` gaps) and atomically validated export (gated on passing WP07 confirmation) |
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
live-hardware hardening through `e4cb760` (`1,558` local CPU pytest passing),
the WP02a 16×2 MIT GSM8K behavioral pilot (`locally_reproduced`,
`source_reproduction_pilot_only`), and **WP05–WP07 automatic discovery round 1**
(`locally_reproduced`, `causal_control_verdict=targeted_outperforms_controls`,
`overall_outcome=confirmation_no_patch`, `repair_acceptance_validated: false`)
have completed on live Colab CUDA hardware (`native:strict-bf16:vllm:0.34.0`,
`torch@2.14.0`, `transformers@5.22.2`, `math-verify@0.9.0`). Full compact
provenance is stored in
[wp02a-wp07-live-l4-evidence-20261206.json](wp02a-wp07-live-l4-evidence-20261206.json).
`export_validated_checkpoint` and CLI `run` remain disabled.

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

Round 1 of **WP05–WP07** (`wp07-gsm8k-discovery`) completed on live `NVIDIA L4`
hardware (`15` discovery arms in `18,105.0 s` / `5.03 h`, peak VRAM
`17,599.12 MiB`, `9` pruned trial checkpoints reclaiming `14.64 GiB`). The
automatic pipeline **passed the WP06 post-cast Frobenius norm-matched
causal-control specificity gate** (`targeted_outperforms_controls`: `targeted_a2`
beat orthogonal random-direction by **`+34.375 pp`** and random-column by
**`+25.00 pp`** at matched `‖ΔW‖_F = 0.6659`, `rel_err <= 1.2e-6`), and selected
`targeted_a2` cleanly on development (`+31.25 pp`, `10` rescued / `0` regressed,
clean PPL `0.9917×`). On held-out confirmation + clean preservation, the frozen
WP07 gate returned principled **`no_patch`** (`repair_acceptance_validated: false`).

The active engineering decision before budgeting any round-2 GPU run is whether
to implement the bounded forensic-driven round-2 upgrades on a **fresh**
disjoint GSM8K train confirmation split (never recycling round-1 confirmation
items or relaxing frozen acceptance thresholds without explicit user direction):
1. **Target-family filter (`--target-family {all,mlp_only}` in `localize.py` / `cli.py`):**
   prevent `self_attn.o_proj` from displacing `layers.19.mlp.down_proj` (which
   ranked #3 with single-column peak `0.0896` — `4.6×` higher than any edited
   column in #1/#2 — and matches one of the two published `p50c` matrices).
2. **Higher `alpha` sweep (`[1.0, 2.0, 4.0]` or `[2.0, 3.0, 4.0]`):** round 1
   hit the top grid boundary (`alpha=2.0`) while accuracy climbed monotonically
   and clean PPL improved (`0.9917×`), leaving `59.4%` dev / `62.5%` confirm
   cap-hits (vs. `6.25%` on `wp01_replay`).
3. **Larger fresh confirmation split (`CONF_COUNT=32`, disjoint from round-1
   16-item holdout)** to tighten the Studentized-t CI and sign-flip permutation
   power, alongside revisiting clean-corpus evaluation protocol given the
   finding that unmodified base hit 32K caps on `29/32` (`90.6%`) of non-math
   clean items under `enable_thinking=True`.

#### 2026-12-06 WP02a Strict-BF16 Pilot Receipt (`locally_reproduced`, `source_reproduction_pilot_only`)
- **Experiment / Run / Budget / Evidence:** `wp02a-gsm8k-pilot-16x2` | `run_sha256=0ddc2c678dfe738f9ecf68467e5d7033477b5c39fa4542c32090d25a62cd16ca` | `budget_contract_sha256=8cce384c16b752698841bd073c4964ef50403e4a19bcec7a375fe0ec76b86827` | [wp02a-wp07-live-l4-evidence-20261206.json](wp02a-wp07-live-l4-evidence-20261206.json)
- **Runtime / Hardware:** `native:strict-bf16:vllm:0.34.0` (`bfloat16`, `max_new_tokens=32768`, `math-verify@0.9.0`, `admit-runtime` passed on `NVIDIA L4` for immutable base + exact WP01 `p50c` replay; `repair_acceptance_validated: false`). `base` ran on `NVIDIA L4` (`CHUNK_SIZE=4`, `3,740.3 s`, `246.8 tok/s`); `wp01_replay` resumed on `NVIDIA A100-SXM4-40GB` (`CHUNK_SIZE=16`, `463.7 s`, `956.7 tok/s`).
- **Behavioral outcome (16 GSM8K `main/test` items × 2 samples = 32 paired samples, `not_comparable=0`):**
  - Accuracy: `base 15.625% (5/32)` -> `wp01_replay 56.25% (18/32)` (**+40.625 pp**; `13` rescued, **`0` regressed**, `5` both correct, `14` both wrong; problem-level `11` improved, `5` tied, `0` regressed).
  - 32,768-token cap hits: `84.375% (27/32)` -> `6.25% (2/32)` (`-78.125 pp`; all `13/13` rescued samples were base cap-hits).
  - Usable boxed answer rate: `15.625% (5/32)` -> `90.625% (29/32)`; median generated tokens `32,768` -> `9,839.5` (mean delta `-14,981.4` tok/sample).
  - **WP03/WP05 diagnostic finding:** default exact n-gram repetition flagged only `12/32` (`37.5%`) of base samples vs. `27/32` (`84.4%`) real cap-hits (`15/27` non-exact/rambling/tail cap-hits missed), while `3/5` `new_loop` flags on `wp01_replay` occurred on cleanly solved answers (`2` rescued, `1` both_correct).

#### 2026-12-06 WP05–WP07 Round-1 Live L4 Receipt (`locally_reproduced`, `overall_outcome: confirmation_no_patch`)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (code `e4cb760`, `native:strict-bf16:vllm:0.34.0` on `NVIDIA L4`, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | `budget_contract_sha256=aff8f9acf7d5344539cde9834d56dd5a0eb3f3d09093430af5357b680a7a79f6` | `summary_sha256=88693e1ee723fc179181143238d88c34e75f9d49dc4e43868c1ee1f4bab9264b` | `causal_controls_report_sha256=d16535fb49ce330e5a5b9fd6ddad70eaaa64f2a4c87d2ee10e72199b0d2a8bb4` | `selection_artifact_sha256=95e2d01867c3764c533f3e99785d18f7acb91a962edb4f3b2d4a1749e24714d1` | `confirmation_report_sha256=7597f837928422a5804ae60dd462444875cdb0d4b575960961aacbd95d644480` | [wp02a-wp07-live-l4-evidence-20261206.json](wp02a-wp07-live-l4-evidence-20261206.json)
- **WP05 Automatic Localization (`diagnostic_run_sha256=60efa07d...`):** `diag/base` scored `15.625% (5/32)`, `27/32` cap hits, `18/32` exact repetitions (`1,419.3 s`, `637.1 tok/s`, `17,597.1 MiB` VRAM). 32K activation probing completed with zero OOM (`logits_to_keep=1`), materializing 9 trial arms (`3` alphas × `{targeted, ctrl_dir, ctrl_col}`, `top_k_matrices=2`, `top_k_columns=64`):
  - Top-5 ranked culprits: `#1 model.layers.23.mlp.down_proj` (`combined=0.39896`, `act=0.22229`, top col `46=0.01946`, **edited**); `#2 model.layers.15.self_attn.o_proj` (`combined=0.32522`, `act=0.15224`, top col `1719=0.01501`, **edited**); **`#3 model.layers.19.mlp.down_proj`** (`combined=0.30418`, `act=0.18291`, **top col `11=0.0896`, col `1=0.0343` — `4.6×` stronger single-column signal than any edited matrix and an exact matrix match to published `p50c`**, excluded only because `self_attn.o_proj` occupied #2); `#4 model.layers.19.self_attn.o_proj` (`0.29565`); `#5 model.layers.11.self_attn.o_proj` (`0.28527`).
- **WP06 Post-Cast Frobenius Norm-Matched Causal Controls (`development_run_sha256=2a2049f2...`, `overall_verdict=targeted_outperforms_controls`):**
  - Base dev (`16×2=32` samples): `6.25% (2/32)`, `93.75%` cap hits (`30/32`), `62.5%` literal loops (`20/32`), clean PPL `4.4369`.
  - `alpha=0.5` (`‖ΔW‖_F=0.1666`, `rel_err <= 1.0e-5`): `targeted_a0p5` `18.75%` (`+12.5 pp`, `+5/-1`, PPL `0.9960×`) vs `ctrl_dir_a0p5` `12.50%` (`+3/-1`) & `ctrl_col_a0p5` `9.38%` (`+1/-0`) -> `inconclusive_or_no_targeted_gain` (`targeted_a0p5` rejected on dev due to 1 usability regression).
  - `alpha=1.0` (`‖ΔW‖_F=0.3330`, `rel_err <= 4.0e-8`): `targeted_a1` `18.75%` (`+12.5 pp`, `+4/-0`, rep `15.6%`, PPL `0.9950×`) vs `ctrl_dir_a1` `12.50%` (`+2/-0`, PPL `0.9965×`) & `ctrl_col_a1` `12.50%` (`+2/-0`, PPL `1.0133×`) -> **`targeted_outperforms_controls`**.
  - `alpha=2.0` (`‖ΔW‖_F=0.6659`, `128,455` bit-changed BF16 entries, `rel_err <= 1.2e-6`, **selected**): **`targeted_a2` `37.50%` (`+31.25 pp`, `+10/-0`, cap `59.4%`, PPL `4.4002 = 0.9917×`)** vs **`ctrl_dir_a2` `3.12%` (`-3.12 pp`, `+0/-1`, cap `96.9%`, PPL `1.0048×`)** and **`ctrl_col_a2` `12.50%` (`+6.25 pp`, `+2/-0`, cap `87.5%`, PPL `1.0203×`)** -> **`targeted_outperforms_controls`** (**`+34.375 pp`** over random-direction, **`+25.00 pp`** over random-column; clean PPL *improved* on targeted while rising on both random controls).
- **WP07 Held-Out Confirmation & Clean Preservation (`confirmation_run_sha256=d76e29fc...`, `clean_run_sha256=881d9406...`, `overlap_disjoint=true`, `outcome=no_patch`):**
  - Untouched GSM8K train holdout (`16×2=32` samples): `base 15.625% (5/32)` -> `targeted_a2 37.50% (12/32)` (**`+21.875 pp`**, `10` rescued / `3` regressed; `7` problems improved, `7` tied, `2` regressed; cap hits `27/32 -> 20/32`); `95% Studentized-t CI = [-0.01893, +0.45643]`; `sign-flip permutation p = 0.06175` (> `0.025`); `usable_regressions = 3` (> `0`).
  - 32-item MIT Clean Corpus (`32×1=32` samples): clean perplexity **PASSED** (`0.9917× <= 1.25×`); clean accuracy rose **`34.375% (11/32) -> 56.25% (18/32)` (`+21.875 pp`, `9` rescued / `2` regressed)**; clean cap hits dropped `29/32 -> 18/32` and literal repetitions dropped `20/32 -> 10/32`.
  - Frozen gate failure reasons (5): `confirmation_usability_regression_exceeded`, `confirmation_ci_lower_not_positive`, `confirmation_permutation_p_exceeded`, `clean_preservation_correctness_regression`, `clean_preservation_usability_regression`.
- **Offline Forensic Findings (zero benchmark text committed):**
  - **Zero reasoning/arithmetic regressions on both confirmation and clean splits:** all `3/3` confirmation regressions (`gsm8k-train-1cc4dbb37b6e985d#1`, `gsm8k-train-9266deb7930f6495#0`, `gsm8k-train-9c29d5c6f25d9105#0`) were `finish_reason='length'` 32K cap-hits (`no_extracted_answer`), and all `10/10` confirmation rescues converted base `length` cap-hits to clean `stop` completions.
  - **Clean-corpus base instability under `enable_thinking=True`:** unmodified `Qwen3.5-0.8B` hit the 32K cap on **`29/32` (`90.6%`)** of non-math clean items (finishing cleanly on only `3/32`; `8` cap-hit items still contained an extractable boxed answer before looping). On `clean-mit-0005` both base and `targeted_a2` hit the 32K cap (base looped after emitting a boxed answer); on `clean-mit-0031` candidate hit the 32K cap under stochastic `temperature=0.6` sampling.
  - **Hardware & disk telemetry:** `15` WP05–WP07 `NVIDIA L4` arms totaled **`18,105.0 s` (`301.75 min` / `5.03 h`, `~760–780 tok/s` per GSM8K arm at `CHUNK_SIZE=16`)** with peak VRAM **`17,599.12 MiB`**; `9` pruned trial checkpoints reclaimed `15,722,483,400` bytes (`14.64 GiB`) while keeping immutable base intact. (`wp07_discovery_summary.json` reports `17` telemetry files / `22,309.0 s` because it aggregates the `2` earlier `pilot/` arms totaling `4,204.1 s`.)

| Priority | Slice | Specific gap & owning code | Observable evidence to advance |
| --- | --- | --- | --- |
| **P0-1** | **Scale batch, token, and file envelopes (R01)** — *merged, CI & live L4 verified* | `BatchLimits` (widened to `max_model_len * 192` after live 32K JSON-escaped record >1 MiB), strict ASCII newline JSONL splitting (`e4cb760`), streaming JSONL, incremental SHA-256 diagnosis, `--envelope {strict,profile}`, and `--allow-gsm8k-projection-bridge` verified on live L4 32K runs. | Done. |
| **P0-2** | **Qwen3.5-0.8B runtime admission check & resumable vLLM runner (R02)** — *live L4 verified* | `admit-runtime` passed on live `NVIDIA L4` (`vllm@0.34.0`, `bfloat16`) verifying exact 15-MTP parity, BF16 target dtypes, pinned Qwen3.5 `<think>` chat template, and live EOS behavior; resumable `generate-records` completed 17 arms across pilot + discovery with Drive checkpoint recovery and device-wide VRAM telemetry (`17,599 MiB`). | Done. |
| **P0-3** | **WP02a bounded MIT GSM8K pilot (R03)** — *locally reproduced (2026-12-06)* | Prospectively budgeted 16×2 strict-BF16 pilot (`run_sha256=0ddc2c67...`) completed (`base` on L4, `wp01_replay` on A100-40GB; `+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits `84.4% -> 6.25%`); `repair_acceptance_validated: false`. | Done (pilot gate met; full 1,319-item run remains optional/separately budgeted). |
| **P1-1** | **WP02a full GSM8K reproduction** *(optional follow-up)* | Full 1,319-item (`2,638` samples/arm) comparison under frozen `source_reproduction` (~10.6 h candidate on A100-40GB or ~22 h base at `CHUNK_SIZE=16` on L4) if separately budgeted. | Complete paired GSM8K reproduction report with discrepancies vs. `source_reported` metrics and exact uncertainty. |
| **P1-2** | **Unify legacy & recorded pipelines (R04)** — *live L4 verified* | `probe.py` (`use_cache=False`, `logits_to_keep=1` verified OOM-free on 32K traces), `localize.py`, `verify.py`, and `manifest.py` verified offline and end-to-end on live L4. | Done. |
| **P1-3** | **WP05–WP07 norm-matched controls & confirmation (R05)** — *round 1 complete (`targeted_outperforms_controls`, `confirmation_no_patch`)* | Live L4 round 1 passed WP06 causal specificity (`+34.4 pp` over random-direction, `+25.0 pp` over random-column at `alpha=2.0`) and dev selection (`+31.25 pp`, `+10/-0`), then returned principled `no_patch` on held-out confirmation (`+21.9 pp`, `+10/-3`, `p=0.0618`) and clean preservation (`+21.9 pp`, `+9/-2`, PPL `0.9917×`) due to `self_attn.o_proj` dilution, `alpha=2.0` ceiling, and stochastic 32K cap-hits. | **Next decision point:** add `--target-family mlp_only` filter in `localize.py`/`cli.py` + prospectively budget round-2 discovery with expanded alpha grid and a **fresh** disjoint confirmation split (`CONF_COUNT=32`), keeping frozen thresholds unchanged unless explicitly redirected. |
| **P2** | **Legacy manifest invariants & maintenance (R07, R08)** — *merged & CI-verified* | Hardened `validate_edit_manifest` and `docs/PLAN_HISTORY.md` archive merged to `main`. | Done offline (green GitHub Actions `pytest`). |

**Recent completed offline increments (retained):**
- **2026-12-06 (Live-hardware hardening through `e4cb760`):** Colab subprocess
  output streaming, `--no-deps` editable install preserving CUDA `torch`/`vllm`
  ABI, widened 32K JSONL `BatchLimits.for_run`, frozen pilot manifest reuse,
  device-wide `torch.cuda.mem_get_info` VRAM sampling, `use_cache=False` +
  `logits_to_keep=1` 32K probe OOM guard, and strict ASCII newline JSONL
  splitting (`_split_jsonl_lines`, fixing `openai/gsm8k` `main/train` row 2382
  `\u2028`/`\u2029` line splitting; `1,558` local CPU pytest passing).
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
| **WP02a (pilot complete): Strict-BF16 vLLM + MIT GSM8K** | Live `admit-runtime` and bounded 16×2 pilot passed (`+40.6 pp`, `13` rescued / `0` regressed; `base` on L4, `wp01_replay` on A100-40GB); opt-in [NGC `26.05-py3` profile][ngc-profile] also passed RTX A3000 Podman smoke (`--expect-existing-container` workaround noted). Full 1,319-item GSM8K reproduction remains optional and separately budgeted. |
| **WP02b (decoupled): MATH-500** | Blocked on missing explicit dataset card license / upstream competition-problem rights and incidental PRM800K quarantine; does **not** block WP02a or WP05–WP07 math discovery. |
| **WP02c (decoupled): IFEval** | Blocked on NLTK `punkt_tab` / `langdetect` rights and official checker kwargs normalization; does **not** block WP02a or math discovery. |
| **WP06 / WP07 / WP08: Discovery, Confirmation & Validated Export** | Round 1 passed WP06 norm-matched causal specificity (`targeted_outperforms_controls`) on live `NVIDIA L4`, and returned principled WP07 `no_patch` on held-out confirmation + clean preservation. Validated export (`export_validated_checkpoint`) and CLI `run` remain disabled until a round-2 candidate passes confirmation on a fresh disjoint holdout. |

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
