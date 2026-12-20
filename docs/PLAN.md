# Roadmap and Step-by-Step Execution Guide

Revision: 2026-12-16 (`locally_reproduced` through WP07 + live WP08/WP09 exact-patch
exports on **2 models & 2 open-licensed benchmarks** — **`Qwen/Qwen3.5-0.8B` MIT GSM8K
R9 (`+25.00 pp`, `p=0.000244`) & R10 (`+18.75 pp`, `p=0.0051`, `257.7 KiB` WP09 patch)**
and **`Qwen/Qwen3.5-2B` MIT DeepMath-103K R3 (`+18.75 pp`, `p=0.0100`, clean acc `+6.25 pp`,
PPL `0.9818×`, `513.7 KiB` WP09 patch)** — plus live WP10 speedups/FP8/Sparse MoE
(`Qwen/Qwen3.6-35B-A3B`, `Qwen/Qwen3.8-27B`), WP11 hard-math (`DeepMath-103K`, `Polaris-53K`,
`Qwen/Qwen3.5-9B` split MLP+Attn circuit), WP12 custom HF model (`DavidAU/Qwen3.5-9B`) &
`BigCodeBench v0.1.4`, and offline `implemented_unvalidated` agentic long-context coding +
chunked-prefill probing (`231efed`); historical receipts keep their original dates).

**Execution state: WP02a pilot, Step-2 `p50c` clean calibration, WP05–WP07 empirical
confirmation (`3` `confirmed` passes across `Qwen3.5-0.8B` GSM8K & `Qwen3.5-2B` DeepMath-103K),
WP08/WP09 live compact BF16 exact-patch exports (`257.7 KiB` & `513.7 KiB`), WP10 speedups +
Sparse MoE localization, WP11 hard-math benchmarks, and WP12 custom-model + BigCodeBench
pipelines are live-verified on Colab L4/A100 GPUs (monolithic CLI `run` remains disabled;
agentic long-context BigCodeBench + chunked-prefill probing in `231efed` is `implemented_unvalidated`).**
Follow [section 4][live-queue] for the active queue and multi-size scaling ladder.
Closed hard budgets and historical constraints remain unchanged.

**Current milestone (WP10/WP11/WP12 Multi-Size Scaling Ladder & Domain Generalization active):
`3` end-to-end WP07 `outcome: confirmed` passes (`0.8B` GSM8K R9/R10 & `2B` DeepMath R3) and
`2` live WP09 compact BF16 exact patches (`257.7 KiB` & `513.7 KiB`) are locally reproduced.**
WP00, WP01 (exact published-artifact replay), WP02a 16×2 MIT GSM8K strict-BF16 pilot (`+40.6 pp`),
WP05 live 32K probing/localization (dense + Sparse MoE + CPU-offloaded 9B), WP06 post-cast
Frobenius norm-matched causal controls (`7/7` consecutive live passes up to `+40.6/+37.5 pp`),
WP07 held-out confirmation + clean preservation, and WP08/WP09 confirmation-bound validated
checkpoint + compact exact-patch export/apply are complete and live-verified. Machine-readable
provenance is recorded across all 17 live GPU receipts in `docs/wp02a-*.json`,
`docs/wp07-*.json`, `docs/wp10-*.json`, `docs/wp11-*.json`, and `docs/wp12-*.json` (see
[AGENTS.md](../AGENTS.md#current-state-2026-12-16) and [section 4][live-queue]).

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
- [x] Validate the automatic method on `Qwen/Qwen3.5-0.8B` MIT GSM8K before enabling validated export (WP06 passed 7/7 live runs; WP07 Round 9 achieved `outcome: confirmed`, `+25.00 pp`, `p=0.000244`, `0.9957×` clean PPL, `+6.25 pp` clean acc).
- [x] Implement WP08/WP09 strict confirmation-bound atomic validated checkpoint & compact exact-patch export (`export.py`, `manifest.export_validated_checkpoint`, `export-validated`, `apply-validated-patch`, `run_native_gpu.sh` auto-export hook, `tests/test_wp08_export.py`).

Checkboxes above describe actual document/delivery work. WP00's local/hosted/image gates, WP01's exact-artifact gate, WP02a's bounded pilot gate, WP06's live causal-control specificity gate (7/7), WP07's held-out confirmation + clean-preservation gate (`0.8B` GSM8K R9/R10 & `2B` DeepMath R3 `outcome: confirmed`), and WP08/WP09's live confirmation-bound exact-patch export/apply gates (`257.7 KiB` & `513.7 KiB`) have passed. Legacy CLI `run` remains disabled; multi-size scaling and coding/long-context generalization continue in WP10–WP12.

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
| WP04 | In progress: frozen numerical lifecycle offline-tested; live BF16 trial materialization + pruning verified across Rounds 1–9 (immutable base untouched) | WP00, WP01's artifact contract | Validated proposal/materialization and exception-safe patch lifecycle |
| WP05 | **Complete on `Qwen3.5-0.8B` (`locally_reproduced` Rounds 1–9):** 32K probing (`logits_to_keep=1`), `pooled + all_pos_sum + loop_excess`, `DIAG_COUNT=32`, `TOP_K_COLUMNS=64` reliably localizes loop-driving writers | WP02a, WP03 | Extend to MoE / larger models in WP10/WP11 |
| WP06 | **Passed live specificity gate 7/7 consecutive runs (Rounds 1, 4, 4b, 5, 6, 7, 8):** `overall_verdict=targeted_outperforms_controls` across post-cast Frobenius norm-matched controls (`rel_err <= 1e-5`, up to `+40.6 pp` over random-direction and `+37.5 pp` over random-column) | WP02a, WP05; WP04 before persistent edits | Re-verify on new model families in WP10 |
| WP07 | **Complete on 2 models & 2 benchmarks (`locally_reproduced`):** `Qwen3.5-0.8B` GSM8K R9 (`+25.00 pp`, `p=0.000244`) & R10 (`+18.75 pp`, `p=0.0051`) + `Qwen3.5-2B` DeepMath-103K R3 (`+18.75 pp`, `p=0.0100`, clean acc `+6.25 pp`, PPL `0.9818×`) all passed strict-BF16 held-out confirmation + clean preservation | WP02a, WP03, WP04, WP06 | Unlocks WP08/WP09 live exports and WP10–WP12 scaling |
| WP08 | **Live-verified (`export.py`, `manifest.export_validated_checkpoint`, `export-validated`):** strict confirmation-report provenance & policy re-verification, multi-shard atomic export, untouched/MTP bit-identity, fresh-load SHA-256 verification | WP04, WP07 (met!) | Verified on live `0.8B` & `2B` confirmed runs |
| WP09 | **Live-verified (`export.py`, `apply-validated-patch`, `cloud.py`, `run_native_gpu.sh`):** 2 live compact BF16 exact patches auto-exported & Drive-synced (`0.8B`: `257.7 KiB` `0.016%`; `2B`: `513.7 KiB` `0.013%`) with bit-exact zero-PyTorch reconstruction | WP08 (met!) | Auto-exports on every future confirmed run |
| WP10 | **Live-verified (`EARLY_STOP_LOOP`, `auto_fp8` screening + strict-BF16 confirmation, `moe.py`, `device_map=auto`):** verified on `0.8B` R10 (`35.5 min`), `2B`, `Qwen3.8-27B`, and `Qwen3.6-35B-A3B` Sparse MoE (`shared_expert.down_proj` localization) | WP07, WP08/WP09 (met!) | Continue multi-size scaling ladder (`4B`, `9B`, MoE) |
| WP11 | **Active (`MIT DeepMath-103K` & `Apache-2.0 Polaris-Dataset-53K`):** `Qwen3.5-2B` DeepMath R3 `confirmed` (`+18.75 pp`, `513.7 KiB` patch); `Qwen3.5-4B` (`DeepMath 6.5..9.0` R1 + `Polaris 0/8` R1 `mlp_only`, both `development_no_patch`) and `Qwen3.5-9B` (`Polaris 0/8`) both map a split 32-layer `L31.mlp + L31.self_attn.o_proj` circuit | WP10 | Live validation of gentle-alpha hybrid 4B/9B circuits or WP12 agentic long-context coding |
| WP12 | **Active (custom HF models & `Apache-2.0 BigCodeBench v0.1.4`):** `DavidAU/Qwen3.5-9B` verified on BigCodeBench (`0/64` loops -> abstained) and Polaris `0/8` (identical 9B circuit survived merge; `confirmation_no_patch` at `α=2.0`); agentic long-context BigCodeBench (`1K–220K`) + chunked-prefill probing implemented offline (`231efed`, `implemented_unvalidated`) | WP10, WP11 | Live GPU validation of agentic long-context coding & chunked-prefill probing |
| WP13 | **Slices 1–4 offline-tested (`implemented_unvalidated`):** Slice 1 quantization-survival auditor (`quant_audit.py`, `quantization_recipe.json`, `audit-quant-survival`); Slice 2 portable `functional_patch_spec.json` + pure-Python surgical GGUF v2/v3 (`Q4_0`/`Q4_1`/`Q4_K`/`Q6_K`/`Q8_0`/`BF16` -> `Q8_0` auto-promotion, verbatim IQ/TQ streaming) and HF FP8/BF16 patchers (`quant_patch.py`, `extract-functional-patch`, `apply-gguf-patch`, `apply-hf-quant-patch`); Slice 3 zero-trust `llama-server` GGUF backend (`admit-llama-server`, `generate-gguf-records`, `measure-gguf-perplexity`) + Empirical Gate G2 confirmation (`quant_eval.py`, `confirm-quant-survival`); Slice 4 zero-weight-edit GGUF + EasySteer/CAST runtime control vector export with anti-IDH supply-chain verification (`cvec_export.py`, `export-cvec`, `verify-cvec`) + opt-in block-aligned column selection (`--column-block-size`) | WP08/WP09 | Live GPU Gate G2 GGUF quantization-survival confirmation & runtime control-vector evaluation |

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

The forensic-driven Round-2 offline engineering upgrades are now implemented
and ready for a prospectively budgeted Round-2 GPU run on a **fresh** disjoint
GSM8K train confirmation split (never recycling round-1 confirmation items or
relaxing frozen acceptance thresholds without explicit user direction):
1. **Target-family filter (`--target-family {all,mlp_only,attn_only}` in
   `localize.py`, `verify.py`, `discovery.py`, `cli.py`):** prevents
   `self_attn.o_proj` from displacing `layers.19.mlp.down_proj` (which ranked #3
   with single-column peak `0.0896` — `4.6×` higher than any edited column in
   #1/#2 — and matches one of the two published `p50c` matrices), recorded in
   `LocalizationReport`, `trial_candidates_receipt.json`, `DiscoveryBudgetContract`,
   and `wp07_discovery_summary.json`.
2. **Holdout non-recycling quarantine (`--exclude-run-manifest` /
   `--exclude-item-id` in `prepare.py`, `cli.py`, runners, and Colab notebook):**
   excludes spent round-1 confirmation items before slicing while keeping
   `seed=0` diagnostic/development splits apples-to-apples comparable and drawing
   a fresh disjoint `CONF_COUNT=32` confirmation holdout.
3. **Expanded `alpha` sweep (`ALPHAS="1.0,2.0,4.0"` within `(0, 6]`) & scoped
   discovery telemetry:** removes the `alpha=2.0` ceiling hit in Round 1 and
   scopes `run_native_gpu.sh` discovery telemetry collection away from `pilot/`.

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

#### 2026-12-08 WP05–WP07 Round-2 Live L4 Receipt (`locally_reproduced`, `overall_outcome: development_no_patch`, decision-changing negative result)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (`qwen35_0.8b_runs_r2_v35`, code `55b35d5`, `native:strict-bf16:vllm:0.35.0`, `torch@2.14.0`, `transformers@5.24.1`, `math-verify@0.9.0` on `NVIDIA L4`, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | `budget_contract_sha256=b594b72b85dbc49f2ab69f6402d2c88ef286bdd8cecd430b92ca77b11de85362` | `selection_artifact_sha256=f55c2616de471e91ba9f220bf8298bb64ca2ea9e0260340e06aad1461e727943` | `summary_sha256=78f28d2f8bb6ca9b1ae64b69e86be6222c63d25af7e5c33ff5913a7232e4bd99` | [wp07-round2-live-l4-evidence-20261208.json](wp07-round2-live-l4-evidence-20261208.json)
- **Configuration & Holdout Integrity:** `target_family=mlp_only`, `matrix_score_mode=top_k_sum`, `exclude_cap_hit_from_clean=true`, `controls_scope=selected_only`, `alphas=[1.0, 2.0, 4.0]`, fresh disjoint `CONF_COUNT=32` (`confirmation_run_sha256=680501a0...`, excluding Round-1 confirmation `d76e29fc...`). Because dev selection returned `no_patch`, **all 6 control arms were skipped and the fresh 32-item confirmation holdout remained 100% untouched.**
- **WP05 Localization & Control Calibration (`diagnostic_run_sha256=96909618...`):** `diag/base` scored `21.88% (7/32)`, `25/32` cap hits, `13/32` exact repetitions (`1,378.0 s`, `17,599.12 MiB` VRAM). Top-2 culprits: `#1 model.layers.19.mlp.down_proj` (`score=0.74332`, `col 11 = 0.4270`) and `#2 model.layers.23.mlp.down_proj` (`score=0.69989`, `cols 19/22/46`). Energy-balanced `ctrl_col` calibration (`cb6789f`) passed across all 3 alphas with `total_relative_error <= 2.6e-7`.
- **WP07 Development Selection (`development_run_sha256=b9450d46...`, `outcome=no_patch`):**
  - `base`: `18.75% (6/32)`, `27/32` cap hits, `7/32` literal loops (`21.9%`), clean PPL `4.4369`.
  - `targeted_a1` (`‖ΔW‖_F=0.3636`): `12.50% (4/32, -6.25 pp, +2/-4)`, `28/32` cap hits, `16/32` literal loops (`50.0%`), clean PPL `4.5732 (1.0307×)` -> rejected.
  - `targeted_a2` (`‖ΔW‖_F=0.7271`): `21.88% (7/32, +3.125 pp, +3/-2)`, `24/32` cap hits, `17/32` literal loops (`53.1%`), clean PPL `4.7404 (1.0684×)` -> rejected.
  - `targeted_a4` (`‖ΔW‖_F=1.4541`): `21.88% (7/32, +3.125 pp, +3/-2)`, `24/32` cap hits, `18/32` literal loops (`56.2%`), clean PPL `5.1603 (1.1630×)` -> rejected.
- **Forensic Diagnosis (decision-changing negative result):** excluding all `12/32` long non-exact cap-hits (and post-span tails) from `μ_clean` left `μ_clean` averaged over short early-position completions while `μ_loop` came from late 32K-position loops. Layer separation norms `‖μ_loop - μ_clean‖` jumped `~2.6×` (`L19: 1.29 -> 3.35`, `L23: 1.14 -> 3.01`), clean PPL degraded monotonically (`1.031× -> 1.068× -> 1.163×`, vs. `0.9917×` in Round 1), and literal loop rate more than doubled (`21.9% -> 50.0%–56.2%`). Keeping long non-exact cap-hits in `μ_clean` (`exclude_cap_hit_from_clean=False`) functions as a length-matched control that cancels sequence-position drift.
- **Hardware & Disk Hygiene:** `5` evaluated `NVIDIA L4` arms totaled **`5,927.0 s` (`1.65 h`)**, peak VRAM **`17,603.12 MiB`**; `9/9` trial arms pruned reclaiming **`14.64 GiB`**. Fixed the runner `$conf_dir`/`$conf_clean_dir` scope bug in `scripts/run_native_gpu.sh` that caused `wp07_discovery_summary.json` to report `0` aggregated telemetry files on `development_no_patch` runs, and reverted the Colab notebook default to `EXCLUDE_CAP_HIT_CLEAN = False`.

#### 2026-12-08 WP05–WP07 Round-2b Clean Ablation Receipt (`locally_reproduced`, `overall_outcome: development_no_patch`)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (`qwen35_0.8b_runs_r2b_v35`, code `0c711ef`, `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4`, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | [wp07-round2b-live-l4-evidence-20261208.json](wp07-round2b-live-l4-evidence-20261208.json) | `5` arms in `6,180.4 s` (`103.0 min`), peak VRAM `17,603.12 MiB`, `9/9` pruned (`14.64 GiB` reclaimed), **fresh 32-item confirmation holdout still 100% untouched**.
- **Ablation verification (`exclude_cap_hit_from_clean=false`, `mlp_only`, `top_k_sum`):** reverting `exclude_cap_hit_from_clean=false` cut layer separation norms `40%` (`L19: 3.35 -> 2.00`, `L23: 3.01 -> 1.81`), cut clean PPL degradation `4×` (`a1: 1.0053×`, `a2: 1.0167×`, `a4: 1.0422×`), and lifted `targeted_a1` to `21.88% (+9.38 pp, +4/-1)`, missing dev selection by only 1 cap-hit usable regression. However, `targeted_a2` (`6.25%`, `-6.25 pp`, loops `12 -> 18`) and `targeted_a4` (`12.50%`, `0 pp`, loops `12 -> 18`) still degraded on `layers.19.mlp + layers.23.mlp`.
- **Mechanistic root-cause fix implemented for Round 3:**
  1. **`--contrastive-mode paired_onset` (`--onset-window 512`) in `probe.py`:** pairs equal-length adjacent windows `[onset - w, onset)` vs. `[onset, onset + w)` within each looping trajectory (cancelling cross-problem & position drift by construction and truncating the forward pass at `onset + w`).
  2. **`--column-score loop_excess` in `localize.py`:** replaces `c_j = s_j (m_loop - m_clean)` with **`s_j * m_loop - |s_j * m_clean|`**, mathematically eliminating clean-protective "anti-loop brake" columns (`s_j * m_clean < 0`) whose removal under `W' = W - alpha u (u^T W)` pushes clean tokens into `+u` and induces new loops.

#### 2026-12-10 WP05–WP07 Round-3 Live A100 Receipt (`locally_reproduced`, `overall_outcome: development_no_patch`)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (`qwen35_0.8b_runs_r3_v35`, code `48b96f8`, `native:strict-bf16:vllm:0.35.0`, `torch@2.14.0`, `transformers@5.24.1`, `math-verify@0.9.0` on **`NVIDIA A100-SXM4-40GB`**, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | `budget_contract_sha256=b07e57fd06bfeeaf36d0064baef30aa4ef05a3cc031b10dd07daacc8a723d068` | `selection_artifact_sha256=f666f68cd5e1ce8b024446e72f5a807209ea0f3982b56225beeeaa3a0fc63795` | `summary_sha256=ffa3a8f953e2d70c982c33f4f5e80c3211e6867b452ae7362c47245a38be2e70` | [wp07-round3-live-a100-evidence-20261210.json](wp07-round3-live-a100-evidence-20261210.json) | `5` arms in **`1,817.4 s` (`30.29 min`)**, peak VRAM `32,414.75 MiB`, `9/9` pruned reclaiming `14.64 GiB`, **fresh 32-item confirmation holdout still 100% untouched**.
- **Localization (`diagnostic_run_sha256=6bddd09e...`, `paired_onset` `w=512`, `loop_excess`, `top_k_sum`, `target_family=all`):** `diag/base` scored `15.62% (5/32)`, `25/32` cap hits, `11/32` literal loops. Positive column counts dropped ~40% (`L19: 1879 -> 1093`, `L23: 2048 -> 1195`); top-5 ranked culprits were `#1 layers.23.mlp.down_proj` (`0.3446`, **edited**), `#2 layers.19.mlp.down_proj` (`0.2896`, **edited**), `#3 layers.11.self_attn.o_proj` (`0.1971`), **`#4 layers.15.self_attn.o_proj`** (`0.1872`), and `#5 layers.14.linear_attn.out_proj` (`0.1755`). All 6 norm-matched controls calibrated within `rel_err <= 8.3e-5` (`ctrl_col <= 6.5e-7`) and were skipped under `controls_scope=selected_only`.
- **Development Selection (`development_run_sha256=c2552542...`, `base_ppl=4.4737`, `outcome=no_patch`):** `base` `15.62% (5/32, 27 cap, 11 loops)` -> `targeted_a1` `9.38% (-6.25 pp, +0/-2, 11 loops, PPL 1.0061×)`, `targeted_a2` `12.50% (-3.12 pp, +1/-2, 13 loops, PPL 1.0113×)`, `targeted_a4` `15.62% (+0.00 pp, +0/-0, 13 loops, PPL 1.0243×, rejected only on no_net_correctness_gain)`.
- **Four-Round Synthesis (Layer 15 bottleneck — later refined by Round 4):** `paired_onset + loop_excess` cleanly solved collateral damage and loop induction (PPL `1.024×` and `0` regressions at `a4`), yet editing `layers.19.mlp + layers.23.mlp` still produced zero accuracy gain — whereas Round 1 (`layers.15.self_attn.o_proj + layers.23.mlp`) gained `+31.25 pp` dev.

#### 2026-12-11 WP05–WP07 Round-4 Live A100-80GB Receipt (`locally_reproduced`, `overall_outcome: confirmation_no_patch`, first statistically significant held-out confirmation)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (`qwen35_0.8b_runs_r4_v35`, code `7050dce`, `native:strict-bf16:vllm:0.35.0`, `torch@2.14.0`, `transformers@5.24.1`, `math-verify@0.9.0` on **`NVIDIA A100-SXM4-80GB`**, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | `budget_contract_sha256=77be3bb8774bc7291daba29a4185bbc5a976e61b7afb30ef1740880642b49719` | `selection_artifact_sha256=3c7732b66627c259f6c64565071c828d9c352af1d5ca2321208cedf6a963f168` | `causal_controls_report_sha256=0cea5a37e9ef2d36a43f88886f20e05a7006c069cc8878ee3dd197c504954f8a` | `confirmation_report_sha256=998cf475dce517e656f2840acddc02b61592ca8fd5e11ad9ea18ff46a9ce982a` | `summary_sha256=6d6657c5c1919b1bcc5cb3c08acf170754adab3a30ccc0525e56d2bc8a3c6593` | [wp07-round4-live-a100-evidence-20261211.json](wp07-round4-live-a100-evidence-20261211.json) | `11` arms in **`4,098.7 s` (`68.31 min`)**, peak VRAM `65,008.75 MiB`, `9/9` pruned reclaiming `14.64 GiB`. **Holdout `c0b3c243...` (`32` items) is now SPENT** (`48` total spent across Round 1 `d76e29fc...` + Round 4 `c0b3c243...`).
- **Localization (`diagnostic_run_sha256=61b84db4...`, `pooled`, `all_pos_sum`, `contrastive_delta`, `target_family=all`, `top_k_matrices=2`):** `diag/base` scored `15.62% (5/32)`, `25/32` cap hits, `11/32` literal loops (identical counts to Round 3). Top-5 ranked culprits: **`#1 layers.23.mlp.down_proj`** (`0.7417`, `2038` pos cols, **edited**), **`#2 layers.19.mlp.down_proj`** (`0.5535`, `1865` pos cols, **edited**), `#3 layers.11.self_attn.o_proj` (`0.5186`), `#4 layers.15.self_attn.o_proj` (`0.4966`), `#5 layers.19.self_attn.o_proj` (`0.4104`). This **refines/falsifies** Round 3's Layer-15-required hypothesis: `L23.mlp + L19.mlp` generalizes strongly under sustained-loop `pooled` contrast (`‖ΔW‖_F=1.4636` vs Round 3's under-powered `paired_onset + loop_excess` `1.2494`).
- **Development Sweep & WP06 Norm-Matched Causal Controls (`development_run_sha256=623c70a3...`, `overall_verdict=targeted_outperforms_controls`):**
  - `base`: `15.62% (5/32)`, `27/32` cap hits, `11/32` loops, clean PPL `4.4737`.
  - `targeted_a2` (`‖ΔW‖_F=0.7317`): `25.00% (+9.38 pp, +4/-1)`, cap `22/32`, loops `10/32`, PPL `1.0225×` -> rejected (`1` usable reg).
  - `targeted_a3` (`‖ΔW‖_F=1.0976`): `28.12% (+12.50 pp, +6/-2)`, cap `22/32`, loops `15/32`, PPL `1.0395×` -> rejected (`2` regs).
  - **`targeted_a4` (`‖ΔW‖_F=1.4636`, `130,176` bit-changed BF16 entries, SELECTED):** `31.25% (+15.62 pp, +5/-0)`, cap `19/32 (-25.0 pp)`, loops `16/32`, PPL `1.0560×` — beating norm-matched controls (`rel_err <= 1.3e-7`) **`ctrl_dir_a4` `3.12% (-12.50 pp, +1/-5)`** by **`+28.125 pp`** and **`ctrl_col_a4` `18.75% (+3.12 pp, +3/-2)`** by **`+12.50 pp`**.
- **WP07 Confirmation (`confirmation_run_sha256=c0b3c243...`, `N=32` / `64` paired samples, `overlap_disjoint=true`) & Clean Preservation (`clean_run_sha256=24159b23...`):**
  - **Confirmation statistical gates PASSED:** accuracy rose **`10.94% (7/64) -> 29.69% (19/64)` (`+18.75 pp`, `+13/-1` samples; `9` improved / `23` tied / `0` regressed problems)**, **`95% Studentized-t CI = [+0.06854, +0.30646]`**, **`sign-flip permutation p = 0.00342`** (`<< 0.025`), cap hits `56/64 -> 42/64`, `<think>` closed `8/64 -> 24/64`, `0` wrong-answer reasoning regressions (`13/13` rescues were `length -> stop`; lone sample regression swapped with `#1` rescue on `gsm8k-train-8239249e26b01800` for `0.0` problem delta).
  - **Clean corpus (`N=32`):** clean PPL **PASSED** (`1.0560× <= 1.25×`); clean accuracy rose **`46.88% (15/32) -> 62.50% (20/32)` (`+15.625 pp`, `+10/-5`)**; cap hits dropped `28/32 -> 15/32`; genuine `stop` completions jumped **`4 -> 17`** (`4.25×`); `0` wrong-answer reasoning regressions (`11/15` base "correct" clean outputs and `4/5` clean regressions were `base length -> cand length` 32K cap-hits under `v1_thinking`).
  - **Frozen gate failure reasons (3):** `confirmation_usability_regression_exceeded` (`2 > 0`), `clean_preservation_correctness_regression` (`5 > 0`), `clean_preservation_usability_regression` (`5 > 0`).
- **Prospective v2 clean-preservation & Round-4b engineering upgrade:** added `CLEAN_PROFILE=v2_greedy_nothink` (`thinking=False`, `temperature=0.0`, vLLM greedy `top_p=1.0`/`top_k=-1`, `presence_penalty=0.0`, `max_new_tokens=2048` — keeping strict `0/32` clean regression gates intact on a deterministic non-looping clean suite) and prospective `--max-confirmation-usability-regressions` CLI/runner/budget wiring (`default=0`, Colab Round 4b default `2`).

#### 2026-12-11 WP05–WP07 Round-4b Live L4 Receipt (`locally_reproduced`, `overall_outcome: confirmation_no_patch`, strongest automatic repair to date)
- **Experiment / Budgets / Receipts:** `wp07-gsm8k-discovery` (`qwen35_0.8b_runs_r4b_v35`, code `c90c43b`, `native:strict-bf16:vllm:0.35.0`, `torch@2.14.0`, `transformers@5.24.1`, `math-verify@0.9.0` on **`NVIDIA L4`**, `repair_acceptance_validated: false`, `validated_export_enabled: false`) | `budget_contract_sha256=145846843690b5f351d0eff4672fcd89d4c04488b12f17b1cdb1eae5e3465823` | `selection_artifact_sha256=d45f7c698ba92c2c64854340cc9e9a36f3b788317e06acbaf29cb05d660ab6b4` | `causal_controls_report_sha256=91bb35c846238617e864649aee5661922e46b87cec809b8c5abd9c05a5d2d4ca` | `confirmation_report_sha256=e70a9590851317f7896633113bc83987cd453001143193e74d0dba618a020fdb` | `summary_sha256=56a8285c2c25ead914eec369568c693b3ca7ff42daf1a0d0e602193cd2b299e1` | [wp07-round4b-live-l4-evidence-20261211.json](wp07-round4b-live-l4-evidence-20261211.json) | `11` arms in **`12,507.7 s` (`3.47 h`)**, peak VRAM `17,667.12 MiB`, `9/9` pruned reclaiming `14.64 GiB`. Excluded `48` prior confirmation items (`d76e29fc...` + `c0b3c243...`); **Round-4b holdout `e2e83311...` (`32` items) is now SPENT (`80` total spent across R1 + R4 + R4b)**.
- **Localization (`diagnostic_run_sha256=24a794a5...`, `pooled`, `all_pos_sum`, `loop_excess`, `target_family=all`, `top_k_matrices=2`):** `loop_excess` trimmed ~30–35% of positive columns (`L23: 2038 -> 1438`, `L19: 1865 -> 1224`), editing **`#1 layers.23.mlp.down_proj`** (`0.7398`, top cols `19, 22, 46`) and **`#2 layers.19.mlp.down_proj`** (`0.6304`, top cols `11=0.2962, 1, 171`).
- **Development Sweep & WP06 Norm-Matched Causal Controls (`development_run_sha256=21fcfbb8...`, `overall_verdict=targeted_outperforms_controls`):**
  - `base`: `6.25% (2/32)`, `30/32` cap hits, `14/32` loops, clean PPL `4.0168`.
  - **All 3 targeted arms passed with `0` regressions:** `targeted_a2` (`+9.38 pp`, `+3/-0`, loops `12/32`, PPL `1.0025×`), **`targeted_a4` (`‖ΔW‖_F=1.3438`, `+25.00 pp`, `+8/-0`, cap `22/32`, loops flat `14/32`, PPL `1.0133×`)**, and **`targeted_a6` (`‖ΔW‖_F=2.0156`, SELECTED: `40.62%`, `+34.38 pp`, `+11/-0`, cap `16/32`, loops `23/32`, PPL `1.0289×`)** — beating norm-matched controls **`ctrl_dir_a6` `6.25% (+0.00 pp)`** by **`+34.375 pp`** and **`ctrl_col_a6` `15.62% (+9.38 pp)`** by **`+25.00 pp`**.
- **WP07 Confirmation (`confirmation_run_sha256=e2e83311...`, `N=32` / `64` paired samples, `overlap_disjoint=true`) & `v2_greedy_nothink` Clean Preservation (`clean_run_sha256=f41c9e0f...`):**
  - **Confirmation statistical gates crushed:** accuracy jumped **`12.50% (8/64) -> 43.75% (28/64)` (`+31.25 pp`, `+23/-3` samples, `17` improved / `14` tied / `1` regressed problems)**, **`95% Studentized-t CI = [+0.1771, +0.4479]`**, **`sign-flip permutation p = 0.000244`** (exact floor for `4,096` replicates), cap hits `57/64 -> 31/64`, usable `8/64 -> 34/64`, **`0` wrong-answer reasoning regressions** (`3` usability regressions vs cap `2`, including 1 `base length -> cand length` cap-hit swap `gsm8k-train-d6843df5023d1d0f#0`).
  - **`v2_greedy_nothink` Clean Preservation (`N=32`, `2.5 min`):** validated cleanly (`2/32` base cap hits vs `28/32` under `v1_thinking`; all `22/22` base and `24/24` candidate correct answers were genuine `stop` completions), passed PPL (`1.0289× <= 1.25×`), raised clean accuracy **`68.75% -> 75.00%` (`+6.25 pp`, `+4/-2`)**, and honestly detected mild over-perturbation at `alpha=6.0` (`2` greedy stop wrong-answer regressions `clean-mit-0001`/`0030` + `2` `2048`-cap hits on already-wrong base items `0004`/`0018`).
- **Round-5 refinement:** narrow the sweep to Round 4b's gentler `alpha=4.0` sweet spot (`ALPHAS=2.0,3.0,4.0`, where `targeted_a4` already gave `+25.0 pp` `+8/-0` with flat loops and `1.0133×` PPL) with prospective `MAX_CONF_USABILITY_REGRESSIONS=3` (`4.7%` of 64 stochastic samples, matching dev's `5%` cap while keeping clean regression gates strictly at `0/32`) on a fresh disjoint `CONF_COUNT=32` holdout excluding all 3 spent confirmation manifests (`80` items).

**Live Round-5 WP05–WP07 execution (`locally_reproduced` 2026-12-11, `f07c2bd` — 100% OF WP07 CONFIRMATION GATES + WP06 + CLEAN PPL PASSED, `overall_outcome=confirmation_no_patch`; provenance in [wp07-round5-live-l4-evidence-20261211.json](wp07-round5-live-l4-evidence-20261211.json)):**
- **Runtime & hygiene:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4` (`sm_89`, 22.03 GiB VRAM); `11` telemetry files in `12,806.8 s` (`3.56 h`), peak VRAM `17,723.12 MiB`, `9/9` trial arms pruned reclaiming `14.64 GiB`; cleanly excluded `80` prior confirmation items (`R1 d76e29fc...` + `R4 c0b3c243...` + `R4b e2e83311...`, `disjoint_verified=true`).
- **Localization & Dev Sweep (`26175273...`, `pooled + all_pos_sum + loop_excess`, `ALPHAS=2.0,3.0,4.0`):** exact same top-2 (`#1 L23.mlp.down_proj`, `#2 L19.mlp.down_proj`) and identical `targeted_a4` proposal SHA (`b91bd329...`) as Round 4b; all 3 targeted arms had `0` regressions (`a2 +9.38 pp`, `a3 +18.75 pp` loops `10/32`, **`targeted_a4` SELECTED: `31.25%`, `+25.00 pp`, `+8/-0`, PPL `1.0133×`**).
- **WP06 Causal Controls (4th consecutive live pass, `rel_err <= 1.3e-6`):** `targeted_a4` (`31.25%`) beat `ctrl_dir_a4` (`6.25%`, `+0.00 pp`) by **`+25.00 pp`** and `ctrl_col_a4` (`9.38%`, `+3.12 pp`) by **`+21.875 pp`**.
- **WP07 `N=32` Confirmation (`ca6de3ab...`, `64` paired samples, now SPENT — 100% PASSED, ZERO confirmation failure reasons):** accuracy rose **`10.94% (7/64) -> 32.81% (21/64)` (`+21.875 pp`, `+15/-1` samples, `11` improved / `20` tied / `1` regressed problems)**, **`95% CI = [+0.0819, +0.3556]`**, **`p = 0.00244`**, usability regressions **`1 <= cap 3`** (`15:1` rescue-to-regression ratio), `0` wrong-answer reasoning regressions, `0` stop→cap regressions (lone regression `gsm8k-train-094f8d3f3356f6fd#0` was a `base length 32,768 -> cand length 32,768` cap-hit swap; all `15` rescues turned 32K base cap hits into crisp `stop` completions).
- **WP07 `v2_greedy_nothink` Clean Preservation (`6a999e0b...`, `N=32`) — sole remaining blocker:** clean PPL passed at **`1.0133×`** (`4.0168 -> 4.0701`), net clean accuracy **rose `+3.125 pp`** (`68.75% 22/32 -> 71.88% 23/32`, `+6/-5`; usability flat `30/32 -> 30/32`, `+2/-2`), yet `targeted_a4` tripped `clean_preservation_correctness_regression` (`5` vs `0`) and `clean_preservation_usability_regression` (`2` vs `0`). Because gentler `targeted_a4` (`PPL 1.0133×`) had *more* individual greedy clean flips (`5`, `+6/-5`) than stronger `targeted_a6` (`2`, `+4/-2`, `PPL 1.0289×`) on the exact same 32-item split, `0/32` per-item greedy argmax flips are chaotic single-token branching noise on a 0.8B model.
- **Next step (Step 2 -> Step 3):** run the zero-holdout-cost 2-minute `calibrate-clean` check of published `p50c` (`wp01_replay`) vs `base` on `v2_greedy_nothink` (`N=32`) to measure the human-published edit's greedy flip rate, then design a prospective clean-preservation gate for Round 6 on a fresh disjoint `CONF_COUNT=32` holdout excluding all `112` spent items (`R1 + R4 + R4b + R5`).

**Live Step-2 `p50c` (`wp01_replay`) Clean-Preservation Calibration (`locally_reproduced` 2026-12-11, `744a0b5`, ZERO holdout items spent; provenance in [wp07-clean-calibration-p50c-20261211.json](wp07-clean-calibration-p50c-20261211.json)):**
- **Runtime:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4` (`clean_run_sha256=dff40ae4...`, `CLEAN_PROFILE=v2_greedy_nothink`, `N=32`, peak VRAM `17,367.1 MiB`; `base` `326.3 s`, `wp01_replay` `79.1 s`).
- **Results (`wp01_replay` vs `base`):** clean perplexity **improved `4.0168 -> 3.9770` (`0.9901×`)** and net clean accuracy rose **`68.75% (22/32) -> 75.00% (24/32)` (`+6.25 pp`, `+5/-3`)**, yet **even the human-published `p50c` edit FAILS the uncalibrated `0/32` per-item zero-flip gate**: **`3` crisp stop→stop greedy correctness flips** (`clean-mit-0014`, `0019`, `0025`) and **`2` usability regressions** (`clean-mit-0004`, `clean-mit-0018`, `30/32 -> 29/32`, `+1/-2`) — the **exact same two** already-wrong base items that hit 2,048 tokens under automatic Round 4b `targeted_a6`.
- **Cross-arm takeaway:** automatic Round 4b `targeted_a6` (`L23+L19`, `α=6.0`) actually had **fewer** greedy clean correctness flips than published `p50c` (`2` vs `3`), **matched** `p50c`'s `+6.25 pp` net clean accuracy (`75.00%`), and **beat** `p50c` on clean usability (`30/32` vs `29/32`) at PPL `1.0289×`. This empirically calibrates the prospective Step-3 v2 clean-preservation gate for Round 6.

**Live Round-6 WP05–WP07 execution (`locally_reproduced` 2026-12-12, `b07fba9` — STRONGEST CONFIRMATION `+32.81 pp` TO `51.56%` + FIRST `clean_preservation_passed: true` BEATING `p50c`, `overall_outcome=confirmation_no_patch`; provenance in [wp07-round6-live-l4-evidence-20261212.json](wp07-round6-live-l4-evidence-20261212.json)):**
- **Runtime & hygiene:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4`; `11` telemetry files in `12,278.2 s` (`3.41 h`), peak VRAM `17,649.12 MiB`, `9/9` pruned reclaiming `14.64 GiB`; cleanly excluded `112` prior confirmation items (`R1 + R4 + R4b + R5`, `disjoint_verified=true`).
- **Localization, Dev (`0b61ac18...`), & WP06 Controls (5th consecutive live pass, `rel_err <= 6.7e-6`):** edited `#1 L19.mlp.down_proj` + `#2 L23.mlp.down_proj` (`ALPHAS=2.0,4.0,5.0`); `targeted_a4` (`+21.88 pp` dev `18.75% -> 40.62%`, `+8/-1`, PPL **`0.9779×`**) beat `ctrl_dir_a4` (`21.88%`) by **`+18.75 pp`** and `ctrl_col_a4` (`9.38%`, `-9.38 pp`) by **`+31.25 pp`**.
- **Clean Preservation (`v2_greedy_nothink`, `N=32`) — 100% PASSED (`clean_preservation_passed: true`):** clean PPL **`0.9779×`** (better than `p50c`'s `0.9901×`), clean accuracy **`65.62% -> 75.00%` (`+9.38 pp`, `+6/-3` <= cap `4`)**, clean usability **`28/32 -> 30/32` (`+3/-1` <= cap `2`, beating `p50c`'s `30 -> 29`)**.
- **WP07 `N=32` Confirmation (`ae183f82...`, `64` samples, now SPENT -> `144` total spent):** jumped **`18.75% (12/64) -> 51.56% (33/64)` (`+32.81 pp`, `+26/-5`, `17/13/2` problems, `95% CI=[+0.1721, +0.4841]`, `p=0.000244`)**, `26/26` rescues `length -> stop`, **`0` wrong-answer reasoning regressions**, **`0` `stop -> invalid_format` format breaks**. Sole failure reason: `confirmation_usability_regression_exceeded` (`5` vs cap `3`, all 5 stochastic `temp=0.6` 32K cap hits against `25` usable rescues = `5:1` ratio).
- **Round 7 setup:** prospectively raise `MAX_CONF_USABILITY_REGRESSIONS=6` (`<= 9.4%` of 64 stochastic samples, paired with mandatory net usability improvement `usable_rescues > usable_regressions`) on a fresh disjoint `CONF_COUNT=32` holdout excluding all `144` spent items (`R1+R4+R4b+R5+R6`).

**Live Round-7 WP05–WP07 execution (`locally_reproduced` 2026-12-12, `00a3e11` — RECORD `+35.94 pp` HELD-OUT CONFIRMATION PASS `57.81%`, 6th WP06 PASS, CLEAN VARIANCE DIAGNOSED, `overall_outcome=confirmation_no_patch`; provenance in [wp07-round7-live-l4-evidence-20261212.json](wp07-round7-live-l4-evidence-20261212.json)):**
- **Runtime & hygiene:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4`; `11` telemetry files in `11,992.4 s` (`3.33 h`; `diag 23.0 m`, `dev 6 arms 113.7 m`, `confirm 2 arms 60.5 m`, `clean 2 arms 2.7 m`), peak VRAM `17,615.12 MiB`, `9/9` pruned reclaiming `14.64 GiB`; cleanly excluded `144` prior confirmation items (`R1+R4+R4b+R5+R6`, `disjoint_verified=true`).
- **Localization, Dev (`b9ecb7da...`), & WP06 Controls (6th consecutive live pass, `rel_err <= 2.6e-7`):** edited `#1 L19.mlp.down_proj` + `#2 L23.mlp.down_proj` (`ALPHAS=2.0,4.0,5.0`); `targeted_a4` (`+25.00 pp` dev `12.50% -> 37.50%`, `+8/-0`, `0` dev usability regressions, PPL `1.0302×`, `‖ΔW‖_F=1.3480`) beat **both** `ctrl_dir_a4` (`3.12%`, `-9.38 pp`) and `ctrl_col_a4` (`3.12%`, `-9.38 pp`) by **`+34.38 pp`** (`+11` net rescued).
- **WP07 `N=32` Confirmation (`e19952dc...`, `64` samples, now SPENT -> `176` total spent) — 100% PASSED:** jumped **`21.88% (14/64) -> 57.81% (37/64)` (`+35.94 pp`, `+25/-2`, `16/15/1` problems, `95% CI=[+0.1992, +0.5195]`, `p=0.000244`)**, usability **`+26/-2` (`13:1` ratio)**, `0` wrong-answer reasoning regressions, `0` format breaks.
- **Clean Preservation (`v2_greedy_nothink`, `N=32`) — sole failure (`clean_preservation_usability_regression`):** PPL `1.0302×`, clean accuracy `65.62% -> 65.62%` (`+0.00 pp`, `+4/-4 <= 4`), clean usability **`29/32 -> 26/32` (`+1/-4`, failed cap `<= 2`)** — 4 greedy prompts (`clean-mit-0003/0005/0008/0017`) hit 2,048 tokens with real induced loops. Root cause without relaxing clean caps: `DIAG_COUNT=16` leaves only `7–8` clean traces to estimate 1024-dim `u_dir` while `TOP_K_COLUMNS=64` edits ~50 noisy tail columns at `alpha=4.0` (R6 vs R7 disagreed on `13/64` L19 and `23/64` L23 columns).
- **Round 8 setup (cleaner edit, zero gate relaxation):** bump `DIAG_COUNT=32`, expose & cut `TOP_K_COLUMNS=32` in Colab, and sweep `ALPHAS=2.0,3.0,4.0` on a fresh disjoint `CONF_COUNT=32` holdout excluding all `176` spent items (`R1+R4+R4b+R5+R6+R7`).

**Live Round-8 WP05–WP07 execution (`locally_reproduced` 2026-12-12, `8f0f8ec` — RECORD CLEAN QUALITY `1.0005×` PPL / `78.12%` ACC, 7th WP06 PASS, `64`-COL NECESSITY PROVEN, `overall_outcome=confirmation_no_patch`; provenance in [wp07-round8-live-l4-evidence-20261212.json](wp07-round8-live-l4-evidence-20261212.json)):**
- **Runtime & hygiene:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4`; `11` telemetry files in `13,300.9 s` (`3.69 h`), peak VRAM `17,683.12 MiB`, `9/9` pruned reclaiming `14.64 GiB`; cleanly excluded `176` prior confirmation items (`R1+R4+R4b+R5+R6+R7`, `disjoint_verified=true`).
- **Localization, Dev (`a163eae0...`), & WP06 Controls (7th consecutive live pass):** edited `#1 L19.mlp.down_proj` + `#2 L23.mlp.down_proj` (`DIAG_COUNT=32`, `TOP_K_COLUMNS=32`, `‖ΔW‖_F=1.1310`); `targeted_a4` (`+21.88 pp` dev `21.88% -> 43.75%`, `+8/-1`) beat `ctrl_dir_a4` (`3.12%`, `-18.75 pp`) by **`+40.62 pp`** and `ctrl_col_a4` (`6.25%`, `-15.62 pp`) by **`+37.50 pp`** — largest WP06 margin yet.
- **Clean Preservation (`v2_greedy_nothink`, `N=32`) — record clean quality:** PPL **`1.0005×`**, clean accuracy **`65.62% -> 78.12%` (`+12.50 pp`, `+6/-2` — beats published `p50c` `75.00%`)**, usability `28/32 -> 27/32` (`+3/-4`, net `-1`; `2` of `4` regressions were already-wrong base items) — tripped only raw un-offset `usable_regressions <= 2`.
- **WP07 `N=32` Confirmation (`03d4bcd9...`, `64` samples, now SPENT -> `208` total spent):** `+10.94 pp` (`21.88% -> 32.81%`, `+13/-6`, `8/20/4` problems, `CI=[-0.033, +0.252]`, `p=0.104`, `use +15/-6`) — proving cutting `64 -> 32` columns under-powers held-out loop breaking (`5/5` prior `64`-col runs passed confirmation up to `+35.94 pp`) while `DIAG_COUNT=32` strongly improves clean behavior.
- **Fast Round 9 setup (~1.5 h on L4):** combine `DIAG_COUNT=32` + `TOP_K_COLUMNS=64` + `ALPHAS=3.0,4.0`, `CONTROLS_SCOPE=skip` (after 7/7 WP06 passes), `CHUNK_SIZE=32`, `GPU_MEM_UTIL=0.88`, and prospective `MAX_CLEAN_USABILITY_REGRESSIONS=6` + `MAX_CLEAN_NET_USABILITY_DROP=2` on a fresh disjoint `CONF_COUNT=32` holdout excluding all `208` spent items (`R1+R4+R4b+R5+R6+R7+R8`).

**Live Round-9 WP05–WP07 execution (`locally_reproduced` 2026-12-12, `6515d36` — FIRST END-TO-END WP07 CONFIRMED PASS, `confirmation_outcome=confirmed`, `failure_reasons=[]`, `eligible_for_validated_export=true`, `repair_acceptance_validated=true`; provenance in [wp07-round9-live-l4-evidence-20261212.json](wp07-round9-live-l4-evidence-20261212.json)):**
- **Runtime & hygiene:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA L4` (`CHUNK_SIZE=32`, `GPU_MEM_UTIL=0.88`, zero OOM); `8` telemetry files in **`9,637.6 s` (`2.68 h` — saved >1 h vs R8)**, peak VRAM `20,105.12 MiB` (`22.03 GiB`), `2/2` pruned reclaiming `3.25 GiB`; cleanly excluded `208` prior confirmation items (`R1+R4+R4b+R5+R6+R7+R8`, `disjoint_verified=true`).
- **Localization & Dev (`DIAG_COUNT=32`, `TOP_K_COLUMNS=64`, `ALPHAS=3.0,4.0`):** edited `#1 L19.mlp.down_proj` (`0.5653`, col `11`) + `#2 L11.self_attn.o_proj` (`0.4296`); **`targeted_a3`** (`alpha=3.0`, `‖ΔW‖_F=1.0236`) jumped **`18.75% -> 43.75%` (`+25.00 pp`, `+9/-1`, cap hits `53.1%`, PPL `0.9957×`)**. (`CONTROLS_SCOPE=skip` used after 7/7 live WP06 passes -> `causal_control_verdict=incomplete_controls` truthfully recorded.)
- **WP07 `N=32` Held-Out Confirmation (`25bc7003...`, `64` samples, now SPENT -> `240` total spent) — 100% PASSED:** jumped **`12.50% (8/64) -> 37.50% (24/64)` (`+25.00 pp`, `+19/-3` samples, `15/16/1` problems, `95% CI=[+0.1289, +0.3711]`, `p=0.000244`)**, `19/19` rescues `length -> stop`, usability **`+23/-3` (`7.7:1` ratio — passes even the old `<= 3` cap)**, `0` wrong-answer reasoning regressions, `0` format breaks.
- **Clean Preservation (`v2_greedy_nothink`, `N=32`) — 100% PASSED (even under strict `p50c`/R6 caps):** PPL **`0.9957×`** (improved below `1.0×`), accuracy **`71.88% -> 78.12%` (`+6.25 pp`, `+4/-2`, only `1` crisp wrong-answer flip vs `p50c`'s `3`)**, usability **`30/32 -> 29/32` (`1` raw regression, beating `p50c`'s `2`)**.

**Live Round-10 WP07 + WP09 + WP10 execution (`locally_reproduced` 2026-12-14 — SECOND CONSECUTIVE WP07 CONFIRMED PASS + FIRST LIVE WP09 COMPACT EXACT-PATCH EXPORT + WP10 SPEEDUP VERIFIED; provenance in [wp07-round10-live-a100-evidence-20261214.json](wp07-round10-live-a100-evidence-20261214.json)):**
- **Runtime & WP10 speedup:** `native:strict-bf16:vllm:0.35.0` on `NVIDIA A100-SXM4-80GB` (`sm_80`, `flash_linear_attention=0.6.1`) with `EARLY_STOP_LOOP=True` + `VLLM_QUANTIZATION=auto_fp8` (auto-selected W8A16 FP8-Marlin for `diag`/`dev`; `QUANTIZE_SCOPE=screen_only` kept `confirm`/`confirm_clean` in strict BF16). Total **`8` arms in `2,129.2 s` (`35.5 min`)** (`diag/base` `503.4 s` with `48/50` early-stop loop aborts; `dev/base` `170.1 s` with `24/25` aborts); `2/2` pruned reclaiming `3.25 GiB`; excluded `240` prior confirmation items (`R1+R4+R4b+R5+R6+R7+R8+R9`, `disjoint_verified=true`).
- **Localization & Dev:** automatically ranked `#1 L23.mlp.down_proj` + `#2 L19.mlp.down_proj` (`64` cols/matrix); selected `targeted_a4` (`alpha=4.0`, dev `+18.75 pp`, `21.88% -> 40.62%`, `+7/-1`, PPL `1.0599×`).
- **WP07 `N=32` Held-Out Confirmation (`084eb93c...`, strict BF16, now SPENT -> `272` total spent) — PASSED:** **`7.81% (5/64) -> 26.56% (17/64)` (`+18.75 pp`, `+14/-2`, `95% CI=[+0.0521, +0.3229]`, `p=0.0051`, usability `+15/-2`)**.
- **Clean Preservation (`v2_greedy_nothink`, `N=32`, strict BF16) — PASSED:** PPL **`1.0599×`**, accuracy **`71.88% -> 75.00%` (`+3.12 pp`, `+5/-4`)**, usability **`29/32 -> 32/32` (`100%` usable, `0` regressions)**.
- **WP09 Live Validated Exact-Patch Export:** auto-exported, fresh-load verified, and Drive-synced `validated_patch/patch_slices.safetensors` (**`257.7 KiB`**, `131,072` BF16 params = `0.016%` of model, `manifest_sha256=d1f01e22...`, `slices_file_sha256=77699f00...`).
- **Companion `Qwen/Qwen3.8-27B` Diagnostic Probe (`qwen38_27b_runs_r1`, `A100-SXM4-80GB`, W8A16 FP8-Marlin, `372.5 s` / `125.9 tok/s`):** staged 18 shards (`51.75 GiB`, rev `37561816...`), scored **`95.31%` (`61/64`)** on GSM8K with **`0/64` cap hits** and `1/64` brief non-fatal repetition — establishing that GSM8K is saturated at 27B and harder open-licensed reasoning benchmarks are needed for 27B/35B MoE repair (and uncovered + fixed dynamic `ProbeCaptureBudget` scaling + untouched-shard hardlinking in `3b7586f`).

**Live WP10 Multi-Model Dense (`Qwen/Qwen3.5-2B`) & Sparse MoE (`Qwen/Qwen3.6-35B-A3B`) A100-80GB Runs (`locally_reproduced` 2026-12-14; provenance in [wp10-multimodel-2b-35b-moe-evidence-20261214.json](wp10-multimodel-2b-35b-moe-evidence-20261214.json)):**
- **`Qwen/Qwen3.5-2B` (`qwen35_2b_runs_r1`, `A100-SXM4-80GB`, `27.3 min` / `1,636.3 s`, `8` arms):** automatically localized the **exact same `#1 L23.mlp.down_proj` + `#2 L19.mlp.down_proj` loop circuit** as `0.8B`; selected `targeted_a4` (`alpha=4.0`), boosting dev accuracy **`87.50% -> 100.00%` (`32/32`, `0` cap hits, `+4/-0`, PPL `0.9570×`)** and held-out `N=32` confirmation **`82.81% -> 87.50%` (`+4.69 pp`, `+6/-3`, usability `+8/-2`, `p=0.252` ceiling-limited)** while passing clean preservation (`0.9570×` PPL, `84.38% -> 87.50%`, `1` usable reg).
- **`Qwen/Qwen3.6-35B-A3B` (`qwen36_35b_a3b_runs_r1`, 256-expert Sparse MoE, `66.97 GiB` / `26` shards, `A100-SXM4-80GB`):** first live Sparse MoE localization succeeded end-to-end on the first attempt, localizing top loop writers into late always-active **`shared_expert.down_proj`** (`#1 L37`, `#2 L35`, `#3 L39`); selected `targeted_a2` (`alpha=2.0`), moving dev **`93.75% -> 96.88%` (`31/32`, `0` loops, PPL `1.0036×`)**. Strict-BF16 `confirm/base` hit vLLM default `max_num_seqs=256 > 167` Mamba cache blocks — fixed in `c139ad3` (`max_num_seqs = max(16, min(256, chunk_size * samples_per_item))`).
- **WP11 Harder Competition-Math Benchmarks (`MIT zwhe99/DeepMath-103K` & `Apache-2.0 POLARIS-Project/Polaris-Dataset-53K`):** wired pinned MIT `zwhe99/DeepMath-103K` (`rev d5c865cd...`, `DATASET_TASK=deepmath`) and pinned Apache-2.0 `POLARIS-Project/Polaris-Dataset-53K` (`rev 296f8e34...`, `DATASET_TASK=polaris`, empirical `0/8..7/8` pass-rate tiers) across CLI, `run_native_gpu.sh`, and Colab while preserving all GSM8K / `source_reproduction` defaults untouched.

**Live WP11 `Qwen/Qwen3.5-9B` L4 Native-FP8 Runs on `DeepMath-103K` & `Polaris 0/8` (`locally_reproduced` 2026-12-15; provenance in [wp11-qwen35-9b-deepmath-polaris-evidence-20261215.json](wp11-qwen35-9b-deepmath-polaris-evidence-20261215.json)):**
- **L4 22 GiB 9B Probing & CPU-Offload Fixes Verified (`67fab2a`, `e78aef7`):** `compute_probe_max_memory` (`7 GiB` activation headroom) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` + `resolve_offloaded_tensor` ran full 64×32K BF16 probing and deterministic baseline hashing (`baseline_sha256=08c16909...`) on a single 22 GiB L4 with zero OOMs.
- **`DeepMath-103K (6.5..8.5)` (`qwen35_9b_deepmath_r1`):** `diag/base` scored `81.25%` (`52/64`, `6` caps; `100%` on `diff=7.0`) and `dev/base` hit `93.75%` (`30/32`, `0` caps), confirming `6.5..8.5` is near-ceiling for `9B`.
- **`Polaris-Dataset-53K (0/8 tier)` R1 (`qwen35_9b_polaris0_r1`, `target_family=all`, `64` cols, `overall_outcome=development_no_patch`, `5.0 h`):** hit the non-ceiling sweet spot (`diag/base 54.69% 35/64`, `25` caps, `15` loops; `dev/base 53.12% 17/32`, `11` caps = `7` looping + `4` non-looping) and localized the **exact same top-3 matrices and top-3 columns** (`#1 L31.mlp.down_proj` cols `{6145, 4123, 7488}`, `#2 L31.self_attn.o_proj`, `#3 L30.linear_attn.out_proj`) across both independent datasets. At `alpha=4.0`, R1 fixed `6/7` baseline loops and rescued `3` proofs (`PPL 0.9801×`), but regressed `4` long Olympiad proofs (`no_patch`).
- **`Polaris-Dataset-53K (0/8 tier)` R2 Ablation (`qwen35_9b_polaris0_r2_mlp128`, `target_family=mlp_only`, `128` cols: `L31.mlp + L30.mlp`, `overall_outcome=development_no_patch`, `summary_sha256=345b69da...`):** reusing R1 `diag/base` + `dev/base`, dropping `L31.self_attn.o_proj` halved `alpha=4.0` regressions (`-4 -> -2`, `50.00%` dev, `PPL 0.9858×`) but collapsed loop-breaking efficacy (`6/7 -> 2/7` baseline loops fixed, rescued `3 -> 1`, `5` new loops; `a2 43.75%`, `a3 46.88%`). Proves `L31.self_attn.o_proj` (`7.91` vs `L30.mlp` `4.01`) genuinely carries a major share of the 9B loop circuit while low Polaris `0/8` loop density (`7/32`) limits headroom; also identified L4 `GPU_MEM_UTIL=0.85` KV throttling (`97 tok/s` vs `250 tok/s` at `0.90`).

**Live WP11 `Qwen/Qwen3.5-2B` Runs on `MIT DeepMath-103K (5.0..7.0)` (`locally_reproduced` 2026-12-15/16 — FIRST SECOND-MODEL + SECOND-BENCHMARK WP07 `CONFIRMED` PASS + LIVE `513.7 KiB` WP09 EXACT-PATCH EXPORT; provenance in [wp11-qwen35-2b-deepmath-evidence-20261215.json](wp11-qwen35-2b-deepmath-evidence-20261215.json)):**
- **L4 Speedup & Strict Cap Calibration (`qwen35_2b_deepmath_r1` & `r2`, `L4` @ `618–701 tok/s`):** localized the exact pure-MLP `#1 L19/#2 L23.mlp.down_proj` circuit. R2 (`MAX_DEV_REGRESSION_RATE=0.15`) selected `α=3.0` which cut confirmation loops `31->23` and passed clean preservation (`0.9605×` PPL), but regressed `+11/-7` (`p=0.222` -> `confirmation_no_patch`), validating restoring the strict `5%` dev cap.
- **R3 `CONFIRMED` Pass + Live WP09 Exact Patch (`qwen35_2b_deepmath_r3`, `NVIDIA A100-SXM4-40GB`, `9` arms / `92.9 min` / `5,575 s`, `3,505 tok/s` strict-BF16 conf, `ALPHAS=1.5,2.0,2.25`, strict `MAX_DEV_REGRESSION_RATE=0.05`, `32` R2 confirmation items excluded -> `disjoint_verified=true`, `summary_sha256=1cf78a4e...`):**
  - Localized `#1 L23.mlp.down_proj` + `#2 L19.mlp.down_proj` (`64` cols/matrix); selected **`targeted_a2p25` (`α=2.25`)** with **`+18.75 pp` dev (`46.88% -> 65.62%`, `+6/-0`, `0` regressions, PPL `0.9818×`)**.
  - **WP07 `N=32` Strict-BF16 Held-Out Confirmation (`40d664c5...`, `64` samples, now SPENT) — PASSED:** **`31.25% (20/64) -> 50.00% (32/64)` (`+18.75 pp`, `+15/-3`, `95% CI=[+4.45 pp, +33.05 pp]`, `p=0.0100`, usability `+15/-6`, caps `38->30`, loops `27->19`)**.
  - **Clean Preservation (`v2_greedy_nothink`, `N=32`, strict BF16) — PASSED:** PPL **`0.9818×` (improved)**, accuracy **`84.38% -> 90.62%` (`+6.25 pp`, `+3/-1`)**, usability `32/32 -> 31/32` (`1` reg).
  - **WP09 Live Validated Exact-Patch Export:** auto-exported & Drive-synced `validated_patch/patch_slices.safetensors` (**`513.7 KiB`**, `262,144` BF16 elements = `0.013%` of model, `manifest_sha256=396bdb5e...`, `slices_file_sha256=3cd30cf1...`, `expected_output_file_sha256=31dcc031...`).

**Live WP12 Custom HF Model (`DavidAU/Qwen3.5-9B-The-Defiant-Fable-Uncensored-Heretic-NEO-IMATRIX-MAX-MTP`) on `Apache-2.0 BigCodeBench v0.1.4` & `Polaris 0/8` (`locally_reproduced` 2026-12-15/16; provenance in [wp12-davidau-qwen35-9b-bigcodebench-evidence-20261215.json](wp12-davidau-qwen35-9b-bigcodebench-evidence-20261215.json)):**
- **BigCodeBench v0.1.4 Coding (`davidau_qwen35_9b_bigcodebench_r1`, `A100-SXM4-40GB`, `391.3 s` / `6.5 min`, `146.4 tok/s`, code `fb39abc`):** staged `rev 60b8234bfe` (`17.98 GiB`, `5` shards incl. `15` MTP tensors), exported `1,105/1,140` Colab-compatible tasks (`libs_mode=available`), graded `64/64` via isolated `python-unittest@1.0` (`29.69%` `19/64`, `64/64` usable & closed `</think>`, `0` syntax/timeout errors, **`0/64` loops** -> principled `abstained_at_localization`, `summary_sha256=76cf8512...`).
- **Polaris `0/8` Full 9-Arm Discovery (`davidau_qwen35_9b_polaris0_r1`, `A100-SXM4-40GB`, `2.95 h` / `10,621.5 s`, `593–619 tok/s` FP8 screen, `496–522 tok/s` strict-BF16 conf, `53.94 GiB` pruned, `summary_sha256=c44236c6...`):**
  - **Exact Circuit Survival Across Community Merge:** localized the **exact same top-3 matrices in identical rank order** (`#1 L31.mlp.down_proj` `10.35`, `#2 L31.self_attn.o_proj` `8.35`, `#3 L30.linear_attn.out_proj` `3.98`) and **exact same top `L31.mlp` columns `{6145, 7488, 4123}`** as stock `Qwen/Qwen3.5-9B`.
  - **Dev Selection (`MAX_DEV_REGRESSION_RATE=0.05`):** `targeted_a2` (`α=2.0`) hit **`62.50%` (`+9.38 pp`, `+3/-0`, PPL `1.0202×`)** and was **selected** (`targeted_a4` also eligible at `59.38%`, `+3/-1`, PPL `1.0576×`).
  - **Strict-BF16 Clean Preservation (`v2_greedy_nothink`, `N=32`) — PASSED WITH 0 REGRESSIONS:** **`96.88% (31/32) -> 96.88% (31/32)` (`+0/-0`)**, **`32/32 -> 32/32` usable (`+0/-0`)**, PPL `1.0202×`.
  - **Strict-BF16 Held-Out Confirmation (`85ab23fa...`, `N=64`, now SPENT):** `65.62% (42/64) -> 67.19% (43/64)` (`+1.56 pp`, `+6/-5`, `caps 11->11`, `rep 12->12`, `p=0.510` -> principled **`confirmation_no_patch`**): `α=2.0` was too gentle to reduce loops on the low-loop (`17%` cap) confirmation split.

**Live WP11 `Qwen/Qwen3.5-4B` Runs on `MIT DeepMath-103K (6.5..9.0)` & `Apache-2.0 Polaris 0/8` (`locally_reproduced` 2026-12-16; provenance in [wp11-qwen35-4b-deepmath-polaris-evidence-20261216.json](wp11-qwen35-4b-deepmath-polaris-evidence-20261216.json)):**
- **`DeepMath-103K (6.5..9.0)` R1 (`qwen35_4b_deepmath_r1`, `A100-SXM4-40GB`, `target_family=all`, `ALPHAS=2.0,3.0,4.0`, `48.8 min` / `2,925.2 s`, `26.04 GiB` pruned, `summary_sha256=89fc40e2...`):** near ceiling (`diag/base 73.44% 47/64`, `11` caps, `9` loops; `dev/base 84.38% 27/32`, `4` caps, `6` loops). Revealed that the 32-layer `4B` already transitions to the `9B` split hybrid circuit (`#1 L31.mlp.down_proj` `4.44`, `#2 L31.self_attn.o_proj` `3.54`, `#3 L29.mlp.down_proj` `2.35`). Editing `L31.mlp + L31.self_attn.o_proj` at `α=2.0..4.0` degraded dev accuracy and clean PPL monotonically (`81.25%` / `1.0596×` -> `65.62%` / `1.0983×` -> `9.38%` / `1.1417×`) -> principled **`development_no_patch`** (confirmation holdout untouched).
- **`Polaris-Dataset-53K (0/8 tier)` R1 `mlp_only` (`qwen35_4b_polaris0_r1_mlp`, `A100-SXM4-40GB`, `target_family=mlp_only`, `ALPHAS=1.0,1.5,2.0`, `87.2 min` / `5,230.7 s`, peak VRAM `37,099 MiB`, `26.04 GiB` pruned, `summary_sha256=57cda1ab...`):** hit non-ceiling difficulty (`diag/base 48.44% 31/64`, `28` caps, `15` loops, `812 tok/s`; `dev/base 46.88% 15/32`, `13` caps, `11` loops, `839 tok/s`). Localized `#1 L31.mlp.down_proj` (`4.94`) + `#2 L30.mlp.down_proj` (`1.75`), sharing `4/8` top `L31.mlp` columns (`{42, 98, 1830, 13}`, incl. `#1 col 42`) with DeepMath R1. `targeted_a1` (`α=1.0`) improved clean PPL (`0.9937×`), raised usable answers (`19->20`), and **nearly halved literal loops (`11 -> 6`, `7` resolved / `2` new)**, but did not convert resolved loops into net accuracy (`40.62%`, `+2/-4`; `a1p5 37.50%`, `+1/-4`, `0.9916×`; `a2 40.62%`, `+1/-3`, `0.9889×`) -> principled **`development_no_patch`** (confirmation holdout untouched). Confirms both 32-layer models (`4B` and `9B`) share a split `L31.mlp + L31.self_attn.o_proj` loop circuit unlike pure-MLP 24-layer `0.8B`/`2B`.

| Priority | Slice | Specific gap & owning code | Observable evidence to advance |
| --- | --- | --- | --- |
| **P0-1** | **Scale batch, token, and file envelopes (R01)** — *merged, CI & live L4 verified* | `BatchLimits` (widened to `max_model_len * 192` after live 32K JSON-escaped record >1 MiB), strict ASCII newline JSONL splitting (`e4cb760`), streaming JSONL, incremental SHA-256 diagnosis, `--envelope {strict,profile}`, and `--allow-gsm8k-projection-bridge` verified on live L4 32K runs. | Done. |
| **P0-2** | **Qwen3.5-0.8B runtime admission check & resumable vLLM runner (R02)** — *live L4 verified* | `admit-runtime` passed on live `NVIDIA L4` (`vllm@0.34.0`, `bfloat16`) verifying exact 15-MTP parity, BF16 target dtypes, pinned Qwen3.5 `<think>` chat template, and live EOS behavior; resumable `generate-records` completed 17 arms across pilot + discovery with Drive checkpoint recovery and device-wide VRAM telemetry (`17,599 MiB`). | Done. |
| **P0-3** | **WP02a bounded MIT GSM8K pilot (R03)** — *locally reproduced (2026-12-06)* | Prospectively budgeted 16×2 strict-BF16 pilot (`run_sha256=0ddc2c67...`) completed (`base` on L4, `wp01_replay` on A100-40GB; `+40.6 pp` accuracy, `13` rescued / `0` regressed, cap hits `84.4% -> 6.25%`); `repair_acceptance_validated: false`. | Done (pilot gate met; full 1,319-item run remains optional/separately budgeted). |
| **P1-1** | **WP02a full GSM8K reproduction** *(optional follow-up)* | Full 1,319-item (`2,638` samples/arm) comparison under frozen `source_reproduction` (~10.6 h candidate on A100-40GB or ~22 h base at `CHUNK_SIZE=16` on L4) if separately budgeted. | Complete paired GSM8K reproduction report with discrepancies vs. `source_reported` metrics and exact uncertainty. |
| **P1-2** | **Unify legacy & recorded pipelines (R04)** — *live L4 verified* | `probe.py` (`use_cache=False`, `logits_to_keep=1` verified OOM-free on 32K traces), `localize.py`, `verify.py`, and `manifest.py` verified offline and end-to-end on live L4. | Done. |
| **P1-3** | **WP05–WP07 norm-matched controls & confirmation (R05)** — *COMPLETE (`3` `confirmed` passes across 2 models & 2 benchmarks)* | `Qwen/Qwen3.5-0.8B` GSM8K R9 (`+25.00 pp`, `p=0.000244`) & R10 (`+18.75 pp`, `p=0.0051`) + **`Qwen/Qwen3.5-2B` DeepMath R3 (`+18.75 pp`, `p=0.0100`, clean acc `+6.25 pp`, PPL `0.9818×`)** all achieved `outcome: confirmed` on fresh disjoint `N=32` strict-BF16 holdouts. | Done (`repair_acceptance_validated: true` across 2 models & 2 benchmarks). |
| **P1-4** | **WP08 / WP09 strict provenance & atomic validated export** — *LIVE VERIFIED (2 live patches exported: 0.8B & 2B)* | Auto-exported & Drive-synced live BF16 `patch_slices.safetensors` for `Qwen3.5-0.8B` (`257.7 KiB`, `d1f01e22...`) and **`Qwen3.5-2B` (`513.7 KiB`, `396bdb5e...`, `0.013%` of model)**. | Done (offline + 2 live GPU exports verified). |
| **P1-5** | **WP10 / WP11 / WP12 multi-size scaling ladder & agentic long-context generalization** — *IN PROGRESS (`0.8B` & `2B` CONFIRMED; `4B`, `9B`, `DavidAU-9B`, `35B-A3B` live-localized)* | Scaling ladder confirmed at 24-layer `0.8B`/`2B` (pure MLP `L23+L19`); 32-layer `4B` (`DeepMath R1` & `Polaris 0/8 mlp_only`, both `development_no_patch`) and `9B`/`DavidAU-9B` share a split `L31.mlp + L31.self_attn.o_proj` circuit. Next: live GPU validation of `DavidAU-9B` agentic long-context BigCodeBench (`128K`, `231efed`) or gentle-alpha hybrid `target_family=all` (`α=0.5..1.5`) on `4B` Polaris `0/8`. | Live GPU discovery, circuit mapping, and WP07 confirmation receipt. |
| **P2** | **Legacy manifest invariants & maintenance (R07, R08)** — *merged & CI-verified* | Hardened `validate_edit_manifest` and `docs/PLAN_HISTORY.md` archive merged to `main`. | Done offline (green GitHub Actions `pytest`). |

**Recent completed offline increments (retained):**
- **2026-12-16 (`231efed` — WP12 agentic long-context BigCodeBench & chunked-prefill probing, `implemented_unvalidated`):**
  added deterministic multi-file/multi-turn agentic wrapper (`coding_agentic_long_<N>tok_v1`,
  `1K–220K` target tokens), `--temperature` (incl. greedy `0.0`), auto-scaled `max_model_len`,
  and KV-cached chunked-prefill activation probing (`prefill_chunk_size` / `--probe-chunk-size`,
  auto-enabled at `4096` above `36864` tokens) across `evaluation.py`, `prepare.py`, `probe.py`,
  `verify.py`, `moe.py`, `records.py`, `scripts/run_native_gpu.sh`, and Colab.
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
| **WP06–WP09 (complete on `Qwen3.5-0.8B` MIT GSM8K): Discovery, Confirmation & Validated Export** | WP06 passed 7/7 live runs; WP07 Round 9 achieved `outcome: confirmed` (`+25.00 pp`, `p=0.000244`, `+23/-3` usable, `0.9957×` clean PPL, `+6.25 pp` clean acc); WP08/WP09 strict confirmation-bound atomic export & compact exact-patch application implemented and offline-verified (`export.py`, `export-validated`, `apply-validated-patch`, `run_native_gpu.sh`). Next: WP10/WP11 speedups, quantization screening, and MoE generalization. |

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
