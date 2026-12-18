# llm-loop-fix

Research prototype for training-free, gradient-free diagnosis and repair of small-model generation failures, inspired by [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/).

**Status:** automatic training-free weight-space loop repair has been empirically confirmed (`locally_reproduced`, `repair_acceptance_validated: true`) with strict-BF16 held-out `N=32` confirmation, clean-corpus preservation, and live compact BF16 exact-patch exports (`apply-validated-patch`) on **two models and two open-licensed benchmarks**: `Qwen/Qwen3.5-0.8B` on MIT GSM8K (`+25.00 pp`, `p=0.000244`; `+18.75 pp`, `p=0.0051`; `257.7 KiB` patch) and `Qwen/Qwen3.5-2B` on MIT DeepMath-103K (`+18.75 pp`, `p=0.0100`, clean accuracy `+6.25 pp`, clean PPL `0.9818×`; `513.7 KiB` patch). Multi-size dense (`9B`), custom community merges (`DavidAU/Qwen3.5-9B`), Sparse MoE (`Qwen3.6-35B-A3B`), and Python coding (`BigCodeBench v0.1.4`) pipelines are live-verified on Colab L4/A100 GPUs; monolithic CLI `run` remains disabled in favor of the staged, auditable discovery workflow in [docs/PLAN.md](docs/PLAN.md).

## Project Documents

| Document | Purpose |
| --- | --- |
| [docs/REVIEW.md](docs/REVIEW.md) | Dated publication/log analysis (F01–F18), code reviews, and the [2026-12-04 deep project review](docs/REVIEW.md#10-deep-project-and-architecture-review-2026-12-04) (R01–R08) |
| [docs/DESIGN.md](docs/DESIGN.md) | Revised scope, data/evaluation contracts, numerical invariants, and acceptance policy |
| [docs/PLAN.md](docs/PLAN.md) | Work packages, dependency map, and [live execution queue](docs/PLAN.md#4-immediate-implementation-queue) (dated Sections 5+ archived verbatim in [docs/PLAN_HISTORY.md](docs/PLAN_HISTORY.md)) |

## Approach

1. Reconstruct the exact published Qwen3.5-0.8B edit and verify its baseline/edited tensor hashes.
2. Reproduce its behavior with pinned inference, data, sampling, and grading profiles, starting with a bounded hardware pilot (decoupled into MIT GSM8K first via the two-environment NGC vLLM + locked CPU grading workflow).
3. Test whether matched activation contexts and controlled, reversible weight edits can discover a useful repair automatically.
4. Require usable-answer benefit, independent confirmation, clean-behavior preservation, and rollback-safe verified export. No edit is a valid result.

The publication supports a specific looping-model intervention, not a universal loop direction or a fixed 20-50-forward-pass cost guarantee. Cap hits, repetition, thinking closure, answer correctness, and degeneration are separate observations. LLM-editor integration, broad model support, attention/quantization research, and patch distribution are conditional later work.

## Development

For an existing compatible Python environment:

```bash
python -m pip install -e '.[dev,evaluation]'
python -m pytest -q
ruff check src tests .devcontainer/smoke.py .devcontainer/gpu-ngc/smoke.py .github/hooks/outcome_checkpoint.py
llm-loop-fix --help
```

The dev extra includes pytest and Ruff; evaluation supplies the pinned math-grading stack required by the evaluation tests and recorded comparison. Mandatory lint rules are `E4`, `E7`, `E9`, and `F`, targeting Python 3.10 syntax; annotation/style modernization is not part of this gate. Runtime bounds follow the PyTorch 2.10 line, Transformers 5.17+, NumPy 2.2.6+, and Safetensors 0.8+, while preserving Python `>=3.10`. Those ranges are not an assertion that every allowed combination has been tested.

For hash-locked Linux x86-64 CPU installs and the opt-in digest-pinned NVIDIA NGC vLLM GPU container (`26.05-py3`), use the matching instructions in [.devcontainer/README.md](.devcontainer/README.md). The 3.12 CPU profile uses Transformers 5.22.1; the 3.10 compatibility profile uses 5.20.2 because 5.22.1 requires Python 3.11+. Do not reuse the 3.12 lock on Python 3.10. Intended empirical execution separates GPU generation/probing (in the NGC vLLM container, writing versioned `GenerationRecord` JSONL under `.runs/`) from offline math grading and analysis (in the locked CPU environment) so the two Torch/vLLM and `math-verify` stacks do not conflict.

[CI](.github/workflows/ci.yml) defines pytest, Ruff (covering `src`, `tests`, container smoke scripts, and repository hooks), shellcheck (`.devcontainer/prepare-build.sh` and `.devcontainer/gpu-ngc/check.sh`), offline tiny-model wiring for both CPU profiles, and a `packaging` job that builds the wheel/sdist and verifies isolated wheel installation and CLI entry points. Fresh CUDA-image construction is not hosted GPU-runtime validation. Exact inputs, checks, and limits are recorded in [docs/PLAN.md](docs/PLAN.md). Tests and CLI help do not establish real-model repair. Pretrained downloads and large inference jobs are not required for the ordinary unit baseline.

The five items in [examples/sample_prompts.jsonl](examples/sample_prompts.jsonl) are illustrative prompts, not a benchmark or a labeled development/confirmation dataset. `diagnose` remains a legacy experimental path (FP32 greedy decoding without chat templates or recorded-contract guarantees) and emits a `DeprecationWarning` recommending `generate-records` + `diagnose-records`. Monolithic CLI `run` remains disabled before model loading or output creation in favor of the staged, auditable discovery and confirmation workflow (`prepare-*` -> `generate-records` -> `localize-candidates` -> `select-development` -> `confirm-repair` -> `export-validated`). Internal health-only sweeps return candidate evidence and restore trial weights; selecting a candidate does not accept or export it.

The [manifest module](src/llm_loop_fix/manifest.py) and [export module](src/llm_loop_fix/export.py) expose recorded-byte checkpoint transactions and strict confirmation-bound validated exports. `export_recorded_checkpoint` explicitly declares unvalidated repair acceptance; `export_validated_checkpoint` (`export-validated` / `apply-validated-patch`) refuses unless given a cryptographically self-consistent WP07 `confirmed` report (`failure_reasons == []`, `overlap_disjoint == True`, `eligible_for_validated_export == True`) and verifies bit-exact untouched/MTP preservation on fresh reload. See the [2026-11-13 code review](docs/REVIEW.md#9-post-wip-code-review-2026-11-13) and [2026-12-04 deep review](docs/REVIEW.md#10-deep-project-and-architecture-review-2026-12-04).

## Recorded Diagnosis

On Linux, complete persisted diagnostic/development evidence can be inspected without pretrained loading:

```bash
llm-loop-fix diagnose-records \
	--run-manifest RUN.json \
	--generations GENERATIONS.jsonl \
	--expected-run-sha256 RUN_SHA256 \
	--candidate-id base
```

Use the canonical run API, immutable `BatchLimits`, and streaming JSONL loaders in [src/llm_loop_fix/records.py](src/llm_loop_fix/records.py). By default (`--envelope strict`), inputs enforce tight fixture-sized bounds (regular non-symlink UTF-8 files: at most 1 MiB for the run, 4 MiB / 128 lines for generation JSONL, and 32,768 total generated tokens in `diagnose_generation_batch`). Pass `--envelope profile` to derive bounded scale limits directly from the frozen `EvaluationRunIdentity` (`BatchLimits.for_run`) for real 32K-token cohorts while still refusing symlinks, malformed records, and unbounded inputs. The command prints a readonly JSON report; it does not grade, localize, edit, load a model or create an output artifact. Protected roles and incomplete/stale evidence refuse before reporting.

To check independently expected prompt/context snapshots, also supply `--expected-prompt-contexts PROMPTS.json --expected-prompt-contexts-sha256 PROMPTS_SHA256`. The optional regular non-symlink UTF-8 file is a complete JSON mapping such as `{"item-a":[[1,4],true]}`: every run item needs its token IDs and explicit boolean thinking-prefix context. The paired hash pins the exact file bytes, including whitespace; duplicate fields, incomplete mappings and prompt/context drift refuse without a report. This does not authenticate tokenizer execution or change the readonly report schema.

The required external hash binds the caller's expected declaration, not authenticated engine/template/model execution. `no_patch` is conservative recorded-evidence abstention, not proof of healthy reasoning; `insufficient_evidence` does not authorize localization or repair. Empirical calibration and accepted utility remain unverified.

## Recorded Comparison

Compare complete baseline and edited math records under one frozen
`source_reproduction` run, without pretrained loading or weight mutation:

```bash
llm-loop-fix compare-records \
	--run-manifest RUN.json \
	--expected-run-sha256 RUN_SHA256 \
	--baseline-generations BASE.jsonl --baseline-candidate-id base \
	--candidate-generations EDIT.jsonl --candidate-id edit \
	--envelope profile \
	--allow-gsm8k-projection-bridge
```

The command regrades both arms with the pinned math stack and prints one JSON
report: mean sample accuracy (not pass@k), paired rescues/regressions, per-item
counts, finish reasons, usability, and independently available health metrics.
Both complete key sets and prompt/context identities are checked before grading;
input order does not determine pairing. Existing stored correctness is not
trusted. Missing dependencies/references and grader/backend failures remain
explicit unavailable/error counts; an incomplete arm has `null` mean accuracy.

With the default `--envelope strict`, this bounded path accepts at most 16
planned samples and 262,144 aggregate tokens; pass `--envelope profile` for
real 32K-token cohorts derived from the frozen run manifest, and pass
`--allow-gsm8k-projection-bridge` to explicitly opt into grading
`SourceGsm8kProjection` (`source-mathqa-is-correct`) items with pinned
`math-verify@0.9.0`. Install `.[evaluation]` for standalone math grading.
Confirmation items and `validated_repair` runs are refused; the CLI does not
load an official IFEval registry. It creates no output files, selects no repair,
and does not authenticate native execution, admit datasets, validate
reproduction, or enable export. Cap-hit reduction alone is not a correctness
improvement.

## NGC Runtime Admission and Resumable Generation

For the GPU leg of the two-environment workflow (inside the digest-pinned NVIDIA
NGC vLLM container), [src/llm_loop_fix/runner.py](src/llm_loop_fix/runner.py)
provides two fail-closed CLI commands:

```bash
# 0. Freeze deterministic MIT GSM8K pilot (or disjoint train splits) manifests & prompts:
llm-loop-fix prepare-gsm8k \
	--mode pilot --input-jsonl /path/to/gsm8k_test.jsonl \
	--output-dir .runs/wp02a/pilot --tokenizer /path/to/qwen35-base \
	--item-count 32 --seed 0

# 1. Verify 15 MTP tensors, BF16 target dtypes, tokenizer framing, and live EOS IDs:
llm-loop-fix admit-runtime \
	--checkpoint /path/to/qwen35-base \
	--edited-checkpoint /path/to/qwen35-wp01-replay

# 2. Run resumable, fsync-checkpointed generation writing GenerationRecord JSONL:
llm-loop-fix generate-records \
	--run-manifest RUN.json --expected-run-sha256 RUN_SHA256 \
	--expected-prompt-contexts PROMPTS.json \
	--expected-prompt-contexts-sha256 PROMPTS_SHA256 \
	--candidate-id base --model /path/to/qwen35-base \
	--backend-version 0.20.1+7124b12a.nv26.5.50625635 \
	--output-jsonl .runs/wp02a/base.jsonl \
	--telemetry-out .runs/wp02a/base.telemetry.json
```

`prepare-gsm8k` supports both `--mode pilot` (applying `SourceGsm8kProjection`,
quarantine checks, and deterministic `SHA-256(seed || item_id)` selection) and
`--mode train-splits` (partitioning local MIT `main/train` rows into strictly
disjoint `diagnostic`, `development`, and `confirmation` manifests invariant to
input row order). `prepare-clean-corpus` freezes a disjoint `clean_reference`
preservation corpus (either the built-in 32-item MIT corpus or a custom MIT/CC0
JSONL, quarantined against supplied run manifests). `admit-runtime` exits non-zero if checkpoint keysets, MTP counts, BF16 target
dtypes, chat-template SHA-256, `<think>\n` opening, or live EOS stopping drift.
Both `admit-runtime` and `generate-records` accept optional
`--gpu-memory-utilization` and `--enforce-eager` flags for tight 12 GB VRAM /
WSL2 hosts. `generate-records` validates existing checkpoint JSONL lines before
resuming, refuses partial items or identity/prompt drift, and flushes/fsyncs
completed chunks so interrupted runs resume cleanly. `localize-candidates`
materializes unvalidated trial candidate checkpoints and post-cast Frobenius
norm-matched controls from recorded `diagnostic` outputs while preserving all
untouched/MTP safetensors byte-for-byte. On the locked CPU leg, `grade-records`
attaches health observations (`RepetitionSpec` + optional `TokenTailSpec`) and
pinned `math-verify@0.9.0` grading to raw NGC JSONLs before `compare-records`,
`select-development`, and `confirm-repair`; `measure-perplexity` measures
stored-dtype clean-reference perplexity for preservation gating, and
`export-validated` / `apply-validated-patch` export and reconstruct verified
compact BF16 exact patches once a WP07 confirmation report passes (`CLI run`
remains disabled).

For a turnkey 16×2 RTX A3000 pilot with automatic receipt chaining (zero manual
SHA-256 copy-paste) and a prospective budget contract, run the read-only WSL2
preflight doctor ([scripts/wsl_gpu_doctor.sh](scripts/wsl_gpu_doctor.sh)) and
[scripts/run_wp02a_pilot.sh](scripts/run_wp02a_pilot.sh):

```bash
# 0. Verify Podman/Docker, cached NGC image, GPU VRAM, disk headroom, and CPU math-verify:
bash scripts/wsl_gpu_doctor.sh --engine podman --base-model /path/to/Qwen3.5-0.8B

# 1. Run the bounded 16x2 WP02a base vs. WP01 replay pilot:
BASE_MODEL_DIR=/path/to/Qwen3.5-0.8B \
REPLAY_MODEL_DIR=/path/to/qwen35-wp01-replay \
ENGINE=podman \
bash scripts/run_wp02a_pilot.sh all   # or step-by-step: export, prepare, admit, generate, grade, status

# 2. Run the turnkey WP05-WP07 automatic discovery, norm-matched controls, and confirmation pipeline:
BASE_MODEL_DIR=/path/to/Qwen3.5-0.8B \
ENGINE=podman \
bash scripts/run_wp07_discovery.sh all   # or: doctor, prepare, admit, localize, evaluate-dev, select, confirm, prune, status
```

`run_wp07_discovery.sh` enforces disjoint MIT GSM8K train splits (`diagnostic`,
`development`, `confirmation`) plus the quarantined 32-item MIT clean
preservation corpus, serializes GPU evaluation on a single 12 GB RTX A3000
(`--gpu-memory-utilization 0.80 --enforce-eager`), runs an automated
targeted-vs-norm-matched-controls specificity report (`compare-causal-controls`),
and safely prunes bulky unvalidated `.safetensors` trial shards once their
evidence receipts are verified on disk (`prune-trial-checkpoint`, always
preserving `trial_manifest.json` and the read-only base checkpoint).

For container-free Google Colab / cloud GPU execution (native BF16 on L4/A100/A3000
or exploratory T4 `sm_75` checks) and pure-CPU end-to-end wiring checks via the
`transformers` backend (strictly isolated from `source_reproduction` parity), open
[notebooks/colab_l4_a100_runner.ipynb](notebooks/colab_l4_a100_runner.ipynb) in
Google Colab or run `doctor-env`, `stage-wp01`, `render-report`,
`sync-checkpoints`, and [scripts/run_native_gpu.sh](scripts/run_native_gpu.sh):

```bash
# 0. Inspect GPU compute capability, BF16 hardware support, vLLM/transformers, disk, and Drive mount:
llm-loop-fix doctor-env --required-mode strict-bf16 --drive-dir /content/drive/MyDrive/llm-loop-fix-runs

# 1. Download & SHA-256 verify pinned Qwen/Qwen3.5-0.8B and reconstruct the bit-exact WP01 replay directory:
llm-loop-fix stage-wp01 \
	--base-dir /content/models/qwen35_0.8b_base \
	--replay-dir /content/models/qwen35_0.8b_wp01_replay \
	--receipt-out .runs/native/wp01_stage_receipt.json

# 2. Run container-free pilot or discovery with automatic metadata-only Google Drive resume/mirror
#    (renders self-contained offline HTML + Markdown paired comparison dashboards; never uploads .safetensors):
BASE_MODEL_DIR=/content/models/qwen35_0.8b_base \
EDITED_MODEL_DIR=/content/models/qwen35_0.8b_wp01_replay \
DRIVE_DIR=/content/drive/MyDrive/llm-loop-fix-runs \
MODE=strict-bf16 \
bash scripts/run_native_gpu.sh pilot       # stages: doctor | hydrate | stage | pilot | discovery | mirror | status
```

Live GPU admission, WP02a pilot, WP05–WP07 confirmation (`Qwen/Qwen3.5-0.8B` GSM8K and `Qwen/Qwen3.5-2B` DeepMath-103K), and WP08/WP09 compact exact-patch exports are verified on Colab L4/A100 GPUs (see [docs/PLAN.md](docs/PLAN.md) for committed evidence receipts); monolithic CLI `run` remains disabled.

### Quantization-Survival & Control-Vector Extension (WP13)

Applying surgical BF16 weight edits before converting to 3–4-bit block-quantized formats (or ternary PTQ) can lose the intended delta to block rounding and spillover. WP13 adds pure-Python, fail-closed tooling (implemented and offline-tested; live GPU Gate G2 confirmation remains pending) for four quantization-survival paths:

- **Pre-quantization audit & selective pinning recipes (`audit-quant-survival`):** simulates quantization survival across `Q8_0`, `FP8_E4M3`, `Q6_K`, `Q4_K_M`, `INT4_G128`, `IQ3_XXS`, and `TERNARY_PTQ1`, reports directional retention / cosine / SQNR / off-support drift, and emits `quantization_recipe.json` with exact `llama-quantize --tensor-type ...=q8_0` pinning flags and HuggingFace/vLLM ignore-module lists (also auto-emitted during `export-validated`).
- **Portable functional patching of already-quantized models (`extract-functional-patch`, `apply-gguf-patch`, `apply-hf-quant-patch`):** extracts a scale-independent rank-1 `functional_patch_spec.json` and surgically patches only the 2–4 edited tensors inside existing GGUF v2/v3 or HF FP8/BF16 checkpoints—promoting edited tensors to `Q8_0` (GGUF) or `BF16` (HF FP8, updating `config.json` and `model.safetensors.index.json`) while copying all untouched tensors verbatim with fresh-load SHA-256 verification.
- **Zero-trust `llama-server` evaluation & Empirical Gate G2 (`admit-llama-server`, `generate-gguf-records`, `measure-gguf-perplexity`, `confirm-quant-survival`):** audits `llama-server` `/health` & `/props` (rejecting suspicious embedded publisher templates), evaluates frozen `--backend llama_server` manifests strictly via raw `prompt_token_ids`, and verifies quantized rescue retention (`>= 95%` of BF16 net gain, `p < 0.05`, `0` new tail degenerations, clean PPL ratio `<= 1.03`, plus optional unpinned ablation).
- **Block-aligned localization & zero-weight-edit control vectors (`localize-candidates --column-block-size`, `export-cvec`, `verify-cvec`):** aligns selected columns to GGUF/FP8 block boundaries (`32`/`64`/`128`) and exports locally generated, cryptographically hash-bound `control_vector.gguf` (`llama.cpp` / Strata) + `easysteer_cvec.safetensors` / `easysteer_cvec.json` (EasySteer + CAST) bundles guarded by fail-closed anti-IDH supply-chain verification.

## Implementation Owners

The separate [replay utility](src/llm_loop_fix/replay.py) reconstructs the pinned sparse BF16 artifact without inference; [its report](docs/wp01-replay-report.json) establishes tensor parity only. Core pipeline modules and their ownership:

| Module | Ownership |
| --- | --- |
| [records.py](src/llm_loop_fix/records.py) | Frozen run manifests, `BatchLimits`, and streaming JSONL record contracts |
| [prepare.py](src/llm_loop_fix/prepare.py) | Deterministic MIT GSM8K, MIT DeepMath-103K, Apache-2.0 Polaris-53K, Apache-2.0 BigCodeBench (including agentic long-context), and clean-reference split builders |
| [pilot.py](src/llm_loop_fix/pilot.py) | Lock-safe open-licensed benchmark exporters, prospective WP02a budget contract, and feasibility summarizer |
| [discovery.py](src/llm_loop_fix/discovery.py) | Prospective WP05–WP07 discovery budget, candidate assembly, causal-control comparator, fail-closed trial pruner, and run summarizer |
| [cloud.py](src/llm_loop_fix/cloud.py) | Container-free Colab/native CUDA/CPU environment doctor (`doctor-env`) and metadata-only Google Drive checkpoint mirror/hydrate (`sync-checkpoints`, including `.html` dashboards, compact validated patches, and compact cvec bundles) |
| [staging.py](src/llm_loop_fix/staging.py) | Hash-pinned model acquisition and idempotent bit-exact WP01 sparse BF16 replay staging (`stage-wp01`) |
| [report.py](src/llm_loop_fix/report.py) | Self-contained offline HTML + Markdown paired comparison dashboard with inline SVG charts (`render-report`) |
| [runner.py](src/llm_loop_fix/runner.py) | Runtime admission checks, early-stop loop termination, FP8/BF16 vLLM, and resumable `vllm` / `transformers` generation runner |
| [detector.py](src/llm_loop_fix/detector.py) | Independent generation-health observations and calibrated spans |
| [evaluation.py](src/llm_loop_fix/evaluation.py) | Pinned math grading (`math-verify`), isolated Python unittest grading (`BigCodeBench`), and `grade-records` health+grading bridge |
| [moe.py](src/llm_loop_fix/moe.py) | Pure-Python Sparse MoE & residual-writer taxonomy (`dense_mlp`, `shared_mlp`, `attn`, `routed_expert`), model presets, and dynamic probe budget scaling |
| [probe.py](src/llm_loop_fix/probe.py) | Explicit dense/MoE model adapters, CPU-offload resolution, chunked-prefill probing, and bounded matched-context statistics |
| [localize.py](src/llm_loop_fix/localize.py) | Candidate directions, signed attribution, optional block-aligned column selection, post-cast norm-matched controls, and abstention |
| [patch.py](src/llm_loop_fix/patch.py) | Validated numerical edits, actual-dtype auditing, and exact rollback |
| [selection.py](src/llm_loop_fix/selection.py) | Pure-Python WP07 development selection, calibrated problem-clustered confirmation, and preservation gating |
| [verify.py](src/llm_loop_fix/verify.py) | Complete paired utility evaluation, norm-certified control auditing, clean perplexity receipts, and transactional trials |
| [export.py](src/llm_loop_fix/export.py) | Pure-Python WP08/WP09 confirmation-bound atomic validated checkpoint & compact BF16 exact-patch export/apply |
| [quant_audit.py](src/llm_loop_fix/quant_audit.py) | Pure-Python WP13 quantization-survival simulator, HF-to-GGUF tensor mapper, and `quantization_recipe.json` generator |
| [quant_patch.py](src/llm_loop_fix/quant_patch.py) | Pure-Python WP13 portable `functional_patch_spec.json` extractor and surgical streaming GGUF v2/v3 & HF FP8/BF16 patchers |
| [quant_eval.py](src/llm_loop_fix/quant_eval.py) | Pure-Python WP13 zero-trust `llama-server` admission/generation/perplexity backend and Empirical Gate G2 confirmation evaluator |
| [cvec_export.py](src/llm_loop_fix/cvec_export.py) | Pure-Python WP13 zero-weight-edit GGUF + EasySteer/CAST control-vector exporter and fail-closed anti-IDH supply-chain verifier |
| [manifest.py](src/llm_loop_fix/manifest.py) | Strict provenance bound to the actual accepted artifact and hardlinked multi-shard trial materialization |
| [cli.py](src/llm_loop_fix/cli.py) | Structured profiles/records, explicit outcomes, and atomic orchestration |
| [test_pipeline.py](tests/test_pipeline.py) | Synthetic numerical/lifecycle checks, distinct from empirical repair evidence |

## License

Repository code is MIT licensed; see [LICENSE](LICENSE). Upstream model weights, research artifacts, and benchmark data retain their respective licenses and attribution requirements.
