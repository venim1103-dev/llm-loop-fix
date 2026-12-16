#!/usr/bin/env bash
# Container-free runner for Google Colab (L4/A100/T4), cloud CUDA VMs, and pure-CPU wiring tests.
# Supports Google Drive checkpoint hydrate/mirror (compact receipts/JSONLs only; never uploads .safetensors).
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)

PYTHON_BIN=${PYTHON_BIN:-python3}
MODE=${MODE:-strict-bf16}
RUN_DIR=${RUN_DIR:-$REPO_ROOT/.runs/native}
DRIVE_DIR=${DRIVE_DIR:-}
MODEL_REPO=${MODEL_REPO:-Qwen/Qwen3.5-0.8B}
MODEL_REVISION=${MODEL_REVISION:-}
EXPECTED_EOS_TOKEN_IDS=${EXPECTED_EOS_TOKEN_IDS:-auto}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-}
EDITED_MODEL_DIR=${EDITED_MODEL_DIR:-}
LOCAL_GSM8K_SOURCE=${LOCAL_GSM8K_SOURCE:-}
GSM8K_SOURCE_MODE=${GSM8K_SOURCE_MODE:-auto}
DATASET_TASK=${DATASET_TASK:-gsm8k}
LOCAL_DEEPMATH_SOURCE=${LOCAL_DEEPMATH_SOURCE:-}
DEEPMATH_SHARD_COUNT=${DEEPMATH_SHARD_COUNT:-1}
DEEPMATH_MIN_DIFFICULTY=${DEEPMATH_MIN_DIFFICULTY:-5.0}
DEEPMATH_MAX_DIFFICULTY=${DEEPMATH_MAX_DIFFICULTY:-9.5}
LOCAL_POLARIS_SOURCE=${LOCAL_POLARIS_SOURCE:-}
POLARIS_MIN_PASS_RATE=${POLARIS_MIN_PASS_RATE:-0}
POLARIS_MAX_PASS_RATE=${POLARIS_MAX_PASS_RATE:-0}
LOCAL_BIGCODEBENCH_SOURCE=${LOCAL_BIGCODEBENCH_SOURCE:-}
BIGCODEBENCH_LIBS_MODE=${BIGCODEBENCH_LIBS_MODE:-available}
CODING_THINKING=${CODING_THINKING:-1}
CODING_CONTEXT_TOKENS=${CODING_CONTEXT_TOKENS:-0}
CODING_TEMPERATURE=${CODING_TEMPERATURE:-0.6}
CODING_MAX_NEW_TOKENS=${CODING_MAX_NEW_TOKENS:-0}

ITEM_COUNT=${ITEM_COUNT:-16}
DIAG_COUNT=${DIAG_COUNT:-16}
DEV_COUNT=${DEV_COUNT:-16}
CONF_COUNT=${CONF_COUNT:-16}
SAMPLES_PER_ITEM=${SAMPLES_PER_ITEM:-2}
SEED=${SEED:-0}

ALPHAS=${ALPHAS:-0.5,1.0,2.0}
TOP_K_MATRICES=${TOP_K_MATRICES:-2}
TOP_K_COLUMNS=${TOP_K_COLUMNS:-64}
TARGET_FAMILY=${TARGET_FAMILY:-all}
MATRIX_SCORE=${MATRIX_SCORE:-all_pos_sum}
COLUMN_SCORE=${COLUMN_SCORE:-contrastive_delta}
CONTRASTIVE_MODE=${CONTRASTIVE_MODE:-pooled}
ONSET_WINDOW=${ONSET_WINDOW:-512}
EXCLUDE_CAP_HIT_CLEAN=${EXCLUDE_CAP_HIT_CLEAN:-0}
CONTROLS_SCOPE=${CONTROLS_SCOPE:-all_alphas}
CLEAN_PROFILE=${CLEAN_PROFILE:-v1_thinking}
MAX_DEV_REGRESSION_RATE=${MAX_DEV_REGRESSION_RATE:-0.05}
MAX_DEV_USABILITY_REGRESSIONS=${MAX_DEV_USABILITY_REGRESSIONS:-0}
MAX_CONF_USABILITY_REGRESSIONS=${MAX_CONF_USABILITY_REGRESSIONS:-0}
MAX_CLEAN_CORRECTNESS_REGRESSIONS=${MAX_CLEAN_CORRECTNESS_REGRESSIONS:-0}
MAX_CLEAN_USABILITY_REGRESSIONS=${MAX_CLEAN_USABILITY_REGRESSIONS:-0}
MAX_CLEAN_NET_USABILITY_DROP=${MAX_CLEAN_NET_USABILITY_DROP:-}
MIN_CLEAN_NET_ACCURACY_GAIN=${MIN_CLEAN_NET_ACCURACY_GAIN:-}
EXCLUDE_RUN_MANIFESTS=${EXCLUDE_RUN_MANIFESTS:-}
INCLUDE_CONTROLS=${INCLUDE_CONTROLS:-1}
CONTROL_SEED=${CONTROL_SEED:-0}
CLEANUP_POLICY=${CLEANUP_POLICY:-prune_controls_immediately}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.80}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
CHUNK_SIZE=${CHUNK_SIZE:-4}
MEASURE_PPL=${MEASURE_PPL:-1}
ALLOW_UNPINNED_CHAT_TEMPLATE=${ALLOW_UNPINNED_CHAT_TEMPLATE:-0}
WHITESPACE_TOKEN_IDS=${WHITESPACE_TOKEN_IDS:-}
TAIL_MIN_RUN_TOKENS=${TAIL_MIN_RUN_TOKENS:-16}
ALLOW_UNAVAILABLE_TAIL_HEALTH=${ALLOW_UNAVAILABLE_TAIL_HEALTH:-1}
ALLOW_JSONL_SHRINK=${ALLOW_JSONL_SHRINK:-0}
EXPORT_VALIDATED_PATCH=${EXPORT_VALIDATED_PATCH:-1}
EXPORT_VALIDATED_CHECKPOINT=${EXPORT_VALIDATED_CHECKPOINT:-0}
EARLY_STOP_LOOP=${EARLY_STOP_LOOP:-0}
VLLM_QUANTIZATION=${VLLM_QUANTIZATION:-}
VLLM_KV_CACHE_DTYPE=${VLLM_KV_CACHE_DTYPE:-auto}
QUANTIZE_SCOPE=${QUANTIZE_SCOPE:-screen_only}
TENSOR_PARALLEL_SIZE=${TENSOR_PARALLEL_SIZE:-1}
MTP_SPECULATIVE_TOKENS=${MTP_SPECULATIVE_TOKENS:-0}
PROBE_DEVICE_MAP=${PROBE_DEVICE_MAP:-}
PROBE_CHUNK_SIZE=${PROBE_CHUNK_SIZE:-0}

usage() {
    local code=${1:-2}
    cat <<'EOF' >&2
Usage: scripts/run_native_gpu.sh <doctor|hydrate|stage|pilot|discovery|calibrate-clean|mirror|status>

Container-free runner for Google Colab (L4/A100/T4), cloud GPUs, or pure-CPU wiring tests.

Environment variables:
  MODE                      strict-bf16 (default, L4/A100/3090/A3000), t4-exploratory, or cpu-wiring
  PYTHON_BIN                Active Python interpreter (default: python3)
  RUN_DIR                   Fast local SSD output directory (default: .runs/native)
  DRIVE_DIR                 Optional Google Drive mirror directory for auto-hydrate/auto-mirror
  MODEL_REPO                HuggingFace model repo ID (default: Qwen/Qwen3.5-0.8B; e.g. Qwen/Qwen3.8-27B, Qwen/Qwen3.6-35B-A3B, Qwen/Qwen4-35B-A3B)
  MODEL_REVISION            Optional 40-char HF commit SHA (default: preset pin or resolved from model_stage_receipt.json)
  EXPECTED_EOS_TOKEN_IDS    Comma-separated EOS token IDs or auto (default: auto)
  BASE_MODEL_DIR            Local base checkpoint directory (required for pilot/discovery)
  EDITED_MODEL_DIR          Local WP01 replayed checkpoint (required for pilot)
  LOCAL_GSM8K_SOURCE        Optional pre-downloaded MIT GSM8K JSONL/Parquet file
  DATASET_TASK              Discovery benchmark task: gsm8k (MIT), deepmath (MIT DeepMath-103K), polaris (Apache-2.0 Polaris-Dataset-53K), or bigcodebench (Apache-2.0 BigCodeBench v0.1.4 Python coding)
  LOCAL_DEEPMATH_SOURCE     Optional pre-downloaded MIT DeepMath-103K JSONL/Parquet file
  DEEPMATH_SHARD_COUNT      Number of DeepMath-103K HF parquet shards to download (1..10, default: 1)
  DEEPMATH_MIN_DIFFICULTY   Minimum DeepMath difficulty score (1.0..10.0, default: 5.0)
  DEEPMATH_MAX_DIFFICULTY   Maximum DeepMath difficulty score (1.0..10.0, default: 9.5)
  LOCAL_POLARIS_SOURCE      Optional pre-downloaded Apache-2.0 Polaris-Dataset-53K JSONL file
  POLARIS_MIN_PASS_RATE     Minimum Polaris pass-rate numerator (0..7 for 0/8..7/8, default: 0)
  POLARIS_MAX_PASS_RATE     Maximum Polaris pass-rate numerator (0..7 for 0/8..7/8, default: 0 = hardest 0/8 tier)
  LOCAL_BIGCODEBENCH_SOURCE Optional pre-downloaded Apache-2.0 BigCodeBench v0.1.4 Parquet/JSONL file
  BIGCODEBENCH_LIBS_MODE    BigCodeBench library filter: available (default), stdlib, or all
  CODING_THINKING           1 (default, <think> reasoning) or 0 (non-thinking custom models) for bigcodebench
  CODING_CONTEXT_TOKENS     Optional agentic long-context prompt target tokens for bigcodebench (0=short default; 1024..220000, e.g. 65536, 131072, 200000)
  CODING_TEMPERATURE        Sampling temperature for bigcodebench (0.0=greedy, 0.2=low-temp coding, 0.6=default)
  CODING_MAX_NEW_TOKENS     Optional max_new_tokens override for bigcodebench (0=use mode default; e.g. 8192 for 64K-200K long-context runs)
  ITEM_COUNT                Pilot item count (default: 16)
  DIAG_COUNT / DEV_COUNT / CONF_COUNT  Discovery train-split sizes (default: 16/16/16)
  SAMPLES_PER_ITEM          Samples per problem (default: 2)
  TARGET_FAMILY             Residual-writer family filter: all (default, always-active dense/shared/attn) | mlp_only | attn_only | shared_mlp_only | routed_experts_only | all_with_experts
  MATRIX_SCORE              Matrix ranking rule: all_pos_sum (default) | top_k_sum
  COLUMN_SCORE              Column attribution rule: contrastive_delta (default) | loop_excess
  CONTRASTIVE_MODE          Contrastive probing mode: pooled (default) | paired_onset
  ONSET_WINDOW              Matched pre/post-onset token window for paired_onset (default: 512)
  EXCLUDE_CAP_HIT_CLEAN     1 to exclude 32K cap-hit records from clean contrastive mean (default: 0)
  CONTROLS_SCOPE            Causal control evaluation scope: all_alphas (default) | selected_only | skip
  CLEAN_PROFILE             Clean-preservation decoding profile: v1_thinking (default) | v2_greedy_nothink
  MAX_DEV_REGRESSION_RATE            Prospective development correctness regression rate cap in [0, 1] (default: 0.05)
  MAX_DEV_USABILITY_REGRESSIONS      Prospective development usability regression cap (default: 0)
  MAX_CONF_USABILITY_REGRESSIONS     Prospective confirmation usability regression cap (default: 0)
  MAX_CLEAN_CORRECTNESS_REGRESSIONS  Prospective clean correctness regression cap (default: 0)
  MAX_CLEAN_USABILITY_REGRESSIONS    Prospective clean usability regression cap (default: 0)
  MAX_CLEAN_NET_USABILITY_DROP       Optional prospective clean net usability drop cap (e.g. 2)
  MIN_CLEAN_NET_ACCURACY_GAIN        Optional prospective minimum clean net accuracy gain (e.g. 0.0)
  EXCLUDE_RUN_MANIFESTS     Optional comma-separated prior run.json paths to exclude from fresh splits
  CLEANUP_POLICY            prune_controls_immediately (default) | prune_after_select | keep_all
  GPU_MEM_UTIL              vLLM gpu_memory_utilization (default: 0.80)
  ENFORCE_EAGER             1 (default) to avoid CUDA graph OOM on 12-16 GB GPUs
  MEASURE_PPL               1 (default) to measure clean perplexity, 0 to skip
  WHITESPACE_TOKEN_IDS      Optional comma-separated tokenizer whitespace token IDs to enable tail-health gating
  TAIL_MIN_RUN_TOKENS       Minimum whitespace tail run tokens when WHITESPACE_TOKEN_IDS is set (default: 16)
  ALLOW_JSONL_SHRINK        1 to force mirror .jsonl copies to overwrite larger local .jsonl files on hydrate (default: 0)
  EXPORT_VALIDATED_PATCH    1 (default) to auto-export compact WP09 patch on confirmed WP07 pass (mirrored to Drive)
  EXPORT_VALIDATED_CHECKPOINT  1 to also export full WP08 validated checkpoint directory locally (default: 0)
  EARLY_STOP_LOOP           1 to abort rollouts locked in exact periodic loops during diag/dev ONLY (default: 0; never used on confirmation/clean)
  VLLM_QUANTIZATION         Optional vLLM weight quantization for discovery: "" (default BF16), auto_fp8 (W8A8 on sm>=8.9, W8A16 FP8-Marlin on sm>=8.0 Ampere A100/3090, else BF16), fp8, awq, awq_marlin, gptq, gptq_marlin, bitsandbytes, compressed-tensors, modelopt, online, fp8_marlin
  VLLM_KV_CACHE_DTYPE       Optional vLLM KV-cache dtype for discovery: auto (default), auto_fp8 (fp8 on sm>=8.9 else BF16 auto), fp8, fp8_e4m3, fp8_e5m2
  QUANTIZE_SCOPE            screen_only (default: diag/dev only; confirmation stays strict BF16) | all_discovery (also confirmation/clean for 35B+ models)
  TENSOR_PARALLEL_SIZE      vLLM tensor parallel degree: 1 (default), 2..16 (e.g. 2 for dual RTX 3090 NVLink), or auto (uses detected gpu_count)
  MTP_SPECULATIVE_TOKENS    Optional native Qwen3.5 MTP speculative tokens for discovery: 0 (default off) or 1..8 (best for 27B/35B at low batch)
  PROBE_DEVICE_MAP          Optional HuggingFace device_map for localize-candidates / measure-perplexity (e.g. "auto" for 35B+ MoE on 2x3090/CPU offload)
  PROBE_CHUNK_SIZE          Optional KV-cached prefill chunk size in tokens for long-context probing (0=auto: 4096 when seq_len > 36864; e.g. 2048 or 4096)
EOF
    exit "$code"
}

case "$MODE" in
    strict-bf16|t4-exploratory|cpu-wiring) ;;
    *)
        printf 'ERROR: MODE must be strict-bf16, t4-exploratory, or cpu-wiring (got %s)\n' "$MODE" >&2
        exit 2
        ;;
esac

case "$TARGET_FAMILY" in
    all|mlp_only|attn_only|shared_mlp_only|routed_experts_only|all_with_experts) ;;
    *)
        printf 'ERROR: TARGET_FAMILY must be all, mlp_only, attn_only, shared_mlp_only, routed_experts_only, or all_with_experts (got %s)\n' "$TARGET_FAMILY" >&2
        exit 2
        ;;
esac

case "$MATRIX_SCORE" in
    all_pos_sum|top_k_sum) ;;
    *)
        printf 'ERROR: MATRIX_SCORE must be all_pos_sum or top_k_sum (got %s)\n' "$MATRIX_SCORE" >&2
        exit 2
        ;;
esac

case "$COLUMN_SCORE" in
    contrastive_delta|loop_excess) ;;
    *)
        printf 'ERROR: COLUMN_SCORE must be contrastive_delta or loop_excess (got %s)\n' "$COLUMN_SCORE" >&2
        exit 2
        ;;
esac

case "$CONTRASTIVE_MODE" in
    pooled|paired_onset) ;;
    *)
        printf 'ERROR: CONTRASTIVE_MODE must be pooled or paired_onset (got %s)\n' "$CONTRASTIVE_MODE" >&2
        exit 2
        ;;
esac

if ! [[ "$ONSET_WINDOW" =~ ^[1-9][0-9]*$ ]]; then
    printf 'ERROR: ONSET_WINDOW must be a positive integer (got %s)\n' "$ONSET_WINDOW" >&2
    exit 2
fi

case "$EXCLUDE_CAP_HIT_CLEAN" in
    0|1) ;;
    *)
        printf 'ERROR: EXCLUDE_CAP_HIT_CLEAN must be 0 or 1 (got %s)\n' "$EXCLUDE_CAP_HIT_CLEAN" >&2
        exit 2
        ;;
esac

case "$CONTROLS_SCOPE" in
    all_alphas|selected_only|skip) ;;
    *)
        printf 'ERROR: CONTROLS_SCOPE must be all_alphas, selected_only, or skip (got %s)\n' "$CONTROLS_SCOPE" >&2
        exit 2
        ;;
esac

case "$CLEAN_PROFILE" in
    v1_thinking|v2_greedy_nothink) ;;
    *)
        printf 'ERROR: CLEAN_PROFILE must be v1_thinking or v2_greedy_nothink (got %s)\n' "$CLEAN_PROFILE" >&2
        exit 2
        ;;
esac

if ! [[ "$MAX_DEV_REGRESSION_RATE" =~ ^(0(\.[0-9]+)?|1(\.0+)?)$ ]]; then
    printf 'ERROR: MAX_DEV_REGRESSION_RATE must be a finite number in [0, 1] (got %s)\n' "$MAX_DEV_REGRESSION_RATE" >&2
    exit 2
fi

if ! [[ "$MAX_DEV_USABILITY_REGRESSIONS" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: MAX_DEV_USABILITY_REGRESSIONS must be a nonnegative integer (got %s)\n' "$MAX_DEV_USABILITY_REGRESSIONS" >&2
    exit 2
fi

if ! [[ "$MAX_CONF_USABILITY_REGRESSIONS" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: MAX_CONF_USABILITY_REGRESSIONS must be a nonnegative integer (got %s)\n' "$MAX_CONF_USABILITY_REGRESSIONS" >&2
    exit 2
fi

if ! [[ "$MAX_CLEAN_CORRECTNESS_REGRESSIONS" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: MAX_CLEAN_CORRECTNESS_REGRESSIONS must be a nonnegative integer (got %s)\n' "$MAX_CLEAN_CORRECTNESS_REGRESSIONS" >&2
    exit 2
fi

if ! [[ "$MAX_CLEAN_USABILITY_REGRESSIONS" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: MAX_CLEAN_USABILITY_REGRESSIONS must be a nonnegative integer (got %s)\n' "$MAX_CLEAN_USABILITY_REGRESSIONS" >&2
    exit 2
fi

if [[ -n "$MAX_CLEAN_NET_USABILITY_DROP" ]] && ! [[ "$MAX_CLEAN_NET_USABILITY_DROP" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: MAX_CLEAN_NET_USABILITY_DROP must be a nonnegative integer or empty (got %s)\n' "$MAX_CLEAN_NET_USABILITY_DROP" >&2
    exit 2
fi

if [[ -n "$MIN_CLEAN_NET_ACCURACY_GAIN" ]] && ! [[ "$MIN_CLEAN_NET_ACCURACY_GAIN" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
    printf 'ERROR: MIN_CLEAN_NET_ACCURACY_GAIN must be a finite number or empty (got %s)\n' "$MIN_CLEAN_NET_ACCURACY_GAIN" >&2
    exit 2
fi

if [[ "$TENSOR_PARALLEL_SIZE" != "auto" ]] && { ! [[ "$TENSOR_PARALLEL_SIZE" =~ ^[1-9][0-9]*$ ]] || (( TENSOR_PARALLEL_SIZE > 16 )); }; then
    printf 'ERROR: TENSOR_PARALLEL_SIZE must be auto or an integer between 1 and 16 (got %s)\n' "$TENSOR_PARALLEL_SIZE" >&2
    exit 2
fi

if ! [[ "$MTP_SPECULATIVE_TOKENS" =~ ^[0-8]$ ]]; then
    printf 'ERROR: MTP_SPECULATIVE_TOKENS must be an integer between 0 and 8 (got %s)\n' "$MTP_SPECULATIVE_TOKENS" >&2
    exit 2
fi

case "$QUANTIZE_SCOPE" in
    screen_only|all_discovery) ;;
    *)
        printf 'ERROR: QUANTIZE_SCOPE must be screen_only or all_discovery (got %s)\n' "$QUANTIZE_SCOPE" >&2
        exit 2
        ;;
esac

if ! [[ "$PROBE_CHUNK_SIZE" =~ ^[0-9]+$ ]]; then
    printf 'ERROR: PROBE_CHUNK_SIZE must be a nonnegative integer (got %s)\n' "$PROBE_CHUNK_SIZE" >&2
    exit 2
fi

run_cli() {
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" \
        "$PYTHON_BIN" -m llm_loop_fix.cli "$@"
}

read_json_field() {
    local file_path=$1
    local dotted_key=$2
    "$PYTHON_BIN" - "$file_path" "$dotted_key" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    obj = json.load(fh)
for part in sys.argv[2].split("."):
    obj = obj[part]
if isinstance(obj, bool):
    print("true" if obj else "false")
elif obj is None:
    print("")
else:
    print(obj)
PY
}

telemetry_is_completed() {
    local telem_path=$1
    local expected_run_sha=$2
    local expected_candidate_id=$3
    local raw_jsonl=$4
    [[ -s "$telem_path" && -s "$raw_jsonl" ]] || return 1
    "$PYTHON_BIN" - "$telem_path" "$expected_run_sha" "$expected_candidate_id" "$raw_jsonl" <<'PY'
import json
from pathlib import Path
import sys

telem_path, expected_run_sha, expected_candidate_id, raw_jsonl_path = sys.argv[1:5]
try:
    payload = json.loads(Path(telem_path).read_text(encoding="utf-8"))
    if payload.get("record_type") != "resumable_generation_telemetry":
        raise SystemExit(1)
    if payload.get("status") != "completed":
        raise SystemExit(1)
    if payload.get("run_sha256") != expected_run_sha:
        raise SystemExit(1)
    if payload.get("candidate_id") != expected_candidate_id:
        raise SystemExit(1)
    total_items = payload.get("total_items")
    completed_items = payload.get("completed_items")
    remaining_items = payload.get("remaining_items")
    total_records = payload.get("total_records")
    if (
        type(total_items) is not int
        or type(completed_items) is not int
        or type(remaining_items) is not int
        or type(total_records) is not int
        or total_items <= 0
        or completed_items != total_items
        or remaining_items != 0
        or total_records <= 0
    ):
        raise SystemExit(1)
    raw_bytes = Path(raw_jsonl_path).read_bytes()
    if not raw_bytes.endswith(b"\n"):
        raise SystemExit(1)
    raw_text = raw_bytes.decode("utf-8").replace("\r\n", "\n")
    lines = raw_text[:-1].split("\n")
    if len(lines) != total_records:
        raise SystemExit(1)
    for line in lines:
        rec = json.loads(line)
        if (
            not isinstance(rec, dict)
            or rec.get("record_type") != "generation"
            or rec.get("experiment_id") != expected_run_sha
            or rec.get("candidate_id") != expected_candidate_id
        ):
            raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

graded_cache_matches() {
    local manifest=$1
    local run_sha=$2
    local candidate_id=$3
    local graded_jsonl=$4
    local summary_json=$5
    [[ -s "$graded_jsonl" && -s "$summary_json" ]] || return 1
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
        "$manifest" "$run_sha" "$candidate_id" "$graded_jsonl" "$summary_json" \
        "$WHITESPACE_TOKEN_IDS" "$TAIL_MIN_RUN_TOKENS" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from llm_loop_fix.cli import _parse_eos_ids
from llm_loop_fix.detector import TokenTailSpec
from llm_loop_fix.records import EvaluationRunIdentity

manifest_path, expected_run_sha, candidate_id, graded_path, summary_path, ws_raw, min_run_raw = sys.argv[1:8]
try:
    summary = json.loads(Path(summary_path).read_text(encoding="utf-8"))
    if summary.get("record_type") != "graded_generation_summary":
        raise SystemExit(1)
    if summary.get("run_sha256") != expected_run_sha or summary.get("candidate_id") != candidate_id:
        raise SystemExit(1)
    expected_tail_sha = None
    if ws_raw.strip():
        min_run = int(min_run_raw)
        identity = EvaluationRunIdentity.from_json(
            Path(manifest_path).read_text(encoding="utf-8"),
            expected_sha256=expected_run_sha,
            max_bytes=64 * 1048576,
        )
        tail_spec = TokenTailSpec(
            tokenizer_repo=identity.profile.tokenizer_repo,
            tokenizer_revision=identity.profile.tokenizer_revision,
            whitespace_token_ids=_parse_eos_ids(ws_raw),
            eos_token_ids=identity.profile.eos_token_ids,
            min_run_tokens=min_run,
            max_tokens=max(min_run, min(identity.profile.max_new_tokens, 32768)),
        )
        expected_tail_sha = tail_spec.sha256
    if summary.get("tail_spec_sha256") != expected_tail_sha:
        raise SystemExit(1)
    recorded_out_sha = summary.get("output_jsonl_sha256")
    if not isinstance(recorded_out_sha, str) or len(recorded_out_sha) != 64:
        raise SystemExit(1)
    actual_out_sha = hashlib.sha256(Path(graded_path).read_bytes()).hexdigest()
    if actual_out_sha != recorded_out_sha:
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

confirmation_report_matches() {
    local conf_path=$1
    local sel_path=$2
    local expected_dev_sha=$3
    local expected_conf_sha=$4
    local expected_clean_sha=$5
    [[ -s "$conf_path" && -s "$sel_path" ]] || return 1
    "$PYTHON_BIN" - "$conf_path" "$sel_path" "$expected_dev_sha" "$expected_conf_sha" "$expected_clean_sha" <<'PY'
import json
from pathlib import Path
import sys

conf_path, sel_path, expected_dev_sha, expected_conf_sha, expected_clean_sha = sys.argv[1:6]
try:
    sel = json.loads(Path(sel_path).read_text(encoding="utf-8"))
    conf = json.loads(Path(conf_path).read_text(encoding="utf-8"))
    if sel.get("record_type") != "wp07_development_selection":
        raise SystemExit(1)
    if sel.get("outcome") != "selected":
        raise SystemExit(1)
    if conf.get("record_type") != "wp07_confirmation_report":
        raise SystemExit(1)
    sel_sha = sel.get("artifact_sha256")
    sel_cand = sel.get("selected_candidate_id")
    if not isinstance(sel_sha, str) or len(sel_sha) != 64 or not isinstance(sel_cand, str) or not sel_cand:
        raise SystemExit(1)
    if conf.get("selection_artifact_sha256") != sel_sha:
        raise SystemExit(1)
    if conf.get("selected_candidate_id") != sel_cand:
        raise SystemExit(1)
    if sel.get("development_run_sha256") != expected_dev_sha:
        raise SystemExit(1)
    if conf.get("development_run_sha256") != expected_dev_sha:
        raise SystemExit(1)
    if conf.get("confirmation_run_sha256") != expected_conf_sha:
        raise SystemExit(1)
    if expected_clean_sha and conf.get("clean_run_sha256") != expected_clean_sha:
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

perplexity_cache_matches() {
    local ppl_path=$1
    local expected_clean_sha=$2
    [[ -s "$ppl_path" ]] || return 1
    "$PYTHON_BIN" - "$ppl_path" "$expected_clean_sha" <<'PY'
import json
import math
from pathlib import Path
import sys

ppl_path, expected_clean_sha = sys.argv[1:3]
try:
    rec = json.loads(Path(ppl_path).read_text(encoding="utf-8"))
    if rec.get("record_type") != "clean_perplexity_receipt":
        raise SystemExit(1)
    if rec.get("run_sha256") != expected_clean_sha:
        raise SystemExit(1)
    ppl = rec.get("clean_perplexity")
    if isinstance(ppl, bool) or not isinstance(ppl, (int, float)) or not math.isfinite(ppl) or float(ppl) < 1.0:
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

trial_dir_has_shards() {
    local ckpt_dir=$1
    [[ -d "$ckpt_dir" ]] || return 1
    local shard
    for shard in "$ckpt_dir"/*.safetensors; do
        if [[ -f "$shard" && ! -L "$shard" ]]; then
            return 0
        fi
    done
    return 1
}

detect_backend_version() {
    local backend_name=$1
    "$PYTHON_BIN" - "$backend_name" <<'PY'
import importlib.metadata
import sys

pkg = sys.argv[1]
try:
    print(importlib.metadata.version(pkg))
except importlib.metadata.PackageNotFoundError:
    print("0.0.0-local")
PY
}

resolve_mode_settings() {
    case "$MODE" in
        strict-bf16)
            EFFECTIVE_BACKEND=${BACKEND:-vllm}
            EFFECTIVE_DTYPE=${DTYPE:-bfloat16}
            EFFECTIVE_DEVICE=${DEVICE:-cuda}
            EFFECTIVE_MAX_NEW=${MAX_NEW_TOKENS:-32768}
            EFFECTIVE_MAX_LEN=${MAX_MODEL_LEN:-34816}
            EFFECTIVE_PILOT_TRACK=source_reproduction
            ;;
        t4-exploratory)
            EFFECTIVE_BACKEND=${BACKEND:-vllm}
            EFFECTIVE_DTYPE=${DTYPE:-float16}
            EFFECTIVE_DEVICE=${DEVICE:-cuda}
            EFFECTIVE_MAX_NEW=${MAX_NEW_TOKENS:-4096}
            EFFECTIVE_MAX_LEN=${MAX_MODEL_LEN:-6144}
            EFFECTIVE_PILOT_TRACK=validated_repair
            ;;
        cpu-wiring)
            EFFECTIVE_BACKEND=transformers
            EFFECTIVE_DTYPE=${DTYPE:-float32}
            EFFECTIVE_DEVICE=cpu
            EFFECTIVE_MAX_NEW=${MAX_NEW_TOKENS:-64}
            EFFECTIVE_MAX_LEN=${MAX_MODEL_LEN:-512}
            EFFECTIVE_PILOT_TRACK=validated_repair
            ;;
    esac
    EFFECTIVE_BACKEND_VERSION=${BACKEND_VERSION:-$(detect_backend_version "$EFFECTIVE_BACKEND")}
}

require_dir() {
    local label=$1
    local dir_path=$2
    if [[ -z "$dir_path" || ! -d "$dir_path" ]]; then
        printf 'ERROR: %s directory is missing or unset: %s\n' "$label" "${dir_path:-<empty>}" >&2
        exit 1
    fi
}

stage_doctor() {
    local args=(
        doctor-env
        --required-mode "$MODE"
        --output-dir "$RUN_DIR"
        --output-json "$RUN_DIR/environment_doctor_receipt.json"
    )
    if [[ -n "$BASE_MODEL_DIR" ]]; then
        args+=(--base-model "$BASE_MODEL_DIR")
    fi
    if [[ -n "$DRIVE_DIR" ]]; then
        args+=(--drive-dir "$DRIVE_DIR")
    fi
    mkdir -p "$RUN_DIR"
    run_cli "${args[@]}"
}

stage_hydrate() {
    if [[ -z "$DRIVE_DIR" ]]; then
        return 0
    fi
    mkdir -p "$RUN_DIR"
    printf '[Native] Hydrating compact checkpoints from Drive mirror: %s -> %s\n' "$DRIVE_DIR" "$RUN_DIR"
    local sync_args=(
        sync-checkpoints
        --local-dir "$RUN_DIR"
        --mirror-dir "$DRIVE_DIR"
        --direction hydrate
        --receipt-out "$RUN_DIR/last_hydrate_receipt.json"
    )
    if [[ "$ALLOW_JSONL_SHRINK" == "1" ]]; then
        sync_args+=(--allow-jsonl-shrink)
    fi
    run_cli "${sync_args[@]}" >/dev/null
}

stage_mirror() {
    if [[ -z "$DRIVE_DIR" ]]; then
        return 0
    fi
    printf '[Native] Mirroring compact checkpoints to Drive (excluding .safetensors): %s -> %s\n' "$RUN_DIR" "$DRIVE_DIR"
    run_cli sync-checkpoints \
        --local-dir "$RUN_DIR" \
        --mirror-dir "$DRIVE_DIR" \
        --direction mirror \
        --receipt-out "$RUN_DIR/last_mirror_receipt.json" >/dev/null
}

resolve_model_identity() {
    EFFECTIVE_MODEL_REPO="$MODEL_REPO"
    EFFECTIVE_MODEL_REVISION="$MODEL_REVISION"
    if [[ -z "$EFFECTIVE_MODEL_REVISION" || "${EFFECTIVE_MODEL_REVISION,,}" == "auto" ]]; then
        if [[ -f "$RUN_DIR/model_stage_receipt.json" ]]; then
            local rec_repo rec_rev
            rec_repo=$(read_json_field "$RUN_DIR/model_stage_receipt.json" "repo_id" 2>/dev/null || printf '')
            rec_rev=$(read_json_field "$RUN_DIR/model_stage_receipt.json" "resolved_revision" 2>/dev/null || printf '')
            if [[ "$rec_repo" == "$EFFECTIVE_MODEL_REPO" && "$rec_rev" =~ ^[0-9a-f]{40}$ ]]; then
                EFFECTIVE_MODEL_REVISION="$rec_rev"
            fi
        fi
    fi
    if [[ -z "$EFFECTIVE_MODEL_REVISION" || "${EFFECTIVE_MODEL_REVISION,,}" == "auto" ]]; then
        if [[ "$EFFECTIVE_MODEL_REPO" == "Qwen/Qwen3.5-0.8B" ]]; then
            EFFECTIVE_MODEL_REVISION="2fc06364715b967f1860aea9cf38778875588b17"
        else
            EFFECTIVE_MODEL_REVISION="0000000000000000000000000000000000000000"
        fi
    fi
    if [[ "${EXPECTED_EOS_TOKEN_IDS,,}" == "auto" ]]; then
        if [[ "$EFFECTIVE_MODEL_REPO" == "Qwen/Qwen3.5-0.8B" ]]; then
            EFFECTIVE_EOS_IDS="248046,248044"
        else
            EFFECTIVE_EOS_IDS="auto"
        fi
    else
        EFFECTIVE_EOS_IDS="$EXPECTED_EOS_TOKEN_IDS"
    fi
    if [[ "$ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" || "$EFFECTIVE_MODEL_REPO" != "Qwen/Qwen3.5-0.8B" ]]; then
        EFFECTIVE_ALLOW_UNPINNED_CHAT_TEMPLATE=1
    else
        EFFECTIVE_ALLOW_UNPINNED_CHAT_TEMPLATE=0
    fi
}

stage_wp01() {
    mkdir -p "$RUN_DIR/models"
    if [[ "$MODEL_REPO" == "Qwen/Qwen3.5-0.8B" ]]; then
        local base_out=${BASE_MODEL_DIR:-$RUN_DIR/models/qwen35_0.8b_base}
        local replay_out=${EDITED_MODEL_DIR:-$RUN_DIR/models/qwen35_0.8b_wp01_replay}
        local artifacts_out="$RUN_DIR/models/wp01_artifacts"
        local stage_receipt="$RUN_DIR/wp01_stage_receipt.json"
        printf '[Native] Staging pinned Qwen/Qwen3.5-0.8B base + bit-exact WP01 replay -> %s\n' "$replay_out"
        run_cli stage-wp01 \
            --base-dir "$base_out" \
            --replay-dir "$replay_out" \
            --artifacts-dir "$artifacts_out" \
            --receipt-out "$stage_receipt" >/dev/null
        stage_mirror
        printf '[Native] WP01 staging verified -> %s\n' "$stage_receipt"
    else
        local slug
        slug=$(PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" -c 'import sys; from llm_loop_fix.moe import model_slug_for_repo; print(model_slug_for_repo(sys.argv[1]))' "$MODEL_REPO")
        local base_out=${BASE_MODEL_DIR:-$RUN_DIR/models/${slug}_base}
        local stage_receipt="$RUN_DIR/model_stage_receipt.json"
        local -a st_args=(
            stage-model
            --repo "$MODEL_REPO"
            --output-dir "$base_out"
            --receipt-out "$stage_receipt"
        )
        if [[ -n "$MODEL_REVISION" && "${MODEL_REVISION,,}" != "auto" ]]; then
            st_args+=(--revision "$MODEL_REVISION")
        fi
        printf '[Native] Staging HuggingFace model %s -> %s\n' "$MODEL_REPO" "$base_out"
        run_cli "${st_args[@]}" >/dev/null
        stage_mirror
        printf '[Native] Model staging verified -> %s\n' "$stage_receipt"
    fi
}

resolve_tensor_parallel_size() {
    if [[ "$TENSOR_PARALLEL_SIZE" == "auto" ]]; then
        local detected="1"
        if [[ -f "$RUN_DIR/environment_doctor_receipt.json" ]]; then
            detected=$(read_json_field "$RUN_DIR/environment_doctor_receipt.json" "gpu_count" 2>/dev/null || printf '1')
        fi
        if [[ "$detected" =~ ^[1-9][0-9]*$ ]] && (( detected <= 16 )); then
            printf '%s' "$detected"
        else
            printf '1'
        fi
    else
        printf '%s' "$TENSOR_PARALLEL_SIZE"
    fi
}

generate_and_grade() {
    local manifest=$1
    local run_sha=$2
    local prompts=$3
    local prompts_sha=$4
    local model_dir=$5
    local candidate_id=$6
    local out_dir=$7
    local allow_early_stop=${8:-0}
    local allow_quant=${9:-$allow_early_stop}
    local allow_mtp=${10:-$allow_quant}

    mkdir -p "$out_dir"
    local raw_jsonl="$out_dir/${candidate_id}.jsonl"
    local telem_json="$out_dir/${candidate_id}.telemetry.json"
    local graded_jsonl="$out_dir/${candidate_id}.graded.jsonl"
    local summary_json="$out_dir/${candidate_id}.graded.summary.json"

    if [[ ! -s "$raw_jsonl" ]] || ! telemetry_is_completed "$telem_json" "$run_sha" "$candidate_id" "$raw_jsonl"; then
        local gen_args=(
            generate-records
            --run-manifest "$manifest"
            --expected-run-sha256 "$run_sha"
            --expected-prompt-contexts "$prompts"
            --expected-prompt-contexts-sha256 "$prompts_sha"
            --candidate-id "$candidate_id"
            --model "$model_dir"
            --backend-version "$EFFECTIVE_BACKEND_VERSION"
            --chunk-size "$CHUNK_SIZE"
            --device "$EFFECTIVE_DEVICE"
            --output-jsonl "$raw_jsonl"
            --telemetry-out "$telem_json"
        )
        local eff_quant=""
        local eff_kv_dtype="auto"
        local eff_tp="1"
        local eff_mtp="0"
        if [[ "$EFFECTIVE_BACKEND" == "vllm" ]]; then
            gen_args+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
            if [[ "$ENFORCE_EAGER" == "1" ]]; then
                gen_args+=(--enforce-eager)
            fi
            eff_tp=$(resolve_tensor_parallel_size)
            if (( eff_tp > 1 )); then
                gen_args+=(--tensor-parallel-size "$eff_tp")
            fi
            if [[ "$allow_quant" == "1" && ( -n "$VLLM_QUANTIZATION" || "$VLLM_KV_CACHE_DTYPE" != "auto" ) ]]; then
                local fp8_hw="False"
                local fp8_w8a16="False"
                if [[ -f "$RUN_DIR/environment_doctor_receipt.json" ]]; then
                    fp8_hw=$(read_json_field "$RUN_DIR/environment_doctor_receipt.json" "fp8_hardware_supported" 2>/dev/null || printf 'False')
                    fp8_w8a16=$(read_json_field "$RUN_DIR/environment_doctor_receipt.json" "fp8_w8a16_marlin_supported" 2>/dev/null || printf 'False')
                fi
                if [[ "$VLLM_QUANTIZATION" == "auto_fp8" ]]; then
                    if [[ "$fp8_hw" == "True" || "$fp8_hw" == "true" ]]; then
                        eff_quant="fp8"
                    elif [[ "$fp8_w8a16" == "True" || "$fp8_w8a16" == "true" ]]; then
                        eff_quant="fp8"
                        printf '[Native] VLLM_QUANTIZATION=auto_fp8: Ampere sm>=8.0 detected (fp8_w8a16=true, fp8_hw=false); enabling W8A16 FP8-Marlin weights (KV cache stays BF16).\n'
                    else
                        printf '[Native] VLLM_QUANTIZATION=auto_fp8: GPU lacks FP8/Marlin support (fp8_hw=%s, fp8_w8a16=%s); staying on BF16/FP16.\n' "$fp8_hw" "$fp8_w8a16"
                    fi
                elif [[ -n "$VLLM_QUANTIZATION" ]]; then
                    eff_quant="$VLLM_QUANTIZATION"
                fi
                if [[ "$VLLM_KV_CACHE_DTYPE" == "auto_fp8" ]]; then
                    if [[ "$fp8_hw" == "True" || "$fp8_hw" == "true" ]]; then
                        eff_kv_dtype="fp8"
                    else
                        printf '[Native] VLLM_KV_CACHE_DTYPE=auto_fp8: GPU lacks native sm>=8.9 FP8 KV-cache (fp8_hw=%s); keeping KV cache auto/BF16.\n' "$fp8_hw"
                    fi
                elif [[ -n "$VLLM_KV_CACHE_DTYPE" ]]; then
                    eff_kv_dtype="$VLLM_KV_CACHE_DTYPE"
                fi
                if [[ -n "$eff_quant" ]]; then
                    gen_args+=(--quantization "$eff_quant")
                fi
                if [[ "$eff_kv_dtype" != "auto" ]]; then
                    gen_args+=(--kv-cache-dtype "$eff_kv_dtype")
                fi
            fi
            if [[ "$allow_mtp" == "1" ]] && (( MTP_SPECULATIVE_TOKENS > 0 )); then
                eff_mtp="$MTP_SPECULATIVE_TOKENS"
                gen_args+=(--mtp-speculative-tokens "$eff_mtp")
            fi
        fi
        local early_stop_flag=0
        if [[ "$allow_early_stop" == "1" && "$EARLY_STOP_LOOP" == "1" ]]; then
            gen_args+=(--early-stop-loop)
            early_stop_flag=1
        fi
        printf '[Native] generate-records backend=%s device=%s candidate=%s tp=%s early_stop_loop=%s quant=%s kv_cache=%s mtp=%s\n' \
            "$EFFECTIVE_BACKEND" "$EFFECTIVE_DEVICE" "$candidate_id" "$eff_tp" "$early_stop_flag" "${eff_quant:-none}" "$eff_kv_dtype" "$eff_mtp"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${gen_args[@]}" >/dev/null
        rm -f "$graded_jsonl" "$summary_json"
        stage_mirror
    else
        printf '[Native] Reusing completed raw JSONL: %s\n' "$raw_jsonl"
    fi

    if ! graded_cache_matches "$manifest" "$run_sha" "$candidate_id" "$graded_jsonl" "$summary_json"; then
        printf '[Native] grade-records candidate=%s\n' "$candidate_id"
        local grade_args=(
            grade-records
            --run-manifest "$manifest"
            --expected-run-sha256 "$run_sha"
            --expected-prompt-contexts "$prompts"
            --expected-prompt-contexts-sha256 "$prompts_sha"
            --candidate-id "$candidate_id"
            --generations "$raw_jsonl"
            --output-jsonl "$graded_jsonl"
            --summary-out "$summary_json"
            --envelope profile
            --allow-gsm8k-projection-bridge
            --reobserve-health
        )
        if [[ -n "$WHITESPACE_TOKEN_IDS" ]]; then
            grade_args+=(
                --whitespace-token-ids "$WHITESPACE_TOKEN_IDS"
                --tail-min-run-tokens "$TAIL_MIN_RUN_TOKENS"
            )
        fi
        run_cli "${grade_args[@]}" >/dev/null
        stage_mirror
    else
        printf '[Native] Reusing verified graded JSONL: %s\n' "$graded_jsonl"
    fi
}

pilot_manifest_matches() {
    local pilot_dir=$1
    local rec_path="$pilot_dir/pilot_receipt.json"
    local run_path="$pilot_dir/run.json"
    local prompts_path="$pilot_dir/prompts.json"
    [[ -s "$rec_path" && -s "$run_path" && -s "$prompts_path" ]] || return 1
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
        "$rec_path" "$run_path" "$prompts_path" \
        "$ITEM_COUNT" "$SAMPLES_PER_ITEM" "$SEED" \
        "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION" "$EFFECTIVE_DTYPE" \
        "$EFFECTIVE_MAX_NEW" "$EFFECTIVE_MAX_LEN" "$EFFECTIVE_PILOT_TRACK" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from llm_loop_fix.records import EvaluationRunIdentity

(
    rec_path,
    run_path,
    prompts_path,
    item_count_raw,
    samples_raw,
    seed_raw,
    backend,
    backend_version,
    dtype,
    max_new_raw,
    max_len_raw,
    track,
) = sys.argv[1:13]
try:
    rec = json.loads(Path(rec_path).read_text(encoding="utf-8"))
    if rec.get("record_type") != "prepared_gsm8k_pilot":
        raise SystemExit(1)
    if int(rec.get("seed", -1)) != int(seed_raw):
        raise SystemExit(1)
    art = rec.get("artifact")
    if not isinstance(art, dict):
        raise SystemExit(1)
    run_sha = art.get("run_sha256")
    prompts_sha = art.get("prompts_sha256")
    if not isinstance(run_sha, str) or len(run_sha) != 64:
        raise SystemExit(1)
    if not isinstance(prompts_sha, str) or len(prompts_sha) != 64:
        raise SystemExit(1)
    actual_prompts_sha = hashlib.sha256(Path(prompts_path).read_bytes()).hexdigest()
    if actual_prompts_sha != prompts_sha:
        raise SystemExit(1)
    identity = EvaluationRunIdentity.from_json(
        Path(run_path).read_text(encoding="utf-8"),
        expected_sha256=run_sha,
        max_bytes=64 * 1048576,
    )
    if len(identity.dataset.items) != int(item_count_raw):
        raise SystemExit(1)
    p = identity.profile
    if (
        p.track != track
        or p.backend != backend
        or p.backend_version != backend_version
        or p.dtype != dtype
        or p.max_new_tokens != int(max_new_raw)
        or p.max_model_len != int(max_len_raw)
        or p.samples_per_item != int(samples_raw)
    ):
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

discovery_splits_match() {
    local splits_dir=$1
    local clean_dir=$2
    local splits_rec="$splits_dir/splits_receipt.json"
    local clean_rec="$clean_dir/clean_corpus_receipt.json"
    [[ -s "$splits_rec" && -s "$clean_rec" ]] || return 1
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
        "$splits_dir" "$clean_dir" \
        "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$SAMPLES_PER_ITEM" "$SEED" \
        "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION" "$EFFECTIVE_DTYPE" \
        "$EFFECTIVE_MAX_NEW" "$EFFECTIVE_MAX_LEN" "$EXCLUDE_RUN_MANIFESTS" "$CLEAN_PROFILE" \
        "${EFFECTIVE_MODEL_REPO:-}" "${EFFECTIVE_MODEL_REVISION:-}" \
        "${DATASET_TASK:-gsm8k}" "${DEEPMATH_MIN_DIFFICULTY:-}" "${DEEPMATH_MAX_DIFFICULTY:-}" \
        "${POLARIS_MIN_PASS_RATE:-}" "${POLARIS_MAX_PASS_RATE:-}" "${BIGCODEBENCH_LIBS_MODE:-available}" "${CODING_THINKING:-1}" \
        "${CODING_CONTEXT_TOKENS:-0}" "${CODING_TEMPERATURE:-0.6}" "${EFFECTIVE_CLEAN_MAX_LEN:-$EFFECTIVE_MAX_LEN}" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from llm_loop_fix.evaluation import format_agentic_coding_prompt_template
from llm_loop_fix.prepare import V2_CLEAN_MAX_NEW_TOKENS
from llm_loop_fix.records import EvaluationRunIdentity

(
    splits_dir_raw,
    clean_dir_raw,
    diag_n_raw,
    dev_n_raw,
    conf_n_raw,
    samples_raw,
    seed_raw,
    backend,
    backend_version,
    dtype,
    max_new_raw,
    max_len_raw,
    exclude_raw,
    clean_profile,
    model_repo,
    model_revision,
) = sys.argv[1:17]
dataset_task = (sys.argv[17] if len(sys.argv) > 17 else "gsm8k").strip() or "gsm8k"
dm_min_raw = (sys.argv[18] if len(sys.argv) > 18 else "").strip()
dm_max_raw = (sys.argv[19] if len(sys.argv) > 19 else "").strip()
pol_min_raw = (sys.argv[20] if len(sys.argv) > 20 else "").strip()
pol_max_raw = (sys.argv[21] if len(sys.argv) > 21 else "").strip()
bcb_libs_raw = (sys.argv[22] if len(sys.argv) > 22 else "").strip()
coding_thinking_raw = (sys.argv[23] if len(sys.argv) > 23 else "1").strip()
coding_ctx_raw = (sys.argv[24] if len(sys.argv) > 24 else "0").strip() or "0"
coding_temp_raw = (sys.argv[25] if len(sys.argv) > 25 else "0.6").strip() or "0.6"
clean_max_len_raw = (sys.argv[26] if len(sys.argv) > 26 else max_len_raw).strip() or max_len_raw
try:
    splits_dir = Path(splits_dir_raw)
    clean_dir = Path(clean_dir_raw)
    srec = json.loads((splits_dir / "splits_receipt.json").read_text(encoding="utf-8"))
    crec = json.loads((clean_dir / "clean_corpus_receipt.json").read_text(encoding="utf-8"))
    expected_srec_type = {
        "gsm8k": "prepared_gsm8k_train_splits",
        "deepmath": "prepared_deepmath_train_splits",
        "polaris": "prepared_polaris_train_splits",
        "bigcodebench": "prepared_bigcodebench_train_splits",
    }.get(dataset_task)
    if expected_srec_type is None or srec.get("record_type") != expected_srec_type or srec.get("disjoint_verified") is not True:
        raise SystemExit(1)
    expected_coding_template = "coding_python_v1"
    expected_coding_temp = 0.6
    if dataset_task == "deepmath":
        if dm_min_raw:
            rec_min = srec.get("min_difficulty")
            if rec_min is None or abs(float(rec_min) - float(dm_min_raw)) > 1e-9:
                raise SystemExit(1)
        if dm_max_raw:
            rec_max = srec.get("max_difficulty")
            if rec_max is None or abs(float(rec_max) - float(dm_max_raw)) > 1e-9:
                raise SystemExit(1)
    elif dataset_task == "polaris":
        if pol_min_raw:
            rec_min = srec.get("min_pass_rate")
            if rec_min is None or int(rec_min) != int(pol_min_raw):
                raise SystemExit(1)
        if pol_max_raw:
            rec_max = srec.get("max_pass_rate")
            if rec_max is None or int(rec_max) != int(pol_max_raw):
                raise SystemExit(1)
    elif dataset_task == "bigcodebench":
        if bcb_libs_raw and srec.get("libs_mode") != bcb_libs_raw:
            raise SystemExit(1)
        ctx_tokens = int(coding_ctx_raw)
        expected_coding_template = (
            format_agentic_coding_prompt_template(ctx_tokens) if ctx_tokens > 0 else "coding_python_v1"
        )
        expected_coding_temp = float(coding_temp_raw)
    if crec.get("record_type") != "prepared_clean_corpus":
        raise SystemExit(1)
    if crec.get("clean_profile", "v1_thinking") != clean_profile:
        raise SystemExit(1)
    if int(srec.get("seed", -1)) != int(seed_raw):
        raise SystemExit(1)

    expected_excl_shas = []
    if exclude_raw.strip():
        for part in exclude_raw.split(","):
            p = part.strip()
            if not p:
                continue
            ident = EvaluationRunIdentity.from_json(Path(p).read_text(encoding="utf-8"), max_bytes=64 * 1048576)
            expected_excl_shas.append(ident.sha256)
    expected_excl_shas = sorted(set(expected_excl_shas))
    recorded_excl_shas = sorted(srec.get("excluded_manifest_sha256s", []))
    if recorded_excl_shas != expected_excl_shas:
        raise SystemExit(1)

    role_counts = {
        "diagnostic": int(diag_n_raw),
        "development": int(dev_n_raw),
        "confirmation": int(conf_n_raw),
    }
    artifacts = srec.get("artifacts", {})
    for role, expected_n in role_counts.items():
        art = artifacts.get(role)
        if not isinstance(art, dict):
            raise SystemExit(1)
        run_sha = art.get("run_sha256")
        prompts_sha = art.get("prompts_sha256")
        run_path = splits_dir / role / "run.json"
        prompts_path = splits_dir / role / "prompts.json"
        if not run_path.is_file() or not prompts_path.is_file():
            raise SystemExit(1)
        if hashlib.sha256(prompts_path.read_bytes()).hexdigest() != prompts_sha:
            raise SystemExit(1)
        ident = EvaluationRunIdentity.from_json(
            run_path.read_text(encoding="utf-8"),
            expected_sha256=run_sha,
            max_bytes=64 * 1048576,
        )
        if len(ident.dataset.items) != expected_n:
            raise SystemExit(1)
        p = ident.profile
        if (
            p.task != dataset_task
            or (dataset_task == "bigcodebench" and bool(p.thinking) != (coding_thinking_raw != "0"))
            or (dataset_task == "bigcodebench" and p.prompt_template != expected_coding_template)
            or (dataset_task == "bigcodebench" and abs(float(p.temperature) - expected_coding_temp) > 1e-9)
            or (model_repo and p.model_repo != model_repo)
            or (model_revision and p.model_revision != model_revision)
            or p.backend != backend
            or p.backend_version != backend_version
            or p.dtype != dtype
            or p.max_new_tokens != int(max_new_raw)
            or p.max_model_len != int(max_len_raw)
            or p.samples_per_item != int(samples_raw)
        ):
            raise SystemExit(1)

    cart = crec.get("artifact")
    if not isinstance(cart, dict):
        raise SystemExit(1)
    c_run_path = clean_dir / "run.json"
    c_prompts_path = clean_dir / "prompts.json"
    if not c_run_path.is_file() or not c_prompts_path.is_file():
        raise SystemExit(1)
    if hashlib.sha256(c_prompts_path.read_bytes()).hexdigest() != cart.get("prompts_sha256"):
        raise SystemExit(1)
    c_ident = EvaluationRunIdentity.from_json(
        c_run_path.read_text(encoding="utf-8"),
        expected_sha256=cart.get("run_sha256"),
        max_bytes=64 * 1048576,
    )
    cp = c_ident.profile
    expected_clean_max_new = (
        min(int(max_new_raw), V2_CLEAN_MAX_NEW_TOKENS)
        if clean_profile == "v2_greedy_nothink"
        else int(max_new_raw)
    )
    expected_clean_thinking = clean_profile != "v2_greedy_nothink"
    expected_clean_temp = 0.0 if clean_profile == "v2_greedy_nothink" else 0.6
    if (
        (model_repo and cp.model_repo != model_repo)
        or (model_revision and cp.model_revision != model_revision)
        or cp.backend != backend
        or cp.backend_version != backend_version
        or cp.dtype != dtype
        or cp.max_new_tokens != expected_clean_max_new
        or cp.max_model_len != int(clean_max_len_raw)
        or cp.thinking != expected_clean_thinking
        or cp.temperature != expected_clean_temp
    ):
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

stage_pilot() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_dir "EDITED_MODEL_DIR" "$EDITED_MODEL_DIR"
    resolve_mode_settings
    stage_hydrate
    stage_doctor

    local data_dir="$RUN_DIR/data"
    local pilot_dir="$RUN_DIR/pilot"
    local gsm_jsonl="$data_dir/gsm8k_test.jsonl"
    local export_rec="$data_dir/gsm8k_test.export_receipt.json"
    mkdir -p "$data_dir" "$pilot_dir"

    local exp_args=(export-gsm8k --output-jsonl "$gsm_jsonl" --split test --source-mode "$GSM8K_SOURCE_MODE" --receipt-out "$export_rec")
    if [[ -n "$LOCAL_GSM8K_SOURCE" ]]; then
        exp_args+=(--local-source "$LOCAL_GSM8K_SOURCE")
    fi
    printf '[Native] export-gsm8k (split=test, source_mode=%s) -> %s\n' "$GSM8K_SOURCE_MODE" "$gsm_jsonl"
    run_cli "${exp_args[@]}" >/dev/null

    local pilot_rec="$pilot_dir/pilot_receipt.json"
    local budget_json="$pilot_dir/wp02a_budget_contract.json"
    local admission_json="$pilot_dir/admission_receipt.json"
    local pilot_summary_json="$pilot_dir/pilot_summary.json"
    local pilot_summary_md="$pilot_dir/pilot_summary.md"

    if pilot_manifest_matches "$pilot_dir"; then
        printf '[Native] Reusing verified frozen pilot manifest under %s (preserving completed checkpoints)\n' "$pilot_dir"
    else
        local git_commit
        git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
        local prep_args=(
            prepare-gsm8k
            --mode pilot
            --input-jsonl "$gsm_jsonl"
            --output-dir "$pilot_dir"
            --tokenizer "$BASE_MODEL_DIR"
            --item-count "$ITEM_COUNT"
            --samples-per-item "$SAMPLES_PER_ITEM"
            --seed "$SEED"
            --backend "$EFFECTIVE_BACKEND"
            --backend-version "$EFFECTIVE_BACKEND_VERSION"
            --dtype "$EFFECTIVE_DTYPE"
            --max-new-tokens "$EFFECTIVE_MAX_NEW"
            --max-model-len "$EFFECTIVE_MAX_LEN"
            --track "$EFFECTIVE_PILOT_TRACK"
            --git-commit "$git_commit"
        )
        if [[ "$ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" ]]; then
            prep_args+=(--allow-unpinned-chat-template)
        fi
        printf '[Native] prepare-gsm8k (mode=pilot, items=%s, samples=%s, track=%s, backend=%s@%s)\n' \
            "$ITEM_COUNT" "$SAMPLES_PER_ITEM" "$EFFECTIVE_PILOT_TRACK" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${prep_args[@]}" >/dev/null
    fi

    local run_sha prompts_sha
    run_sha=$(read_json_field "$pilot_rec" "artifact.run_sha256")
    prompts_sha=$(read_json_field "$pilot_rec" "artifact.prompts_sha256")

    if [[ "$EFFECTIVE_PILOT_TRACK" == "source_reproduction" ]]; then
        local pilot_bud_args=(
            write-pilot-budget
            --pilot-receipt "$pilot_rec"
            --export-receipt "$export_rec"
            --output-json "$budget_json"
            --runtime-label "native:${MODE}:${EFFECTIVE_BACKEND}:${EFFECTIVE_BACKEND_VERSION}"
            --gpu-memory-utilization "$GPU_MEM_UTIL"
            --retention-dir "$pilot_dir"
        )
        if [[ "$ENFORCE_EAGER" != "1" ]]; then
            pilot_bud_args+=(--no-enforce-eager)
        fi
        printf '[Native] write-pilot-budget -> %s\n' "$budget_json"
        run_cli "${pilot_bud_args[@]}" >/dev/null

        local admitted=""
        if [[ -s "$admission_json" ]]; then
            admitted=$(read_json_field "$admission_json" "admitted" 2>/dev/null || printf '')
        fi
        if [[ "$admitted" != "true" ]]; then
            local admit_args=(
                admit-runtime
                --checkpoint "$BASE_MODEL_DIR"
                --edited-checkpoint "$EDITED_MODEL_DIR"
                --output-json "$admission_json"
            )
            if [[ "$EFFECTIVE_BACKEND" == "vllm" ]]; then
                admit_args+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
                if [[ "$ENFORCE_EAGER" == "1" ]]; then
                    admit_args+=(--enforce-eager)
                fi
                local admit_tp
                admit_tp=$(resolve_tensor_parallel_size)
                if (( admit_tp > 1 )); then
                    admit_args+=(--tensor-parallel-size "$admit_tp")
                fi
            fi
            if [[ "$ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" ]]; then
                admit_args+=(--allow-unpinned-chat-template)
            fi
            printf '[Native] admit-runtime (base + WP01 replay) -> %s\n' "$admission_json"
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${admit_args[@]}" >/dev/null
        fi
    fi
    stage_mirror

    generate_and_grade "$pilot_dir/run.json" "$run_sha" "$pilot_dir/prompts.json" "$prompts_sha" "$BASE_MODEL_DIR" "base" "$pilot_dir"
    generate_and_grade "$pilot_dir/run.json" "$run_sha" "$pilot_dir/prompts.json" "$prompts_sha" "$EDITED_MODEL_DIR" "wp01_replay" "$pilot_dir"

    local render_args=(
        render-report
        --run-manifest "$pilot_dir/run.json"
        --expected-run-sha256 "$run_sha"
        --expected-prompt-contexts "$pilot_dir/prompts.json"
        --expected-prompt-contexts-sha256 "$prompts_sha"
        --baseline-generations "$pilot_dir/base.graded.jsonl"
        --baseline-candidate-id base
        --candidate-generations "$pilot_dir/wp01_replay.graded.jsonl"
        --candidate-id wp01_replay
        --output-html "$pilot_dir/pilot_comparison_report.html"
        --output-md "$pilot_dir/pilot_comparison_report.md"
        --output-json "$pilot_dir/pilot_comparison_report.receipt.json"
        --envelope profile
        --title "WP02a Pilot — Base vs. WP01 Replay"
    )
    if [[ "$EFFECTIVE_PILOT_TRACK" == "source_reproduction" ]]; then
        printf '[Native] compare-records -> %s\n' "$pilot_dir/comparison_report.json"
        run_cli compare-records \
            --run-manifest "$pilot_dir/run.json" \
            --expected-run-sha256 "$run_sha" \
            --expected-prompt-contexts "$pilot_dir/prompts.json" \
            --expected-prompt-contexts-sha256 "$prompts_sha" \
            --baseline-generations "$pilot_dir/base.graded.jsonl" \
            --baseline-candidate-id base \
            --candidate-generations "$pilot_dir/wp01_replay.graded.jsonl" \
            --candidate-id wp01_replay \
            --envelope profile \
            --allow-gsm8k-projection-bridge >"$pilot_dir/comparison_report.json"
        printf '[Native] summarize-pilot -> %s\n' "$pilot_summary_json"
        run_cli summarize-pilot \
            --pilot-receipt "$pilot_rec" \
            --budget-contract "$budget_json" \
            --admission-receipt "$admission_json" \
            --base-telemetry "$pilot_dir/base.telemetry.json" \
            --candidate-telemetry "$pilot_dir/wp01_replay.telemetry.json" \
            --comparison-report "$pilot_dir/comparison_report.json" \
            --base-graded-summary "$pilot_dir/base.graded.summary.json" \
            --candidate-graded-summary "$pilot_dir/wp01_replay.graded.summary.json" \
            --output-json "$pilot_summary_json" \
            --output-md "$pilot_summary_md" >/dev/null
        render_args+=(--pilot-summary "$pilot_summary_json")
    fi
    printf '[Native] render-report -> %s\n' "$pilot_dir/pilot_comparison_report.html"
    run_cli "${render_args[@]}" >/dev/null
    stage_mirror
    printf '[Native] Pilot complete under %s (mode=%s, backend=%s, dtype=%s)\n' \
        "$pilot_dir" "$MODE" "$EFFECTIVE_BACKEND" "$EFFECTIVE_DTYPE"
    printf '[Native] Pilot HTML dashboard -> %s\n' "$pilot_dir/pilot_comparison_report.html"
}

stage_discovery() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    resolve_mode_settings
    stage_hydrate
    stage_doctor

    local data_dir="$RUN_DIR/data"
    local splits_dir="$RUN_DIR/splits"
    local clean_dir="$RUN_DIR/clean_reference"
    local trial_dir="$RUN_DIR/trial_grid"
    local diag_dir="$RUN_DIR/diag"
    local dev_dir="$RUN_DIR/dev"
    local conf_dir="$RUN_DIR/confirm"
    local conf_clean_dir="$RUN_DIR/confirm_clean"
    local ppl_dir="$RUN_DIR/perplexity"
    if [[ "$DATASET_TASK" != "gsm8k" && "$DATASET_TASK" != "deepmath" && "$DATASET_TASK" != "polaris" && "$DATASET_TASK" != "bigcodebench" ]]; then
        printf '[Native] Unsupported DATASET_TASK=%s (expected gsm8k, deepmath, polaris, or bigcodebench)\n' "$DATASET_TASK" >&2
        exit 2
    fi
    EFFECTIVE_CLEAN_MAX_LEN="$EFFECTIVE_MAX_LEN"
    if [[ "$DATASET_TASK" == "bigcodebench" ]]; then
        if [[ "$BIGCODEBENCH_LIBS_MODE" != "available" && "$BIGCODEBENCH_LIBS_MODE" != "stdlib" && "$BIGCODEBENCH_LIBS_MODE" != "all" ]]; then
            printf '[Native] Unsupported BIGCODEBENCH_LIBS_MODE=%s (expected available, stdlib, or all)\n' "$BIGCODEBENCH_LIBS_MODE" >&2
            exit 2
        fi
        if [[ "$CODING_THINKING" != "0" && "$CODING_THINKING" != "1" ]]; then
            printf '[Native] Unsupported CODING_THINKING=%s (expected 0 or 1)\n' "$CODING_THINKING" >&2
            exit 2
        fi
        if ! [[ "$CODING_CONTEXT_TOKENS" =~ ^[0-9]+$ ]] || { (( CODING_CONTEXT_TOKENS != 0 )) && { (( CODING_CONTEXT_TOKENS < 1024 )) || (( CODING_CONTEXT_TOKENS > 220000 )); }; }; then
            printf '[Native] Unsupported CODING_CONTEXT_TOKENS=%s (expected 0 or integer in 1024..220000)\n' "$CODING_CONTEXT_TOKENS" >&2
            exit 2
        fi
        if ! [[ "$CODING_TEMPERATURE" =~ ^([01](\.[0-9]+)?|2(\.0+)?)$ ]]; then
            printf '[Native] Unsupported CODING_TEMPERATURE=%s (expected finite number in 0.0..2.0)\n' "$CODING_TEMPERATURE" >&2
            exit 2
        fi
        if ! [[ "$CODING_MAX_NEW_TOKENS" =~ ^[0-9]+$ ]]; then
            printf '[Native] Unsupported CODING_MAX_NEW_TOKENS=%s (expected nonnegative integer)\n' "$CODING_MAX_NEW_TOKENS" >&2
            exit 2
        fi
        if (( CODING_MAX_NEW_TOKENS > 0 )); then
            EFFECTIVE_MAX_NEW="$CODING_MAX_NEW_TOKENS"
            if (( EFFECTIVE_CLEAN_MAX_LEN <= EFFECTIVE_MAX_NEW )); then
                EFFECTIVE_CLEAN_MAX_LEN=$(( EFFECTIVE_MAX_NEW + 2048 ))
            fi
        fi
        if (( CODING_CONTEXT_TOKENS > 0 )); then
            local _ctx_headroom=$(( CODING_CONTEXT_TOKENS / 6 ))
            if (( _ctx_headroom < 4096 )); then
                _ctx_headroom=4096
            fi
            local _needed_len=$(( CODING_CONTEXT_TOKENS + _ctx_headroom + EFFECTIVE_MAX_NEW ))
            if (( _needed_len > EFFECTIVE_MAX_LEN )); then
                EFFECTIVE_MAX_LEN="$_needed_len"
            fi
        fi
    fi
    local train_jsonl="$data_dir/gsm8k_train.jsonl"
    local export_rec="$data_dir/gsm8k_train.export_receipt.json"
    mkdir -p "$data_dir" "$splits_dir" "$clean_dir" "$ppl_dir"

    if [[ "$DATASET_TASK" == "deepmath" ]]; then
        train_jsonl="$data_dir/deepmath_train.jsonl"
        export_rec="$data_dir/deepmath_train.export_receipt.json"
        local exp_args=(
            export-deepmath
            --output-jsonl "$train_jsonl"
            --shard-count "$DEEPMATH_SHARD_COUNT"
            --min-difficulty "$DEEPMATH_MIN_DIFFICULTY"
            --max-difficulty "$DEEPMATH_MAX_DIFFICULTY"
            --receipt-out "$export_rec"
        )
        if [[ -n "$LOCAL_DEEPMATH_SOURCE" ]]; then
            exp_args+=(--local-source "$LOCAL_DEEPMATH_SOURCE")
        fi
        printf '[Native] export-deepmath (shards=%s, difficulty=%s..%s) -> %s\n' \
            "$DEEPMATH_SHARD_COUNT" "$DEEPMATH_MIN_DIFFICULTY" "$DEEPMATH_MAX_DIFFICULTY" "$train_jsonl"
        run_cli "${exp_args[@]}" >/dev/null
    elif [[ "$DATASET_TASK" == "polaris" ]]; then
        train_jsonl="$data_dir/polaris_train.jsonl"
        export_rec="$data_dir/polaris_train.export_receipt.json"
        local exp_args=(
            export-polaris
            --output-jsonl "$train_jsonl"
            --min-pass-rate "$POLARIS_MIN_PASS_RATE"
            --max-pass-rate "$POLARIS_MAX_PASS_RATE"
            --receipt-out "$export_rec"
        )
        if [[ -n "$LOCAL_POLARIS_SOURCE" ]]; then
            exp_args+=(--local-source "$LOCAL_POLARIS_SOURCE")
        fi
        printf '[Native] export-polaris (pass_rate=%s/8..%s/8) -> %s\n' \
            "$POLARIS_MIN_PASS_RATE" "$POLARIS_MAX_PASS_RATE" "$train_jsonl"
        run_cli "${exp_args[@]}" >/dev/null
    elif [[ "$DATASET_TASK" == "bigcodebench" ]]; then
        train_jsonl="$data_dir/bigcodebench_train.jsonl"
        export_rec="$data_dir/bigcodebench_train.export_receipt.json"
        local exp_args=(
            export-bigcodebench
            --output-jsonl "$train_jsonl"
            --libs-mode "$BIGCODEBENCH_LIBS_MODE"
            --receipt-out "$export_rec"
        )
        if [[ -n "$LOCAL_BIGCODEBENCH_SOURCE" ]]; then
            exp_args+=(--local-source "$LOCAL_BIGCODEBENCH_SOURCE")
        fi
        printf '[Native] export-bigcodebench (libs_mode=%s) -> %s\n' \
            "$BIGCODEBENCH_LIBS_MODE" "$train_jsonl"
        run_cli "${exp_args[@]}" >/dev/null
    else
        local exp_args=(export-gsm8k --output-jsonl "$train_jsonl" --split train --source-mode "$GSM8K_SOURCE_MODE" --receipt-out "$export_rec")
        if [[ -n "$LOCAL_GSM8K_SOURCE" ]]; then
            exp_args+=(--local-source "$LOCAL_GSM8K_SOURCE")
        fi
        printf '[Native] export-gsm8k (split=train, source_mode=%s) -> %s\n' "$GSM8K_SOURCE_MODE" "$train_jsonl"
        run_cli "${exp_args[@]}" >/dev/null
    fi

    resolve_model_identity
    if discovery_splits_match "$splits_dir" "$clean_dir"; then
        printf '[Native] Reusing existing frozen discovery splits and clean corpus manifests: %s\n' "$splits_dir"
    else
        local git_commit
        git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
        local -a prep_args=()
        if [[ "$DATASET_TASK" == "deepmath" ]]; then
            prep_args=(
                prepare-deepmath
                --input-jsonl "$train_jsonl"
                --output-dir "$splits_dir"
                --tokenizer "$BASE_MODEL_DIR"
                --model-repo "$EFFECTIVE_MODEL_REPO"
                --model-revision "$EFFECTIVE_MODEL_REVISION"
                --expected-eos-token-ids "$EFFECTIVE_EOS_IDS"
                --diagnostic-count "$DIAG_COUNT"
                --development-count "$DEV_COUNT"
                --confirmation-count "$CONF_COUNT"
                --samples-per-item "$SAMPLES_PER_ITEM"
                --seed "$SEED"
                --min-difficulty "$DEEPMATH_MIN_DIFFICULTY"
                --max-difficulty "$DEEPMATH_MAX_DIFFICULTY"
                --backend "$EFFECTIVE_BACKEND"
                --backend-version "$EFFECTIVE_BACKEND_VERSION"
                --dtype "$EFFECTIVE_DTYPE"
                --max-new-tokens "$EFFECTIVE_MAX_NEW"
                --max-model-len "$EFFECTIVE_MAX_LEN"
                --git-commit "$git_commit"
            )
        elif [[ "$DATASET_TASK" == "polaris" ]]; then
            prep_args=(
                prepare-polaris
                --input-jsonl "$train_jsonl"
                --output-dir "$splits_dir"
                --tokenizer "$BASE_MODEL_DIR"
                --model-repo "$EFFECTIVE_MODEL_REPO"
                --model-revision "$EFFECTIVE_MODEL_REVISION"
                --expected-eos-token-ids "$EFFECTIVE_EOS_IDS"
                --diagnostic-count "$DIAG_COUNT"
                --development-count "$DEV_COUNT"
                --confirmation-count "$CONF_COUNT"
                --samples-per-item "$SAMPLES_PER_ITEM"
                --seed "$SEED"
                --min-pass-rate "$POLARIS_MIN_PASS_RATE"
                --max-pass-rate "$POLARIS_MAX_PASS_RATE"
                --backend "$EFFECTIVE_BACKEND"
                --backend-version "$EFFECTIVE_BACKEND_VERSION"
                --dtype "$EFFECTIVE_DTYPE"
                --max-new-tokens "$EFFECTIVE_MAX_NEW"
                --max-model-len "$EFFECTIVE_MAX_LEN"
                --git-commit "$git_commit"
            )
        elif [[ "$DATASET_TASK" == "bigcodebench" ]]; then
            prep_args=(
                prepare-bigcodebench
                --input-jsonl "$train_jsonl"
                --output-dir "$splits_dir"
                --tokenizer "$BASE_MODEL_DIR"
                --model-repo "$EFFECTIVE_MODEL_REPO"
                --model-revision "$EFFECTIVE_MODEL_REVISION"
                --expected-eos-token-ids "$EFFECTIVE_EOS_IDS"
                --diagnostic-count "$DIAG_COUNT"
                --development-count "$DEV_COUNT"
                --confirmation-count "$CONF_COUNT"
                --samples-per-item "$SAMPLES_PER_ITEM"
                --seed "$SEED"
                --libs-mode "$BIGCODEBENCH_LIBS_MODE"
                --context-target-tokens "$CODING_CONTEXT_TOKENS"
                --temperature "$CODING_TEMPERATURE"
                --backend "$EFFECTIVE_BACKEND"
                --backend-version "$EFFECTIVE_BACKEND_VERSION"
                --dtype "$EFFECTIVE_DTYPE"
                --max-new-tokens "$EFFECTIVE_MAX_NEW"
                --max-model-len "$EFFECTIVE_MAX_LEN"
                --git-commit "$git_commit"
            )
            if [[ "$CODING_THINKING" == "0" ]]; then
                prep_args+=(--no-thinking)
            fi
        else
            prep_args=(
                prepare-gsm8k
                --mode train-splits
                --input-jsonl "$train_jsonl"
                --output-dir "$splits_dir"
                --tokenizer "$BASE_MODEL_DIR"
                --model-repo "$EFFECTIVE_MODEL_REPO"
                --model-revision "$EFFECTIVE_MODEL_REVISION"
                --expected-eos-token-ids "$EFFECTIVE_EOS_IDS"
                --diagnostic-count "$DIAG_COUNT"
                --development-count "$DEV_COUNT"
                --confirmation-count "$CONF_COUNT"
                --samples-per-item "$SAMPLES_PER_ITEM"
                --seed "$SEED"
                --backend "$EFFECTIVE_BACKEND"
                --backend-version "$EFFECTIVE_BACKEND_VERSION"
                --dtype "$EFFECTIVE_DTYPE"
                --max-new-tokens "$EFFECTIVE_MAX_NEW"
                --max-model-len "$EFFECTIVE_MAX_LEN"
                --git-commit "$git_commit"
            )
        fi
        if [[ -n "$EXCLUDE_RUN_MANIFESTS" ]]; then
            local _old_ifs=$IFS
            local -a _excl_paths=()
            local _excl_item
            IFS=',' read -r -a _excl_paths <<< "$EXCLUDE_RUN_MANIFESTS"
            IFS=$_old_ifs
            for _excl_item in "${_excl_paths[@]}"; do
                _excl_item=${_excl_item#"${_excl_item%%[![:space:]]*}"}
                _excl_item=${_excl_item%"${_excl_item##*[![:space:]]}"}
                if [[ -n "$_excl_item" ]]; then
                    prep_args+=(--exclude-run-manifest "$_excl_item")
                fi
            done
        fi
        local clean_args=(
            prepare-clean-corpus
            --builtin-mit-corpus
            --output-dir "$clean_dir"
            --tokenizer "$BASE_MODEL_DIR"
            --model-repo "$EFFECTIVE_MODEL_REPO"
            --model-revision "$EFFECTIVE_MODEL_REVISION"
            --expected-eos-token-ids "$EFFECTIVE_EOS_IDS"
            --quarantined-run-manifest "$splits_dir/diagnostic/run.json"
            --quarantined-run-manifest "$splits_dir/development/run.json"
            --quarantined-run-manifest "$splits_dir/confirmation/run.json"
            --backend "$EFFECTIVE_BACKEND"
            --backend-version "$EFFECTIVE_BACKEND_VERSION"
            --dtype "$EFFECTIVE_DTYPE"
            --max-new-tokens "$EFFECTIVE_MAX_NEW"
            --max-model-len "$EFFECTIVE_CLEAN_MAX_LEN"
            --clean-profile "$CLEAN_PROFILE"
            --git-commit "$git_commit"
        )
        if [[ "$EFFECTIVE_ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" ]]; then
            prep_args+=(--allow-unpinned-chat-template)
            clean_args+=(--allow-unpinned-chat-template)
        fi
        if [[ "$DATASET_TASK" == "deepmath" ]]; then
            printf '[Native] prepare-deepmath (model=%s, difficulty=%s..%s, diag=%s, dev=%s, conf=%s, backend=%s@%s)\n' \
                "$EFFECTIVE_MODEL_REPO" "$DEEPMATH_MIN_DIFFICULTY" "$DEEPMATH_MAX_DIFFICULTY" \
                "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
        elif [[ "$DATASET_TASK" == "polaris" ]]; then
            printf '[Native] prepare-polaris (model=%s, pass_rate=%s/8..%s/8, diag=%s, dev=%s, conf=%s, backend=%s@%s)\n' \
                "$EFFECTIVE_MODEL_REPO" "$POLARIS_MIN_PASS_RATE" "$POLARIS_MAX_PASS_RATE" \
                "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
        elif [[ "$DATASET_TASK" == "bigcodebench" ]]; then
            printf '[Native] prepare-bigcodebench (model=%s, libs_mode=%s, thinking=%s, ctx=%s, temp=%s, max_new=%s, max_len=%s, diag=%s, dev=%s, conf=%s, backend=%s@%s)\n' \
                "$EFFECTIVE_MODEL_REPO" "$BIGCODEBENCH_LIBS_MODE" "$CODING_THINKING" \
                "$CODING_CONTEXT_TOKENS" "$CODING_TEMPERATURE" "$EFFECTIVE_MAX_NEW" "$EFFECTIVE_MAX_LEN" \
                "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
        else
            printf '[Native] prepare-gsm8k (model=%s, mode=train-splits, diag=%s, dev=%s, conf=%s, backend=%s@%s)\n' \
                "$EFFECTIVE_MODEL_REPO" "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
        fi
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${prep_args[@]}" >/dev/null
        printf '[Native] prepare-clean-corpus (profile=%s) -> %s\n' "$CLEAN_PROFILE" "$clean_dir"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${clean_args[@]}" >/dev/null
    fi

    local splits_rec="$splits_dir/splits_receipt.json"
    local clean_rec="$clean_dir/clean_corpus_receipt.json"
    local budget_json="$RUN_DIR/wp07_budget_contract.json"
    local exp_id="wp07-gsm8k-discovery"
    if [[ "$DATASET_TASK" == "deepmath" ]]; then
        exp_id="wp07-deepmath-discovery"
    elif [[ "$DATASET_TASK" == "polaris" ]]; then
        exp_id="wp07-polaris-discovery"
    elif [[ "$DATASET_TASK" == "bigcodebench" ]]; then
        exp_id="wp07-bigcodebench-discovery"
    fi
    local bud_args=(
        write-discovery-budget
        --train-splits-receipt "$splits_rec"
        --clean-corpus-receipt "$clean_rec"
        --export-receipt "$export_rec"
        --output-json "$budget_json"
        --experiment-id "$exp_id"
        --runtime-label "native:${MODE}:${EFFECTIVE_BACKEND}:${EFFECTIVE_BACKEND_VERSION}"
        --alphas "$ALPHAS"
        --top-k-matrices "$TOP_K_MATRICES"
        --top-k-columns "$TOP_K_COLUMNS"
        --target-family "$TARGET_FAMILY"
        --matrix-score "$MATRIX_SCORE"
        --column-score "$COLUMN_SCORE"
        --contrastive-mode "$CONTRASTIVE_MODE"
        --onset-window "$ONSET_WINDOW"
        --controls-scope "$CONTROLS_SCOPE"
        --clean-profile "$CLEAN_PROFILE"
        --max-dev-correctness-regression-rate "$MAX_DEV_REGRESSION_RATE"
        --max-dev-usability-regressions "$MAX_DEV_USABILITY_REGRESSIONS"
        --max-confirmation-usability-regressions "$MAX_CONF_USABILITY_REGRESSIONS"
        --max-clean-correctness-regressions "$MAX_CLEAN_CORRECTNESS_REGRESSIONS"
        --max-clean-usability-regressions "$MAX_CLEAN_USABILITY_REGRESSIONS"
        --control-seed "$CONTROL_SEED"
        --cleanup-policy "$CLEANUP_POLICY"
        --gpu-target "$MODE"
        --retention-dir "$RUN_DIR"
    )
    if [[ -n "$MAX_CLEAN_NET_USABILITY_DROP" ]]; then
        bud_args+=(--max-clean-net-usability-drop "$MAX_CLEAN_NET_USABILITY_DROP")
    fi
    if [[ -n "$MIN_CLEAN_NET_ACCURACY_GAIN" ]]; then
        bud_args+=(--min-clean-net-accuracy-gain "$MIN_CLEAN_NET_ACCURACY_GAIN")
    fi
    if [[ "$EXCLUDE_CAP_HIT_CLEAN" == "1" ]]; then
        bud_args+=(--exclude-cap-hit-clean)
    fi
    if [[ "$INCLUDE_CONTROLS" != "1" || "$CONTROLS_SCOPE" == "skip" ]]; then
        bud_args+=(--no-norm-matched-controls)
    fi
    run_cli "${bud_args[@]}" >/dev/null
    stage_mirror

    local diag_sha diag_prompts_sha dev_sha dev_prompts_sha conf_sha conf_prompts_sha clean_sha clean_prompts_sha
    diag_sha=$(read_json_field "$splits_rec" "artifacts.diagnostic.run_sha256")
    diag_prompts_sha=$(read_json_field "$splits_rec" "artifacts.diagnostic.prompts_sha256")
    dev_sha=$(read_json_field "$splits_rec" "artifacts.development.run_sha256")
    dev_prompts_sha=$(read_json_field "$splits_rec" "artifacts.development.prompts_sha256")
    conf_sha=$(read_json_field "$splits_rec" "artifacts.confirmation.run_sha256")
    conf_prompts_sha=$(read_json_field "$splits_rec" "artifacts.confirmation.prompts_sha256")
    clean_sha=$(read_json_field "$clean_rec" "artifact.run_sha256")
    clean_prompts_sha=$(read_json_field "$clean_rec" "artifact.prompts_sha256")

    generate_and_grade "$splits_dir/diagnostic/run.json" "$diag_sha" "$splits_dir/diagnostic/prompts.json" "$diag_prompts_sha" "$BASE_MODEL_DIR" "base" "$diag_dir" "1"

    local trial_rec="$trial_dir/trial_candidates_receipt.json"
    local loc_args=(
        localize-candidates
        --diagnostic-run-manifest "$splits_dir/diagnostic/run.json"
        --expected-diagnostic-run-sha256 "$diag_sha"
        --diagnostic-generations "$diag_dir/base.graded.jsonl"
        --diagnostic-candidate-id base
        --expected-prompt-contexts "$splits_dir/diagnostic/prompts.json"
        --expected-prompt-contexts-sha256 "$diag_prompts_sha"
        --model "$BASE_MODEL_DIR"
        --output-dir "$trial_dir"
        --alphas "$ALPHAS"
        --top-k-matrices "$TOP_K_MATRICES"
        --top-k-columns "$TOP_K_COLUMNS"
        --target-family "$TARGET_FAMILY"
        --matrix-score "$MATRIX_SCORE"
        --column-score "$COLUMN_SCORE"
        --contrastive-mode "$CONTRASTIVE_MODE"
        --onset-window "$ONSET_WINDOW"
        --control-seed "$CONTROL_SEED"
        --envelope profile
        --device "$EFFECTIVE_DEVICE"
        --dev-generations-dir "$dev_dir"
    )
    if [[ -n "$PROBE_DEVICE_MAP" ]]; then
        loc_args+=(--device-map "$PROBE_DEVICE_MAP")
    fi
    if (( PROBE_CHUNK_SIZE > 0 )); then
        loc_args+=(--probe-chunk-size "$PROBE_CHUNK_SIZE")
    fi
    if [[ "$EXCLUDE_CAP_HIT_CLEAN" == "1" ]]; then
        loc_args+=(--exclude-cap-hit-clean)
    fi
    if [[ "$INCLUDE_CONTROLS" != "1" || "$CONTROLS_SCOPE" == "skip" ]]; then
        loc_args+=(--no-norm-matched-controls)
    fi
    if [[ ! -s "$trial_rec" ]]; then
        if [[ -d "$trial_dir/trials" && ! -L "$trial_dir/trials" ]]; then
            printf '[Native] Removing incomplete trial staging directory before retry: %s\n' "$trial_dir/trials"
            rm -rf "$trial_dir/trials"
        fi
        printf '[Native] localize-candidates device=%s target_family=%s top_k_matrices=%s matrix_score=%s column_score=%s contrastive=%s(w=%s) probe_chunk=%s alphas=%s -> %s\n' \
            "$EFFECTIVE_DEVICE" "$TARGET_FAMILY" "$TOP_K_MATRICES" "$MATRIX_SCORE" "$COLUMN_SCORE" "$CONTRASTIVE_MODE" "$ONSET_WINDOW" "$PROBE_CHUNK_SIZE" "$ALPHAS" "$trial_dir"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" >/dev/null
        stage_mirror
    fi

    local loc_outcome
    loc_outcome=$(read_json_field "$trial_rec" "outcome")
    if [[ "$loc_outcome" != "materialized" ]]; then
        printf '[Native] Localization abstained (%s); writing summary.\n' "$loc_outcome"
        run_cli summarize-discovery \
            --budget-contract "$budget_json" \
            --trial-receipt "$trial_rec" \
            --output-json "$RUN_DIR/wp07_discovery_summary.json" \
            --output-md "$RUN_DIR/wp07_discovery_summary.md" >/dev/null
        stage_mirror
        return 0
    fi

    generate_and_grade "$splits_dir/development/run.json" "$dev_sha" "$splits_dir/development/prompts.json" "$dev_prompts_sha" "$BASE_MODEL_DIR" "base" "$dev_dir" "1"
    if [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/base.perplexity.json" "$clean_sha"; then
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli measure-perplexity \
            --run-manifest "$clean_dir/run.json" \
            --expected-run-sha256 "$clean_sha" \
            --expected-prompt-contexts "$clean_dir/prompts.json" \
            --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
            --model "$BASE_MODEL_DIR" \
            --envelope profile \
            --device "$EFFECTIVE_DEVICE" \
            --output-json "$ppl_dir/base.perplexity.json" >/dev/null
    fi

    local rematerialized_shards=0
    local line cand_id arm ckpt_dir
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        cand_id=${line%%|*}
        arm=${line#*|}
        if [[ ("$CONTROLS_SCOPE" == "selected_only" || "$CONTROLS_SCOPE" == "skip") && "$arm" != "targeted" ]]; then
            continue
        fi
        ckpt_dir="$trial_dir/trials/$cand_id"
        local need_shards=0
        if [[ ! -s "$dev_dir/${cand_id}.jsonl" ]] || ! telemetry_is_completed "$dev_dir/${cand_id}.telemetry.json" "$dev_sha" "$cand_id" "$dev_dir/${cand_id}.jsonl"; then
            need_shards=1
        fi
        if [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/${cand_id}.perplexity.json" "$clean_sha"; then
            need_shards=1
        fi
        if [[ "$need_shards" == "1" ]] && ! trial_dir_has_shards "$ckpt_dir"; then
            if [[ "$rematerialized_shards" == "0" ]]; then
                printf '[Native] Restoring missing local trial .safetensors shards after Drive hydrate -> %s\n' "$trial_dir"
                HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" --rematerialize-missing-shards >/dev/null
                rematerialized_shards=1
            fi
        fi
        generate_and_grade "$splits_dir/development/run.json" "$dev_sha" "$splits_dir/development/prompts.json" "$dev_prompts_sha" "$ckpt_dir" "$cand_id" "$dev_dir" "1"
        if [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/${cand_id}.perplexity.json" "$clean_sha"; then
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli measure-perplexity \
                --run-manifest "$clean_dir/run.json" \
                --expected-run-sha256 "$clean_sha" \
                --expected-prompt-contexts "$clean_dir/prompts.json" \
                --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
                --model "$ckpt_dir" \
                --envelope profile \
                --device "$EFFECTIVE_DEVICE" \
                --output-json "$ppl_dir/${cand_id}.perplexity.json" >/dev/null
        fi
        if [[ "$CLEANUP_POLICY" == "prune_controls_immediately" && "$arm" != "targeted" ]]; then
            local prune_args=(
                prune-trial-checkpoint
                --trial-dir "$ckpt_dir"
                --require-evidence "$dev_dir/${cand_id}.jsonl"
                --require-evidence "$dev_dir/${cand_id}.telemetry.json"
                --require-evidence "$dev_dir/${cand_id}.graded.jsonl"
                --require-evidence "$dev_dir/${cand_id}.graded.summary.json"
            )
            if [[ "$MEASURE_PPL" == "1" ]]; then
                prune_args+=(--require-evidence "$ppl_dir/${cand_id}.perplexity.json")
            fi
            run_cli "${prune_args[@]}" >/dev/null
        fi
        stage_mirror
    done < <("$PYTHON_BIN" - "$trial_rec" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
for cand in data.get("candidates", []):
    print(f"{cand['candidate_id']}|{cand['arm']}")
PY
)

    local dev_cands="$dev_dir/development_candidates.json"
    local sel_json="$RUN_DIR/selection_artifact.json"
    local causal_json="$RUN_DIR/causal_controls_report.json"
    local causal_md="$RUN_DIR/causal_controls_report.md"
    local conf_json="$RUN_DIR/confirmation_report.json"

    local asm_args=(assemble-dev-candidates --trial-receipt "$trial_rec" --dev-generations-dir "$dev_dir" --output-json "$dev_cands")
    local sel_args=(
        select-development
        --run-manifest "$splits_dir/development/run.json"
        --expected-run-sha256 "$dev_sha"
        --baseline-candidate-id base
        --baseline-generations "$dev_dir/base.graded.jsonl"
        --candidates-json "$dev_cands"
        --expected-prompt-contexts "$splits_dir/development/prompts.json"
        --expected-prompt-contexts-sha256 "$dev_prompts_sha"
        --max-correctness-regression-rate "$MAX_DEV_REGRESSION_RATE"
        --max-usability-regressions "$MAX_DEV_USABILITY_REGRESSIONS"
        --envelope profile
        --output-json "$sel_json"
    )
    if [[ -z "$WHITESPACE_TOKEN_IDS" && "$ALLOW_UNAVAILABLE_TAIL_HEALTH" == "1" ]]; then
        sel_args+=(--allow-unavailable-tail-health)
    fi
    local cmp_args=(
        compare-causal-controls
        --dev-run-manifest "$splits_dir/development/run.json"
        --expected-dev-run-sha256 "$dev_sha"
        --baseline-generations "$dev_dir/base.graded.jsonl"
        --baseline-candidate-id base
        --trial-receipt "$trial_rec"
        --dev-generations-dir "$dev_dir"
        --expected-prompt-contexts "$splits_dir/development/prompts.json"
        --expected-prompt-contexts-sha256 "$dev_prompts_sha"
        --selection-artifact "$sel_json"
        --output-json "$causal_json"
        --output-md "$causal_md"
        --envelope profile
    )
    if [[ "$MEASURE_PPL" == "1" ]]; then
        local base_ppl
        base_ppl=$(read_json_field "$ppl_dir/base.perplexity.json" "clean_perplexity")
        asm_args+=(--perplexity-dir "$ppl_dir" --require-clean-perplexity --expected-clean-run-sha256 "$clean_sha")
        sel_args+=(--baseline-clean-perplexity "$base_ppl" --require-clean-perplexity)
        cmp_args+=(--perplexity-dir "$ppl_dir" --baseline-perplexity "$ppl_dir/base.perplexity.json" --expected-clean-run-sha256 "$clean_sha")
    fi

    run_cli "${asm_args[@]}" >/dev/null
    run_cli "${sel_args[@]}" >/dev/null

    local sel_outcome winner_id
    sel_outcome=$(read_json_field "$sel_json" "outcome")
    winner_id=$(read_json_field "$sel_json" "selected_candidate_id")

    if [[ "$CONTROLS_SCOPE" == "selected_only" && "$INCLUDE_CONTROLS" == "1" && "$sel_outcome" == "selected" && -n "$winner_id" ]]; then
        printf '[Native] CONTROLS_SCOPE=selected_only -> evaluating norm-matched controls for winner=%s\n' "$winner_id"
        # Pre-clear stale pruned_receipt.json on unevaluated winner/controls when resuming after a prior no_patch prune so one rematerialization restores all needed shards.
        local winner_pre_ckpt="$trial_dir/trials/$winner_id"
        if ! trial_dir_has_shards "$winner_pre_ckpt"; then
            if [[ ! -s "$conf_dir/${winner_id}.jsonl" ]] || ! telemetry_is_completed "$conf_dir/${winner_id}.telemetry.json" "$conf_sha" "$winner_id" "$conf_dir/${winner_id}.jsonl" || [[ ! -s "$conf_clean_dir/${winner_id}.jsonl" ]] || ! telemetry_is_completed "$conf_clean_dir/${winner_id}.telemetry.json" "$clean_sha" "$winner_id" "$conf_clean_dir/${winner_id}.jsonl"; then
                rm -f "$winner_pre_ckpt/pruned_receipt.json"
            fi
        fi
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            cand_id=${line%%|*}
            ckpt_dir="$trial_dir/trials/$cand_id"
            if ! trial_dir_has_shards "$ckpt_dir"; then
                if [[ ! -s "$dev_dir/${cand_id}.jsonl" ]] || ! telemetry_is_completed "$dev_dir/${cand_id}.telemetry.json" "$dev_sha" "$cand_id" "$dev_dir/${cand_id}.jsonl" || { [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/${cand_id}.perplexity.json" "$clean_sha"; }; then
                    rm -f "$ckpt_dir/pruned_receipt.json"
                fi
            fi
        done < <("$PYTHON_BIN" - "$trial_rec" "$winner_id" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
winner_id = sys.argv[2]
cands = data.get("candidates", [])
winner_slug = winner_id.rsplit("_a", 1)[1] if "_a" in winner_id else None
winner_alpha = None
for cand in cands:
    if cand.get("candidate_id") == winner_id:
        winner_alpha = cand.get("alpha")
        break
for cand in cands:
    if cand.get("arm") == "targeted":
        continue
    cid = str(cand.get("candidate_id", ""))
    cand_slug = cid.rsplit("_a", 1)[1] if "_a" in cid else None
    if winner_slug is not None and cand_slug is not None:
        if cand_slug == winner_slug:
            print(f"{cid}|{cand['arm']}")
    elif winner_alpha is not None and cand.get("alpha") == winner_alpha:
        print(f"{cid}|{cand['arm']}")
PY
)
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            cand_id=${line%%|*}
            arm=${line#*|}
            ckpt_dir="$trial_dir/trials/$cand_id"
            local need_ctrl_shards=0
            if [[ ! -s "$dev_dir/${cand_id}.jsonl" ]] || ! telemetry_is_completed "$dev_dir/${cand_id}.telemetry.json" "$dev_sha" "$cand_id" "$dev_dir/${cand_id}.jsonl"; then
                need_ctrl_shards=1
            fi
            if [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/${cand_id}.perplexity.json" "$clean_sha"; then
                need_ctrl_shards=1
            fi
            if [[ "$need_ctrl_shards" == "1" ]] && ! trial_dir_has_shards "$ckpt_dir"; then
                rm -f "$ckpt_dir/pruned_receipt.json"
                printf '[Native] Restoring missing local trial .safetensors shards -> %s\n' "$ckpt_dir"
                HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" --rematerialize-missing-shards >/dev/null
                rematerialized_shards=1
            fi
            generate_and_grade "$splits_dir/development/run.json" "$dev_sha" "$splits_dir/development/prompts.json" "$dev_prompts_sha" "$ckpt_dir" "$cand_id" "$dev_dir" "1"
            if [[ "$MEASURE_PPL" == "1" ]] && ! perplexity_cache_matches "$ppl_dir/${cand_id}.perplexity.json" "$clean_sha"; then
                HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli measure-perplexity \
                    --run-manifest "$clean_dir/run.json" \
                    --expected-run-sha256 "$clean_sha" \
                    --expected-prompt-contexts "$clean_dir/prompts.json" \
                    --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
                    --model "$ckpt_dir" \
                    --envelope profile \
                    --device "$EFFECTIVE_DEVICE" \
                    --output-json "$ppl_dir/${cand_id}.perplexity.json" >/dev/null
            fi
            if [[ "$CLEANUP_POLICY" == "prune_controls_immediately" ]]; then
                local ctrl_prune_args=(
                    prune-trial-checkpoint
                    --trial-dir "$ckpt_dir"
                    --require-evidence "$dev_dir/${cand_id}.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.telemetry.json"
                    --require-evidence "$dev_dir/${cand_id}.graded.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.graded.summary.json"
                )
                if [[ "$MEASURE_PPL" == "1" ]]; then
                    ctrl_prune_args+=(--require-evidence "$ppl_dir/${cand_id}.perplexity.json")
                fi
                run_cli "${ctrl_prune_args[@]}" >/dev/null
            fi
            stage_mirror
        done < <("$PYTHON_BIN" - "$trial_rec" "$winner_id" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
winner_id = sys.argv[2]
cands = data.get("candidates", [])
winner_slug = winner_id.rsplit("_a", 1)[1] if "_a" in winner_id else None
winner_alpha = None
for cand in cands:
    if cand.get("candidate_id") == winner_id:
        winner_alpha = cand.get("alpha")
        break
for cand in cands:
    if cand.get("arm") == "targeted":
        continue
    cid = str(cand.get("candidate_id", ""))
    cand_slug = cid.rsplit("_a", 1)[1] if "_a" in cid else None
    if winner_slug is not None and cand_slug is not None:
        if cand_slug == winner_slug:
            print(f"{cid}|{cand['arm']}")
    elif winner_alpha is not None and cand.get("alpha") == winner_alpha:
        print(f"{cid}|{cand['arm']}")
PY
)
    elif [[ "$CONTROLS_SCOPE" == "selected_only" ]]; then
        printf '[Native] CONTROLS_SCOPE=selected_only -> dev selection outcome=%s; skipping control arms.\n' "$sel_outcome"
    elif [[ "$CONTROLS_SCOPE" == "skip" ]]; then
        printf '[Native] CONTROLS_SCOPE=skip -> skipping norm-matched control arms.\n'
    fi

    run_cli "${cmp_args[@]}" >/dev/null

    if [[ -f "$conf_json" ]] && ! confirmation_report_matches "$conf_json" "$sel_json" "$dev_sha" "$conf_sha" "$clean_sha"; then
        rm -f "$conf_json"
    fi

    if [[ "$CLEANUP_POLICY" != "keep_all" ]]; then
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            cand_id=${line%%|*}
            arm=${line#*|}
            ckpt_dir="$trial_dir/trials/$cand_id"
            local prune_args=(
                prune-trial-checkpoint
                --trial-dir "$ckpt_dir"
            )
            if [[ -s "$dev_dir/${cand_id}.graded.jsonl" ]]; then
                prune_args+=(
                    --require-evidence "$dev_dir/${cand_id}.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.telemetry.json"
                    --require-evidence "$dev_dir/${cand_id}.graded.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.graded.summary.json"
                )
                if [[ "$MEASURE_PPL" == "1" ]]; then
                    prune_args+=(--require-evidence "$ppl_dir/${cand_id}.perplexity.json")
                fi
            elif [[ ("$CONTROLS_SCOPE" == "selected_only" || "$CONTROLS_SCOPE" == "skip") && "$arm" != "targeted" ]]; then
                prune_args+=(
                    --require-evidence "$sel_json"
                    --require-evidence "$causal_json"
                )
            else
                prune_args+=(
                    --require-evidence "$dev_dir/${cand_id}.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.telemetry.json"
                    --require-evidence "$dev_dir/${cand_id}.graded.jsonl"
                    --require-evidence "$dev_dir/${cand_id}.graded.summary.json"
                )
            fi
            if [[ -n "$winner_id" ]]; then
                prune_args+=(--protect-candidate-id "$winner_id")
            fi
            run_cli "${prune_args[@]}" >/dev/null
        done < <("$PYTHON_BIN" - "$trial_rec" <<'PY'
import json
import sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
for cand in data.get("candidates", []):
    print(f"{cand['candidate_id']}|{cand['arm']}")
PY
)
    fi

    if [[ "$sel_outcome" == "selected" && -n "$winner_id" ]]; then
        local winner_ckpt="$trial_dir/trials/$winner_id"
        local sel_sha
        sel_sha=$(read_json_field "$sel_json" "artifact_sha256")
        local need_winner_shards=0
        if [[ ! -s "$conf_dir/${winner_id}.jsonl" ]] || ! telemetry_is_completed "$conf_dir/${winner_id}.telemetry.json" "$conf_sha" "$winner_id" "$conf_dir/${winner_id}.jsonl"; then
            need_winner_shards=1
        fi
        if [[ ! -s "$conf_clean_dir/${winner_id}.jsonl" ]] || ! telemetry_is_completed "$conf_clean_dir/${winner_id}.telemetry.json" "$clean_sha" "$winner_id" "$conf_clean_dir/${winner_id}.jsonl"; then
            need_winner_shards=1
        fi
        if [[ "$need_winner_shards" == "1" ]] && ! trial_dir_has_shards "$winner_ckpt"; then
            rm -f "$winner_ckpt/pruned_receipt.json"
            printf '[Native] Restoring missing winner trial .safetensors shards for confirmation -> %s\n' "$winner_ckpt"
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" --rematerialize-missing-shards >/dev/null
        fi
        local conf_allow_quant=0
        if [[ "$QUANTIZE_SCOPE" == "all_discovery" ]]; then
            conf_allow_quant=1
        fi
        generate_and_grade "$splits_dir/confirmation/run.json" "$conf_sha" "$splits_dir/confirmation/prompts.json" "$conf_prompts_sha" "$BASE_MODEL_DIR" "base" "$conf_dir" "0" "$conf_allow_quant" "1"
        generate_and_grade "$splits_dir/confirmation/run.json" "$conf_sha" "$splits_dir/confirmation/prompts.json" "$conf_prompts_sha" "$winner_ckpt" "$winner_id" "$conf_dir" "0" "$conf_allow_quant" "1"
        generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$BASE_MODEL_DIR" "base" "$conf_clean_dir" "0" "$conf_allow_quant" "1"
        generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$winner_ckpt" "$winner_id" "$conf_clean_dir" "0" "$conf_allow_quant" "1"

        local conf_args=(
            confirm-repair
            --selection-artifact "$sel_json"
            --expected-selection-sha256 "$sel_sha"
            --development-run-manifest "$splits_dir/development/run.json"
            --expected-development-run-sha256 "$dev_sha"
            --confirmation-run-manifest "$splits_dir/confirmation/run.json"
            --expected-confirmation-run-sha256 "$conf_sha"
            --confirmation-baseline-generations "$conf_dir/base.graded.jsonl"
            --confirmation-candidate-generations "$conf_dir/${winner_id}.graded.jsonl"
            --confirmation-prompt-contexts "$splits_dir/confirmation/prompts.json"
            --confirmation-prompt-contexts-sha256 "$conf_prompts_sha"
            --clean-run-manifest "$clean_dir/run.json"
            --expected-clean-run-sha256 "$clean_sha"
            --clean-baseline-generations "$conf_clean_dir/base.graded.jsonl"
            --clean-candidate-generations "$conf_clean_dir/${winner_id}.graded.jsonl"
            --clean-prompt-contexts "$clean_dir/prompts.json"
            --clean-prompt-contexts-sha256 "$clean_prompts_sha"
            --min-problems "$CONF_COUNT"
            --max-confirmation-usability-regressions "$MAX_CONF_USABILITY_REGRESSIONS"
            --max-clean-correctness-regressions "$MAX_CLEAN_CORRECTNESS_REGRESSIONS"
            --max-clean-usability-regressions "$MAX_CLEAN_USABILITY_REGRESSIONS"
            --envelope profile
            --output-json "$conf_json"
        )
        if [[ -n "$MAX_CLEAN_NET_USABILITY_DROP" ]]; then
            conf_args+=(--max-clean-net-usability-drop "$MAX_CLEAN_NET_USABILITY_DROP")
        fi
        if [[ -n "$MIN_CLEAN_NET_ACCURACY_GAIN" ]]; then
            conf_args+=(--min-clean-net-accuracy-gain "$MIN_CLEAN_NET_ACCURACY_GAIN")
        fi
        if [[ -z "$WHITESPACE_TOKEN_IDS" && "$ALLOW_UNAVAILABLE_TAIL_HEALTH" == "1" ]]; then
            conf_args+=(--allow-unavailable-tail-health)
        fi
        if [[ "$MEASURE_PPL" == "1" ]]; then
            local conf_base_ppl conf_winner_ppl
            conf_base_ppl=$(read_json_field "$ppl_dir/base.perplexity.json" "clean_perplexity")
            conf_winner_ppl=$(read_json_field "$ppl_dir/${winner_id}.perplexity.json" "clean_perplexity")
            conf_args+=(
                --baseline-clean-perplexity "$conf_base_ppl"
                --candidate-clean-perplexity "$conf_winner_ppl"
                --require-clean-perplexity
            )
        fi
        run_cli "${conf_args[@]}" >/dev/null

        local conf_outcome conf_report_sha
        conf_outcome=$(read_json_field "$conf_json" "outcome")
        conf_report_sha=$(read_json_field "$conf_json" "report_sha256")
        if [[ "$conf_outcome" == "confirmed" && ("$EXPORT_VALIDATED_PATCH" == "1" || "$EXPORT_VALIDATED_CHECKPOINT" == "1") ]]; then
            local val_patch_dir="$RUN_DIR/validated_patch"
            local val_ckpt_dir="$RUN_DIR/validated_checkpoint"
            local -a exp_args=(
                export-validated
                --base-model-dir "$BASE_MODEL_DIR"
                --base-model-repo "$EFFECTIVE_MODEL_REPO"
                --base-model-revision "$EFFECTIVE_MODEL_REVISION"
                --trial-dir "$winner_ckpt"
                --selection-artifact "$sel_json"
                --confirmation-report "$conf_json"
                --expected-confirmation-report-sha256 "$conf_report_sha"
            )
            local need_export=0
            if [[ "$EXPORT_VALIDATED_PATCH" == "1" && ! -f "$val_patch_dir/validated_patch_manifest.json" ]]; then
                exp_args+=(--patch-output-dir "$val_patch_dir")
                need_export=1
            fi
            if [[ "$EXPORT_VALIDATED_CHECKPOINT" == "1" && ! -f "$val_ckpt_dir/validated_export_manifest.json" ]]; then
                exp_args+=(--output-dir "$val_ckpt_dir")
                need_export=1
            fi
            if [[ "$need_export" == "1" ]]; then
                if ! trial_dir_has_shards "$winner_ckpt"; then
                    rm -f "$winner_ckpt/pruned_receipt.json"
                    printf '[Native] Restoring winner trial .safetensors shards for WP08/WP09 validated export -> %s\n' "$winner_ckpt"
                    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" --rematerialize-missing-shards >/dev/null
                fi
                printf '[Native] WP07 CONFIRMED -> exporting validated repair (patch=%s, checkpoint=%s)\n' "$EXPORT_VALIDATED_PATCH" "$EXPORT_VALIDATED_CHECKPOINT"
                run_cli "${exp_args[@]}" >/dev/null
                if [[ -f "$val_patch_dir/validated_patch_manifest.json" ]]; then
                    printf '[Native] WP09 compact validated patch exported -> %s\n' "$val_patch_dir"
                fi
                if [[ -f "$val_ckpt_dir/validated_export_manifest.json" ]]; then
                    printf '[Native] WP08 full validated checkpoint exported -> %s\n' "$val_ckpt_dir"
                fi
            fi
        fi

        if [[ "$CLEANUP_POLICY" != "keep_all" ]]; then
            local winner_prune_args=(
                prune-trial-checkpoint
                --trial-dir "$winner_ckpt"
                --require-evidence "$dev_dir/${winner_id}.jsonl"
                --require-evidence "$dev_dir/${winner_id}.telemetry.json"
                --require-evidence "$dev_dir/${winner_id}.graded.jsonl"
                --require-evidence "$dev_dir/${winner_id}.graded.summary.json"
                --require-evidence "$conf_json"
            )
            if [[ "$MEASURE_PPL" == "1" ]]; then
                winner_prune_args+=(--require-evidence "$ppl_dir/${winner_id}.perplexity.json")
            fi
            run_cli "${winner_prune_args[@]}" >/dev/null
        fi
        stage_mirror
    fi

    local sum_args=(
        summarize-discovery
        --budget-contract "$budget_json"
        --trial-receipt "$trial_rec"
        --causal-report "$causal_json"
        --selection-artifact "$sel_json"
        --output-json "$RUN_DIR/wp07_discovery_summary.json"
        --output-md "$RUN_DIR/wp07_discovery_summary.md"
    )
    if confirmation_report_matches "$conf_json" "$sel_json" "$dev_sha" "$conf_sha" "$clean_sha"; then
        sum_args+=(--confirmation-report "$conf_json")
    fi
    local -a telem_dirs=()
    local _tdir
    for _tdir in "$diag_dir" "$dev_dir" "$conf_dir" "$conf_clean_dir"; do
        [[ -d "$_tdir" ]] && telem_dirs+=("$_tdir")
    done
    local f
    if (( ${#telem_dirs[@]} > 0 )); then
        while IFS= read -r f; do
            [[ -n "$f" ]] && sum_args+=(--telemetry "$f")
        done < <(find "${telem_dirs[@]}" -maxdepth 1 -type f -name '*.telemetry.json' 2>/dev/null | sort)
    fi
    while IFS= read -r f; do
        [[ -n "$f" ]] && sum_args+=(--pruned-receipt "$f")
    done < <(find "$trial_dir/trials" -maxdepth 2 -type f -name 'pruned_receipt.json' 2>/dev/null | sort)
    run_cli "${sum_args[@]}" >/dev/null

    local primary_cand
    primary_cand=$("$PYTHON_BIN" - "$sel_json" "$trial_rec" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    sel = json.load(fh)
chosen = sel.get("selected_candidate_id")
if isinstance(chosen, str) and chosen:
    print(chosen)
else:
    with open(sys.argv[2], "r", encoding="utf-8") as fh:
        trial = json.load(fh)
    targeted = [c["candidate_id"] for c in trial.get("candidates", []) if c.get("arm") == "targeted"]
    if targeted:
        print(targeted[0])
    elif trial.get("candidates"):
        print(trial["candidates"][0]["candidate_id"])
PY
)
    if [[ -n "$primary_cand" && -s "$dev_dir/${primary_cand}.graded.jsonl" ]]; then
        local rep_args=(
            render-report
            --run-manifest "$splits_dir/development/run.json"
            --expected-run-sha256 "$dev_sha"
            --expected-prompt-contexts "$splits_dir/development/prompts.json"
            --expected-prompt-contexts-sha256 "$dev_prompts_sha"
            --baseline-generations "$dev_dir/base.graded.jsonl"
            --baseline-candidate-id base
            --candidate-generations "$dev_dir/${primary_cand}.graded.jsonl"
            --candidate-id "$primary_cand"
            --causal-report "$causal_json"
            --output-html "$RUN_DIR/discovery_comparison_report.html"
            --output-md "$RUN_DIR/discovery_comparison_report.md"
            --output-json "$RUN_DIR/discovery_comparison_report.receipt.json"
            --envelope profile
            --title "WP05-WP07 Discovery — Base vs. ${primary_cand}"
        )
        if [[ "$MEASURE_PPL" == "1" && -s "$ppl_dir/base.perplexity.json" && -s "$ppl_dir/${primary_cand}.perplexity.json" ]]; then
            rep_args+=(
                --baseline-perplexity "$ppl_dir/base.perplexity.json"
                --candidate-perplexity "$ppl_dir/${primary_cand}.perplexity.json"
            )
        fi
        run_cli "${rep_args[@]}" >/dev/null
        printf '[Native] Discovery HTML dashboard -> %s\n' "$RUN_DIR/discovery_comparison_report.html"
    fi
    stage_mirror
    printf '[Native] Discovery summary written -> %s\n' "$RUN_DIR/wp07_discovery_summary.md"
}

clean_calibration_manifest_matches() {
    local clean_dir=$1
    local clean_rec="$clean_dir/clean_corpus_receipt.json"
    [[ -s "$clean_rec" ]] || return 1
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON_BIN" - \
        "$clean_dir" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION" \
        "$EFFECTIVE_DTYPE" "$EFFECTIVE_MAX_NEW" "$EFFECTIVE_MAX_LEN" "$CLEAN_PROFILE" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

from llm_loop_fix.prepare import V2_CLEAN_MAX_NEW_TOKENS
from llm_loop_fix.records import EvaluationRunIdentity

clean_dir_raw, backend, backend_version, dtype, max_new_raw, max_len_raw, clean_profile = sys.argv[1:8]
try:
    clean_dir = Path(clean_dir_raw)
    crec = json.loads((clean_dir / "clean_corpus_receipt.json").read_text(encoding="utf-8"))
    if crec.get("record_type") != "prepared_clean_corpus":
        raise SystemExit(1)
    if crec.get("clean_profile", "v1_thinking") != clean_profile:
        raise SystemExit(1)
    cart = crec.get("artifact")
    if not isinstance(cart, dict):
        raise SystemExit(1)
    c_run_path = clean_dir / "run.json"
    c_prompts_path = clean_dir / "prompts.json"
    if not c_run_path.is_file() or not c_prompts_path.is_file():
        raise SystemExit(1)
    if hashlib.sha256(c_prompts_path.read_bytes()).hexdigest() != cart.get("prompts_sha256"):
        raise SystemExit(1)
    c_ident = EvaluationRunIdentity.from_json(
        c_run_path.read_text(encoding="utf-8"),
        expected_sha256=cart.get("run_sha256"),
        max_bytes=64 * 1048576,
    )
    cp = c_ident.profile
    expected_clean_max_new = (
        min(int(max_new_raw), V2_CLEAN_MAX_NEW_TOKENS)
        if clean_profile == "v2_greedy_nothink"
        else int(max_new_raw)
    )
    expected_clean_thinking = clean_profile != "v2_greedy_nothink"
    expected_clean_temp = 0.0 if clean_profile == "v2_greedy_nothink" else 0.6
    if (
        cp.backend != backend
        or cp.backend_version != backend_version
        or cp.dtype != dtype
        or cp.max_new_tokens != expected_clean_max_new
        or cp.max_model_len != int(max_len_raw)
        or cp.thinking != expected_clean_thinking
        or cp.temperature != expected_clean_temp
    ):
        raise SystemExit(1)
except SystemExit:
    raise
except Exception:
    raise SystemExit(1)
PY
}

stage_calibrate_clean() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_dir "EDITED_MODEL_DIR" "$EDITED_MODEL_DIR"
    resolve_mode_settings
    stage_hydrate
    stage_doctor

    local cal_dir="$RUN_DIR/clean_calibration"
    local clean_dir="$cal_dir/clean_reference"
    local ppl_dir="$cal_dir/perplexity"
    mkdir -p "$cal_dir" "$clean_dir" "$ppl_dir"

    if clean_calibration_manifest_matches "$clean_dir"; then
        printf '[Native] Reusing verified clean-calibration corpus manifest: %s (profile=%s)\n' "$clean_dir" "$CLEAN_PROFILE"
    else
        local git_commit
        git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
        local clean_args=(
            prepare-clean-corpus
            --builtin-mit-corpus
            --output-dir "$clean_dir"
            --tokenizer "$BASE_MODEL_DIR"
            --backend "$EFFECTIVE_BACKEND"
            --backend-version "$EFFECTIVE_BACKEND_VERSION"
            --dtype "$EFFECTIVE_DTYPE"
            --max-new-tokens "$EFFECTIVE_MAX_NEW"
            --max-model-len "$EFFECTIVE_MAX_LEN"
            --clean-profile "$CLEAN_PROFILE"
            --git-commit "$git_commit"
        )
        if [[ "$ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" ]]; then
            clean_args+=(--allow-unpinned-chat-template)
        fi
        printf '[Native] prepare-clean-corpus (calibration, profile=%s) -> %s\n' "$CLEAN_PROFILE" "$clean_dir"
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${clean_args[@]}" >/dev/null
    fi
    stage_mirror

    local clean_rec="$clean_dir/clean_corpus_receipt.json"
    local clean_sha clean_prompts_sha
    clean_sha=$(read_json_field "$clean_rec" "artifact.run_sha256")
    clean_prompts_sha=$(read_json_field "$clean_rec" "artifact.prompts_sha256")

    generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$BASE_MODEL_DIR" "base" "$cal_dir"
    generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$EDITED_MODEL_DIR" "wp01_replay" "$cal_dir"

    if [[ "$MEASURE_PPL" == "1" ]]; then
        if ! perplexity_cache_matches "$ppl_dir/base.perplexity.json" "$clean_sha"; then
            printf '[Native] measure-perplexity candidate=base -> %s\n' "$ppl_dir/base.perplexity.json"
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli measure-perplexity \
                --run-manifest "$clean_dir/run.json" \
                --expected-run-sha256 "$clean_sha" \
                --expected-prompt-contexts "$clean_dir/prompts.json" \
                --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
                --model "$BASE_MODEL_DIR" \
                --envelope profile \
                --device "$EFFECTIVE_DEVICE" \
                --output-json "$ppl_dir/base.perplexity.json" >/dev/null
        fi
        if ! perplexity_cache_matches "$ppl_dir/wp01_replay.perplexity.json" "$clean_sha"; then
            printf '[Native] measure-perplexity candidate=wp01_replay -> %s\n' "$ppl_dir/wp01_replay.perplexity.json"
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli measure-perplexity \
                --run-manifest "$clean_dir/run.json" \
                --expected-run-sha256 "$clean_sha" \
                --expected-prompt-contexts "$clean_dir/prompts.json" \
                --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
                --model "$EDITED_MODEL_DIR" \
                --envelope profile \
                --device "$EFFECTIVE_DEVICE" \
                --output-json "$ppl_dir/wp01_replay.perplexity.json" >/dev/null
        fi
    fi

    local rep_args=(
        render-report
        --run-manifest "$clean_dir/run.json"
        --expected-run-sha256 "$clean_sha"
        --expected-prompt-contexts "$clean_dir/prompts.json"
        --expected-prompt-contexts-sha256 "$clean_prompts_sha"
        --baseline-generations "$cal_dir/base.graded.jsonl"
        --baseline-candidate-id base
        --candidate-generations "$cal_dir/wp01_replay.graded.jsonl"
        --candidate-id wp01_replay
        --output-html "$cal_dir/clean_calibration_report.html"
        --output-md "$cal_dir/clean_calibration_report.md"
        --output-json "$cal_dir/clean_calibration_report.receipt.json"
        --envelope profile
        --title "Clean Preservation Calibration (${CLEAN_PROFILE}) — Base vs. WP01 Replay (p50c)"
    )
    if [[ "$MEASURE_PPL" == "1" && -s "$ppl_dir/base.perplexity.json" && -s "$ppl_dir/wp01_replay.perplexity.json" ]]; then
        rep_args+=(
            --baseline-perplexity "$ppl_dir/base.perplexity.json"
            --candidate-perplexity "$ppl_dir/wp01_replay.perplexity.json"
        )
    fi
    printf '[Native] render-report -> %s\n' "$cal_dir/clean_calibration_report.html"
    run_cli "${rep_args[@]}" >/dev/null

    "$PYTHON_BIN" - "$cal_dir" "$CLEAN_PROFILE" "$clean_sha" "$ppl_dir/base.perplexity.json" "$ppl_dir/wp01_replay.perplexity.json" <<'PY'
import json
from pathlib import Path
import sys

cal_dir = Path(sys.argv[1])
clean_profile = sys.argv[2]
clean_sha = sys.argv[3]
base_ppl_path = Path(sys.argv[4])
cand_ppl_path = Path(sys.argv[5])

def load_jsonl(path: Path):
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[(rec["key"]["item_id"], rec["key"]["sample_index"])] = rec
    return out

base = load_jsonl(cal_dir / "base.graded.jsonl")
cand = load_jsonl(cal_dir / "wp01_replay.graded.jsonl")
if set(base) != set(cand):
    raise SystemExit("Mismatched sample keys in clean calibration JSONLs")

rescued = []
regressed = []
usable_rescues = []
usable_regressions = []
base_correct = 0
cand_correct = 0
base_usable = 0
cand_usable = 0
for key in sorted(base):
    b, c = base[key], cand[key]
    bc = b["quality"]["correctness"] is True
    cc = c["quality"]["correctness"] is True
    bu = b["quality"]["usability"] == "usable"
    cu = c["quality"]["usability"] == "usable"
    base_correct += int(bc)
    cand_correct += int(cc)
    base_usable += int(bu)
    cand_usable += int(cu)
    detail = {
        "item_id": key[0],
        "sample_index": key[1],
        "base_correct": bc,
        "cand_correct": cc,
        "base_usable": b["quality"]["usability"],
        "cand_usable": c["quality"]["usability"],
        "base_finish": b["finish_reason"],
        "cand_finish": c["finish_reason"],
        "base_tokens": len(b.get("generated_token_ids", [])),
        "cand_tokens": len(c.get("generated_token_ids", [])),
        "base_rep": bool(b["health"]["repetition_detected"]),
        "cand_rep": bool(c["health"]["repetition_detected"]),
    }
    if not bc and cc:
        rescued.append(detail)
    elif bc and not cc:
        regressed.append(detail)
    if not bu and cu:
        usable_rescues.append(detail)
    elif bu and not cu:
        usable_regressions.append(detail)

n = len(base)
base_ppl = None
cand_ppl = None
ppl_ratio = None
if base_ppl_path.is_file() and cand_ppl_path.is_file():
    base_ppl = float(json.loads(base_ppl_path.read_text(encoding="utf-8"))["clean_perplexity"])
    cand_ppl = float(json.loads(cand_ppl_path.read_text(encoding="utf-8"))["clean_perplexity"])
    ppl_ratio = cand_ppl / base_ppl

summary = {
    "record_type": "clean_preservation_calibration_summary",
    "schema_version": 1,
    "claim_scope": "clean_preservation_calibration_only",
    "contains_benchmark_text": False,
    "repair_acceptance_validated": False,
    "clean_profile": clean_profile,
    "clean_run_sha256": clean_sha,
    "baseline_candidate_id": "base",
    "candidate_id": "wp01_replay",
    "paired_samples": n,
    "baseline_correct": base_correct,
    "candidate_correct": cand_correct,
    "baseline_accuracy": base_correct / n if n else 0.0,
    "candidate_accuracy": cand_correct / n if n else 0.0,
    "net_accuracy_gain": (cand_correct - base_correct) / n if n else 0.0,
    "rescued": len(rescued),
    "regressed": len(regressed),
    "baseline_usable": base_usable,
    "candidate_usable": cand_usable,
    "usable_rescues": len(usable_rescues),
    "usable_regressions": len(usable_regressions),
    "baseline_clean_perplexity": base_ppl,
    "candidate_clean_perplexity": cand_ppl,
    "clean_perplexity_ratio": ppl_ratio,
    "correctness_regressions_detail": regressed,
    "usability_regressions_detail": usable_regressions,
    "correctness_rescues_detail": rescued,
}
out_path = cal_dir / "clean_calibration_summary.json"
out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(
    f"[Native] Clean calibration ({clean_profile}, N={n}): "
    f"base={base_correct}/{n} ({summary['baseline_accuracy']*100:.2f}%) -> "
    f"wp01_replay={cand_correct}/{n} ({summary['candidate_accuracy']*100:.2f}%) "
    f"(delta={summary['net_accuracy_gain']*100:+.2f} pp, +{len(rescued)}/-{len(regressed)} corr, "
    f"+{len(usable_rescues)}/-{len(usable_regressions)} usable"
    + (f", PPL ratio={ppl_ratio:.4f}x)" if ppl_ratio is not None else ")")
)
print(f"[Native] Clean calibration summary -> {out_path}")
PY
    stage_mirror
    printf '[Native] Clean calibration HTML dashboard -> %s\n' "$cal_dir/clean_calibration_report.html"
}

stage_status() {
    printf 'Native Run Directory: %s (MODE=%s)\n' "$RUN_DIR" "$MODE"
    if [[ -n "$DRIVE_DIR" ]]; then
        printf 'Google Drive Mirror : %s\n' "$DRIVE_DIR"
    fi
    local f
    for f in \
        "$RUN_DIR/environment_doctor_receipt.json" \
        "$RUN_DIR/wp01_stage_receipt.json" \
        "$RUN_DIR/pilot/pilot_receipt.json" \
        "$RUN_DIR/pilot/pilot_comparison_report.html" \
        "$RUN_DIR/clean_calibration/clean_calibration_summary.json" \
        "$RUN_DIR/clean_calibration/clean_calibration_report.html" \
        "$RUN_DIR/splits/splits_receipt.json" \
        "$RUN_DIR/trial_grid/trial_candidates_receipt.json" \
        "$RUN_DIR/selection_artifact.json" \
        "$RUN_DIR/causal_controls_report.md" \
        "$RUN_DIR/confirmation_report.json" \
        "$RUN_DIR/validated_patch/validated_patch_manifest.json" \
        "$RUN_DIR/wp07_discovery_summary.md" \
        "$RUN_DIR/discovery_comparison_report.html"; do
        if [[ -f "$f" ]]; then
            printf '  [PRESENT] %s\n' "$f"
        else
            printf '  [MISSING] %s\n' "$f"
        fi
    done
}

case "${1:-}" in
    doctor) stage_doctor ;;
    hydrate) stage_hydrate ;;
    stage) stage_wp01 ;;
    pilot) stage_pilot ;;
    discovery) stage_discovery ;;
    calibrate-clean) stage_calibrate_clean ;;
    mirror) stage_mirror ;;
    status) stage_status ;;
    -h|--help) usage 0 ;;
    *) usage 2 ;;
esac
