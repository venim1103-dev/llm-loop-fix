#!/usr/bin/env bash
# Container-free runner for Google Colab (L4/A100/T4), cloud CUDA VMs, and pure-CPU wiring tests.
# Supports Google Drive checkpoint hydrate/mirror (compact receipts/JSONLs only; never uploads .safetensors).
set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd -P)

PYTHON_BIN=${PYTHON_BIN:-python3}
MODE=${MODE:-strict-bf16}
RUN_DIR=${RUN_DIR:-$REPO_ROOT/.runs/native}
DRIVE_DIR=${DRIVE_DIR:-}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-}
EDITED_MODEL_DIR=${EDITED_MODEL_DIR:-}
LOCAL_GSM8K_SOURCE=${LOCAL_GSM8K_SOURCE:-}
GSM8K_SOURCE_MODE=${GSM8K_SOURCE_MODE:-auto}

ITEM_COUNT=${ITEM_COUNT:-16}
DIAG_COUNT=${DIAG_COUNT:-16}
DEV_COUNT=${DEV_COUNT:-16}
CONF_COUNT=${CONF_COUNT:-16}
SAMPLES_PER_ITEM=${SAMPLES_PER_ITEM:-2}
SEED=${SEED:-0}

ALPHAS=${ALPHAS:-0.5,1.0,2.0}
TOP_K_MATRICES=${TOP_K_MATRICES:-2}
TOP_K_COLUMNS=${TOP_K_COLUMNS:-64}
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

usage() {
    local code=${1:-2}
    cat <<'EOF' >&2
Usage: scripts/run_native_gpu.sh <doctor|hydrate|stage|pilot|discovery|mirror|status>

Container-free runner for Google Colab (L4/A100/T4), cloud GPUs, or pure-CPU wiring tests.

Environment variables:
  MODE                      strict-bf16 (default, L4/A100/A3000), t4-exploratory, or cpu-wiring
  PYTHON_BIN                Active Python interpreter (default: python3)
  RUN_DIR                   Fast local SSD output directory (default: .runs/native)
  DRIVE_DIR                 Optional Google Drive mirror directory for auto-hydrate/auto-mirror
  BASE_MODEL_DIR            Local base checkpoint directory (required for pilot/discovery)
  EDITED_MODEL_DIR          Local WP01 replayed checkpoint (required for pilot)
  LOCAL_GSM8K_SOURCE        Optional pre-downloaded MIT GSM8K JSONL/Parquet file
  ITEM_COUNT                Pilot item count (default: 16)
  DIAG_COUNT / DEV_COUNT / CONF_COUNT  Discovery train-split sizes (default: 16/16/16)
  SAMPLES_PER_ITEM          Samples per problem (default: 2)
  CLEANUP_POLICY            prune_controls_immediately (default) | prune_after_select | keep_all
  GPU_MEM_UTIL              vLLM gpu_memory_utilization (default: 0.80)
  ENFORCE_EAGER             1 (default) to avoid CUDA graph OOM on 12-16 GB GPUs
  MEASURE_PPL               1 (default) to measure clean perplexity, 0 to skip
  WHITESPACE_TOKEN_IDS      Optional comma-separated tokenizer whitespace token IDs to enable tail-health gating
  TAIL_MIN_RUN_TOKENS       Minimum whitespace tail run tokens when WHITESPACE_TOKEN_IDS is set (default: 16)
  ALLOW_JSONL_SHRINK        1 to force mirror .jsonl copies to overwrite larger local .jsonl files on hydrate (default: 0)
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

stage_wp01() {
    local base_out=${BASE_MODEL_DIR:-$RUN_DIR/models/qwen35_0.8b_base}
    local replay_out=${EDITED_MODEL_DIR:-$RUN_DIR/models/qwen35_0.8b_wp01_replay}
    local artifacts_out="$RUN_DIR/models/wp01_artifacts"
    local stage_receipt="$RUN_DIR/wp01_stage_receipt.json"
    mkdir -p "$RUN_DIR/models"
    printf '[Native] Staging pinned Qwen/Qwen3.5-0.8B base + bit-exact WP01 replay -> %s\n' "$replay_out"
    run_cli stage-wp01 \
        --base-dir "$base_out" \
        --replay-dir "$replay_out" \
        --artifacts-dir "$artifacts_out" \
        --receipt-out "$stage_receipt" >/dev/null
    stage_mirror
    printf '[Native] WP01 staging verified -> %s\n' "$stage_receipt"
}

generate_and_grade() {
    local manifest=$1
    local run_sha=$2
    local prompts=$3
    local prompts_sha=$4
    local model_dir=$5
    local candidate_id=$6
    local out_dir=$7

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
        if [[ "$EFFECTIVE_BACKEND" == "vllm" ]]; then
            gen_args+=(--gpu-memory-utilization "$GPU_MEM_UTIL")
            if [[ "$ENFORCE_EAGER" == "1" ]]; then
                gen_args+=(--enforce-eager)
            fi
        fi
        printf '[Native] generate-records backend=%s device=%s candidate=%s\n' \
            "$EFFECTIVE_BACKEND" "$EFFECTIVE_DEVICE" "$candidate_id"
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
    local ppl_dir="$RUN_DIR/perplexity"
    local gsm_jsonl="$data_dir/gsm8k_train.jsonl"
    local export_rec="$data_dir/gsm8k_train.export_receipt.json"
    mkdir -p "$data_dir" "$splits_dir" "$clean_dir" "$ppl_dir"

    local exp_args=(export-gsm8k --output-jsonl "$gsm_jsonl" --split train --source-mode "$GSM8K_SOURCE_MODE" --receipt-out "$export_rec")
    if [[ -n "$LOCAL_GSM8K_SOURCE" ]]; then
        exp_args+=(--local-source "$LOCAL_GSM8K_SOURCE")
    fi
    printf '[Native] export-gsm8k (split=train, source_mode=%s) -> %s\n' "$GSM8K_SOURCE_MODE" "$gsm_jsonl"
    run_cli "${exp_args[@]}" >/dev/null

    local git_commit
    git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
    local prep_args=(
        prepare-gsm8k
        --mode train-splits
        --input-jsonl "$gsm_jsonl"
        --output-dir "$splits_dir"
        --tokenizer "$BASE_MODEL_DIR"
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
    local clean_args=(
        prepare-clean-corpus
        --builtin-mit-corpus
        --output-dir "$clean_dir"
        --tokenizer "$BASE_MODEL_DIR"
        --quarantined-run-manifest "$splits_dir/diagnostic/run.json"
        --quarantined-run-manifest "$splits_dir/development/run.json"
        --quarantined-run-manifest "$splits_dir/confirmation/run.json"
        --backend "$EFFECTIVE_BACKEND"
        --backend-version "$EFFECTIVE_BACKEND_VERSION"
        --dtype "$EFFECTIVE_DTYPE"
        --max-new-tokens "$EFFECTIVE_MAX_NEW"
        --max-model-len "$EFFECTIVE_MAX_LEN"
        --git-commit "$git_commit"
    )
    if [[ "$ALLOW_UNPINNED_CHAT_TEMPLATE" == "1" ]]; then
        prep_args+=(--allow-unpinned-chat-template)
        clean_args+=(--allow-unpinned-chat-template)
    fi
    printf '[Native] prepare-gsm8k (mode=train-splits, diag=%s, dev=%s, conf=%s, backend=%s@%s)\n' \
        "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$EFFECTIVE_BACKEND" "$EFFECTIVE_BACKEND_VERSION"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${prep_args[@]}" >/dev/null
    printf '[Native] prepare-clean-corpus -> %s\n' "$clean_dir"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${clean_args[@]}" >/dev/null

    local splits_rec="$splits_dir/splits_receipt.json"
    local clean_rec="$clean_dir/clean_corpus_receipt.json"
    local budget_json="$RUN_DIR/wp07_budget_contract.json"
    local bud_args=(
        write-discovery-budget
        --train-splits-receipt "$splits_rec"
        --clean-corpus-receipt "$clean_rec"
        --export-receipt "$export_rec"
        --output-json "$budget_json"
        --runtime-label "native:${MODE}:${EFFECTIVE_BACKEND}:${EFFECTIVE_BACKEND_VERSION}"
        --alphas "$ALPHAS"
        --top-k-matrices "$TOP_K_MATRICES"
        --top-k-columns "$TOP_K_COLUMNS"
        --control-seed "$CONTROL_SEED"
        --cleanup-policy "$CLEANUP_POLICY"
        --gpu-target "$MODE"
        --retention-dir "$RUN_DIR"
    )
    if [[ "$INCLUDE_CONTROLS" != "1" ]]; then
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

    generate_and_grade "$splits_dir/diagnostic/run.json" "$diag_sha" "$splits_dir/diagnostic/prompts.json" "$diag_prompts_sha" "$BASE_MODEL_DIR" "base" "$diag_dir"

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
        --control-seed "$CONTROL_SEED"
        --envelope profile
        --device "$EFFECTIVE_DEVICE"
        --dev-generations-dir "$dev_dir"
    )
    if [[ "$INCLUDE_CONTROLS" != "1" ]]; then
        loc_args+=(--no-norm-matched-controls)
    fi
    if [[ ! -s "$trial_rec" ]]; then
        printf '[Native] localize-candidates device=%s -> %s\n' "$EFFECTIVE_DEVICE" "$trial_dir"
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

    generate_and_grade "$splits_dir/development/run.json" "$dev_sha" "$splits_dir/development/prompts.json" "$dev_prompts_sha" "$BASE_MODEL_DIR" "base" "$dev_dir"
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
        generate_and_grade "$splits_dir/development/run.json" "$dev_sha" "$splits_dir/development/prompts.json" "$dev_prompts_sha" "$ckpt_dir" "$cand_id" "$dev_dir"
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
    run_cli "${cmp_args[@]}" >/dev/null

    local sel_outcome winner_id
    sel_outcome=$(read_json_field "$sel_json" "outcome")
    winner_id=$(read_json_field "$sel_json" "selected_candidate_id")

    if [[ -f "$conf_json" ]] && ! confirmation_report_matches "$conf_json" "$sel_json" "$dev_sha" "$conf_sha" "$clean_sha"; then
        rm -f "$conf_json"
    fi

    if [[ "$CLEANUP_POLICY" != "keep_all" ]]; then
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            cand_id=${line%%|*}
            ckpt_dir="$trial_dir/trials/$cand_id"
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
        local conf_dir="$RUN_DIR/confirm"
        local conf_clean_dir="$RUN_DIR/confirm_clean"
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
            printf '[Native] Restoring missing winner trial .safetensors shards for confirmation -> %s\n' "$winner_ckpt"
            HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cli "${loc_args[@]}" --rematerialize-missing-shards >/dev/null
        fi
        generate_and_grade "$splits_dir/confirmation/run.json" "$conf_sha" "$splits_dir/confirmation/prompts.json" "$conf_prompts_sha" "$BASE_MODEL_DIR" "base" "$conf_dir"
        generate_and_grade "$splits_dir/confirmation/run.json" "$conf_sha" "$splits_dir/confirmation/prompts.json" "$conf_prompts_sha" "$winner_ckpt" "$winner_id" "$conf_dir"
        generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$BASE_MODEL_DIR" "base" "$conf_clean_dir"
        generate_and_grade "$clean_dir/run.json" "$clean_sha" "$clean_dir/prompts.json" "$clean_prompts_sha" "$winner_ckpt" "$winner_id" "$conf_clean_dir"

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
            --envelope profile
            --output-json "$conf_json"
        )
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
    local f
    while IFS= read -r f; do
        [[ -n "$f" ]] && sum_args+=(--telemetry "$f")
    done < <(find "$RUN_DIR" -maxdepth 2 -type f -name '*.telemetry.json' 2>/dev/null | sort)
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
        "$RUN_DIR/splits/splits_receipt.json" \
        "$RUN_DIR/trial_grid/trial_candidates_receipt.json" \
        "$RUN_DIR/selection_artifact.json" \
        "$RUN_DIR/causal_controls_report.md" \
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
    mirror) stage_mirror ;;
    status) stage_status ;;
    -h|--help) usage 0 ;;
    *) usage 2 ;;
esac
