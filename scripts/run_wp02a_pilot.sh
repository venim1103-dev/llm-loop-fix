#!/usr/bin/env bash
set -euo pipefail

# Turnkey two-environment runner for the WP02a 16x2 MIT GSM8K RTX A3000 pilot.
#
# - Stages 0, 1, 3 run in the locked CPU Python environment (CPU_PYTHON).
# - Stage 2 (admit, generate) runs inside the cached digest-pinned NVIDIA NGC
#   vLLM container with --pull=never --network=none and PYTHONPATH=/workspace/src
#   (never mutating NVIDIA's bundled packages or installing project wheels).

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

ENGINE=${ENGINE:-podman}
CPU_PYTHON=${CPU_PYTHON:-python3}
PILOT_DIR=${PILOT_DIR:-$REPO_ROOT/.runs/wp02a/pilot-16x2}
ITEM_COUNT=${ITEM_COUNT:-16}
SAMPLES_PER_ITEM=${SAMPLES_PER_ITEM:-2}
SEED=${SEED:-0}
GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.80}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
MAX_WALL_MIN=${MAX_WALL_MIN:-90}
MAX_DISK_GIB=${MAX_DISK_GIB:-2.0}
CHUNK_SIZE=${CHUNK_SIZE:-4}
BACKEND_VERSION=${BACKEND_VERSION:-0.20.1+7124b12a.nv26.5.50625635}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-}
REPLAY_MODEL_DIR=${REPLAY_MODEL_DIR:-}
LOCAL_GSM8K_SOURCE=${LOCAL_GSM8K_SOURCE:-}
GSM8K_SOURCE_MODE=${GSM8K_SOURCE_MODE:-auto}
PREPARE_CLEAN_CORPUS=${PREPARE_CLEAN_CORPUS:-0}

DATA_DIR="$PILOT_DIR/data"
GSM8K_JSONL="$DATA_DIR/gsm8k_test.jsonl"
EXPORT_RECEIPT="$DATA_DIR/gsm8k_test.export_receipt.json"
BUNDLE_DIR="$PILOT_DIR/bundle"
PILOT_RECEIPT="$BUNDLE_DIR/pilot_receipt.json"
RUN_MANIFEST="$BUNDLE_DIR/run.json"
PROMPTS_JSON="$BUNDLE_DIR/prompts.json"
BUDGET_CONTRACT="$PILOT_DIR/wp02a_budget_contract.json"
ADMISSION_RECEIPT="$PILOT_DIR/admission_receipt.json"
BASE_RAW_JSONL="$PILOT_DIR/base.jsonl"
BASE_TELEM="$PILOT_DIR/base.telemetry.json"
REPLAY_RAW_JSONL="$PILOT_DIR/wp01_replay.jsonl"
REPLAY_TELEM="$PILOT_DIR/wp01_replay.telemetry.json"
BASE_GRADED_JSONL="$PILOT_DIR/base.graded.jsonl"
BASE_GRADED_SUMMARY="$PILOT_DIR/base.graded.summary.json"
REPLAY_GRADED_JSONL="$PILOT_DIR/wp01_replay.graded.jsonl"
REPLAY_GRADED_SUMMARY="$PILOT_DIR/wp01_replay.graded.summary.json"
COMPARISON_JSON="$PILOT_DIR/comparison.json"
SUMMARY_JSON="$PILOT_DIR/wp02a_pilot_summary.json"
SUMMARY_MD="$PILOT_DIR/wp02a_pilot_summary.md"

usage() {
    cat <<'EOF' >&2
Usage: scripts/run_wp02a_pilot.sh <export|prepare|admit|generate|grade|all|status>

Environment variables:
  ENGINE               Container engine: podman (default, WSL2 CDI) or docker
  CPU_PYTHON           Locked CPU Python interpreter (default: python3)
  PILOT_DIR            Output directory under git-ignored .runs/ (default: .runs/wp02a/pilot-16x2)
  BASE_MODEL_DIR       Local immutable Qwen/Qwen3.5-0.8B checkpoint directory (required for prepare/admit/generate)
  REPLAY_MODEL_DIR     Local WP01 sparse BF16 replay checkpoint directory (required for admit/generate)
  LOCAL_GSM8K_SOURCE   Optional pre-downloaded local GSM8K .jsonl or .parquet file
  GSM8K_SOURCE_MODE    auto (default), hf_parquet, or github_jsonl
  ITEM_COUNT           Pilot item count (default: 16)
  SAMPLES_PER_ITEM     Samples per item (default: 2)
  SEED                 Deterministic selection seed (default: 0)
  GPU_MEM_UTIL         vLLM gpu_memory_utilization cap for 12 GB RTX A3000 (default: 0.80)
  ENFORCE_EAGER        1 to pass --enforce-eager (default: 1), 0 to omit
  MAX_WALL_MIN         Hard wall-clock timeout in minutes per GPU arm (default: 90)
  CHUNK_SIZE           Resumable generation chunk size (default: 4)
  PREPARE_CLEAN_CORPUS Set to 1 to also freeze the built-in 32-item MIT clean reference corpus
EOF
    exit 2
}

require_dir() {
    local var_name=$1
    local dir_path=$2
    if [[ -z "$dir_path" ]]; then
        printf 'ERROR: %s must be set to a local directory path.\n' "$var_name" >&2
        exit 1
    fi
    if [[ -L "$dir_path" || ! -d "$dir_path" ]]; then
        printf 'ERROR: %s must be a real non-symlink directory: %s\n' "$var_name" "$dir_path" >&2
        exit 1
    fi
}

require_file() {
    local label=$1
    local file_path=$2
    if [[ -L "$file_path" || ! -f "$file_path" ]]; then
        printf 'ERROR: Missing required %s: %s\n' "$label" "$file_path" >&2
        exit 1
    fi
}

run_cpu_cli() {
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" -m llm_loop_fix.cli "$@"
}

read_receipt_field() {
    local json_path=$1
    local dot_path=$2
    "$CPU_PYTHON" - "$json_path" "$dot_path" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
cur = data
for part in sys.argv[2].split("."):
    cur = cur[part]
if isinstance(cur, bool):
    print("true" if cur else "false")
else:
    print(cur)
PY
}

profile_for_engine() {
    case "$ENGINE" in
        podman) printf '%s\n' "$REPO_ROOT/.devcontainer/gpu-ngc-podman/devcontainer.json" ;;
        docker) printf '%s\n' "$REPO_ROOT/.devcontainer/gpu-ngc/devcontainer.json" ;;
        *)
            printf 'ERROR: Unsupported ENGINE=%s (expected podman or docker).\n' "$ENGINE" >&2
            exit 1
            ;;
    esac
}

resolve_ngc_image() {
    local profile
    profile=$(profile_for_engine)
    "$CPU_PYTHON" - "$REPO_ROOT/src" "$profile" <<'PY'
import sys

sys.path.insert(0, sys.argv[1])
from llm_loop_fix.pilot import read_pinned_ngc_image

print(read_pinned_ngc_image(sys.argv[2]))
PY
}

check_ngc_runtime_prereqs() {
    local image
    image=$(resolve_ngc_image)
    if ! command -v "$ENGINE" >/dev/null 2>&1; then
        printf 'ERROR: Container engine %s is not installed on this host.\n' "$ENGINE" >&2
        exit 1
    fi
    if ! "$ENGINE" image inspect --format '{{.Os}}/{{.Architecture}}' "$image" >/dev/null 2>&1; then
        printf 'ERROR: Digest-pinned NGC image is not cached in %s: %s\n' "$ENGINE" "$image" >&2
        printf 'This script never pulls images automatically.\n' >&2
        exit 1
    fi
    if command -v nvidia-smi >/dev/null 2>&1; then
        printf '[WP02a] Live GPU headroom:\n'
        nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu --format=csv,noheader
    fi
}

run_in_ngc() {
    local image
    image=$(resolve_ngc_image)
    local gpu_args=()
    case "$ENGINE" in
        podman) gpu_args=(--device nvidia.com/gpu=all) ;;
        docker) gpu_args=(--gpus 1) ;;
    esac
    local abs_base abs_replay abs_pilot
    abs_base=$(cd -- "$BASE_MODEL_DIR" && pwd -P)
    abs_replay=$(cd -- "$REPLAY_MODEL_DIR" && pwd -P)
    mkdir -p "$PILOT_DIR"
    abs_pilot=$(cd -- "$PILOT_DIR" && pwd -P)

    "$ENGINE" run --rm --pull=never --platform=linux/amd64 --network=none \
        --shm-size=2g "${gpu_args[@]}" \
        --cap-drop=ALL --security-opt=no-new-privileges \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
        -e PYTHONPATH=/workspace/src \
        -v "$REPO_ROOT:/workspace:ro" \
        -v "$abs_base:/models/base:ro" \
        -v "$abs_replay:/models/replay:ro" \
        -v "$abs_pilot:/pilot:rw" \
        --entrypoint /usr/bin/python3 "$image" -m llm_loop_fix.cli "$@"
}

stage_export() {
    printf '[WP02a Stage 0] Exporting verified MIT GSM8K test JSONL -> %s\n' "$GSM8K_JSONL"
    mkdir -p "$DATA_DIR"
    local args=(
        export-gsm8k
        --output-jsonl "$GSM8K_JSONL"
        --split test
        --source-mode "$GSM8K_SOURCE_MODE"
        --receipt-out "$EXPORT_RECEIPT"
    )
    if [[ -n "$LOCAL_GSM8K_SOURCE" ]]; then
        args+=(--local-source "$LOCAL_GSM8K_SOURCE")
    fi
    run_cpu_cli "${args[@]}"
}

stage_prepare() {
    require_file "MIT GSM8K JSONL" "$GSM8K_JSONL"
    require_file "MIT GSM8K export receipt" "$EXPORT_RECEIPT"
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    local profile git_commit
    profile=$(profile_for_engine)
    git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)

    printf '[WP02a Stage 1] Freezing %sx%s pilot bundle -> %s\n' "$ITEM_COUNT" "$SAMPLES_PER_ITEM" "$BUNDLE_DIR"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cpu_cli prepare-gsm8k \
        --mode pilot \
        --input-jsonl "$GSM8K_JSONL" \
        --output-dir "$BUNDLE_DIR" \
        --tokenizer "$BASE_MODEL_DIR" \
        --item-count "$ITEM_COUNT" \
        --samples-per-item "$SAMPLES_PER_ITEM" \
        --seed "$SEED" \
        --backend-version "$BACKEND_VERSION" \
        --git-commit "$git_commit"

    local budget_args=(
        write-pilot-budget
        --pilot-receipt "$PILOT_RECEIPT"
        --export-receipt "$EXPORT_RECEIPT"
        --output-json "$BUDGET_CONTRACT"
        --devcontainer-json "$profile"
        --max-wall-minutes-per-arm "$MAX_WALL_MIN"
        --max-disk-gib "$MAX_DISK_GIB"
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --retention-dir "$PILOT_DIR"
    )
    if [[ "$ENFORCE_EAGER" != "1" ]]; then
        budget_args+=(--no-enforce-eager)
    fi
    printf '[WP02a Stage 1] Writing prospective budget contract -> %s\n' "$BUDGET_CONTRACT"
    run_cpu_cli "${budget_args[@]}"

    if [[ "$PREPARE_CLEAN_CORPUS" == "1" ]]; then
        printf '[WP02a Stage 1] Freezing built-in 32-item MIT clean preservation corpus\n'
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cpu_cli prepare-clean-corpus \
            --builtin-mit-corpus \
            --output-dir "$PILOT_DIR/clean_reference" \
            --tokenizer "$BASE_MODEL_DIR" \
            --quarantined-run-manifest "$RUN_MANIFEST" \
            --backend-version "$BACKEND_VERSION" \
            --git-commit "$git_commit"
    fi
}

stage_admit() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_dir "REPLAY_MODEL_DIR" "$REPLAY_MODEL_DIR"
    check_ngc_runtime_prereqs

    local vram_args=(--gpu-memory-utilization "$GPU_MEM_UTIL")
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
        vram_args+=(--enforce-eager)
    fi

    printf '[WP02a Stage 2a] Running NGC runtime admission (MTP, BF16, chat template, live EOS)\n'
    run_in_ngc admit-runtime \
        --checkpoint /models/base \
        --edited-checkpoint /models/replay \
        "${vram_args[@]}" \
        --output-json /pilot/admission_receipt.json
}

run_ngc_arm() {
    local candidate_id=$1
    local host_model_dir=$2
    local out_jsonl_rel=$3
    local out_telem_rel=$4
    local run_sha=$5
    local prompts_sha=$6

    local image abs_model abs_pilot
    image=$(resolve_ngc_image)
    abs_model=$(cd -- "$host_model_dir" && pwd -P)
    abs_pilot=$(cd -- "$PILOT_DIR" && pwd -P)

    local gpu_args=()
    case "$ENGINE" in
        podman) gpu_args=(--device nvidia.com/gpu=all) ;;
        docker) gpu_args=(--gpus 1) ;;
    esac

    local vram_args=(--gpu-memory-utilization "$GPU_MEM_UTIL")
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
        vram_args+=(--enforce-eager)
    fi

    printf '[WP02a Stage 2b] Generating arm %s with %sm hard timeout\n' "$candidate_id" "$MAX_WALL_MIN"
    timeout --kill-after=30s "${MAX_WALL_MIN}m" \
        "$ENGINE" run --rm --pull=never --platform=linux/amd64 --network=none \
        --shm-size=2g "${gpu_args[@]}" \
        --cap-drop=ALL --security-opt=no-new-privileges \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
        -e PYTHONPATH=/workspace/src \
        -v "$REPO_ROOT:/workspace:ro" \
        -v "$abs_model:/models/arm:ro" \
        -v "$abs_pilot:/pilot:rw" \
        --entrypoint /usr/bin/python3 "$image" -m llm_loop_fix.cli \
        generate-records \
        --run-manifest /pilot/bundle/run.json \
        --expected-run-sha256 "$run_sha" \
        --expected-prompt-contexts /pilot/bundle/prompts.json \
        --expected-prompt-contexts-sha256 "$prompts_sha" \
        --candidate-id "$candidate_id" \
        --model /models/arm \
        --backend-version "$BACKEND_VERSION" \
        --chunk-size "$CHUNK_SIZE" \
        "${vram_args[@]}" \
        --output-jsonl "/pilot/$out_jsonl_rel" \
        --telemetry-out "/pilot/$out_telem_rel"
}

stage_generate() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_dir "REPLAY_MODEL_DIR" "$REPLAY_MODEL_DIR"
    require_file "pilot receipt" "$PILOT_RECEIPT"
    require_file "budget contract" "$BUDGET_CONTRACT"
    require_file "admission receipt" "$ADMISSION_RECEIPT"

    local admitted
    admitted=$(read_receipt_field "$ADMISSION_RECEIPT" "admitted")
    if [[ "$admitted" != "true" ]]; then
        printf 'ERROR: Admission receipt did not pass (admitted=%s); refusing GPU generation.\n' "$admitted" >&2
        exit 1
    fi

    local run_sha prompts_sha
    run_sha=$(read_receipt_field "$PILOT_RECEIPT" "artifact.run_sha256")
    prompts_sha=$(read_receipt_field "$PILOT_RECEIPT" "artifact.prompts_sha256")
    check_ngc_runtime_prereqs

    run_ngc_arm base "$BASE_MODEL_DIR" base.jsonl base.telemetry.json "$run_sha" "$prompts_sha"
    run_ngc_arm wp01_replay "$REPLAY_MODEL_DIR" wp01_replay.jsonl wp01_replay.telemetry.json "$run_sha" "$prompts_sha"
}

stage_grade() {
    require_file "pilot receipt" "$PILOT_RECEIPT"
    require_file "budget contract" "$BUDGET_CONTRACT"
    require_file "admission receipt" "$ADMISSION_RECEIPT"
    require_file "base raw JSONL" "$BASE_RAW_JSONL"
    require_file "base telemetry" "$BASE_TELEM"
    require_file "replay raw JSONL" "$REPLAY_RAW_JSONL"
    require_file "replay telemetry" "$REPLAY_TELEM"

    local run_sha prompts_sha
    run_sha=$(read_receipt_field "$PILOT_RECEIPT" "artifact.run_sha256")
    prompts_sha=$(read_receipt_field "$PILOT_RECEIPT" "artifact.prompts_sha256")

    printf '[WP02a Stage 3] Grading Arm 1 (base) in locked CPU env\n'
    run_cpu_cli grade-records \
        --run-manifest "$RUN_MANIFEST" \
        --expected-run-sha256 "$run_sha" \
        --expected-prompt-contexts "$PROMPTS_JSON" \
        --expected-prompt-contexts-sha256 "$prompts_sha" \
        --candidate-id base \
        --generations "$BASE_RAW_JSONL" \
        --output-jsonl "$BASE_GRADED_JSONL" \
        --summary-out "$BASE_GRADED_SUMMARY" \
        --envelope profile \
        --allow-gsm8k-projection-bridge

    printf '[WP02a Stage 3] Grading Arm 2 (wp01_replay) in locked CPU env\n'
    run_cpu_cli grade-records \
        --run-manifest "$RUN_MANIFEST" \
        --expected-run-sha256 "$run_sha" \
        --expected-prompt-contexts "$PROMPTS_JSON" \
        --expected-prompt-contexts-sha256 "$prompts_sha" \
        --candidate-id wp01_replay \
        --generations "$REPLAY_RAW_JSONL" \
        --output-jsonl "$REPLAY_GRADED_JSONL" \
        --summary-out "$REPLAY_GRADED_SUMMARY" \
        --envelope profile \
        --allow-gsm8k-projection-bridge

    printf '[WP02a Stage 3] Running paired base vs wp01_replay comparison\n'
    run_cpu_cli compare-records \
        --run-manifest "$RUN_MANIFEST" \
        --expected-run-sha256 "$run_sha" \
        --expected-prompt-contexts "$PROMPTS_JSON" \
        --expected-prompt-contexts-sha256 "$prompts_sha" \
        --baseline-generations "$BASE_RAW_JSONL" \
        --baseline-candidate-id base \
        --candidate-generations "$REPLAY_RAW_JSONL" \
        --candidate-id wp01_replay \
        --envelope profile \
        --allow-gsm8k-projection-bridge \
        > "$COMPARISON_JSON.tmp"
    mv -f "$COMPARISON_JSON.tmp" "$COMPARISON_JSON"

    printf '[WP02a Stage 3] Building consolidated WP02a pilot summary -> %s\n' "$SUMMARY_MD"
    run_cpu_cli summarize-pilot \
        --pilot-receipt "$PILOT_RECEIPT" \
        --budget-contract "$BUDGET_CONTRACT" \
        --admission-receipt "$ADMISSION_RECEIPT" \
        --base-telemetry "$BASE_TELEM" \
        --candidate-telemetry "$REPLAY_TELEM" \
        --comparison-report "$COMPARISON_JSON" \
        --base-graded-summary "$BASE_GRADED_SUMMARY" \
        --candidate-graded-summary "$REPLAY_GRADED_SUMMARY" \
        --output-json "$SUMMARY_JSON" \
        --output-md "$SUMMARY_MD"
}

stage_status() {
    printf 'WP02a Pilot Directory: %s\n' "$PILOT_DIR"
    local pairs=(
        "Stage 0 MIT GSM8K JSONL|$GSM8K_JSONL"
        "Stage 0 Export Receipt|$EXPORT_RECEIPT"
        "Stage 1 Pilot Receipt|$PILOT_RECEIPT"
        "Stage 1 Budget Contract|$BUDGET_CONTRACT"
        "Stage 2a Admission Receipt|$ADMISSION_RECEIPT"
        "Stage 2b Base Telemetry|$BASE_TELEM"
        "Stage 2b Replay Telemetry|$REPLAY_TELEM"
        "Stage 3 Paired Comparison|$COMPARISON_JSON"
        "Stage 3 Summary Markdown|$SUMMARY_MD"
    )
    local entry label path state
    for entry in "${pairs[@]}"; do
        label=${entry%%|*}
        path=${entry#*|}
        if [[ -f "$path" ]]; then
            state="PRESENT"
        else
            state="MISSING"
        fi
        printf '  [%-7s] %-28s %s\n' "$state" "$label" "$path"
    done
}

case "${1:-}" in
    export) stage_export ;;
    prepare) stage_prepare ;;
    admit) stage_admit ;;
    generate) stage_generate ;;
    grade) stage_grade ;;
    all)
        stage_export
        stage_prepare
        stage_admit
        stage_generate
        stage_grade
        ;;
    status) stage_status ;;
    *) usage ;;
esac
