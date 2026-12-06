#!/usr/bin/env bash
set -euo pipefail

# Turnkey two-environment WP05-WP07 automatic discovery, norm-matched causal
# control, development selection, and independent confirmation runner tuned for
# a single 12 GB RTX A3000 under WSL2 Podman (CDI) or Docker.
#
# - Prep, grading, causal comparison, selection, confirmation, and trial-shard
#   pruning run in the locked CPU Python environment (CPU_PYTHON).
# - GPU generation, localization, and stored-dtype clean perplexity run inside
#   the cached digest-pinned NVIDIA NGC vLLM container with --pull=never
#   --network=none and PYTHONPATH=/workspace/src (never mutating NGC packages).

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

ENGINE=${ENGINE:-podman}
CPU_PYTHON=${CPU_PYTHON:-python3}
RUN_DIR=${RUN_DIR:-$REPO_ROOT/.runs/wp07/discovery}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-}
LOCAL_GSM8K_TRAIN_SOURCE=${LOCAL_GSM8K_TRAIN_SOURCE:-}
GSM8K_SOURCE_MODE=${GSM8K_SOURCE_MODE:-auto}
ADMISSION_RECEIPT_OVERRIDE=${ADMISSION_RECEIPT:-}

DIAG_COUNT=${DIAG_COUNT:-16}
DEV_COUNT=${DEV_COUNT:-24}
CONF_COUNT=${CONF_COUNT:-32}
SAMPLES_PER_ITEM=${SAMPLES_PER_ITEM:-2}
SEED=${SEED:-0}
ALPHAS=${ALPHAS:-0.5,1.0,2.0}
TOP_K_MATRICES=${TOP_K_MATRICES:-2}
TOP_K_COLUMNS=${TOP_K_COLUMNS:-64}
CONTROL_SEED=${CONTROL_SEED:-0}
INCLUDE_CONTROLS=${INCLUDE_CONTROLS:-1}
CLEANUP_POLICY=${CLEANUP_POLICY:-prune_controls_immediately}

GPU_MEM_UTIL=${GPU_MEM_UTIL:-0.80}
ENFORCE_EAGER=${ENFORCE_EAGER:-1}
MAX_WALL_MIN=${MAX_WALL_MIN:-90}
MAX_DISK_GIB=${MAX_DISK_GIB:-10.0}
CHUNK_SIZE=${CHUNK_SIZE:-4}
BACKEND_VERSION=${BACKEND_VERSION:-0.20.1+7124b12a.nv26.5.50625635}
RUN_DOCTOR=${RUN_DOCTOR:-1}
MEASURE_PPL=${MEASURE_PPL:-1}
LOCALIZE_DEVICE=${LOCALIZE_DEVICE:-cuda}
WHITESPACE_TOKEN_IDS=${WHITESPACE_TOKEN_IDS:-}
TAIL_MIN_RUN_TOKENS=${TAIL_MIN_RUN_TOKENS:-16}

DATA_DIR="$RUN_DIR/data"
GSM8K_TRAIN_JSONL="$DATA_DIR/gsm8k_train.jsonl"
EXPORT_RECEIPT="$DATA_DIR/gsm8k_train.export_receipt.json"
SPLITS_DIR="$RUN_DIR/splits"
SPLITS_RECEIPT="$SPLITS_DIR/splits_receipt.json"
CLEAN_DIR="$RUN_DIR/clean_reference"
CLEAN_RECEIPT="$CLEAN_DIR/clean_corpus_receipt.json"
BUDGET_CONTRACT="$RUN_DIR/wp07_budget_contract.json"
ADMISSION_RECEIPT_PATH="$RUN_DIR/admission_receipt.json"

TRIAL_GRID_DIR="$RUN_DIR/trial_grid"
TRIAL_RECEIPT="$TRIAL_GRID_DIR/trial_candidates_receipt.json"
DEV_OUT_DIR="$RUN_DIR/dev"
PPL_OUT_DIR="$RUN_DIR/perplexity"
DEV_CANDIDATES_JSON="$DEV_OUT_DIR/development_candidates.json"
SELECTION_JSON="$RUN_DIR/selection_artifact.json"
CAUSAL_JSON="$RUN_DIR/causal_controls_report.json"
CAUSAL_MD="$RUN_DIR/causal_controls_report.md"
CONF_OUT_DIR="$RUN_DIR/confirm"
CONFIRMATION_JSON="$RUN_DIR/confirmation_report.json"
SUMMARY_JSON="$RUN_DIR/wp07_discovery_summary.json"
SUMMARY_MD="$RUN_DIR/wp07_discovery_summary.md"

usage() {
    cat <<'EOF' >&2
Usage: scripts/run_wp07_discovery.sh <doctor|prepare|admit|localize|evaluate-dev|select|confirm|prune|all|status>

Environment variables:
  ENGINE                    podman (default, WSL2 CDI) or docker
  CPU_PYTHON                Locked CPU Python interpreter (default: python3)
  RUN_DIR                   Output directory under git-ignored .runs/ (default: .runs/wp07/discovery)
  BASE_MODEL_DIR            Local immutable Qwen/Qwen3.5-0.8B checkpoint directory (required)
  ADMISSION_RECEIPT         Optional existing passing admission_receipt.json to reuse
  LOCAL_GSM8K_TRAIN_SOURCE  Optional pre-downloaded local GSM8K train .jsonl or .parquet
  GSM8K_SOURCE_MODE         auto (default), hf_parquet, or github_jsonl
  DIAG_COUNT / DEV_COUNT / CONF_COUNT  Disjoint split sizes (default: 16 / 24 / 32)
  SAMPLES_PER_ITEM          Samples per item (default: 2)
  ALPHAS                    Comma-separated positive alphas in (0, 6] (default: 0.5,1.0,2.0)
  TOP_K_MATRICES            Culprit matrices to edit (default: 2)
  TOP_K_COLUMNS             Positive columns per matrix (default: 64)
  INCLUDE_CONTROLS          1 to include norm-matched controls (default: 1), 0 to skip
  CLEANUP_POLICY            prune_controls_immediately (default), prune_after_select, or keep_all
  GPU_MEM_UTIL              vLLM VRAM cap for 12 GB RTX A3000 (default: 0.80)
  ENFORCE_EAGER             1 to pass --enforce-eager (default: 1), 0 to omit
  MEASURE_PPL               1 to measure stored-dtype clean perplexity per arm (default: 1)
  MAX_WALL_MIN              Hard wall-clock timeout per GPU arm in minutes (default: 90)
  RUN_DOCTOR                1 to run wsl_gpu_doctor.sh before GPU stages (default: 1)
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

read_json_field() {
    local json_path=$1
    local dot_path=$2
    "$CPU_PYTHON" - "$json_path" "$dot_path" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    cur = json.load(fh)
for part in sys.argv[2].split("."):
    cur = cur[part]
if isinstance(cur, bool):
    print("true" if cur else "false")
elif cur is None:
    print("")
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

stage_doctor() {
    local args=(
        --engine "$ENGINE"
        --cpu-python "$CPU_PYTHON"
        --output-dir "$RUN_DIR"
    )
    if [[ -n "$BASE_MODEL_DIR" ]]; then
        args+=(--base-model "$BASE_MODEL_DIR")
    fi
    "$SCRIPT_DIR/wsl_gpu_doctor.sh" "${args[@]}"
}

maybe_run_doctor() {
    if [[ "$RUN_DOCTOR" == "1" ]]; then
        stage_doctor
    fi
}

run_in_ngc() {
    local host_model_dir=$1
    shift
    local image abs_model abs_run
    image=$(resolve_ngc_image)
    abs_model=$(cd -- "$host_model_dir" && pwd -P)
    mkdir -p "$RUN_DIR"
    abs_run=$(cd -- "$RUN_DIR" && pwd -P)

    local gpu_args=()
    case "$ENGINE" in
        podman) gpu_args=(--device nvidia.com/gpu=all) ;;
        docker) gpu_args=(--gpus 1) ;;
    esac

    timeout --kill-after=30s "${MAX_WALL_MIN}m" \
        "$ENGINE" run --rm --pull=never --platform=linux/amd64 --network=none \
        --shm-size=2g "${gpu_args[@]}" \
        --cap-drop=ALL --security-opt=no-new-privileges \
        -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
        -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
        -e PYTHONPATH=/workspace/src \
        -v "$REPO_ROOT:/workspace:ro" \
        -v "$abs_model:/models/active:ro" \
        -v "$abs_run:/run:rw" \
        --entrypoint /usr/bin/python3 "$image" -m llm_loop_fix.cli "$@"
}

ensure_admitted() {
    if [[ -n "$ADMISSION_RECEIPT_OVERRIDE" && -f "$ADMISSION_RECEIPT_OVERRIDE" && ! -f "$ADMISSION_RECEIPT_PATH" ]]; then
        mkdir -p "$RUN_DIR"
        cp "$ADMISSION_RECEIPT_OVERRIDE" "$ADMISSION_RECEIPT_PATH"
    fi
    require_file "admission receipt" "$ADMISSION_RECEIPT_PATH"
    local admitted
    admitted=$(read_json_field "$ADMISSION_RECEIPT_PATH" "admitted")
    if [[ "$admitted" != "true" ]]; then
        printf 'ERROR: Admission receipt did not pass (admitted=%s); refusing GPU run.\n' "$admitted" >&2
        exit 1
    fi
}

telemetry_is_completed() {
    local telem_path=$1
    local expected_run_sha=$2
    local expected_candidate_id=$3
    local raw_jsonl=$4
    [[ -s "$telem_path" && -s "$raw_jsonl" ]] || return 1
    "$CPU_PYTHON" - "$telem_path" "$expected_run_sha" "$expected_candidate_id" "$raw_jsonl" <<'PY'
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
    PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" - \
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
    "$CPU_PYTHON" - "$conf_path" "$sel_path" "$expected_dev_sha" "$expected_conf_sha" "$expected_clean_sha" <<'PY'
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
    "$CPU_PYTHON" - "$ppl_path" "$expected_clean_sha" <<'PY'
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

generate_and_grade_split() {
    local split_rel=$1
    local run_sha=$2
    local prompts_sha=$3
    local host_model_dir=$4
    local candidate_id=$5
    local out_dir_rel=$6

    local out_dir_host="$RUN_DIR/$out_dir_rel"
    mkdir -p "$out_dir_host"
    local raw_host="$out_dir_host/${candidate_id}.jsonl"
    local telem_host="$out_dir_host/${candidate_id}.telemetry.json"
    local graded_host="$out_dir_host/${candidate_id}.graded.jsonl"
    local summary_host="$out_dir_host/${candidate_id}.graded.summary.json"

    local vram_args=(--gpu-memory-utilization "$GPU_MEM_UTIL")
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
        vram_args+=(--enforce-eager)
    fi

    if [[ ! -s "$raw_host" ]] || ! telemetry_is_completed "$telem_host" "$run_sha" "$candidate_id" "$raw_host"; then
        printf '[WP07] NGC generate-records split=%s candidate=%s\n' "$split_rel" "$candidate_id"
        run_in_ngc "$host_model_dir" generate-records \
            --run-manifest "/run/$split_rel/run.json" \
            --expected-run-sha256 "$run_sha" \
            --expected-prompt-contexts "/run/$split_rel/prompts.json" \
            --expected-prompt-contexts-sha256 "$prompts_sha" \
            --candidate-id "$candidate_id" \
            --model /models/active \
            --backend-version "$BACKEND_VERSION" \
            --chunk-size "$CHUNK_SIZE" \
            "${vram_args[@]}" \
            --output-jsonl "/run/$out_dir_rel/${candidate_id}.jsonl" \
            --telemetry-out "/run/$out_dir_rel/${candidate_id}.telemetry.json"
        rm -f "$graded_host" "$summary_host"
    else
        printf '[WP07] Reusing completed raw records: %s\n' "$raw_host"
    fi

    if ! graded_cache_matches "$RUN_DIR/$split_rel/run.json" "$run_sha" "$candidate_id" "$graded_host" "$summary_host"; then
        printf '[WP07] CPU grade-records split=%s candidate=%s\n' "$split_rel" "$candidate_id"
        local grade_args=(
            grade-records
            --run-manifest "$RUN_DIR/$split_rel/run.json"
            --expected-run-sha256 "$run_sha"
            --expected-prompt-contexts "$RUN_DIR/$split_rel/prompts.json"
            --expected-prompt-contexts-sha256 "$prompts_sha"
            --candidate-id "$candidate_id"
            --generations "$raw_host"
            --output-jsonl "$graded_host"
            --summary-out "$summary_host"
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
        run_cpu_cli "${grade_args[@]}"
    else
        printf '[WP07] Reusing verified graded records: %s\n' "$graded_host"
    fi
}

measure_clean_ppl_for_model() {
    local host_model_dir=$1
    local candidate_id=$2
    if [[ "$MEASURE_PPL" != "1" ]]; then
        return 0
    fi
    mkdir -p "$PPL_OUT_DIR"
    local clean_sha clean_prompts_sha
    clean_sha=$(read_json_field "$CLEAN_RECEIPT" "artifact.run_sha256")
    clean_prompts_sha=$(read_json_field "$CLEAN_RECEIPT" "artifact.prompts_sha256")
    local ppl_host="$PPL_OUT_DIR/${candidate_id}.perplexity.json"
    if perplexity_cache_matches "$ppl_host" "$clean_sha"; then
        printf '[WP07] Reusing verified clean perplexity receipt: %s\n' "$ppl_host"
        return 0
    fi
    printf '[WP07] NGC measure-perplexity candidate=%s\n' "$candidate_id"
    run_in_ngc "$host_model_dir" measure-perplexity \
        --run-manifest /run/clean_reference/run.json \
        --expected-run-sha256 "$clean_sha" \
        --expected-prompt-contexts /run/clean_reference/prompts.json \
        --expected-prompt-contexts-sha256 "$clean_prompts_sha" \
        --model /models/active \
        --envelope profile \
        --device cuda \
        --output-json "/run/perplexity/${candidate_id}.perplexity.json"
}

stage_prepare() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    mkdir -p "$DATA_DIR" "$SPLITS_DIR" "$CLEAN_DIR"

    printf '[WP07 Stage 0] Exporting MIT GSM8K train JSONL -> %s\n' "$GSM8K_TRAIN_JSONL"
    local export_args=(
        export-gsm8k
        --output-jsonl "$GSM8K_TRAIN_JSONL"
        --split train
        --source-mode "$GSM8K_SOURCE_MODE"
        --receipt-out "$EXPORT_RECEIPT"
    )
    if [[ -n "$LOCAL_GSM8K_TRAIN_SOURCE" ]]; then
        export_args+=(--local-source "$LOCAL_GSM8K_TRAIN_SOURCE")
    fi
    run_cpu_cli "${export_args[@]}"

    local git_commit profile
    git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || printf '%040d' 0)
    profile=$(profile_for_engine)

    printf '[WP07 Stage 0] Freezing disjoint train splits (diag=%s dev=%s conf=%s, samples=%s)\n' \
        "$DIAG_COUNT" "$DEV_COUNT" "$CONF_COUNT" "$SAMPLES_PER_ITEM"
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cpu_cli prepare-gsm8k \
        --mode train-splits \
        --input-jsonl "$GSM8K_TRAIN_JSONL" \
        --output-dir "$SPLITS_DIR" \
        --tokenizer "$BASE_MODEL_DIR" \
        --diagnostic-count "$DIAG_COUNT" \
        --development-count "$DEV_COUNT" \
        --confirmation-count "$CONF_COUNT" \
        --samples-per-item "$SAMPLES_PER_ITEM" \
        --seed "$SEED" \
        --backend-version "$BACKEND_VERSION" \
        --git-commit "$git_commit"

    printf '[WP07 Stage 0] Freezing built-in 32-item MIT clean preservation corpus (quarantined)\n'
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 run_cpu_cli prepare-clean-corpus \
        --builtin-mit-corpus \
        --output-dir "$CLEAN_DIR" \
        --tokenizer "$BASE_MODEL_DIR" \
        --quarantined-run-manifest "$SPLITS_DIR/diagnostic/run.json" \
        --quarantined-run-manifest "$SPLITS_DIR/development/run.json" \
        --quarantined-run-manifest "$SPLITS_DIR/confirmation/run.json" \
        --backend-version "$BACKEND_VERSION" \
        --git-commit "$git_commit"

    local budget_args=(
        write-discovery-budget
        --train-splits-receipt "$SPLITS_RECEIPT"
        --clean-corpus-receipt "$CLEAN_RECEIPT"
        --export-receipt "$EXPORT_RECEIPT"
        --output-json "$BUDGET_CONTRACT"
        --alphas "$ALPHAS"
        --top-k-matrices "$TOP_K_MATRICES"
        --top-k-columns "$TOP_K_COLUMNS"
        --control-seed "$CONTROL_SEED"
        --devcontainer-json "$profile"
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --cleanup-policy "$CLEANUP_POLICY"
        --max-wall-minutes-per-arm "$MAX_WALL_MIN"
        --max-disk-gib "$MAX_DISK_GIB"
        --retention-dir "$RUN_DIR"
    )
    if [[ "$INCLUDE_CONTROLS" != "1" ]]; then
        budget_args+=(--no-norm-matched-controls)
    fi
    if [[ "$ENFORCE_EAGER" != "1" ]]; then
        budget_args+=(--no-enforce-eager)
    fi
    printf '[WP07 Stage 0] Writing prospective WP05-WP07 budget contract -> %s\n' "$BUDGET_CONTRACT"
    run_cpu_cli "${budget_args[@]}"
}

stage_admit() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    maybe_run_doctor
    local vram_args=(--gpu-memory-utilization "$GPU_MEM_UTIL")
    if [[ "$ENFORCE_EAGER" == "1" ]]; then
        vram_args+=(--enforce-eager)
    fi
    printf '[WP07 Stage 1a] Running NGC runtime admission on immutable base checkpoint\n'
    run_in_ngc "$BASE_MODEL_DIR" admit-runtime \
        --checkpoint /models/active \
        "${vram_args[@]}" \
        --output-json /run/admission_receipt.json
}

stage_localize() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_file "splits receipt" "$SPLITS_RECEIPT"
    require_file "budget contract" "$BUDGET_CONTRACT"
    maybe_run_doctor
    ensure_admitted

    local diag_sha diag_prompts_sha
    diag_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.diagnostic.run_sha256")
    diag_prompts_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.diagnostic.prompts_sha256")

    generate_and_grade_split "splits/diagnostic" "$diag_sha" "$diag_prompts_sha" "$BASE_MODEL_DIR" "base" "diag"

    if [[ -s "$TRIAL_RECEIPT" ]]; then
        printf '[WP07 Stage 1b] Reusing existing trial grid receipt: %s\n' "$TRIAL_RECEIPT"
        return 0
    fi

    local loc_args=(
        localize-candidates
        --diagnostic-run-manifest /run/splits/diagnostic/run.json
        --expected-diagnostic-run-sha256 "$diag_sha"
        --diagnostic-generations /run/diag/base.graded.jsonl
        --diagnostic-candidate-id base
        --expected-prompt-contexts /run/splits/diagnostic/prompts.json
        --expected-prompt-contexts-sha256 "$diag_prompts_sha"
        --model /models/active
        --output-dir /run/trial_grid
        --alphas "$ALPHAS"
        --top-k-matrices "$TOP_K_MATRICES"
        --top-k-columns "$TOP_K_COLUMNS"
        --control-seed "$CONTROL_SEED"
        --envelope profile
        --device "$LOCALIZE_DEVICE"
        --dev-generations-dir "$DEV_OUT_DIR"
    )
    if [[ "$INCLUDE_CONTROLS" != "1" ]]; then
        loc_args+=(--no-norm-matched-controls)
    fi
    printf '[WP07 Stage 1b] Running NGC localize-candidates -> %s\n' "$TRIAL_GRID_DIR"
    run_in_ngc "$BASE_MODEL_DIR" "${loc_args[@]}"

    local outcome
    outcome=$(read_json_field "$TRIAL_RECEIPT" "outcome")
    printf '[WP07 Stage 1b] Localization outcome: %s\n' "$outcome"
    if [[ "$outcome" != "materialized" ]]; then
        printf '[WP07] Localization abstained cleanly; building summary and halting.\n'
        build_consolidated_summary
    fi
}

list_trial_arms() {
    "$CPU_PYTHON" - "$TRIAL_RECEIPT" <<'PY'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
for cand in data.get("candidates", []):
    print(f"{cand['candidate_id']}|{cand['arm']}")
PY
}

prune_single_arm() {
    local cand_id=$1
    local protect_id=${2:-}
    local trial_dir="$TRIAL_GRID_DIR/trials/$cand_id"
    if [[ ! -d "$trial_dir" ]]; then
        return 0
    fi
    local prune_args=(
        prune-trial-checkpoint
        --trial-dir "$trial_dir"
        --require-evidence "$DEV_OUT_DIR/${cand_id}.jsonl"
        --require-evidence "$DEV_OUT_DIR/${cand_id}.telemetry.json"
        --require-evidence "$DEV_OUT_DIR/${cand_id}.graded.jsonl"
        --require-evidence "$DEV_OUT_DIR/${cand_id}.graded.summary.json"
    )
    if [[ "$MEASURE_PPL" == "1" ]]; then
        prune_args+=(--require-evidence "$PPL_OUT_DIR/${cand_id}.perplexity.json")
    fi
    if [[ -n "$protect_id" ]]; then
        prune_args+=(--protect-candidate-id "$protect_id")
    fi
    run_cpu_cli "${prune_args[@]}" >/dev/null
}

stage_evaluate_dev() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_file "splits receipt" "$SPLITS_RECEIPT"
    require_file "clean receipt" "$CLEAN_RECEIPT"
    require_file "trial receipt" "$TRIAL_RECEIPT"
    maybe_run_doctor
    ensure_admitted

    local loc_outcome
    loc_outcome=$(read_json_field "$TRIAL_RECEIPT" "outcome")
    if [[ "$loc_outcome" != "materialized" ]]; then
        printf '[WP07 Stage 2] Localization abstained (%s); nothing to evaluate on development.\n' "$loc_outcome"
        return 0
    fi

    local dev_sha dev_prompts_sha
    dev_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.development.run_sha256")
    dev_prompts_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.development.prompts_sha256")

    # Evaluate immutable baseline once
    generate_and_grade_split "splits/development" "$dev_sha" "$dev_prompts_sha" "$BASE_MODEL_DIR" "base" "dev"
    measure_clean_ppl_for_model "$BASE_MODEL_DIR" "base"

    local line cand_id arm ckpt_dir
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        cand_id=${line%%|*}
        arm=${line#*|}
        ckpt_dir="$TRIAL_GRID_DIR/trials/$cand_id"
        if [[ ! -d "$ckpt_dir" ]]; then
            printf 'ERROR: Missing trial checkpoint directory for %s: %s\n' "$cand_id" "$ckpt_dir" >&2
            exit 1
        fi
        generate_and_grade_split "splits/development" "$dev_sha" "$dev_prompts_sha" "$ckpt_dir" "$cand_id" "dev"
        measure_clean_ppl_for_model "$ckpt_dir" "$cand_id"
        if [[ "$CLEANUP_POLICY" == "prune_controls_immediately" && "$arm" != "targeted" ]]; then
            printf '[WP07 Stage 2] Pruning verified control trial shards: %s\n' "$cand_id"
            prune_single_arm "$cand_id"
        fi
    done < <(list_trial_arms)
}

stage_select() {
    require_file "splits receipt" "$SPLITS_RECEIPT"
    require_file "clean receipt" "$CLEAN_RECEIPT"
    require_file "trial receipt" "$TRIAL_RECEIPT"

    local loc_outcome
    loc_outcome=$(read_json_field "$TRIAL_RECEIPT" "outcome")
    if [[ "$loc_outcome" != "materialized" ]]; then
        printf '[WP07 Stage 3] Localization abstained (%s); skipping development selection.\n' "$loc_outcome"
        build_consolidated_summary
        return 0
    fi

    local dev_sha dev_prompts_sha clean_sha
    dev_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.development.run_sha256")
    dev_prompts_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.development.prompts_sha256")
    clean_sha=$(read_json_field "$CLEAN_RECEIPT" "artifact.run_sha256")

    local asm_args=(
        assemble-dev-candidates
        --trial-receipt "$TRIAL_RECEIPT"
        --dev-generations-dir "$DEV_OUT_DIR"
        --output-json "$DEV_CANDIDATES_JSON"
    )
    if [[ "$MEASURE_PPL" == "1" ]]; then
        asm_args+=(
            --perplexity-dir "$PPL_OUT_DIR"
            --require-clean-perplexity
            --expected-clean-run-sha256 "$clean_sha"
        )
    fi
    printf '[WP07 Stage 3] Assembling verified development candidate manifest -> %s\n' "$DEV_CANDIDATES_JSON"
    run_cpu_cli "${asm_args[@]}"

    local sel_args=(
        select-development
        --run-manifest "$SPLITS_DIR/development/run.json"
        --expected-run-sha256 "$dev_sha"
        --baseline-candidate-id base
        --baseline-generations "$DEV_OUT_DIR/base.graded.jsonl"
        --candidates-json "$DEV_CANDIDATES_JSON"
        --expected-prompt-contexts "$SPLITS_DIR/development/prompts.json"
        --expected-prompt-contexts-sha256 "$dev_prompts_sha"
        --envelope profile
        --output-json "$SELECTION_JSON"
    )
    if [[ -z "${WHITESPACE_TOKEN_IDS:-}" ]]; then
        sel_args+=(--allow-unavailable-tail-health)
    fi
    if [[ "$MEASURE_PPL" == "1" ]]; then
        local base_ppl
        base_ppl=$(read_json_field "$PPL_OUT_DIR/base.perplexity.json" "clean_perplexity")
        sel_args+=(--baseline-clean-perplexity "$base_ppl" --require-clean-perplexity)
    fi
    printf '[WP07 Stage 3] Running WP07 select-development -> %s\n' "$SELECTION_JSON"
    run_cpu_cli "${sel_args[@]}"

    local conf_sha_for_check
    conf_sha_for_check=$(read_json_field "$SPLITS_RECEIPT" "artifacts.confirmation.run_sha256")
    if [[ -f "$CONFIRMATION_JSON" ]] && ! confirmation_report_matches "$CONFIRMATION_JSON" "$SELECTION_JSON" "$dev_sha" "$conf_sha_for_check" "$clean_sha"; then
        rm -f "$CONFIRMATION_JSON"
    fi

    local cmp_args=(
        compare-causal-controls
        --dev-run-manifest "$SPLITS_DIR/development/run.json"
        --expected-dev-run-sha256 "$dev_sha"
        --baseline-generations "$DEV_OUT_DIR/base.graded.jsonl"
        --baseline-candidate-id base
        --trial-receipt "$TRIAL_RECEIPT"
        --dev-generations-dir "$DEV_OUT_DIR"
        --expected-prompt-contexts "$SPLITS_DIR/development/prompts.json"
        --expected-prompt-contexts-sha256 "$dev_prompts_sha"
        --selection-artifact "$SELECTION_JSON"
        --output-json "$CAUSAL_JSON"
        --output-md "$CAUSAL_MD"
        --envelope profile
    )
    if [[ "$MEASURE_PPL" == "1" ]]; then
        cmp_args+=(
            --perplexity-dir "$PPL_OUT_DIR"
            --baseline-perplexity "$PPL_OUT_DIR/base.perplexity.json"
            --expected-clean-run-sha256 "$clean_sha"
        )
    fi
    printf '[WP07 Stage 3] Running WP06/WP07 causal control specificity report -> %s\n' "$CAUSAL_MD"
    run_cpu_cli "${cmp_args[@]}"

    if [[ "$CLEANUP_POLICY" != "keep_all" ]]; then
        local winner_id
        winner_id=$(read_json_field "$SELECTION_JSON" "selected_candidate_id")
        local line cand_id
        while IFS= read -r line; do
            [[ -z "$line" ]] && continue
            cand_id=${line%%|*}
            prune_single_arm "$cand_id" "$winner_id"
        done < <(list_trial_arms)
    fi

    build_consolidated_summary
}

stage_confirm() {
    require_dir "BASE_MODEL_DIR" "$BASE_MODEL_DIR"
    require_file "splits receipt" "$SPLITS_RECEIPT"
    require_file "clean receipt" "$CLEAN_RECEIPT"
    require_file "selection artifact" "$SELECTION_JSON"
    maybe_run_doctor
    ensure_admitted

    local sel_outcome
    sel_outcome=$(read_json_field "$SELECTION_JSON" "outcome")
    if [[ "$sel_outcome" != "selected" ]]; then
        rm -f "$CONFIRMATION_JSON"
        printf '[WP07 Stage 4] Development selection outcome=%s; confirmation holdout remains untouched.\n' "$sel_outcome"
        build_consolidated_summary
        return 0
    fi

    local winner_id sel_sha dev_sha conf_sha conf_prompts_sha clean_sha clean_prompts_sha
    winner_id=$(read_json_field "$SELECTION_JSON" "selected_candidate_id")
    sel_sha=$(read_json_field "$SELECTION_JSON" "artifact_sha256")
    dev_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.development.run_sha256")
    conf_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.confirmation.run_sha256")
    conf_prompts_sha=$(read_json_field "$SPLITS_RECEIPT" "artifacts.confirmation.prompts_sha256")
    clean_sha=$(read_json_field "$CLEAN_RECEIPT" "artifact.run_sha256")
    clean_prompts_sha=$(read_json_field "$CLEAN_RECEIPT" "artifact.prompts_sha256")

    local winner_ckpt="$TRIAL_GRID_DIR/trials/$winner_id"
    require_dir "selected winner checkpoint" "$winner_ckpt"

    generate_and_grade_split "splits/confirmation" "$conf_sha" "$conf_prompts_sha" "$BASE_MODEL_DIR" "base" "confirm"
    generate_and_grade_split "splits/confirmation" "$conf_sha" "$conf_prompts_sha" "$winner_ckpt" "$winner_id" "confirm"
    generate_and_grade_split "clean_reference" "$clean_sha" "$clean_prompts_sha" "$BASE_MODEL_DIR" "base" "confirm_clean"
    generate_and_grade_split "clean_reference" "$clean_sha" "$clean_prompts_sha" "$winner_ckpt" "$winner_id" "confirm_clean"

    local conf_args=(
        confirm-repair
        --selection-artifact "$SELECTION_JSON"
        --expected-selection-sha256 "$sel_sha"
        --development-run-manifest "$SPLITS_DIR/development/run.json"
        --expected-development-run-sha256 "$dev_sha"
        --confirmation-run-manifest "$SPLITS_DIR/confirmation/run.json"
        --expected-confirmation-run-sha256 "$conf_sha"
        --confirmation-baseline-generations "$CONF_OUT_DIR/base.graded.jsonl"
        --confirmation-candidate-generations "$CONF_OUT_DIR/${winner_id}.graded.jsonl"
        --confirmation-prompt-contexts "$SPLITS_DIR/confirmation/prompts.json"
        --confirmation-prompt-contexts-sha256 "$conf_prompts_sha"
        --clean-run-manifest "$CLEAN_DIR/run.json"
        --expected-clean-run-sha256 "$clean_sha"
        --clean-baseline-generations "$RUN_DIR/confirm_clean/base.graded.jsonl"
        --clean-candidate-generations "$RUN_DIR/confirm_clean/${winner_id}.graded.jsonl"
        --clean-prompt-contexts "$CLEAN_DIR/prompts.json"
        --clean-prompt-contexts-sha256 "$clean_prompts_sha"
        --min-problems "$CONF_COUNT"
        --envelope profile
        --output-json "$CONFIRMATION_JSON"
    )
    if [[ -z "${WHITESPACE_TOKEN_IDS:-}" ]]; then
        conf_args+=(--allow-unavailable-tail-health)
    fi
    if [[ "$MEASURE_PPL" == "1" ]]; then
        local base_ppl winner_ppl
        base_ppl=$(read_json_field "$PPL_OUT_DIR/base.perplexity.json" "clean_perplexity")
        winner_ppl=$(read_json_field "$PPL_OUT_DIR/${winner_id}.perplexity.json" "clean_perplexity")
        conf_args+=(
            --baseline-clean-perplexity "$base_ppl"
            --candidate-clean-perplexity "$winner_ppl"
            --require-clean-perplexity
        )
    fi
    printf '[WP07 Stage 4] Running WP07 confirm-repair -> %s\n' "$CONFIRMATION_JSON"
    run_cpu_cli "${conf_args[@]}"

    if [[ "$CLEANUP_POLICY" != "keep_all" ]]; then
        printf '[WP07 Stage 4] Pruning unvalidated winner trial shards after confirmation receipt\n'
        prune_single_arm "$winner_id" ""
    fi

    build_consolidated_summary
}

stage_prune() {
    require_file "trial receipt" "$TRIAL_RECEIPT"
    local protect_id=""
    local b_dev_sha="" b_conf_sha="" b_clean_sha=""
    if [[ -f "$BUDGET_CONTRACT" ]]; then
        b_dev_sha=$(read_json_field "$BUDGET_CONTRACT" "development_run_sha256" 2>/dev/null || printf '')
        b_conf_sha=$(read_json_field "$BUDGET_CONTRACT" "confirmation_run_sha256" 2>/dev/null || printf '')
        b_clean_sha=$(read_json_field "$BUDGET_CONTRACT" "clean_run_sha256" 2>/dev/null || printf '')
    fi
    if [[ -f "$SELECTION_JSON" ]] && ! confirmation_report_matches "$CONFIRMATION_JSON" "$SELECTION_JSON" "$b_dev_sha" "$b_conf_sha" "$b_clean_sha"; then
        protect_id=$(read_json_field "$SELECTION_JSON" "selected_candidate_id")
    fi
    local line cand_id
    while IFS= read -r line; do
        [[ -z "$line" ]] && continue
        cand_id=${line%%|*}
        prune_single_arm "$cand_id" "$protect_id"
    done < <(list_trial_arms)
    build_consolidated_summary
}

build_consolidated_summary() {
    if [[ ! -f "$BUDGET_CONTRACT" || ! -f "$TRIAL_RECEIPT" ]]; then
        return 0
    fi
    local b_dev_sha b_conf_sha b_clean_sha
    b_dev_sha=$(read_json_field "$BUDGET_CONTRACT" "development_run_sha256" 2>/dev/null || printf '')
    b_conf_sha=$(read_json_field "$BUDGET_CONTRACT" "confirmation_run_sha256" 2>/dev/null || printf '')
    b_clean_sha=$(read_json_field "$BUDGET_CONTRACT" "clean_run_sha256" 2>/dev/null || printf '')
    local sum_args=(
        summarize-discovery
        --budget-contract "$BUDGET_CONTRACT"
        --trial-receipt "$TRIAL_RECEIPT"
        --output-json "$SUMMARY_JSON"
        --output-md "$SUMMARY_MD"
    )
    [[ -f "$ADMISSION_RECEIPT_PATH" ]] && sum_args+=(--admission-receipt "$ADMISSION_RECEIPT_PATH")
    [[ -f "$CAUSAL_JSON" ]] && sum_args+=(--causal-report "$CAUSAL_JSON")
    [[ -f "$SELECTION_JSON" ]] && sum_args+=(--selection-artifact "$SELECTION_JSON")
    if confirmation_report_matches "$CONFIRMATION_JSON" "$SELECTION_JSON" "$b_dev_sha" "$b_conf_sha" "$b_clean_sha"; then
        sum_args+=(--confirmation-report "$CONFIRMATION_JSON")
    fi

    local f
    while IFS= read -r f; do
        [[ -n "$f" ]] && sum_args+=(--telemetry "$f")
    done < <(find "$RUN_DIR" -maxdepth 2 -type f -name '*.telemetry.json' 2>/dev/null | sort)

    while IFS= read -r f; do
        [[ -n "$f" ]] && sum_args+=(--pruned-receipt "$f")
    done < <(find "$TRIAL_GRID_DIR/trials" -maxdepth 2 -type f -name 'pruned_receipt.json' 2>/dev/null | sort)

    run_cpu_cli "${sum_args[@]}" >/dev/null
    printf '[WP07] Updated consolidated summary -> %s\n' "$SUMMARY_MD"
}

stage_status() {
    printf 'WP05-WP07 Discovery Directory: %s\n' "$RUN_DIR"
    local pairs=(
        "Stage 0 MIT GSM8K Train JSONL|$GSM8K_TRAIN_JSONL"
        "Stage 0 Disjoint Splits Receipt|$SPLITS_RECEIPT"
        "Stage 0 Clean Corpus Receipt|$CLEAN_RECEIPT"
        "Stage 0 WP07 Budget Contract|$BUDGET_CONTRACT"
        "Stage 1a NGC Admission Receipt|$ADMISSION_RECEIPT_PATH"
        "Stage 1b Trial Grid Receipt|$TRIAL_RECEIPT"
        "Stage 3 Dev Candidates JSON|$DEV_CANDIDATES_JSON"
        "Stage 3 Selection Artifact|$SELECTION_JSON"
        "Stage 3 Causal Controls MD|$CAUSAL_MD"
        "Stage 4 Confirmation Report|$CONFIRMATION_JSON"
        "Consolidated Summary MD|$SUMMARY_MD"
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
        printf '  [%-7s] %-32s %s\n' "$state" "$label" "$path"
    done
    if [[ -d "$TRIAL_GRID_DIR/trials" ]]; then
        local shards_left pruned_count
        shards_left=$(find "$TRIAL_GRID_DIR/trials" -maxdepth 2 -type f -name '*.safetensors' 2>/dev/null | wc -l | tr -d ' ')
        pruned_count=$(find "$TRIAL_GRID_DIR/trials" -maxdepth 2 -type f -name 'pruned_receipt.json' 2>/dev/null | wc -l | tr -d ' ')
        printf '  Trial shards currently on disk: %s (pruned arms: %s)\n' "$shards_left" "$pruned_count"
    fi
}

case "${1:-}" in
    doctor) stage_doctor ;;
    prepare) stage_prepare ;;
    admit) stage_admit ;;
    localize) stage_localize ;;
    evaluate-dev) stage_evaluate_dev ;;
    select) stage_select ;;
    confirm) stage_confirm ;;
    prune) stage_prune ;;
    all)
        stage_prepare
        if [[ ! -f "$ADMISSION_RECEIPT_PATH" && -z "$ADMISSION_RECEIPT_OVERRIDE" ]]; then
            stage_admit
        fi
        stage_localize
        stage_evaluate_dev
        stage_select
        stage_confirm
        ;;
    status) stage_status ;;
    *) usage ;;
esac
