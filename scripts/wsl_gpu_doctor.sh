#!/usr/bin/env bash
set -euo pipefail

# Read-only WSL2 / Linux RTX A3000 preflight doctor for llm-loop-fix GPU workflows.
# Verifies container engine health, cached digest-pinned NGC image (never pulls),
# GPU VRAM headroom, Podman CDI mapping, disk headroom, local checkpoint integrity,
# and locked CPU grading dependencies before launching long GPU runs.

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)

ENGINE=${ENGINE:-podman}
CPU_PYTHON=${CPU_PYTHON:-python3}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-}
OUTPUT_DIR=${OUTPUT_DIR:-$REPO_ROOT/.runs}
MIN_FREE_GIB=${MIN_FREE_GIB:-12}
MIN_FREE_VRAM_MIB=${MIN_FREE_VRAM_MIB:-8000}

usage() {
    local code=${1:-2}
    cat <<'EOF' >&2
Usage: scripts/wsl_gpu_doctor.sh [options]

Options:
  --engine <podman|docker>   Container engine to inspect (default: podman)
  --cpu-python <path>        Locked CPU Python interpreter (default: python3)
  --base-model <dir>         Optional local base checkpoint directory to validate
  --output-dir <dir>         Target .runs output path for disk-space check (default: .runs)
  --min-free-gib <int>       Minimum recommended free disk GiB (default: 12)
  --min-free-vram-mib <int>  Minimum free GPU VRAM MiB warning threshold (default: 8000)
  -h, --help                 Show this help message
EOF
    exit "$code"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine) ENGINE=${2:-}; shift 2 ;;
        --cpu-python) CPU_PYTHON=${2:-}; shift 2 ;;
        --base-model) BASE_MODEL_DIR=${2:-}; shift 2 ;;
        --output-dir) OUTPUT_DIR=${2:-}; shift 2 ;;
        --min-free-gib) MIN_FREE_GIB=${2:-}; shift 2 ;;
        --min-free-vram-mib) MIN_FREE_VRAM_MIB=${2:-}; shift 2 ;;
        -h|--help) usage 0 ;;
        *)
            printf 'ERROR: Unknown option: %s\n' "$1" >&2
            usage 2
            ;;
    esac
done

PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

report_pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf '[PASS] %-26s %s\n' "$1" "$2"
}

report_warn() {
    WARN_COUNT=$((WARN_COUNT + 1))
    printf '[WARN] %-26s %s\n' "$1" "$2"
}

report_fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf '[FAIL] %-26s %s\n' "$1" "$2"
}

printf '=== llm-loop-fix WSL2 / RTX A3000 Preflight Doctor ===\n'

# 1. Host / WSL2 environment
kernel_rel=$(uname -r 2>/dev/null || printf 'unknown')
if [[ "$kernel_rel" == *WSL* || "$kernel_rel" == *microsoft* ]]; then
    report_pass "Host Environment" "WSL2 kernel detected ($kernel_rel)"
else
    report_pass "Host Environment" "Linux kernel ($kernel_rel)"
fi

# 2. Container engine & responsiveness
profile_json=""
case "$ENGINE" in
    podman) profile_json="$REPO_ROOT/.devcontainer/gpu-ngc-podman/devcontainer.json" ;;
    docker) profile_json="$REPO_ROOT/.devcontainer/gpu-ngc/devcontainer.json" ;;
    *)
        report_fail "Container Engine" "Unsupported ENGINE=$ENGINE (expected podman or docker)"
        ;;
esac

if [[ -n "$profile_json" ]]; then
    if ! command -v "$ENGINE" >/dev/null 2>&1; then
        report_fail "Container Engine" "$ENGINE not found on PATH"
    elif timeout 10s "$ENGINE" info >/dev/null 2>&1; then
        report_pass "Container Engine" "$ENGINE responsive"
    else
        report_fail "Container Engine" "$ENGINE info timed out or failed (check WSL2 podman/docker daemon)"
    fi
fi

# 3. Digest-pinned NGC image cache (strictly offline, never pulls)
pinned_image=""
if [[ -n "$profile_json" && -f "$profile_json" ]]; then
    if pinned_image=$("$CPU_PYTHON" - "$REPO_ROOT/src" "$profile_json" <<'PY' 2>/dev/null
import sys
sys.path.insert(0, sys.argv[1])
from llm_loop_fix.pilot import read_pinned_ngc_image
print(read_pinned_ngc_image(sys.argv[2]))
PY
    ); then
        if command -v "$ENGINE" >/dev/null 2>&1 && "$ENGINE" image inspect --format '{{.Os}}/{{.Architecture}}' "$pinned_image" >/dev/null 2>&1; then
            report_pass "Cached NGC Image" "$pinned_image"
        else
            report_fail "Cached NGC Image" "Not cached locally in $ENGINE: $pinned_image (pull manually before offline runs)"
        fi
    else
        report_fail "Cached NGC Image" "Could not parse pinned NGC image from $profile_json"
    fi
fi

# 4. Podman CDI spec check (WSL2 NVIDIA GPU passthrough)
if [[ "$ENGINE" == "podman" ]]; then
    if [[ -f /etc/cdi/nvidia.yaml || -f /var/run/cdi/nvidia.yaml ]]; then
        report_pass "Podman NVIDIA CDI" "CDI spec present"
    else
        report_warn "Podman NVIDIA CDI" "No /etc/cdi/nvidia.yaml found (run: sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml)"
    fi
fi

# 5. GPU visibility and VRAM headroom
if command -v nvidia-smi >/dev/null 2>&1; then
    gpu_line=$(nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)
    if [[ -n "$gpu_line" ]]; then
        IFS=',' read -r gpu_name mem_total mem_used mem_free <<<"$gpu_line"
        gpu_name=${gpu_name#"${gpu_name%%[![:space:]]*}"}
        mem_total=${mem_total// /}
        mem_used=${mem_used// /}
        mem_free=${mem_free// /}
        if [[ "$mem_free" =~ ^[0-9]+$ ]] && (( mem_free >= MIN_FREE_VRAM_MIB )); then
            report_pass "GPU & VRAM Headroom" "$gpu_name (${mem_free}/${mem_total} MiB free, ${mem_used} MiB used)"
        else
            report_warn "GPU & VRAM Headroom" "$gpu_name has only ${mem_free} MiB free (< ${MIN_FREE_VRAM_MIB} MiB); close GPU apps or lower GPU_MEM_UTIL"
        fi
    else
        report_fail "GPU & VRAM Headroom" "nvidia-smi returned no GPU rows"
    fi
else
    report_fail "GPU & VRAM Headroom" "nvidia-smi not found on host"
fi

# 6. Disk headroom on target output mount
probe_dir="$OUTPUT_DIR"
while [[ ! -d "$probe_dir" && "$probe_dir" != "/" ]]; do
    probe_dir=$(dirname -- "$probe_dir")
done
avail_kib=$(df -Pk "$probe_dir" 2>/dev/null | awk 'NR==2 {print $4}')
if [[ "${avail_kib:-}" =~ ^[0-9]+$ ]]; then
    avail_gib=$(( avail_kib / 1048576 ))
    if (( avail_gib >= MIN_FREE_GIB )); then
        report_pass "Disk Headroom" "${avail_gib} GiB free on $probe_dir (min ${MIN_FREE_GIB} GiB)"
    else
        report_fail "Disk Headroom" "Only ${avail_gib} GiB free on $probe_dir (need >= ${MIN_FREE_GIB} GiB; keep CLEANUP_POLICY=prune_controls_immediately)"
    fi
else
    report_warn "Disk Headroom" "Unable to query free space for $probe_dir"
fi

# 7. Base checkpoint integrity (when supplied)
if [[ -n "$BASE_MODEL_DIR" ]]; then
    if [[ -L "$BASE_MODEL_DIR" || ! -d "$BASE_MODEL_DIR" ]]; then
        report_fail "Base Checkpoint" "Must be a real non-symlink directory: $BASE_MODEL_DIR"
    else
        shard_count=$(find "$BASE_MODEL_DIR" -maxdepth 1 -type f -name '*.safetensors' | wc -l | tr -d ' ')
        if [[ -f "$BASE_MODEL_DIR/config.json" && -f "$BASE_MODEL_DIR/tokenizer_config.json" && "$shard_count" -ge 1 ]]; then
            report_pass "Base Checkpoint" "Valid directory ($shard_count safetensors shard(s), config + tokenizer present)"
        else
            report_fail "Base Checkpoint" "Incomplete directory (config.json, tokenizer_config.json, or *.safetensors missing in $BASE_MODEL_DIR)"
        fi
    fi
else
    report_warn "Base Checkpoint" "BASE_MODEL_DIR not set (pass --base-model to verify local Qwen3.5-0.8B checkpoint)"
fi

# 8. Locked CPU Python environment and math-verify@0.9.0
if ! command -v "$CPU_PYTHON" >/dev/null 2>&1; then
    report_fail "Locked CPU Python" "$CPU_PYTHON not found"
else
    py_check_out=""
    if py_check_out=$(PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$CPU_PYTHON" - <<'PY' 2>&1
import importlib.metadata
import llm_loop_fix

expected = {
    "math-verify": "0.9.0",
    "latex2sympy2-extended": "1.11.0",
    "antlr4-python3-runtime": "4.13.2",
}
missing = []
for pkg, ver in expected.items():
    try:
        got = importlib.metadata.version(pkg)
        if got != ver:
            missing.append(f"{pkg}=={got} (expected {ver})")
    except importlib.metadata.PackageNotFoundError:
        missing.append(f"{pkg} (missing)")
if missing:
    print("WARN:" + ", ".join(missing))
else:
    print("OK:llm_loop_fix + pinned math-verify@0.9.0 ready")
PY
    ); then
        if [[ "$py_check_out" == OK:* ]]; then
            report_pass "Locked CPU Python" "${py_check_out#OK:}"
        else
            report_warn "Locked CPU Python" "${py_check_out#WARN:} (use CPU_PYTHON pointing to your locked CPU venv)"
        fi
    else
        report_fail "Locked CPU Python" "Import failed: $py_check_out"
    fi
fi

printf '=== Summary: %d passed, %d warnings, %d failed ===\n' "$PASS_COUNT" "$WARN_COUNT" "$FAIL_COUNT"
if (( FAIL_COUNT > 0 )); then
    exit 1
fi
