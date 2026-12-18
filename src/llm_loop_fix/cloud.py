"""Container-free environment doctor (Colab/L4/A100/T4/CPU) and Google Drive checkpoint sync.

Pure-Python at import time: heavy ML libraries (`torch`, `transformers`, `vllm`)
are probed lazily so this module works cleanly in minimal CPU and packaging
environments while providing exact hardware capability triage on CUDA hosts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tempfile
from typing import Any, Callable, Literal

from .records import (
    GenerationRecord,
    SampleKey,
    _reject_constant,
    _split_jsonl_lines,
    _unique_object,
    record_from_json,
)
from .runner import (
    QWEN35_EXPECTED_MTP_TENSOR_COUNT,
    QWEN35_EXPECTED_TARGET_DTYPE,
    _default_runtime_env,
    _write_atomic_json,
    inspect_safetensors_checkpoint,
)


READINESS_TIERS: tuple[str, ...] = (
    "native_bf16_ready",
    "t4_exploratory_only",
    "cpu_wiring_only",
)
DOCTOR_MODES: tuple[str, ...] = (
    "any",
    "strict-bf16",
    "t4-exploratory",
    "cpu-wiring",
)

_ALLOWED_SYNC_SUFFIXES: frozenset[str] = frozenset({".json", ".jsonl", ".md", ".txt", ".html"})
_HEAVY_EXCLUDED_SUFFIXES: frozenset[str] = frozenset(
    {".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"}
)
_COMPACT_PATCH_SLICES_FILENAME = "patch_slices.safetensors"
_COMPACT_PATCH_MANIFEST_FILENAME = "validated_patch_manifest.json"
_COMPACT_CVEC_FILENAMES: frozenset[str] = frozenset(
    {"control_vector.gguf", "easysteer_cvec.safetensors"}
)
_COMPACT_CVEC_MANIFEST_FILENAME = "cvec_manifest.json"
_MAX_COMPACT_PATCH_BYTES = 16 * 1048576
_MAX_SYNC_FILE_BYTES = 256 * 1048576
_MAX_SYNC_FILES = 4096


def _probe_optional_dist(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _default_disk_free_bytes(path: Path) -> int:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(os.fspath(probe))
    return int(usage.free)


def _probe_vllm_torch_mismatch(vllm_ver: str | None, torch_ver: str | None) -> str | None:
    if not vllm_ver or not torch_ver:
        return None
    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        installed_torch = Version(torch_ver)
        for req_str in importlib.metadata.requires("vllm") or ():
            req = Requirement(req_str)
            if req.name.lower() == "torch" and (req.marker is None or req.marker.evaluate()):
                if installed_torch not in req.specifier:
                    return (
                        f"vllm=={vllm_ver} requires {req.name}{req.specifier}, "
                        f"but torch=={torch_ver} is installed"
                    )
    except Exception:
        return None
    return None


def _default_env_probe() -> dict[str, Any]:
    env = dict(_default_runtime_env())
    env["math_verify"] = _probe_optional_dist("math-verify")
    env["causal_conv1d"] = _probe_optional_dist("causal-conv1d") or _probe_optional_dist("causal_conv1d")
    env["flash_linear_attention"] = (
        _probe_optional_dist("flash-linear-attention")
        or _probe_optional_dist("flash_linear_attention")
        or _probe_optional_dist("fla")
    )
    env["in_colab"] = bool("COLAB_RELEASE_TAG" in os.environ or Path("/content").is_dir())
    env["vllm_torch_mismatch"] = _probe_vllm_torch_mismatch(env.get("vllm"), env.get("torch"))
    return env


@dataclass(frozen=True)
class EnvironmentDoctorReport:
    """Structured container-free environment readiness report for Colab, cloud GPU, or CPU."""

    required_mode: str
    readiness_tier: str
    mode_satisfied: bool
    strict_bf16_parity_supported: bool
    in_colab: bool
    python_version: str
    packages: dict[str, str | None]
    cuda_available: bool
    device_name: str | None
    cuda_capability: tuple[int, int] | None
    bf16_hardware_supported: bool
    vram_free_gib: float | None
    vram_total_gib: float | None
    output_dir: str
    disk_free_gib: float
    min_free_gib: float
    disk_ok: bool
    drive_dir: str | None
    drive_mounted: bool | None
    base_model_dir: str | None
    base_model_ok: bool | None
    base_model_summary: dict[str, Any] | None
    warnings: tuple[str, ...]
    remediations: tuple[str, ...]
    fp8_hardware_supported: bool = False
    fp8_w8a16_marlin_supported: bool = False
    gpu_count: int = 0
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="environment_doctor_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.cuda_capability is not None:
            payload["cuda_capability"] = list(self.cuda_capability)
        payload["warnings"] = list(self.warnings)
        payload["remediations"] = list(self.remediations)
        return payload


def diagnose_environment(
    *,
    required_mode: Literal["any", "strict-bf16", "t4-exploratory", "cpu-wiring"] = "any",
    output_dir: str | Path = ".runs",
    base_model_dir: str | Path | None = None,
    drive_dir: str | Path | None = None,
    min_free_gib: float = 8.0,
    min_free_vram_gib: float = 7.5,
    output_json_path: str | Path | None = None,
    env_probe_fn: Callable[[], dict[str, Any]] | None = None,
    disk_free_fn: Callable[[Path], int] | None = None,
) -> EnvironmentDoctorReport:
    """Inspect native Python/CUDA/Colab/Drive readiness without requiring Docker or Podman."""
    if required_mode not in DOCTOR_MODES:
        raise ValueError(f"required_mode must be one of {DOCTOR_MODES}")
    if type(min_free_gib) not in (int, float) or isinstance(min_free_gib, bool) or float(min_free_gib) < 0.0:
        raise ValueError("min_free_gib must be a nonnegative number")
    if type(min_free_vram_gib) not in (int, float) or isinstance(min_free_vram_gib, bool) or float(min_free_vram_gib) < 0.0:
        raise ValueError("min_free_vram_gib must be a nonnegative number")

    probe = dict(_default_env_probe() if env_probe_fn is None else env_probe_fn())
    disk_reader = _default_disk_free_bytes if disk_free_fn is None else disk_free_fn

    python_version = str(probe.get("python") or sys.version.split()[0])
    packages: dict[str, str | None] = {
        "torch": probe.get("torch"),
        "transformers": probe.get("transformers"),
        "safetensors": probe.get("safetensors"),
        "vllm": probe.get("vllm"),
        "math_verify": probe.get("math_verify"),
        "causal_conv1d": probe.get("causal_conv1d"),
        "flash_linear_attention": probe.get("flash_linear_attention"),
    }
    in_colab = bool(probe.get("in_colab", False))
    cuda_available = bool(probe.get("cuda_available", False))
    raw_gpu_count = probe.get("gpu_count", 1 if cuda_available else 0)
    gpu_count = int(raw_gpu_count) if (cuda_available and type(raw_gpu_count) is int and raw_gpu_count >= 0) else (1 if cuda_available else 0)
    device_name = str(probe["device_name"]) if probe.get("device_name") else None

    raw_cap = probe.get("cuda_capability")
    cuda_capability: tuple[int, int] | None = None
    if isinstance(raw_cap, (list, tuple)) and len(raw_cap) == 2:
        cuda_capability = (int(raw_cap[0]), int(raw_cap[1]))

    bf16_hw = bool(
        probe.get(
            "bf16_hardware_supported",
            cuda_available and cuda_capability is not None and cuda_capability >= (8, 0),
        )
    )
    fp8_w8a16_marlin = bool(
        probe.get(
            "fp8_w8a16_marlin_supported",
            cuda_available and cuda_capability is not None and cuda_capability >= (8, 0),
        )
    )
    fp8_hw = bool(
        probe.get(
            "fp8_hardware_supported",
            cuda_available and cuda_capability is not None and cuda_capability >= (8, 9),
        )
    )
    vram_free_b = probe.get("vram_free_bytes")
    vram_total_b = probe.get("vram_total_bytes")
    vram_free_gib = round(int(vram_free_b) / (1024 ** 3), 2) if isinstance(vram_free_b, (int, float)) else None
    vram_total_gib = round(int(vram_total_b) / (1024 ** 3), 2) if isinstance(vram_total_b, (int, float)) else None

    warnings: list[str] = []
    remediations: list[str] = []

    raw_vllm_mismatch = probe.get("vllm_torch_mismatch")
    vllm_torch_mismatch = str(raw_vllm_mismatch) if isinstance(raw_vllm_mismatch, str) and raw_vllm_mismatch.strip() else None
    vllm_compatible = packages["vllm"] is not None and vllm_torch_mismatch is None

    if cuda_available and bf16_hw and vllm_compatible:
        readiness_tier = "native_bf16_ready"
    elif cuda_available:
        readiness_tier = "t4_exploratory_only"
    else:
        readiness_tier = "cpu_wiring_only"

    strict_bf16_parity_supported = readiness_tier == "native_bf16_ready"

    if vllm_torch_mismatch is not None:
        warnings.append(f"vLLM/PyTorch ABI mismatch detected: {vllm_torch_mismatch}.")
        remediations.append(
            "Restore vLLM's matching PyTorch wheel and install llm-loop-fix with --no-deps so pyproject.toml's CPU torch pin does not downgrade CUDA PyTorch "
            "(e.g. `pip install --upgrade vllm && pip install --no-deps -e .[evaluation]`)."
        )

    if cuda_available and not bf16_hw:
        cap_label = f"sm_{cuda_capability[0]}{cuda_capability[1]}" if cuda_capability else "unknown sm"
        warnings.append(
            f"GPU '{device_name or 'unknown'}' ({cap_label}) lacks native hardware BF16 (requires sm_80+ such as L4, A100, or RTX A3000)."
        )
        remediations.append(
            "For strict BF16 source reproduction, switch to a Colab L4/A100 or local RTX A3000; "
            "for exploratory runs on T4, use explicit float16 or transformers mode (never labeled strict source_reproduction)."
        )
    elif cuda_available and packages["vllm"] is None:
        warnings.append("CUDA GPU is available, but 'vllm' is not installed in the active Python environment.")
        remediations.append("Install vllm in this CUDA environment for matched WP02a/WP05-WP07 runs, or use --backend transformers for exploratory checks.")
    elif not cuda_available:
        warnings.append("No CUDA GPU detected; only pure-CPU transformers wiring/smoke checks and offline grading/selection are available.")
        remediations.append("Use --backend transformers --device cpu with small max_new_tokens for local pipeline tests, or run on Colab L4/A100/RTX A3000 for real Qwen3.5-0.8B experiments.")

    if cuda_available and vram_free_gib is not None and vram_free_gib < float(min_free_vram_gib):
        warnings.append(
            f"Free GPU VRAM ({vram_free_gib:.2f} GiB) is below recommended threshold ({float(min_free_vram_gib):.2f} GiB)."
        )
        remediations.append("Close other GPU processes or lower --gpu-memory-utilization (e.g. 0.70 with --enforce-eager).")

    if packages["math_verify"] is None:
        warnings.append("math-verify is not installed in the active Python environment; GSM8K grading requires math-verify==0.9.0.")
        remediations.append("Install pinned math-verify==0.9.0 (or grade records in the locked CPU environment).")

    out_path = Path(output_dir)
    disk_free_gib = round(disk_reader(out_path) / (1024 ** 3), 2)
    disk_ok = disk_free_gib >= float(min_free_gib)
    if not disk_ok:
        warnings.append(
            f"Free disk space at '{out_path}' ({disk_free_gib:.2f} GiB) is below minimum ({float(min_free_gib):.2f} GiB)."
        )
        remediations.append("Free local disk space or set CLEANUP_POLICY=prune_controls_immediately.")

    drive_mounted: bool | None = None
    drive_str: str | None = None
    if drive_dir is not None:
        dpath = Path(drive_dir)
        drive_str = os.fspath(dpath)
        if dpath.is_symlink():
            drive_mounted = False
            warnings.append(f"Drive mirror path must not be a symlink: {dpath}")
        else:
            # Check mount root (/content/drive/MyDrive) or existing parent directory
            drive_mounted = dpath.exists() or dpath.parent.exists()
            if not drive_mounted:
                warnings.append(f"Google Drive mirror path is not mounted/accessible: {dpath}")
                remediations.append("In Colab, run: from google.colab import drive; drive.mount('/content/drive')")

    base_model_ok: bool | None = None
    base_model_summary: dict[str, Any] | None = None
    base_model_str: str | None = None
    if base_model_dir is not None:
        bm_path = Path(base_model_dir)
        base_model_str = os.fspath(bm_path)
        if not bm_path.is_dir() or bm_path.is_symlink():
            base_model_ok = False
            warnings.append(f"Base model directory is missing or is a symlink: {bm_path}")
        else:
            missing = [f for f in ("config.json", "tokenizer_config.json") if not (bm_path / f).is_file()]
            try:
                from .moe import inspect_moe_checkpoint_layout, is_checkpoint_mlp_writer_tensor

                tensors = inspect_safetensors_checkpoint(bm_path)
                cfg_obj = None
                cfg_path = bm_path / "config.json"
                if cfg_path.is_file() and not cfg_path.is_symlink():
                    try:
                        cfg_obj = json.loads(cfg_path.read_text(encoding="utf-8"))
                    except (OSError, UnicodeError, ValueError):
                        cfg_obj = None
                mtp_count = sum(1 for k in tensors if k.startswith("mtp."))
                down_dtypes = sorted(
                    {str(meta["dtype"]) for k, meta in tensors.items() if is_checkpoint_mlp_writer_tensor(k)}
                )
                moe_layout = inspect_moe_checkpoint_layout(
                    tensors, cfg_obj if isinstance(cfg_obj, dict) else None
                )
                base_model_summary = {
                    "tensor_count": len(tensors),
                    "mtp_tensor_count": mtp_count,
                    "down_proj_dtypes": down_dtypes,
                    "missing_files": missing,
                    "moe_layout": moe_layout,
                }
                base_model_ok = len(missing) == 0 and len(tensors) > 0
                if missing:
                    warnings.append(f"Base model directory missing files: {', '.join(missing)}")
                if required_mode == "strict-bf16":
                    if mtp_count != QWEN35_EXPECTED_MTP_TENSOR_COUNT:
                        warnings.append(
                            f"Base model MTP tensor count is {mtp_count} (Qwen3.5-0.8B expects {QWEN35_EXPECTED_MTP_TENSOR_COUNT})."
                        )
                    if down_dtypes and any(dt != QWEN35_EXPECTED_TARGET_DTYPE for dt in down_dtypes):
                        warnings.append(
                            f"Base model down_proj stored dtypes {down_dtypes} differ from strict {QWEN35_EXPECTED_TARGET_DTYPE}."
                        )
                if isinstance(cfg_obj, dict) and str(cfg_obj.get("model_type", "")).startswith(("qwen3_5", "qwen4")):
                    tf_ver = packages.get("transformers")
                    if isinstance(tf_ver, str):
                        major_str = tf_ver.split(".", 1)[0]
                        if major_str.isdigit() and int(major_str) < 5:
                            warnings.append(
                                f"Base model declares model_type={cfg_obj.get('model_type')!r}, "
                                f"but installed transformers=={tf_ver} is <5.0 and may not recognize this Qwen family."
                            )
                            remediations.append(
                                "Upgrade transformers>=5.0 (or use a vLLM build compatible with Qwen3.5/Qwen4 / Transformers v5)."
                            )
            except Exception as exc:
                base_model_ok = False
                base_model_summary = {"error": str(exc), "missing_files": missing}
                warnings.append(f"Base model safetensors inspection failed: {exc}")

    # Determine whether the requested mode is satisfied
    common_ok = disk_ok and (base_model_ok is not False) and (drive_mounted is not False)
    if required_mode == "any":
        mode_satisfied = common_ok
    elif required_mode == "strict-bf16":
        mode_satisfied = common_ok and readiness_tier == "native_bf16_ready"
    elif required_mode == "t4-exploratory":
        has_engine = vllm_compatible or (
            packages["vllm"] is None
            and packages["torch"] is not None
            and packages["transformers"] is not None
        )
        mode_satisfied = common_ok and cuda_available and has_engine
    else:  # cpu-wiring
        has_cpu_stack = all(packages[k] is not None for k in ("torch", "transformers", "safetensors"))
        mode_satisfied = common_ok and has_cpu_stack
        if not has_cpu_stack:
            remediations.append("Install torch, transformers, and safetensors for pure-CPU wiring tests.")

    report = EnvironmentDoctorReport(
        required_mode=required_mode,
        readiness_tier=readiness_tier,
        mode_satisfied=mode_satisfied,
        strict_bf16_parity_supported=strict_bf16_parity_supported,
        in_colab=in_colab,
        python_version=python_version,
        packages=packages,
        cuda_available=cuda_available,
        device_name=device_name,
        cuda_capability=cuda_capability,
        bf16_hardware_supported=bf16_hw,
        vram_free_gib=vram_free_gib,
        vram_total_gib=vram_total_gib,
        output_dir=os.fspath(out_path),
        disk_free_gib=disk_free_gib,
        min_free_gib=float(min_free_gib),
        disk_ok=disk_ok,
        drive_dir=drive_str,
        drive_mounted=drive_mounted,
        base_model_dir=base_model_str,
        base_model_ok=base_model_ok,
        base_model_summary=base_model_summary,
        warnings=tuple(warnings),
        remediations=tuple(remediations),
        fp8_hardware_supported=fp8_hw,
        fp8_w8a16_marlin_supported=fp8_w8a16_marlin,
        gpu_count=gpu_count,
    )
    if output_json_path is not None:
        _write_atomic_json(Path(output_json_path), report.to_dict())
    return report


def format_doctor_report(report: EnvironmentDoctorReport) -> str:
    """Render a concise human-readable terminal summary of EnvironmentDoctorReport."""
    banner = {
        "native_bf16_ready": "STRICT BF16 vLLM READY (L4 / A100 / RTX 3090 / RTX A3000)",
        "t4_exploratory_only": "EXPLORATORY CUDA ONLY (T4 / sm<8.0 or missing vLLM)",
        "cpu_wiring_only": "CPU WIRING ONLY (No CUDA GPU)",
    }[report.readiness_tier]
    cap_str = f"sm_{report.cuda_capability[0]}{report.cuda_capability[1]}" if report.cuda_capability else "none"
    vram_str = (
        f"{report.vram_free_gib:.2f}/{report.vram_total_gib:.2f} GiB free"
        if report.vram_free_gib is not None and report.vram_total_gib is not None
        else "n/a"
    )
    lines = [
        f"=== llm-loop-fix Environment Doctor: {banner} ===",
        f"Mode Check     : required={report.required_mode} -> {'PASS' if report.mode_satisfied else 'FAIL'}",
        f"Readiness Tier : {report.readiness_tier} (strict_bf16_parity={report.strict_bf16_parity_supported}, fp8_hw={report.fp8_hardware_supported}, fp8_w8a16={report.fp8_w8a16_marlin_supported})",
        f"Runtime        : Python {report.python_version} | Colab={report.in_colab}",
        f"GPU / CUDA     : available={report.cuda_available} | gpus={report.gpu_count} | device={report.device_name or 'none'} | capability={cap_str} | VRAM={vram_str}",
        f"Packages       : torch={report.packages.get('torch')} | transformers={report.packages.get('transformers')} | vllm={report.packages.get('vllm')} | math-verify={report.packages.get('math_verify')}",
        f"Fast Kernels   : causal_conv1d={report.packages.get('causal_conv1d')} | flash_linear_attention={report.packages.get('flash_linear_attention')}",
        f"Disk Headroom  : {report.disk_free_gib:.2f} GiB free at {report.output_dir} (min {report.min_free_gib:.2f} GiB -> {'OK' if report.disk_ok else 'LOW'})",
    ]
    if report.drive_dir is not None:
        lines.append(f"Drive Mirror   : {report.drive_dir} (accessible={report.drive_mounted})")
    if report.base_model_dir is not None:
        lines.append(f"Base Model     : {report.base_model_dir} (ok={report.base_model_ok})")
    if report.warnings:
        lines.append("Warnings:")
        for w in report.warnings:
            lines.append(f"  - {w}")
    if report.remediations:
        lines.append("Next Steps:")
        for r in report.remediations:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def _sha256_regular_file(path: Path, max_bytes: int) -> tuple[str, int, bytes]:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Checkpoint sync requires regular non-symlink files: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds sync size cap ({max_bytes} bytes): {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"File exceeds sync size cap ({max_bytes} bytes): {path}")
    return hashlib.sha256(data).hexdigest(), len(data), data


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink during checkpoint sync: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=os.fspath(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


@dataclass(frozen=True)
class CheckpointSyncReceipt:
    """Verification receipt emitted after hydrating or mirroring compact run checkpoints."""

    direction: Literal["hydrate", "mirror"]
    source_dir: str
    destination_dir: str
    copied_files: tuple[dict[str, Any], ...]
    unchanged_files: tuple[str, ...]
    skipped_heavy_files: tuple[str, ...]
    skipped_other_files: tuple[str, ...]
    copied_bytes: int
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="checkpoint_sync_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["copied_files"] = list(self.copied_files)
        payload["unchanged_files"] = list(self.unchanged_files)
        payload["skipped_heavy_files"] = list(self.skipped_heavy_files)
        payload["skipped_other_files"] = list(self.skipped_other_files)
        return payload


_JSONL_IDENTITY_FIELDS: tuple[str, ...] = (
    "record_type",
    "experiment_id",
    "candidate_id",
    "profile_id",
    "run_sha256",
)


def _local_jsonl_is_valid_extension(src_data: bytes, dst_data: bytes) -> bool:
    """Return True only when ``dst_data`` is a strict, identity-bound extension of ``src_data``.

    Protects genuinely newer resumable checkpoints during ``hydrate`` while
    allowing stale, cross-run, or malformed-tail local ``.jsonl`` files to be
    overwritten by the valid mirror copy.
    """
    if not src_data or not dst_data.endswith(b"\n"):
        return False
    try:
        src_text = src_data.decode("utf-8")
        dst_text = dst_data.decode("utf-8")
    except UnicodeDecodeError:
        return False

    src_lines = _split_jsonl_lines(src_text)
    dst_lines = _split_jsonl_lines(dst_text)
    if not src_lines or len(dst_lines) <= len(src_lines):
        return False
    if any(not line.strip() for line in src_lines) or any(not line.strip() for line in dst_lines):
        return False
    if dst_lines[: len(src_lines)] != src_lines:
        return False

    parsed_src: list[dict[str, Any]] = []
    parsed_dst: list[dict[str, Any]] = []
    try:
        for line in src_lines:
            obj = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(obj, dict):
                return False
            parsed_src.append(obj)
        parsed_dst.extend(parsed_src)
        for line in dst_lines[len(src_lines) :]:
            obj = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(obj, dict):
                return False
            parsed_dst.append(obj)
    except (ValueError, RecursionError):
        return False

    if any(obj.get("record_type") == "generation" for obj in parsed_src):
        seen_keys: set[SampleKey] = set()
        expected_identity: tuple[str, str, str, bool] | None = None
        try:
            for line in dst_lines:
                record = record_from_json(line)
                if type(record) is not GenerationRecord:
                    return False
                identity = (
                    record.experiment_id,
                    record.candidate_id,
                    record.profile_id,
                    record.quality is not None,
                )
                if expected_identity is None:
                    expected_identity = identity
                elif identity != expected_identity:
                    return False
                if record.key in seen_keys:
                    return False
                seen_keys.add(record.key)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return False
        return True

    for key in _JSONL_IDENTITY_FIELDS:
        present = [obj[key] for obj in parsed_src if key in obj]
        if present:
            if len(present) != len(parsed_src):
                return False
            expected_val = present[0]
            if any(val != expected_val for val in present[1:]):
                return False
            for obj in parsed_dst[len(parsed_src) :]:
                if key not in obj or obj[key] != expected_val:
                    return False
        elif key == "record_type" and any(key in obj for obj in parsed_dst[len(parsed_src) :]):
            return False

    return True


def sync_run_checkpoints(
    local_dir: str | Path,
    mirror_dir: str | Path,
    *,
    direction: Literal["hydrate", "mirror"],
    receipt_path: str | Path | None = None,
    max_file_bytes: int = _MAX_SYNC_FILE_BYTES,
    allow_jsonl_shrink: bool = False,
) -> CheckpointSyncReceipt:
    """Safely hydrate or mirror compact JSON/JSONL/Markdown run checkpoints without uploading weight shards."""
    if direction not in ("hydrate", "mirror"):
        raise ValueError("direction must be 'hydrate' or 'mirror'")
    if type(max_file_bytes) is not int or not 1024 <= max_file_bytes <= _MAX_SYNC_FILE_BYTES:
        raise ValueError(f"max_file_bytes must be an integer in [1024, {_MAX_SYNC_FILE_BYTES}]")
    if type(allow_jsonl_shrink) is not bool:
        raise ValueError("allow_jsonl_shrink must be a boolean")

    local_root = Path(local_dir)
    mirror_root = Path(mirror_dir)
    for label, p in (("local_dir", local_root), ("mirror_dir", mirror_root)):
        if p.is_symlink():
            raise ValueError(f"{label} must not be a symlink: {p}")

    src_root = mirror_root if direction == "hydrate" else local_root
    dst_root = local_root if direction == "hydrate" else mirror_root

    src_resolved = src_root.resolve()
    dst_resolved = dst_root.resolve()
    if (
        src_resolved == dst_resolved
        or src_resolved in dst_resolved.parents
        or dst_resolved in src_resolved.parents
    ):
        raise ValueError("local_dir and mirror_dir must be distinct and non-nested directories")

    dst_root.mkdir(parents=True, exist_ok=True)

    copied: list[dict[str, Any]] = []
    unchanged: list[str] = []
    skipped_heavy: list[str] = []
    skipped_other: list[str] = []
    copied_bytes = 0

    if src_root.is_dir():
        scanned = 0
        for dirpath, dirnames, filenames in os.walk(os.fspath(src_root), followlinks=False):
            current = Path(dirpath)
            # Refuse symlinks in directory traversal
            dirnames.sort()
            kept_dirs: list[str] = []
            for dname in dirnames:
                dpath = current / dname
                if dpath.is_symlink():
                    raise ValueError(f"Refusing symlinked directory during checkpoint sync: {dpath}")
                kept_dirs.append(dname)
            dirnames[:] = kept_dirs

            for fname in sorted(filenames):
                scanned += 1
                if scanned > _MAX_SYNC_FILES:
                    raise ValueError(f"Checkpoint sync file count exceeds safety cap ({_MAX_SYNC_FILES})")
                src_file = current / fname
                rel = src_file.relative_to(src_root).as_posix()
                if src_file.is_symlink():
                    raise ValueError(f"Refusing symlinked file during checkpoint sync: {src_file}")
                suffix = src_file.suffix.lower()
                is_compact_wp09_patch = (
                    fname == _COMPACT_PATCH_SLICES_FILENAME
                    and (current / _COMPACT_PATCH_MANIFEST_FILENAME).is_file()
                    and not (current / _COMPACT_PATCH_MANIFEST_FILENAME).is_symlink()
                    and src_file.lstat().st_size <= _MAX_COMPACT_PATCH_BYTES
                )
                is_compact_wp13_cvec = (
                    fname in _COMPACT_CVEC_FILENAMES
                    and (current / _COMPACT_CVEC_MANIFEST_FILENAME).is_file()
                    and not (current / _COMPACT_CVEC_MANIFEST_FILENAME).is_symlink()
                    and src_file.lstat().st_size <= _MAX_COMPACT_PATCH_BYTES
                )
                is_compact_exempt = is_compact_wp09_patch or is_compact_wp13_cvec
                if suffix in _HEAVY_EXCLUDED_SUFFIXES and not is_compact_exempt:
                    skipped_heavy.append(rel)
                    continue
                if suffix not in _ALLOWED_SYNC_SUFFIXES and not is_compact_exempt:
                    skipped_other.append(rel)
                    continue

                effective_max_bytes = min(max_file_bytes, _MAX_COMPACT_PATCH_BYTES) if is_compact_exempt else max_file_bytes
                src_sha, src_size, src_data = _sha256_regular_file(src_file, effective_max_bytes)
                dst_file = dst_root / rel
                # Refuse symlinks along any intermediate destination directory component
                probe = dst_root
                for part in Path(rel).parts[:-1]:
                    probe = probe / part
                    if probe.is_symlink():
                        raise ValueError(f"Refusing symlinked destination directory during checkpoint sync: {probe}")
                if dst_file.is_symlink():
                    raise ValueError(f"Refusing to overwrite symlinked destination file: {dst_file}")
                if dst_file.exists():
                    dst_stat = dst_file.lstat()
                    if not stat.S_ISREG(dst_stat.st_mode):
                        raise ValueError(f"Refusing to overwrite non-regular destination path: {dst_file}")
                    if dst_stat.st_size <= max_file_bytes:
                        dst_sha, dst_size, dst_data = _sha256_regular_file(dst_file, max_file_bytes)
                        if dst_sha == src_sha:
                            unchanged.append(rel)
                            continue
                        if (
                            direction == "hydrate"
                            and suffix == ".jsonl"
                            and not allow_jsonl_shrink
                            and dst_size > src_size
                            and _local_jsonl_is_valid_extension(src_data, dst_data)
                        ):
                            unchanged.append(rel)
                            continue
                _atomic_write_bytes(dst_file, src_data)
                copied_bytes += src_size
                copied.append({"relative_path": rel, "sha256": src_sha, "bytes": src_size})

    receipt = CheckpointSyncReceipt(
        direction=direction,
        source_dir=os.fspath(src_root),
        destination_dir=os.fspath(dst_root),
        copied_files=tuple(copied),
        unchanged_files=tuple(unchanged),
        skipped_heavy_files=tuple(skipped_heavy),
        skipped_other_files=tuple(skipped_other),
        copied_bytes=copied_bytes,
    )
    if receipt_path is not None:
        _write_atomic_json(Path(receipt_path), receipt.to_dict())
    return receipt
