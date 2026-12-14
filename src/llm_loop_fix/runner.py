"""Resumable NGC vLLM generation runner and live Qwen3.5 runtime admission check.

All heavy GPU dependencies (`vllm`, `torch`, `transformers`) are imported lazily
inside default runtime adapters so offline CPU environments and CI test suites
can exercise every contract, resume path, and failure mode via dependency injection.
"""

import hashlib
import importlib.metadata
import json
import os
import stat
import struct
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from .records import (
    BatchLimits,
    EvaluationItem,
    EvaluationRunIdentity,
    GenerationRecord,
    SOURCE_CHAT_TEMPLATE_SHA256,
    SampleKey,
    VllmRequestOutput,
    _reject_constant,
    _unique_object,
    iter_generation_records_jsonl,
    record_to_json,
    record_transformers_generations,
    record_vllm_generations,
)


QWEN35_EXPECTED_EOS_TOKEN_IDS: tuple[int, ...] = (248046, 248044)
QWEN35_EXPECTED_MTP_TENSOR_COUNT = 15
QWEN35_EXPECTED_TARGET_DTYPE = "BF16"
SUPPORTED_VLLM_QUANTIZATIONS: tuple[str, ...] = (
    "fp8",
    "online",
    "bitsandbytes",
    "awq",
    "awq_marlin",
    "gptq",
    "gptq_marlin",
    "compressed-tensors",
    "modelopt",
    "fp8_marlin",
)
SUPPORTED_VLLM_KV_CACHE_DTYPES: tuple[str, ...] = (
    "auto",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
)
_MAX_SAFETENSORS_HEADER_BYTES = 64 * 1048576


def _normalize_dtype_label(dtype: str) -> str:
    cleaned = dtype.strip().lower()
    mapping = {
        "bf16": "BF16",
        "bfloat16": "BF16",
        "torch.bfloat16": "BF16",
        "f16": "F16",
        "fp16": "F16",
        "float16": "F16",
        "torch.float16": "F16",
        "f32": "F32",
        "fp32": "F32",
        "float32": "F32",
        "torch.float32": "F32",
    }
    return mapping.get(cleaned, dtype.strip().upper())


def _read_single_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise ValueError(f"Checkpoint file must be a regular non-symlink file: {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        prefix = stream.read(8)
        if len(prefix) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", prefix)
        if not 0 < header_len <= _MAX_SAFETENSORS_HEADER_BYTES:
            raise ValueError(f"Invalid safetensors header size ({header_len} bytes) in {path}")
        raw_header = stream.read(header_len)
        if len(raw_header) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {path}")
    tensors: dict[str, dict[str, Any]] = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict) or not isinstance(meta.get("dtype"), str) or not isinstance(meta.get("shape"), list):
            raise ValueError(f"Malformed tensor metadata for {name!r} in {path}")
        tensors[name] = {"dtype": _normalize_dtype_label(meta["dtype"]), "shape": tuple(meta["shape"])}
    return tensors


def inspect_safetensors_checkpoint(checkpoint_path: str | Path) -> dict[str, dict[str, Any]]:
    """Read tensor names, normalized dtypes, and shapes from a safetensors file or directory."""
    target = Path(checkpoint_path)
    if target.is_symlink():
        raise ValueError(f"Checkpoint path must not be a symlink: {target}")
    if target.is_file():
        if target.suffix != ".safetensors":
            raise ValueError(f"Checkpoint file must have .safetensors suffix: {target}")
        return _read_single_safetensors_header(target)
    if target.is_dir():
        shard_paths = sorted(p for p in target.iterdir() if p.suffix == ".safetensors")
        if not shard_paths:
            raise ValueError(f"No .safetensors files found in checkpoint directory: {target}")
        tensors: dict[str, dict[str, Any]] = {}
        for shard in shard_paths:
            shard_tensors = _read_single_safetensors_header(shard)
            overlap = set(tensors) & set(shard_tensors)
            if overlap:
                raise ValueError(f"Duplicate tensor keys across checkpoint shards: {sorted(overlap)[:5]}")
            tensors.update(shard_tensors)
        return tensors
    raise ValueError(f"Checkpoint path does not exist or is unsupported: {target}")


def _audit_checkpoint_tensors(
    tensors: dict[str, dict[str, Any]],
    *,
    expected_mtp_count: int,
    expected_target_dtype: str,
) -> tuple[dict[str, Any], list[str]]:
    from .moe import inspect_moe_checkpoint_layout, is_checkpoint_mlp_writer_tensor

    reasons: list[str] = []
    if not isinstance(tensors, dict) or not tensors:
        return {"tensor_count": 0, "mtp_tensor_count": 0, "target_dtypes": []}, ["checkpoint_empty_or_invalid"]
    mtp_tensors = sorted(name for name in tensors if name.startswith("mtp."))
    down_proj_tensors = sorted(name for name in tensors if is_checkpoint_mlp_writer_tensor(name))
    target_dtypes = sorted({_normalize_dtype_label(str(tensors[name]["dtype"])) for name in down_proj_tensors})
    normalized_expected = _normalize_dtype_label(expected_target_dtype)
    if len(mtp_tensors) != expected_mtp_count:
        reasons.append(f"mtp_tensor_count_mismatch:expected={expected_mtp_count}:observed={len(mtp_tensors)}")
    if not down_proj_tensors:
        reasons.append("missing_down_proj_target_tensors")
    elif any(dtype != normalized_expected for dtype in target_dtypes):
        reasons.append(f"target_dtype_mismatch:expected={normalized_expected}:observed={','.join(target_dtypes)}")
    summary = {
        "tensor_count": len(tensors),
        "mtp_tensor_count": len(mtp_tensors),
        "down_proj_count": len(down_proj_tensors),
        "target_dtypes": target_dtypes,
        "moe_layout": inspect_moe_checkpoint_layout(tensors),
    }
    return summary, reasons


def _default_runtime_env() -> dict[str, Any]:
    env: dict[str, Any] = {"python": sys.version.split()[0]}
    for dist_name in ("vllm", "torch", "transformers", "safetensors"):
        try:
            env[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            env[dist_name] = None
    try:
        import torch

        env["cuda_build"] = torch.version.cuda
        cuda_ok = bool(torch.cuda.is_available())
        env["cuda_available"] = cuda_ok
        env["gpu_count"] = int(torch.cuda.device_count()) if cuda_ok else 0
        env["device_name"] = torch.cuda.get_device_name(0) if cuda_ok else None
        if cuda_ok:
            major, minor = torch.cuda.get_device_capability(0)
            cap = (int(major), int(minor))
            env["cuda_capability"] = [cap[0], cap[1]]
            env["bf16_hardware_supported"] = bool(cap >= (8, 0))
            env["fp8_w8a16_marlin_supported"] = bool(cap >= (8, 0))
            env["fp8_hardware_supported"] = bool(cap >= (8, 9))
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                env["vram_free_bytes"] = int(free_b)
                env["vram_total_bytes"] = int(total_b)
            except Exception:
                env["vram_free_bytes"] = None
                env["vram_total_bytes"] = None
        else:
            env["cuda_capability"] = None
            env["bf16_hardware_supported"] = False
            env["fp8_w8a16_marlin_supported"] = False
            env["fp8_hardware_supported"] = False
            env["vram_free_bytes"] = None
            env["vram_total_bytes"] = None
    except Exception:
        env["cuda_build"] = None
        env["cuda_available"] = False
        env["gpu_count"] = 0
        env["device_name"] = None
        env["cuda_capability"] = None
        env["bf16_hardware_supported"] = False
        env["fp8_w8a16_marlin_supported"] = False
        env["fp8_hardware_supported"] = False
        env["vram_free_bytes"] = None
        env["vram_total_bytes"] = None
    return env


def _default_peak_vram_bytes() -> int | None:
    try:
        import torch

        if torch.cuda.is_available():
            alloc = int(torch.cuda.max_memory_allocated())
            try:
                free_b, total_b = torch.cuda.mem_get_info(0)
                used_b = max(0, int(total_b) - int(free_b))
                return max(alloc, used_b)
            except Exception:
                return alloc
    except Exception:
        return None
    return None


def _default_inspect_tokenizer(checkpoint_path: Path) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(os.fspath(checkpoint_path), local_files_only=True, trust_remote_code=False)
    template = getattr(tokenizer, "chat_template", None)
    template_sha256 = hashlib.sha256(template.encode("utf-8")).hexdigest() if isinstance(template, str) else None
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2 + 2?"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    thinking_open = isinstance(rendered, str) and "<think>" in rendered and "</think>" not in rendered.rsplit("<think>", 1)[-1]
    eos_ids: list[int] = []
    if isinstance(tokenizer.eos_token_id, int):
        eos_ids.append(tokenizer.eos_token_id)
    elif isinstance(tokenizer.eos_token_id, (list, tuple)):
        eos_ids.extend(int(t) for t in tokenizer.eos_token_id if isinstance(t, int))
    for special in ("<|im_end|>", "<|endoftext|>"):
        token_id = tokenizer.convert_tokens_to_ids(special)
        if isinstance(token_id, int) and token_id >= 0 and token_id not in eos_ids:
            eos_ids.append(token_id)
    return {
        "chat_template_sha256": template_sha256,
        "thinking_open_from_prompt": thinking_open,
        "eos_token_ids": tuple(eos_ids),
    }


def _validate_vllm_runtime_options(
    gpu_memory_utilization: float | None,
    enforce_eager: bool,
    *,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
) -> None:
    if type(enforce_eager) is not bool:
        raise ValueError("enforce_eager must be a boolean")
    if gpu_memory_utilization is not None:
        if (
            isinstance(gpu_memory_utilization, bool)
            or not isinstance(gpu_memory_utilization, (int, float))
            or not (0.1 <= float(gpu_memory_utilization) <= 0.98)
        ):
            raise ValueError("gpu_memory_utilization must be a finite float between 0.1 and 0.98")
    if quantization is not None:
        if type(quantization) is not str or quantization not in SUPPORTED_VLLM_QUANTIZATIONS:
            raise ValueError(
                f"quantization must be None or one of {SUPPORTED_VLLM_QUANTIZATIONS} (got {quantization!r})"
            )
    if type(kv_cache_dtype) is not str or kv_cache_dtype not in SUPPORTED_VLLM_KV_CACHE_DTYPES:
        raise ValueError(
            f"kv_cache_dtype must be one of {SUPPORTED_VLLM_KV_CACHE_DTYPES} (got {kv_cache_dtype!r})"
        )
    if type(tensor_parallel_size) is not int or not 1 <= tensor_parallel_size <= 16:
        raise ValueError(f"tensor_parallel_size must be an integer between 1 and 16 (got {tensor_parallel_size!r})")
    if type(mtp_speculative_tokens) is not int or not 0 <= mtp_speculative_tokens <= 8:
        raise ValueError(
            f"mtp_speculative_tokens must be an integer between 0 and 8 (got {mtp_speculative_tokens!r})"
        )


def _vllm_quantization_kwargs(
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
) -> dict[str, Any]:
    """Return validated vLLM LLM(...) kwargs for online/checkpoint quantization & KV-cache dtype."""
    _validate_vllm_runtime_options(None, False, quantization=quantization, kv_cache_dtype=kv_cache_dtype)
    kwargs: dict[str, Any] = {}
    if quantization is not None:
        kwargs["quantization"] = quantization
    if kv_cache_dtype != "auto":
        kwargs["kv_cache_dtype"] = kv_cache_dtype
    return kwargs


def _vllm_runtime_kwargs(
    *,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    """Return validated vLLM LLM(...) kwargs for quantization, KV cache, TP, MTP, and batch concurrency."""
    _validate_vllm_runtime_options(
        None,
        False,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        tensor_parallel_size=tensor_parallel_size,
        mtp_speculative_tokens=mtp_speculative_tokens,
    )
    if max_num_seqs is not None and (type(max_num_seqs) is not int or not 1 <= max_num_seqs <= 4096):
        raise ValueError(f"max_num_seqs must be None or an integer in [1, 4096] (got {max_num_seqs!r})")
    kwargs = _vllm_quantization_kwargs(quantization=quantization, kv_cache_dtype=kv_cache_dtype)
    if tensor_parallel_size > 1:
        kwargs["tensor_parallel_size"] = tensor_parallel_size
    if mtp_speculative_tokens > 0:
        kwargs["speculative_config"] = {
            "method": "mtp",
            "num_speculative_tokens": mtp_speculative_tokens,
        }
        # Qwen3.5 hybrid GatedDeltaNet + MTP requires prefix caching disabled in vLLM for safe speculative rollback.
        kwargs["enable_prefix_caching"] = False
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = max_num_seqs
    return kwargs


def _is_multimodal_checkpoint(checkpoint_path: Path) -> bool:
    """Return True when a local checkpoint config.json declares a vision/multimodal model."""
    from .moe import QWEN_VLM_MODEL_TYPES

    config_path = checkpoint_path / "config.json" if checkpoint_path.is_dir() else None
    if config_path is None or not config_path.is_file() or config_path.is_symlink():
        return False
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    if isinstance(cfg.get("vision_config"), dict):
        return True
    if str(cfg.get("model_type", "")) in QWEN_VLM_MODEL_TYPES:
        return True
    archs = cfg.get("architectures")
    if isinstance(archs, list) and any(
        isinstance(a, str) and a.endswith("ForConditionalGeneration") for a in archs
    ):
        return True
    return False


def _vllm_text_only_kwargs(checkpoint_path: Path, llm_cls: Any) -> dict[str, Any]:
    """Return safe text-only vLLM kwargs for multimodal checkpoints (e.g. Qwen3.5 VLM)."""
    if not _is_multimodal_checkpoint(checkpoint_path):
        return {}
    import inspect

    supported: set[str] = set()
    try:
        from vllm.engine.arg_utils import EngineArgs  # type: ignore[import-not-found]

        supported.update(inspect.signature(EngineArgs.__init__).parameters)
    except Exception:
        pass
    try:
        supported.update(inspect.signature(llm_cls.__init__).parameters)
    except Exception:
        pass
    if "limit_mm_per_prompt" in supported:
        return {"limit_mm_per_prompt": {"image": 0, "video": 0}}
    return {}


def _release_vllm_instance(llm: Any) -> None:
    """Best-effort GPU/VRAM cleanup after a vLLM admission probe."""
    import gc

    try:
        del llm
    except Exception:
        pass
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _default_run_vllm_probe(
    checkpoint_path: Path,
    expected_eos_token_ids: tuple[int, ...],
    probe_max_tokens: int,
    *,
    gpu_memory_utilization: float | None = None,
    enforce_eager: bool = False,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(os.fspath(checkpoint_path), local_files_only=True, trust_remote_code=False)
    prompt_token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with the number 4 inside \\boxed{4}."}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    if isinstance(prompt_token_ids, dict) or hasattr(prompt_token_ids, "get"):
        prompt_token_ids = prompt_token_ids.get("input_ids")
    llm_kwargs: dict[str, Any] = {
        "model": os.fspath(checkpoint_path),
        "dtype": "bfloat16",
        "max_model_len": max(2048, len(prompt_token_ids) + probe_max_tokens + 64),
        "seed": 0,
        "trust_remote_code": False,
    }
    llm_kwargs.update(_vllm_text_only_kwargs(checkpoint_path, LLM))
    llm_kwargs.update(
        _vllm_runtime_kwargs(
            quantization=quantization,
            kv_cache_dtype=kv_cache_dtype,
            tensor_parallel_size=tensor_parallel_size,
            mtp_speculative_tokens=mtp_speculative_tokens,
        )
    )
    if gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = float(gpu_memory_utilization)
    if enforce_eager:
        llm_kwargs["enforce_eager"] = True
    llm = LLM(**llm_kwargs)
    try:
        sampling = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=probe_max_tokens,
            stop_token_ids=list(expected_eos_token_ids),
            ignore_eos=False,
        )
        outputs = llm.generate(prompts=[{"prompt_token_ids": list(prompt_token_ids)}], sampling_params=sampling)
        completion = outputs[0].outputs[0]
        return {
            "prompt_tokens": len(prompt_token_ids),
            "generated_tokens": len(completion.token_ids),
            "finish_reason": completion.finish_reason,
            "stop_reason": completion.stop_reason,
            "last_token_id": completion.token_ids[-1] if completion.token_ids else None,
        }
    finally:
        _release_vllm_instance(llm)


@dataclass(frozen=True)
class RuntimeAdmissionReceipt:
    """Structured receipt from the live Qwen3.5 NGC runtime admission check."""

    admitted: bool
    reasons: tuple[str, ...]
    checkpoint_audit: dict[str, Any]
    edited_checkpoint_audit: dict[str, Any] | None
    tokenizer_audit: dict[str, Any]
    probe_audit: dict[str, Any]
    runtime_env: dict[str, Any]
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="ngc_runtime_admission", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def admit_ngc_runtime(
    checkpoint_path: str | Path,
    *,
    edited_checkpoint_path: str | Path | None = None,
    expected_eos_token_ids: tuple[int, ...] = QWEN35_EXPECTED_EOS_TOKEN_IDS,
    expected_mtp_count: int = QWEN35_EXPECTED_MTP_TENSOR_COUNT,
    expected_target_dtype: str = QWEN35_EXPECTED_TARGET_DTYPE,
    expected_chat_template_sha256: str | None = SOURCE_CHAT_TEMPLATE_SHA256,
    probe_max_tokens: int = 16,
    gpu_memory_utilization: float | None = None,
    enforce_eager: bool = False,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
    inspect_checkpoint_fn: Callable[[Path], dict[str, dict[str, Any]]] | None = None,
    inspect_tokenizer_fn: Callable[[Path], dict[str, Any]] | None = None,
    run_probe_fn: Callable[[Path, tuple[int, ...], int], dict[str, Any]] | None = None,
    runtime_env_fn: Callable[[], dict[str, Any]] | None = None,
) -> RuntimeAdmissionReceipt:
    """Verify checkpoint MTP coverage, BF16 target dtypes, tokenizer framing, and live EOS behavior."""
    if not isinstance(expected_eos_token_ids, tuple) or not expected_eos_token_ids or any(
        type(token) is not int or token < 0 for token in expected_eos_token_ids
    ):
        raise ValueError("expected_eos_token_ids must be a nonempty tuple of nonnegative integers")
    if type(expected_mtp_count) is not int or expected_mtp_count < 0:
        raise ValueError("expected_mtp_count must be a nonnegative integer")
    if type(probe_max_tokens) is not int or not 1 <= probe_max_tokens <= 256:
        raise ValueError("probe_max_tokens must be an integer between 1 and 256")
    _validate_vllm_runtime_options(
        gpu_memory_utilization,
        enforce_eager,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        tensor_parallel_size=tensor_parallel_size,
        mtp_speculative_tokens=mtp_speculative_tokens,
    )
    if expected_chat_template_sha256 is not None and (
        type(expected_chat_template_sha256) is not str
        or len(expected_chat_template_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in expected_chat_template_sha256)
    ):
        raise ValueError("expected_chat_template_sha256 must be a lowercase SHA-256 or None")

    ckpt_inspector = inspect_safetensors_checkpoint if inspect_checkpoint_fn is None else inspect_checkpoint_fn
    tok_inspector = _default_inspect_tokenizer if inspect_tokenizer_fn is None else inspect_tokenizer_fn
    if run_probe_fn is None:
        def probe_runner(path: Path, eos_ids: tuple[int, ...], max_tok: int) -> dict[str, Any]:
            return _default_run_vllm_probe(
                path,
                eos_ids,
                max_tok,
                gpu_memory_utilization=gpu_memory_utilization,
                enforce_eager=enforce_eager,
                quantization=quantization,
                kv_cache_dtype=kv_cache_dtype,
                tensor_parallel_size=tensor_parallel_size,
                mtp_speculative_tokens=mtp_speculative_tokens,
            )
    else:
        probe_runner = run_probe_fn
    env_collector = _default_runtime_env if runtime_env_fn is None else runtime_env_fn

    reasons: list[str] = []
    base_path = Path(checkpoint_path)
    base_tensors = ckpt_inspector(base_path)
    base_audit, base_reasons = _audit_checkpoint_tensors(
        base_tensors, expected_mtp_count=expected_mtp_count, expected_target_dtype=expected_target_dtype,
    )
    reasons.extend(f"base:{reason}" for reason in base_reasons)

    edited_audit: dict[str, Any] | None = None
    if edited_checkpoint_path is not None:
        edit_tensors = ckpt_inspector(Path(edited_checkpoint_path))
        edited_audit, edit_reasons = _audit_checkpoint_tensors(
            edit_tensors, expected_mtp_count=expected_mtp_count, expected_target_dtype=expected_target_dtype,
        )
        reasons.extend(f"edited:{reason}" for reason in edit_reasons)
        if set(base_tensors) != set(edit_tensors):
            reasons.append("edited:checkpoint_tensor_keyset_mismatch")

    tokenizer_audit = dict(tok_inspector(base_path))
    if expected_chat_template_sha256 is not None and tokenizer_audit.get("chat_template_sha256") != expected_chat_template_sha256:
        reasons.append("tokenizer:chat_template_sha256_mismatch")
    if tokenizer_audit.get("thinking_open_from_prompt") is not True:
        reasons.append("tokenizer:thinking_prefix_not_opened")
    observed_eos = tokenizer_audit.get("eos_token_ids")
    if not isinstance(observed_eos, (list, tuple)) or any(token not in observed_eos for token in expected_eos_token_ids):
        reasons.append("tokenizer:expected_eos_token_ids_missing")

    probe_audit = dict(probe_runner(base_path, expected_eos_token_ids, probe_max_tokens))
    finish_reason = probe_audit.get("finish_reason")
    generated_tokens = probe_audit.get("generated_tokens")
    stop_reason = probe_audit.get("stop_reason")
    last_token_id = probe_audit.get("last_token_id")
    if finish_reason not in ("stop", "length"):
        reasons.append(f"probe:unexpected_finish_reason:{finish_reason}")
    if type(generated_tokens) is not int or not 0 <= generated_tokens <= probe_max_tokens:
        reasons.append("probe:generated_token_count_out_of_bounds")
    if finish_reason == "stop":
        effective_stop = stop_reason if type(stop_reason) is int else last_token_id
        if effective_stop not in expected_eos_token_ids:
            reasons.append(f"probe:unexpected_stop_token:{effective_stop}")

    return RuntimeAdmissionReceipt(
        admitted=not reasons,
        reasons=tuple(reasons),
        checkpoint_audit=base_audit,
        edited_checkpoint_audit=edited_audit,
        tokenizer_audit={
            **tokenizer_audit,
            "eos_token_ids": list(observed_eos) if isinstance(observed_eos, (list, tuple)) else observed_eos,
        },
        probe_audit=probe_audit,
        runtime_env=dict(env_collector()),
    )


@dataclass(frozen=True)
class EarlyStopLoopConfig:
    """Configuration for streaming loop-abort early stopping (diagnostic/development splits only).

    Aborts an individual rollout once its trailing tokens are locked in an exact
    periodic cycle of period <= ``max_period`` repeating at least ``min_repeats``
    times and spanning at least ``min_loop_tokens`` consecutive tokens.
    """

    max_period: int = 256
    min_repeats: int = 6
    min_loop_tokens: int = 1024
    tail_window: int = 2048
    check_interval: int = 256

    def __post_init__(self) -> None:
        for name in ("max_period", "min_repeats", "min_loop_tokens", "tail_window", "check_interval"):
            val = getattr(self, name)
            if type(val) is not int or val < 1:
                raise ValueError(f"EarlyStopLoopConfig.{name} must be a positive integer")
        if self.min_repeats < 3:
            raise ValueError("EarlyStopLoopConfig.min_repeats must be at least 3")
        if self.min_loop_tokens > self.tail_window:
            raise ValueError("EarlyStopLoopConfig.min_loop_tokens must not exceed tail_window")
        if self.max_period * self.min_repeats > self.tail_window * 2:
            raise ValueError("EarlyStopLoopConfig.max_period * min_repeats exceeds 2 * tail_window")

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def detect_early_stop_loop(
    token_ids: Sequence[int],
    config: EarlyStopLoopConfig | None = None,
) -> tuple[bool, int, int, int]:
    """Detect whether the suffix of ``token_ids`` is locked in an exact periodic loop.

    Returns ``(is_loop, period, repeats, covered_tokens)``.
    """
    cfg = EarlyStopLoopConfig() if config is None else config
    n = len(token_ids)
    if n < cfg.min_loop_tokens:
        return False, 0, 0, 0
    tail = token_ids[n - min(n, cfg.tail_window):]
    m = len(tail)
    max_p = min(cfg.max_period, m // cfg.min_repeats)
    for period in range(1, max_p + 1):
        match_len = 0
        for idx in range(m - 1, period - 1, -1):
            if tail[idx] == tail[idx - period]:
                match_len += 1
            else:
                break
        covered = match_len + period
        repeats = covered // period
        if repeats >= cfg.min_repeats and covered >= cfg.min_loop_tokens:
            return True, period, repeats, covered
    return False, 0, 0, 0


@dataclass(frozen=True)
class ResumableGenerationSummary:
    """Compact summary emitted after resumable generation completes."""

    run_sha256: str
    candidate_id: str
    output_jsonl_path: str
    telemetry_path: str | None
    total_items: int
    resumed_items: int
    newly_generated_items: int
    total_records: int
    cap_hits: int
    total_prompt_tokens: int
    total_generated_tokens: int
    elapsed_seconds: float
    tokens_per_second: float | None
    peak_vram_bytes: int | None
    early_stop_loop_aborts: int = 0
    vllm_quantization: str | None = None
    vllm_kv_cache_dtype: str = "auto"
    tensor_parallel_size: int = 1
    mtp_speculative_tokens: int = 0
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="resumable_generation_summary", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _BoundVllmOutput:
    request_id: str
    prompt_token_ids: tuple[int, ...]
    outputs: Sequence[Any]
    finished: bool
    early_stop_aborts: int = 0


def _add_vllm_engine_request(engine: Any, sub_id: str, prompt_dict: dict[str, Any], params: Any) -> None:
    import inspect

    sig = inspect.signature(engine.add_request)
    param_names = list(sig.parameters)
    if "inputs" in param_names:
        engine.add_request(sub_id, inputs=prompt_dict, params=params)
    elif "prompt" in param_names:
        engine.add_request(sub_id, prompt=prompt_dict, params=params)
    else:
        engine.add_request(sub_id, prompt_dict, params)


def _run_vllm_chunk_with_early_stop(
    engine: Any,
    sampling_params_cls: Any,
    requests: tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...],
    sampling_kwargs: dict[str, Any],
    config: EarlyStopLoopConfig,
) -> tuple[_BoundVllmOutput, ...]:
    """Stream a chunk through vLLM's LLMEngine and abort individual samples locked in loops."""
    n_samples = int(sampling_kwargs.get("n", 1))
    base_seed = sampling_kwargs.get("seed")
    sub_meta: dict[str, tuple[int, int]] = {}
    prompt_by_idx: dict[int, tuple[int, ...]] = {}
    req_id_by_idx: dict[int, str] = {}

    for req_idx, (_, request_id, prompt_ids) in enumerate(requests):
        prompt_by_idx[req_idx] = tuple(prompt_ids)
        req_id_by_idx[req_idx] = request_id
        for sample_idx in range(n_samples):
            sub_id = f"{request_id}::s{sample_idx}"
            sub_meta[sub_id] = (req_idx, sample_idx)
            single_kwargs = dict(sampling_kwargs)
            single_kwargs["n"] = 1
            if base_seed is not None and not isinstance(base_seed, bool):
                single_kwargs["seed"] = (int(base_seed) + sample_idx) & 0x7FFFFFFF
            params = sampling_params_cls(**single_kwargs)
            _add_vllm_engine_request(engine, sub_id, {"prompt_token_ids": list(prompt_ids)}, params)

    finished_completions: dict[tuple[int, int], _BoundTransformersCompletion] = {}
    aborted_per_req: dict[int, int] = {idx: 0 for idx in range(len(requests))}
    aborted_ids: set[str] = set()
    last_checked: dict[str, int] = {}

    while engine.has_unfinished_requests():
        step_outputs = engine.step()
        to_abort: list[str] = []
        for out in step_outputs:
            sub_id = out.request_id
            if sub_id not in sub_meta or sub_id in aborted_ids:
                continue
            req_idx, sample_idx = sub_meta[sub_id]
            comp = out.outputs[0]
            toks = tuple(int(t) for t in comp.token_ids)
            if out.finished:
                finished_completions[(req_idx, sample_idx)] = _BoundTransformersCompletion(
                    index=sample_idx,
                    token_ids=toks,
                    text=comp.text,
                    finish_reason=comp.finish_reason,
                    stop_reason=getattr(comp, "stop_reason", None),
                )
                continue
            prev_len = last_checked.get(sub_id, 0)
            if len(toks) >= config.min_loop_tokens and (len(toks) - prev_len) >= config.check_interval:
                last_checked[sub_id] = len(toks)
                is_loop, _period, _reps, _cov = detect_early_stop_loop(toks, config)
                if is_loop:
                    aborted_ids.add(sub_id)
                    to_abort.append(sub_id)
                    aborted_per_req[req_idx] += 1
                    finished_completions[(req_idx, sample_idx)] = _BoundTransformersCompletion(
                        index=sample_idx,
                        token_ids=toks,
                        text=comp.text,
                        finish_reason="length",
                        stop_reason=None,
                    )
        if to_abort:
            engine.abort_request(to_abort)

    bound: list[_BoundVllmOutput] = []
    for req_idx in range(len(requests)):
        completions: list[_BoundTransformersCompletion] = []
        for sample_idx in range(n_samples):
            comp = finished_completions.get((req_idx, sample_idx))
            if comp is None:
                raise ValueError(f"vLLM streaming early-stop missing completion for {req_id_by_idx[req_idx]} sample {sample_idx}")
            completions.append(comp)
        bound.append(
            _BoundVllmOutput(
                request_id=req_id_by_idx[req_idx],
                prompt_token_ids=prompt_by_idx[req_idx],
                outputs=tuple(completions),
                finished=True,
                early_stop_aborts=aborted_per_req[req_idx],
            )
        )
    return tuple(bound)


def _build_default_vllm_batch_fn(
    model_path: Path,
    run_identity: EvaluationRunIdentity,
    *,
    gpu_memory_utilization: float | None = None,
    enforce_eager: bool = False,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
    max_num_seqs: int | None = None,
    early_stop_loop: EarlyStopLoopConfig | None = None,
) -> Callable[[tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...], dict[str, Any]], Sequence[VllmRequestOutput]]:
    from vllm import LLM, SamplingParams

    profile = run_identity.profile
    llm_kwargs: dict[str, Any] = {
        "model": os.fspath(model_path),
        "dtype": profile.dtype,
        "max_model_len": profile.max_model_len,
        "seed": profile.engine_seed,
        "trust_remote_code": False,
    }
    llm_kwargs.update(_vllm_text_only_kwargs(model_path, LLM))
    llm_kwargs.update(
        _vllm_runtime_kwargs(
            quantization=quantization,
            kv_cache_dtype=kv_cache_dtype,
            tensor_parallel_size=tensor_parallel_size,
            mtp_speculative_tokens=mtp_speculative_tokens,
            max_num_seqs=max_num_seqs,
        )
    )
    if gpu_memory_utilization is not None:
        llm_kwargs["gpu_memory_utilization"] = float(gpu_memory_utilization)
    if enforce_eager:
        llm_kwargs["enforce_eager"] = True
    llm = LLM(**llm_kwargs)

    engine = getattr(llm, "llm_engine", None)
    can_stream_abort = (
        early_stop_loop is not None
        and engine is not None
        and all(hasattr(engine, attr) for attr in ("add_request", "step", "abort_request", "has_unfinished_requests"))
    )

    def generate_chunk(
        requests: tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...],
        sampling_kwargs: dict[str, Any],
    ) -> tuple[_BoundVllmOutput, ...]:
        if can_stream_abort and early_stop_loop is not None:
            return _run_vllm_chunk_with_early_stop(
                engine,
                SamplingParams,
                requests,
                sampling_kwargs,
                early_stop_loop,
            )
        params = SamplingParams(**sampling_kwargs)
        prompts = [{"prompt_token_ids": list(prompt_ids)} for _, _, prompt_ids in requests]
        raw_outputs = llm.generate(prompts=prompts, sampling_params=params)
        if len(raw_outputs) != len(requests):
            raise ValueError("vLLM returned an unexpected number of request outputs")
        bound: list[_BoundVllmOutput] = []
        for (_, request_id, _), output in zip(requests, raw_outputs):
            bound.append(_BoundVllmOutput(
                request_id=request_id,
                prompt_token_ids=tuple(output.prompt_token_ids),
                outputs=output.outputs,
                finished=bool(output.finished),
            ))
        return tuple(bound)

    return generate_chunk


@dataclass(frozen=True)
class _BoundTransformersCompletion:
    index: int
    token_ids: tuple[int, ...]
    text: str
    finish_reason: str
    stop_reason: int | str | None


def compute_probe_max_memory(
    gpu_total_bytes_by_idx: dict[int, int],
    *,
    cpu_ram_bytes: int | None = None,
) -> dict[int | str, str]:
    """Compute per-GPU and CPU max_memory caps reserving 32K activation headroom.

    HuggingFace ``device_map="auto"`` defaults to ~90% of GPU VRAM for weights,
    which leaves too little headroom for 32K-token probing activations (e.g. a
    18 GiB 9B BF16 model on a 22 GiB L4 OOMs in ``torch_chunk_gated_delta_rule``).
    """
    max_mem: dict[int | str, str] = {}
    for idx in sorted(gpu_total_bytes_by_idx):
        total_gib = float(gpu_total_bytes_by_idx[idx]) / float(1024 ** 3)
        if total_gib <= 16.0:
            reserve_gib = max(2.0, total_gib * 0.35)
        elif total_gib <= 32.0:
            reserve_gib = 7.0
        else:
            reserve_gib = 8.0
        allowed_mib = max(1024, int((total_gib - reserve_gib) * 1024.0))
        max_mem[int(idx)] = f"{allowed_mib}MiB"
    if cpu_ram_bytes is not None and cpu_ram_bytes > 0:
        cpu_gib = float(cpu_ram_bytes) / float(1024 ** 3)
        cpu_mib = max(4096, int((cpu_gib - 4.0) * 1024.0))
        max_mem["cpu"] = f"{cpu_mib}MiB"
    else:
        max_mem["cpu"] = "64GiB"
    return max_mem


def _detect_host_ram_bytes() -> int | None:
    try:
        page_size = int(os.sysconf("SC_PAGE_SIZE"))
        phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
        if page_size > 0 and phys_pages > 0:
            return page_size * phys_pages
    except (AttributeError, OSError, ValueError):
        return None
    return None


def load_local_transformers_model(
    model_path: str | Path,
    *,
    torch_dtype: Any = "auto",
    device: str = "auto",
    device_map: str | None = None,
) -> Any:
    """Load a local CausalLM or VLM (e.g. Qwen3.5) with Transformers v5 dtype compatibility."""
    import inspect
    import torch
    import transformers as _transformers
    from transformers import AutoModelForCausalLM

    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be one of 'auto', 'cpu', or 'cuda'")
    if device_map is not None and (type(device_map) is not str or not device_map.strip()):
        raise ValueError("device_map must be None or a nonempty string (e.g. 'auto')")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device='cuda' but CUDA is unavailable")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"

    load_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": False,
    }
    if device_map is not None:
        cleaned_dm = device_map.strip()
        load_kwargs["device_map"] = cleaned_dm
        if cleaned_dm in ("auto", "balanced", "balanced_low_0") and torch.cuda.is_available():
            gpu_totals = {
                idx: int(torch.cuda.get_device_properties(idx).total_memory)
                for idx in range(torch.cuda.device_count())
            }
            if gpu_totals:
                load_kwargs["max_memory"] = compute_probe_max_memory(
                    gpu_totals,
                    cpu_ram_bytes=_detect_host_ram_bytes(),
                )
    sig_params = inspect.signature(AutoModelForCausalLM.from_pretrained).parameters
    major_ver = int(str(getattr(_transformers, "__version__", "0")).split(".", 1)[0] or "0")
    if "dtype" in sig_params or major_ver >= 5:
        load_kwargs["dtype"] = torch_dtype
    else:
        load_kwargs["torch_dtype"] = torch_dtype
    try:
        model = AutoModelForCausalLM.from_pretrained(os.fspath(model_path), **load_kwargs)
    except ValueError:
        try:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(os.fspath(model_path), **load_kwargs)
        except (ImportError, ValueError):
            auto_mm = getattr(_transformers, "AutoModelForMultimodalLM", None)
            if auto_mm is None:
                raise
            model = auto_mm.from_pretrained(os.fspath(model_path), **load_kwargs)
    if device_map is None:
        model.to(resolved_device)
    model.eval()
    return model


def _build_default_transformers_batch_fn(
    model_path: Path,
    run_identity: EvaluationRunIdentity,
    *,
    device: str = "auto",
    early_stop_loop: EarlyStopLoopConfig | None = None,
) -> Callable[[tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...], dict[str, Any]], Sequence[VllmRequestOutput]]:
    import torch
    from transformers import AutoTokenizer

    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be one of 'auto', 'cpu', or 'cuda'")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Requested device='cuda' but CUDA is unavailable")
    resolved_device = "cuda" if (device == "cuda" or (device == "auto" and torch.cuda.is_available())) else "cpu"

    profile = run_identity.profile
    dtype_map = {
        "BF16": torch.bfloat16,
        "F16": torch.float16,
        "F32": torch.float32,
    }
    norm_dtype = _normalize_dtype_label(profile.dtype)
    if norm_dtype not in dtype_map:
        raise ValueError(f"Unsupported transformers profile dtype: {profile.dtype!r}")
    torch_dtype = dtype_map[norm_dtype]

    tokenizer = AutoTokenizer.from_pretrained(
        os.fspath(model_path),
        local_files_only=True,
        trust_remote_code=False,
    )
    model = load_local_transformers_model(model_path, torch_dtype=torch_dtype, device=resolved_device)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        pad_token_id = profile.eos_token_ids[0]
    eos_set = set(profile.eos_token_ids)

    stopping_criteria_base: Any = None
    stopping_criteria_list_cls: Any = None
    if early_stop_loop is not None:
        from transformers import StoppingCriteria, StoppingCriteriaList

        stopping_criteria_base = StoppingCriteria
        stopping_criteria_list_cls = StoppingCriteriaList

    def generate_chunk(
        requests: tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...],
        sampling_kwargs: dict[str, Any],
    ) -> tuple[_BoundVllmOutput, ...]:
        n_samples = int(sampling_kwargs["num_return_sequences"])
        do_sample = bool(sampling_kwargs["do_sample"])
        max_new = int(sampling_kwargs["max_new_tokens"])
        base_seed = int(sampling_kwargs["seed"])
        bound: list[_BoundVllmOutput] = []

        for _, request_id, prompt_ids in requests:
            input_ids = torch.tensor([list(prompt_ids)], dtype=torch.long, device=resolved_device)
            attention_mask = torch.ones_like(input_ids)
            completions: list[_BoundTransformersCompletion] = []
            req_aborts = 0
            for sample_idx in range(n_samples):
                sample_seed = (base_seed + sample_idx) & 0x7FFFFFFF
                torch.manual_seed(sample_seed)
                if resolved_device == "cuda":
                    torch.cuda.manual_seed_all(sample_seed)
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "max_new_tokens": max_new,
                    "do_sample": do_sample,
                    "eos_token_id": list(profile.eos_token_ids),
                    "pad_token_id": int(pad_token_id),
                }
                if do_sample:
                    gen_kwargs["temperature"] = float(sampling_kwargs["temperature"])
                    gen_kwargs["top_p"] = float(sampling_kwargs["top_p"])
                    gen_kwargs["top_k"] = int(sampling_kwargs["top_k"])
                aborted_flag = [False]
                if early_stop_loop is not None and stopping_criteria_base is not None:
                    prompt_len = len(prompt_ids)
                    cfg = early_stop_loop

                    class _LoopAbortCriteria(stopping_criteria_base):  # type: ignore[valid-type,misc]
                        def __init__(self) -> None:
                            self._last_checked = 0

                        def __call__(self, cur_ids: Any, scores: Any, **kwargs: Any) -> bool:
                            gen_len = int(cur_ids.shape[1]) - prompt_len
                            if gen_len >= cfg.min_loop_tokens and (gen_len - self._last_checked) >= cfg.check_interval:
                                self._last_checked = gen_len
                                toks = cur_ids[0, prompt_len:].tolist()
                                if detect_early_stop_loop(toks, cfg)[0]:
                                    aborted_flag[0] = True
                                    return True
                            return False

                    gen_kwargs["stopping_criteria"] = stopping_criteria_list_cls([_LoopAbortCriteria()])
                with torch.no_grad():
                    out_tensor = model.generate(**gen_kwargs)
                gen_slice = out_tensor[0, len(prompt_ids):].tolist()
                gen_tokens = tuple(int(tok) for tok in gen_slice)
                if aborted_flag[0]:
                    req_aborts += 1
                    finish_reason = "length"
                    stop_reason: int | str | None = None
                elif gen_tokens and gen_tokens[-1] in eos_set:
                    finish_reason = "stop"
                    stop_reason = gen_tokens[-1]
                else:
                    finish_reason = "length"
                    stop_reason = None
                decoded = tokenizer.decode(list(gen_tokens), skip_special_tokens=False)
                completions.append(
                    _BoundTransformersCompletion(
                        index=sample_idx,
                        token_ids=gen_tokens,
                        text=decoded,
                        finish_reason=finish_reason,
                        stop_reason=stop_reason,
                    )
                )
            bound.append(
                _BoundVllmOutput(
                    request_id=request_id,
                    prompt_token_ids=tuple(prompt_ids),
                    outputs=tuple(completions),
                    finished=True,
                    early_stop_aborts=req_aborts,
                )
            )
        return tuple(bound)

    return generate_chunk


def _write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    if path.is_symlink():
        raise ValueError(f"Telemetry path must not be a symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(dir=os.fspath(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _scan_existing_checkpoint(
    output_path: Path,
    run_identity: EvaluationRunIdentity,
    *,
    candidate_id: str,
    contexts: dict[str, tuple[tuple[int, ...], bool]],
    limits: BatchLimits,
) -> tuple[set[str], int, int, int, int]:
    if not output_path.exists():
        return set(), 0, 0, 0, 0
    if output_path.is_symlink():
        raise ValueError(f"Output JSONL path must not be a symlink: {output_path}")
    if output_path.stat().st_size == 0:
        return set(), 0, 0, 0, 0

    items_by_id = {item.item_id: item for item in run_identity.dataset.items}
    seen_keys: set[SampleKey] = set()
    by_item: dict[str, set[int]] = {}
    record_count = 0
    cap_hits = 0
    prompt_tokens = 0
    generated_tokens = 0

    for record in iter_generation_records_jsonl(output_path, limits=limits):
        if record.key in seen_keys:
            raise ValueError(f"Duplicate sample key in existing checkpoint JSONL: {record.key}")
        seen_keys.add(record.key)
        item = items_by_id.get(record.key.item_id)
        if item is None:
            raise ValueError(f"Unexpected item_id in existing checkpoint JSONL: {record.key.item_id}")
        run_identity.validate_generation(item, record)
        if record.candidate_id != candidate_id:
            raise ValueError("Existing checkpoint JSONL candidate_id mismatch")
        if (record.prompt_token_ids, record.thinking_open_from_prompt) != contexts[item.item_id]:
            raise ValueError("Existing checkpoint JSONL prompt/context mismatch")
        by_item.setdefault(item.item_id, set()).add(record.key.sample_index)
        record_count += 1
        cap_hits += int(record.finish_reason == "length")
        prompt_tokens += record.prompt_tokens
        generated_tokens += len(record.generated_token_ids)

    expected_indices = set(range(run_identity.profile.samples_per_item))
    for item_id, indices in by_item.items():
        if indices != expected_indices:
            raise ValueError(f"Incomplete item in existing checkpoint JSONL: {item_id}")
    return set(by_item), record_count, cap_hits, prompt_tokens, generated_tokens


def run_resumable_generation(
    run_identity: EvaluationRunIdentity,
    *,
    candidate_id: str,
    expected_prompt_contexts: dict[str, tuple[tuple[int, ...], bool]],
    output_jsonl_path: str | Path,
    backend_version: str,
    telemetry_path: str | Path | None = None,
    chunk_size: int = 8,
    limits: BatchLimits | None = None,
    model_path: str | Path | None = None,
    gpu_memory_utilization: float | None = None,
    enforce_eager: bool = False,
    quantization: str | None = None,
    kv_cache_dtype: str = "auto",
    tensor_parallel_size: int = 1,
    mtp_speculative_tokens: int = 0,
    device: str = "auto",
    early_stop_loop: EarlyStopLoopConfig | None = None,
    generate_batch_fn: Callable[
        [tuple[tuple[EvaluationItem, str, tuple[int, ...]], ...], dict[str, Any]],
        Sequence[VllmRequestOutput],
    ] | None = None,
    peak_vram_fn: Callable[[], int | None] | None = None,
    runtime_env_fn: Callable[[], dict[str, Any]] | None = None,
) -> ResumableGenerationSummary:
    """Execute resumable, fsync-checkpointed generation writing GenerationRecord JSONL."""
    if type(run_identity) is not EvaluationRunIdentity:
        raise ValueError("Resumable generation requires a frozen EvaluationRunIdentity")
    if type(candidate_id) is not str or not candidate_id.strip() or len(candidate_id.encode("utf-8")) > 256:
        raise ValueError("candidate_id must be nonempty and at most 256 UTF-8 bytes")
    if type(chunk_size) is not int or not 1 <= chunk_size <= 256:
        raise ValueError("chunk_size must be an integer between 1 and 256")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be one of 'auto', 'cpu', or 'cuda'")
    if early_stop_loop is not None:
        if type(early_stop_loop) is not EarlyStopLoopConfig:
            raise ValueError("early_stop_loop must be an EarlyStopLoopConfig instance or None")
        forbidden_roles = sorted({item.role for item in run_identity.dataset.items if item.role not in ("diagnostic", "development")})
        if forbidden_roles:
            raise ValueError(
                f"Early-stop loop abort is permitted only on diagnostic/development splits, not {forbidden_roles}"
            )
    _validate_vllm_runtime_options(
        gpu_memory_utilization,
        enforce_eager,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
        tensor_parallel_size=tensor_parallel_size,
        mtp_speculative_tokens=mtp_speculative_tokens,
    )
    if quantization is not None or kv_cache_dtype != "auto":
        if run_identity.profile.track == "source_reproduction":
            raise ValueError(
                "vLLM quantization and non-auto kv_cache_dtype are forbidden on strict source_reproduction profiles"
            )
        if run_identity.profile.backend != "vllm":
            raise ValueError("vLLM quantization and kv_cache_dtype require backend='vllm'")
    if mtp_speculative_tokens > 0:
        if run_identity.profile.track == "source_reproduction":
            raise ValueError(
                "vLLM MTP speculative decoding is forbidden on strict source_reproduction profiles"
            )
        if run_identity.profile.backend != "vllm":
            raise ValueError("vLLM MTP speculative decoding requires backend='vllm'")
    if tensor_parallel_size > 1 and run_identity.profile.backend != "vllm":
        raise ValueError("tensor_parallel_size > 1 requires backend='vllm'")
    effective_limits = BatchLimits.for_run(run_identity) if limits is None else limits
    if type(effective_limits) is not BatchLimits:
        raise ValueError("Resumable generation limits must be a BatchLimits instance")
    if len(run_identity.expected_keys) > effective_limits.max_samples:
        raise ValueError("Run sample count exceeds configured BatchLimits.max_samples")

    backend = run_identity.profile.backend
    if backend == "vllm":
        sampling_kwargs = run_identity.profile.vllm_sampling_kwargs(backend_version=backend_version)
        record_fn = record_vllm_generations
    elif backend == "transformers":
        sampling_kwargs = run_identity.profile.transformers_sampling_kwargs(backend_version=backend_version)
        record_fn = record_transformers_generations
    else:
        raise ValueError(f"Unsupported generation backend in frozen profile: {backend!r}")
    contexts = run_identity.snapshot_prompt_contexts(expected_prompt_contexts, limits=effective_limits)
    if contexts is None:
        raise ValueError("Resumable generation requires explicit expected_prompt_contexts")

    output_path = Path(output_jsonl_path)
    if output_path.is_symlink():
        raise ValueError(f"Output JSONL path must not be a symlink: {output_path}")
    telem_path = Path(telemetry_path) if telemetry_path is not None else None
    if telem_path is not None and telem_path.is_symlink():
        raise ValueError(f"Telemetry path must not be a symlink: {telem_path}")

    completed_items, total_records, cap_hits, total_prompt_tokens, total_generated_tokens = _scan_existing_checkpoint(
        output_path, run_identity, candidate_id=candidate_id, contexts=contexts, limits=effective_limits,
    )
    ordered_items = tuple(sorted(run_identity.dataset.items, key=lambda item: item.item_id))
    pending_items = tuple(item for item in ordered_items if item.item_id not in completed_items)

    vram_reader = _default_peak_vram_bytes if peak_vram_fn is None else peak_vram_fn
    env_reader = _default_runtime_env if runtime_env_fn is None else runtime_env_fn
    runtime_env = dict(env_reader())

    started = time.monotonic()
    newly_generated_items = 0
    newly_generated_tokens = 0
    early_stop_aborts = 0
    peak_vram_seen: int | None = None

    def sample_peak_vram() -> int | None:
        nonlocal peak_vram_seen
        sample = vram_reader()
        if isinstance(sample, int) and not isinstance(sample, bool):
            peak_vram_seen = sample if peak_vram_seen is None else max(peak_vram_seen, sample)
        return peak_vram_seen

    def emit_telemetry(status: str) -> None:
        if telem_path is None:
            return
        elapsed = max(0.0, time.monotonic() - started)
        tps = (newly_generated_tokens / elapsed) if elapsed > 0 and newly_generated_tokens > 0 else None
        payload = {
            "schema_version": 1,
            "record_type": "resumable_generation_telemetry",
            "status": status,
            "run_sha256": run_identity.sha256,
            "candidate_id": candidate_id,
            "total_items": len(ordered_items),
            "completed_items": len(completed_items) + newly_generated_items,
            "remaining_items": len(ordered_items) - len(completed_items) - newly_generated_items,
            "resumed_items": len(completed_items),
            "newly_generated_items": newly_generated_items,
            "total_records": total_records,
            "cap_hits": cap_hits,
            "early_stop_loop_aborts": early_stop_aborts,
            "early_stop_loop_config": early_stop_loop.to_dict() if early_stop_loop is not None else None,
            "vllm_quantization": quantization,
            "vllm_kv_cache_dtype": kv_cache_dtype,
            "tensor_parallel_size": tensor_parallel_size,
            "mtp_speculative_tokens": mtp_speculative_tokens,
            "total_prompt_tokens": total_prompt_tokens,
            "total_generated_tokens": total_generated_tokens,
            "elapsed_seconds": round(elapsed, 6),
            "tokens_per_second": round(tps, 4) if tps is not None else None,
            "peak_vram_bytes": sample_peak_vram(),
            "runtime_env": runtime_env,
        }
        _write_atomic_json(telem_path, payload)

    if pending_items:
        if generate_batch_fn is None:
            if model_path is None:
                raise ValueError(f"model_path is required when using the default {backend} backend")
            if backend == "vllm":
                effective_max_num_seqs = max(16, min(256, chunk_size * run_identity.profile.samples_per_item))
                batch_fn = _build_default_vllm_batch_fn(
                    Path(model_path),
                    run_identity,
                    gpu_memory_utilization=gpu_memory_utilization,
                    enforce_eager=enforce_eager,
                    quantization=quantization,
                    kv_cache_dtype=kv_cache_dtype,
                    tensor_parallel_size=tensor_parallel_size,
                    mtp_speculative_tokens=mtp_speculative_tokens,
                    max_num_seqs=effective_max_num_seqs,
                    early_stop_loop=early_stop_loop,
                )
            else:
                batch_fn = _build_default_transformers_batch_fn(
                    Path(model_path),
                    run_identity,
                    device=device,
                    early_stop_loop=early_stop_loop,
                )
        else:
            batch_fn = generate_batch_fn

        output_path.parent.mkdir(parents=True, exist_ok=True)
        open_flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        for offset in range(0, len(pending_items), chunk_size):
            chunk = pending_items[offset:offset + chunk_size]
            requests = tuple(
                (item, f"{run_identity.sha256[:12]}:{candidate_id}:{item.item_id}", contexts[item.item_id][0])
                for item in chunk
            )
            outputs = batch_fn(requests, dict(sampling_kwargs))
            sample_peak_vram()
            if len(outputs) != len(requests):
                raise ValueError("Generation backend returned a mismatched chunk size")

            chunk_lines: list[bytes] = []
            chunk_records: list[GenerationRecord] = []
            for (item, request_id, prompt_ids), output in zip(requests, outputs):
                early_stop_aborts += int(getattr(output, "early_stop_aborts", 0))
                thinking_open = contexts[item.item_id][1]
                records = record_fn(
                    item,
                    output,
                    run_identity.profile,
                    experiment_id=run_identity.sha256,
                    candidate_id=candidate_id,
                    expected_request_id=request_id,
                    expected_prompt_token_ids=prompt_ids,
                    thinking_open_from_prompt=thinking_open,
                    backend_version=backend_version,
                    run_identity=run_identity,
                )
                for record in records:
                    encoded = (record_to_json(record) + "\n").encode("utf-8")
                    if len(encoded) - 1 > effective_limits.max_line_bytes:
                        raise ValueError(
                            f"Serialized generation record ({len(encoded) - 1} bytes) exceeds "
                            f"BatchLimits.max_line_bytes ({effective_limits.max_line_bytes} bytes)"
                        )
                    chunk_lines.append(encoded)
                    chunk_records.append(record)

            fd = os.open(os.fspath(output_path), open_flags, 0o644)
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise ValueError("Output JSONL path must be a regular non-symlink file")
                stream = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            with stream:
                for line in chunk_lines:
                    stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())

            newly_generated_items += len(chunk)
            total_records += len(chunk_records)
            for record in chunk_records:
                cap_hits += int(record.finish_reason == "length")
                total_prompt_tokens += record.prompt_tokens
                gen_len = len(record.generated_token_ids)
                total_generated_tokens += gen_len
                newly_generated_tokens += gen_len
            emit_telemetry("in_progress")

    elapsed = max(0.0, time.monotonic() - started)
    tps = (newly_generated_tokens / elapsed) if elapsed > 0 and newly_generated_tokens > 0 else None
    emit_telemetry("completed")
    return ResumableGenerationSummary(
        run_sha256=run_identity.sha256,
        candidate_id=candidate_id,
        output_jsonl_path=os.fspath(output_path),
        telemetry_path=os.fspath(telem_path) if telem_path is not None else None,
        total_items=len(ordered_items),
        resumed_items=len(completed_items),
        newly_generated_items=newly_generated_items,
        total_records=total_records,
        cap_hits=cap_hits,
        total_prompt_tokens=total_prompt_tokens,
        total_generated_tokens=total_generated_tokens,
        elapsed_seconds=round(elapsed, 6),
        tokens_per_second=round(tps, 4) if tps is not None else None,
        peak_vram_bytes=sample_peak_vram(),
        early_stop_loop_aborts=early_stop_aborts,
        vllm_quantization=quantization,
        vllm_kv_cache_dtype=kv_cache_dtype,
        tensor_parallel_size=tensor_parallel_size,
        mtp_speculative_tokens=mtp_speculative_tokens,
    )
