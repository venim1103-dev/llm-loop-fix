"""Pure-Python unit tests for WP10 Slice 1 speedups (streaming loop-abort & fast kernel doctor)."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_loop_fix.cloud import diagnose_environment, format_doctor_report
from llm_loop_fix.records import (
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
)
from llm_loop_fix.runner import (
    SUPPORTED_VLLM_KV_CACHE_DTYPES,
    SUPPORTED_VLLM_QUANTIZATIONS,
    EarlyStopLoopConfig,
    _run_vllm_chunk_with_early_stop,
    _vllm_quantization_kwargs,
    _vllm_runtime_kwargs,
    detect_early_stop_loop,
    run_resumable_generation,
)


def test_detect_early_stop_loop_accuracy_and_recovery():
    cfg = EarlyStopLoopConfig(
        max_period=64,
        min_repeats=6,
        min_loop_tokens=192,
        tail_window=512,
        check_interval=64,
    )

    # 1. Healthy non-repeating sequence -> False
    healthy = list(range(100, 700))
    assert detect_early_stop_loop(healthy, cfg) == (False, 0, 0, 0)

    # 2. Short benign repetition (< min_loop_tokens) -> False
    short_rep = list(range(500)) + [7, 8, 9, 10] * 10  # 40 tokens < 192
    assert detect_early_stop_loop(short_rep, cfg) == (False, 0, 0, 0)

    # 3. Exact periodic loop (period=16, 15 repeats = 240 >= 192) -> True
    pattern = list(range(5000, 5016))
    looping = list(range(100, 400)) + pattern * 15
    hit, period, repeats, covered = detect_early_stop_loop(looping, cfg)
    assert hit is True
    assert period == 16
    assert repeats >= 15
    assert covered >= 240

    # 4. Loop that recovers cleanly at the tail -> False (zero false positive on recovered outputs!)
    recovered = looping + [9001, 9002, 9003]
    assert detect_early_stop_loop(recovered, cfg) == (False, 0, 0, 0)

    # 5. Config validation rejects invalid bounds
    with pytest.raises(ValueError, match="min_repeats"):
        EarlyStopLoopConfig(min_repeats=2)
    with pytest.raises(ValueError, match="min_loop_tokens"):
        EarlyStopLoopConfig(min_loop_tokens=4096, tail_window=2048)


@dataclass
class _FakeSamplingParams:
    n: int = 1
    seed: int = 0
    max_tokens: int = 1024
    temperature: float = 0.6
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 1.5
    stop_token_ids: tuple[int, ...] = (151645,)


class _FakeVllmEngine:
    """Deterministic pure-Python simulator of vLLM V1 LLMEngine (add_request/step/abort_request)."""

    def __init__(self, scripts_by_sub_id: dict[str, tuple[list[int], str, int | None]]):
        self._scripts = scripts_by_sub_id
        self._active: dict[str, int] = {}
        self.aborted: list[str] = []

    def add_request(self, request_id: str, prompt: dict, params: _FakeSamplingParams) -> None:
        assert request_id in self._scripts
        assert params.n == 1
        self._active[request_id] = 0

    def has_unfinished_requests(self) -> bool:
        return bool(self._active)

    def abort_request(self, request_ids: list[str]) -> None:
        for rid in request_ids:
            self.aborted.append(rid)
            self._active.pop(rid, None)

    def step(self) -> list[SimpleNamespace]:
        outputs: list[SimpleNamespace] = []
        finished_now: list[str] = []
        # Advance each active request by 32 tokens per engine step for fast unit testing.
        for rid, pos in list(self._active.items()):
            full_toks, final_reason, stop_reason = self._scripts[rid]
            new_pos = min(len(full_toks), pos + 32)
            self._active[rid] = new_pos
            done = new_pos >= len(full_toks)
            toks = full_toks[:new_pos]
            comp = SimpleNamespace(
                index=0,
                token_ids=toks,
                text=f"toks:{len(toks)}",
                finish_reason=final_reason if done else None,
                stop_reason=stop_reason if done else None,
            )
            outputs.append(SimpleNamespace(request_id=rid, outputs=[comp], finished=done))
            if done:
                finished_now.append(rid)
        for rid in finished_now:
            self._active.pop(rid, None)
        return outputs


def test_vllm_streaming_early_stop_aborts_only_looping_sample():
    cfg = EarlyStopLoopConfig(
        max_period=32,
        min_repeats=6,
        min_loop_tokens=192,
        tail_window=512,
        check_interval=64,
    )
    req_id = "abc123:cand:item-1"
    # Sample 0 stops cleanly at 160 tokens; Sample 1 loops at period=16 and would burn 2000 tokens if un-aborted!
    clean_toks = list(range(10, 169)) + [151645]
    loop_toks = list(range(10, 110)) + list(range(500, 516)) * 120  # 2020 tokens total
    engine = _FakeVllmEngine(
        {
            f"{req_id}::s0": (clean_toks, "stop", 151645),
            f"{req_id}::s1": (loop_toks, "length", None),
        }
    )
    item = EvaluationItem(
        item_id="item-1",
        source="openai/gsm8k:main/train",
        source_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
        role="diagnostic",
        prompt="What is 2+2?",
        reference_answer="4",
    )
    bound = _run_vllm_chunk_with_early_stop(
        engine,
        _FakeSamplingParams,
        ((item, req_id, (1, 2, 3)),),
        {"n": 2, "seed": 0, "max_tokens": 2048},
        cfg,
    )
    assert len(bound) == 1
    out = bound[0]
    assert out.early_stop_aborts == 1
    assert engine.aborted == [f"{req_id}::s1"]
    # Sample 0 finished naturally untouched
    assert out.outputs[0].finish_reason == "stop"
    assert out.outputs[0].stop_reason == 151645
    assert len(out.outputs[0].token_ids) == len(clean_toks)
    # Sample 1 was aborted well before 2020 tokens, marked as length with stop_reason=None
    assert out.outputs[1].finish_reason == "length"
    assert out.outputs[1].stop_reason is None
    assert len(out.outputs[1].token_ids) < 600


def _make_run_identity(role: str) -> EvaluationRunIdentity:
    item = EvaluationItem(
        item_id=f"gsm8k-{role}-001",
        source="openai/gsm8k:main/train",
        source_revision="e53f048856ff4f594e959d75785d2c2d37b678ee",
        role=role,
        prompt="Compute 3 + 4.",
        reference_answer="7",
    )
    profile = EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="Qwen/Qwen3.5-0.8B",
        model_revision="2fc06364715b967f1860aea9cf38778875588b17",
        tokenizer_repo="Qwen/Qwen3.5-0.8B",
        tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
        chat_template_sha256="a" * 64,
        backend="vllm",
        backend_version="0.35.0",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=(151645,),
        max_new_tokens=2048,
        max_model_len=4096,
        samples_per_item=1,
    )
    return EvaluationRunIdentity(DatasetManifest((item,)), profile, code_revision="0" * 40)


@pytest.mark.parametrize("forbidden_role", ["confirmation", "clean_reference", "benchmark"])
def test_run_resumable_generation_refuses_early_stop_on_protected_roles(tmp_path: Path, forbidden_role: str):
    identity = _make_run_identity(forbidden_role)
    item_id = identity.dataset.items[0].item_id
    with pytest.raises(ValueError, match="diagnostic/development"):
        run_resumable_generation(
            identity,
            candidate_id="base",
            expected_prompt_contexts={item_id: ((1, 2, 3), True)},
            output_jsonl_path=tmp_path / "out.jsonl",
            backend_version="0.35.0",
            early_stop_loop=EarlyStopLoopConfig(),
        )
    assert not (tmp_path / "out.jsonl").exists()


def test_run_resumable_generation_records_early_stop_telemetry_on_diagnostic(tmp_path: Path):
    identity = _make_run_identity("diagnostic")
    item_id = identity.dataset.items[0].item_id
    cfg = EarlyStopLoopConfig(max_period=32, min_repeats=6, min_loop_tokens=192, tail_window=512, check_interval=64)

    def _fake_batch(requests, sampling_kwargs):
        _item, req_id, prompt_ids = requests[0]
        comp = SimpleNamespace(
            index=0,
            token_ids=tuple([42] * 256),
            text="loop",
            finish_reason="length",
            stop_reason=None,
        )
        return (
            SimpleNamespace(
                request_id=req_id,
                prompt_token_ids=prompt_ids,
                outputs=(comp,),
                finished=True,
                early_stop_aborts=1,
            ),
        )

    telem_path = tmp_path / "base.telemetry.json"
    summary = run_resumable_generation(
        identity,
        candidate_id="base",
        expected_prompt_contexts={item_id: ((1, 2, 3), True)},
        output_jsonl_path=tmp_path / "base.jsonl",
        telemetry_path=telem_path,
        backend_version="0.35.0",
        early_stop_loop=cfg,
        generate_batch_fn=_fake_batch,
    )
    assert summary.early_stop_loop_aborts == 1
    telem = json.loads(telem_path.read_text(encoding="utf-8"))
    assert telem["early_stop_loop_aborts"] == 1
    assert telem["early_stop_loop_config"] == cfg.to_dict()


def test_doctor_env_reports_fast_linear_attention_kernels(tmp_path: Path):
    report = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=lambda: {
            "python": "3.13.18",
            "torch": "2.14.0",
            "transformers": "5.24.1",
            "safetensors": "0.5.3",
            "vllm": "0.35.0",
            "math_verify": "0.9.0",
            "causal_conv1d": "1.5.0",
            "flash_linear_attention": "0.2.1",
            "in_colab": True,
            "cuda_available": True,
            "device_name": "NVIDIA L4",
            "cuda_capability": (8, 9),
            "bf16_hardware_supported": True,
            "vram_free_bytes": 21 * 1024**3,
            "vram_total_bytes": 22 * 1024**3,
        },
        disk_free_fn=lambda _: 100 * 1024**3,
    )
    assert report.packages["causal_conv1d"] == "1.5.0"
    assert report.packages["flash_linear_attention"] == "0.2.1"
    assert report.fp8_hardware_supported is True
    rendered = format_doctor_report(report)
    assert "Fast Kernels   : causal_conv1d=1.5.0 | flash_linear_attention=0.2.1" in rendered
    assert "fp8_hw=True" in rendered


def test_doctor_env_fp8_hardware_capability_triage(tmp_path: Path):
    base_probe = {
        "python": "3.13.18",
        "torch": "2.14.0",
        "transformers": "5.24.1",
        "safetensors": "0.5.3",
        "vllm": "0.35.0",
        "math_verify": "0.9.0",
        "in_colab": True,
        "cuda_available": True,
        "vram_free_bytes": 40 * 1024**3,
        "vram_total_bytes": 40 * 1024**3,
    }
    # Turing T4 (sm_75): no BF16, no FP8-Marlin, no native FP8
    r_t4 = diagnose_environment(
        required_mode="t4-exploratory",
        output_dir=tmp_path,
        env_probe_fn=lambda: {**base_probe, "device_name": "Tesla T4", "cuda_capability": (7, 5), "gpu_count": 1},
        disk_free_fn=lambda _: 100 * 1024**3,
    )
    assert r_t4.bf16_hardware_supported is False
    assert r_t4.fp8_w8a16_marlin_supported is False
    assert r_t4.fp8_hardware_supported is False
    assert r_t4.gpu_count == 1

    # A100 (sm_80): BF16 + W8A16 FP8-Marlin ready, NO native sm>=8.9 FP8/KV-cache
    r_a100 = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=lambda: {**base_probe, "device_name": "NVIDIA A100", "cuda_capability": (8, 0), "gpu_count": 1},
        disk_free_fn=lambda _: 100 * 1024**3,
    )
    assert r_a100.bf16_hardware_supported is True
    assert r_a100.fp8_w8a16_marlin_supported is True
    assert r_a100.fp8_hardware_supported is False
    assert r_a100.gpu_count == 1

    # Dual RTX 3090 NVLink (sm_86, gpu_count=2): BF16 + W8A16 FP8-Marlin ready, NO native sm>=8.9 FP8/KV-cache
    r_3090 = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=lambda: {
            **base_probe,
            "in_colab": False,
            "device_name": "NVIDIA GeForce RTX 3090",
            "cuda_capability": (8, 6),
            "gpu_count": 2,
            "vram_free_bytes": 23 * 1024**3,
            "vram_total_bytes": 24 * 1024**3,
        },
        disk_free_fn=lambda _: 100 * 1024**3,
    )
    assert r_3090.bf16_hardware_supported is True
    assert r_3090.fp8_w8a16_marlin_supported is True
    assert r_3090.fp8_hardware_supported is False
    assert r_3090.gpu_count == 2
    rendered_3090 = format_doctor_report(r_3090)
    assert "gpus=2" in rendered_3090
    assert "fp8_hw=False, fp8_w8a16=True" in rendered_3090

    # Blackwell G4 (sm_120): BF16 + W8A16 + native FP8 ready
    r_g4 = diagnose_environment(
        required_mode="strict-bf16",
        output_dir=tmp_path,
        env_probe_fn=lambda: {**base_probe, "device_name": "NVIDIA RTX PRO 6000", "cuda_capability": (12, 0), "gpu_count": 1},
        disk_free_fn=lambda _: 100 * 1024**3,
    )
    assert r_g4.bf16_hardware_supported is True
    assert r_g4.fp8_w8a16_marlin_supported is True
    assert r_g4.fp8_hardware_supported is True


def test_vllm_quantization_kwargs_validation():
    assert _vllm_quantization_kwargs() == {}
    assert _vllm_quantization_kwargs("fp8", "auto") == {"quantization": "fp8"}
    assert _vllm_quantization_kwargs("gptq_marlin", "auto") == {"quantization": "gptq_marlin"}
    assert _vllm_quantization_kwargs("awq_marlin", "auto") == {"quantization": "awq_marlin"}
    assert _vllm_quantization_kwargs("fp8", "fp8") == {"quantization": "fp8", "kv_cache_dtype": "fp8"}
    assert _vllm_quantization_kwargs(None, "fp8_e4m3") == {"kv_cache_dtype": "fp8_e4m3"}
    assert "fp8" in SUPPORTED_VLLM_QUANTIZATIONS
    assert "gptq_marlin" in SUPPORTED_VLLM_QUANTIZATIONS
    assert "awq_marlin" in SUPPORTED_VLLM_QUANTIZATIONS
    assert "fp8" in SUPPORTED_VLLM_KV_CACHE_DTYPES

    with pytest.raises(ValueError, match="quantization"):
        _vllm_quantization_kwargs("int3_magic", "auto")
    with pytest.raises(ValueError, match="kv_cache_dtype"):
        _vllm_quantization_kwargs("fp8", "int4")


def test_vllm_runtime_kwargs_ampere_tp_and_mtp():
    assert _vllm_runtime_kwargs() == {}
    assert _vllm_runtime_kwargs(quantization="fp8", kv_cache_dtype="auto", tensor_parallel_size=2) == {
        "quantization": "fp8",
        "tensor_parallel_size": 2,
    }
    assert _vllm_runtime_kwargs(tensor_parallel_size=2, mtp_speculative_tokens=3, max_num_seqs=32) == {
        "tensor_parallel_size": 2,
        "speculative_config": {"method": "mtp", "num_speculative_tokens": 3},
        "enable_prefix_caching": False,
        "max_num_seqs": 32,
    }
    with pytest.raises(ValueError, match="max_num_seqs"):
        _vllm_runtime_kwargs(max_num_seqs=0)
    with pytest.raises(ValueError, match="max_num_seqs"):
        _vllm_runtime_kwargs(max_num_seqs=5000)
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        _vllm_runtime_kwargs(tensor_parallel_size=0)
    with pytest.raises(ValueError, match="tensor_parallel_size"):
        _vllm_runtime_kwargs(tensor_parallel_size=32)
    with pytest.raises(ValueError, match="mtp_speculative_tokens"):
        _vllm_runtime_kwargs(mtp_speculative_tokens=9)
    with pytest.raises(ValueError, match="mtp_speculative_tokens"):
        _vllm_runtime_kwargs(mtp_speculative_tokens=-1)


def test_run_resumable_generation_refuses_quantization_on_source_reproduction_and_records_on_validated(tmp_path: Path):
    from llm_loop_fix.records import SOURCE_CHAT_TEMPLATE_SHA256

    # Strict source_reproduction profile MUST refuse quantization, non-auto kv_cache_dtype, and MTP speculation!
    src_item = EvaluationItem(
        item_id="gsm8k-src-001",
        source="openai/gsm8k:main/test",
        source_revision="740312add88f781978c0658806c59bc2815b9866",
        role="benchmark",
        prompt="Compute 2 + 2.",
        reference_answer="4",
    )
    src_profile = EvaluationProfile(
        track="source_reproduction",
        task="gsm8k",
        model_repo="Qwen/Qwen3.5-0.8B",
        model_revision="2fc06364715b967f1860aea9cf38778875588b17",
        tokenizer_repo="Qwen/Qwen3.5-0.8B",
        tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version="0.35.0",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="b" * 64,
        eos_token_ids=(248046, 248044),
        max_new_tokens=32768,
        max_model_len=34816,
        samples_per_item=2,
    )
    src_ident = EvaluationRunIdentity(DatasetManifest((src_item,)), src_profile, code_revision="0" * 40)
    with pytest.raises(ValueError, match="forbidden on strict source_reproduction"):
        run_resumable_generation(
            src_ident,
            candidate_id="base",
            expected_prompt_contexts={"gsm8k-src-001": ((1, 2, 3), True)},
            output_jsonl_path=tmp_path / "src.jsonl",
            backend_version="0.35.0",
            quantization="fp8",
        )
    with pytest.raises(ValueError, match="forbidden on strict source_reproduction"):
        run_resumable_generation(
            src_ident,
            candidate_id="base",
            expected_prompt_contexts={"gsm8k-src-001": ((1, 2, 3), True)},
            output_jsonl_path=tmp_path / "src.jsonl",
            backend_version="0.35.0",
            kv_cache_dtype="fp8",
        )
    with pytest.raises(ValueError, match="forbidden on strict source_reproduction"):
        run_resumable_generation(
            src_ident,
            candidate_id="base",
            expected_prompt_contexts={"gsm8k-src-001": ((1, 2, 3), True)},
            output_jsonl_path=tmp_path / "src.jsonl",
            backend_version="0.35.0",
            mtp_speculative_tokens=2,
        )

    # validated_repair run accepts quantization + kv_cache_dtype + TP + MTP and records all in summary & telemetry
    val_ident = _make_run_identity("development")
    item_id = val_ident.dataset.items[0].item_id

    def _fake_batch(requests, sampling_kwargs):
        _item, req_id, prompt_ids = requests[0]
        comp = SimpleNamespace(index=0, token_ids=(10, 151645), text="7", finish_reason="stop", stop_reason=151645)
        return (SimpleNamespace(request_id=req_id, prompt_token_ids=prompt_ids, outputs=(comp,), finished=True),)

    telem_path = tmp_path / "dev_fp8.telemetry.json"
    summary = run_resumable_generation(
        val_ident,
        candidate_id="targeted_a3",
        expected_prompt_contexts={item_id: ((1, 2, 3), True)},
        output_jsonl_path=tmp_path / "dev_fp8.jsonl",
        telemetry_path=telem_path,
        backend_version="0.35.0",
        quantization="fp8",
        kv_cache_dtype="auto",
        tensor_parallel_size=2,
        mtp_speculative_tokens=2,
        generate_batch_fn=_fake_batch,
    )
    assert summary.vllm_quantization == "fp8"
    assert summary.vllm_kv_cache_dtype == "auto"
    assert summary.tensor_parallel_size == 2
    assert summary.mtp_speculative_tokens == 2
    telem = json.loads(telem_path.read_text(encoding="utf-8"))
    assert telem["vllm_quantization"] == "fp8"
    assert telem["vllm_kv_cache_dtype"] == "auto"
    assert telem["tensor_parallel_size"] == 2
    assert telem["mtp_speculative_tokens"] == 2


def test_compute_probe_max_memory_reserves_activation_headroom():
    from llm_loop_fix.runner import compute_probe_max_memory

    gib = 1024 ** 3
    # NVIDIA L4 (22.03 GiB): reserves 7 GiB -> ~15 GiB cap so 18 GiB 9B offloads overflow cleanly
    l4 = compute_probe_max_memory({0: int(22.03 * gib)}, cpu_ram_bytes=int(53.0 * gib))
    assert int(l4[0].removesuffix("MiB")) == int((22.03 - 7.0) * 1024)
    assert int(l4["cpu"].removesuffix("MiB")) == int((53.0 - 4.0) * 1024)

    # Dual RTX 3090 (2x 24 GiB): reserves 7 GiB per GPU -> 17 GiB/GPU
    dual_3090 = compute_probe_max_memory({0: 24 * gib, 1: 24 * gib}, cpu_ram_bytes=64 * gib)
    assert dual_3090[0] == f"{17 * 1024}MiB"
    assert dual_3090[1] == f"{17 * 1024}MiB"

    # A100-80GB (79.25 GiB): reserves 8 GiB -> 71.25 GiB cap (67 GiB 35B-A3B stays 100% on GPU)
    a100 = compute_probe_max_memory({0: int(79.25 * gib)})
    assert int(a100[0].removesuffix("MiB")) > 68 * 1024
    assert a100["cpu"] == "64GiB"
