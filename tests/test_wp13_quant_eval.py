"""Offline unit and live localhost HTTP integration tests for WP13 Slice 3."""

from __future__ import annotations

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
from typing import Any

from llm_loop_fix.cli import main as cli_main
from llm_loop_fix.quant_eval import (
    LLAMA_SERVER_ADMISSION_SCHEMA,
    LLAMA_SERVER_PERPLEXITY_SCHEMA,
    QUANT_SURVIVAL_GATE_G2_SCHEMA,
    QuantSurvivalGateG2Policy,
    admit_llama_server_runtime,
    evaluate_quant_survival_gate_g2,
    measure_llama_server_clean_perplexity,
    run_resumable_llama_server_generation,
    validate_quant_survival_gate_g2_report,
)
from llm_loop_fix.records import (
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationHealth,
    GenerationRecord,
    QualityObservation,
    SampleKey,
    ThinkingObservation,
    load_generation_records_jsonl,
    record_to_json,
)
from llm_loop_fix.selection import (
    CandidateSelectionSpec,
    ConfirmationPolicy,
    DevelopmentSelectionPolicy,
    evaluate_confirmation_gate,
    select_development_candidate,
)


def _make_profile(
    *,
    backend: str = "llama_server",
    backend_version: str = "llama.cpp-b13024",
    dtype: str = "gguf_q4_k_m_q8_pinned",
    samples_per_item: int = 1,
    temperature: float = 0.0,
    presence_penalty: float | None = None,
) -> EvaluationProfile:
    eff_penalty = (0.0 if temperature == 0.0 else 1.5) if presence_penalty is None else presence_penalty
    return EvaluationProfile(
        track="validated_repair",
        task="gsm8k",
        model_repo="Qwen/Qwen3.5-0.8B",
        model_revision="2fc06364715b967f1860aea9cf38778875588b17",
        tokenizer_repo="Qwen/Qwen3.5-0.8B",
        tokenizer_revision="2fc06364715b967f1860aea9cf38778875588b17",
        chat_template_sha256="273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80",
        backend=backend,
        backend_version=backend_version,
        dtype=dtype,
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="a" * 64,
        eos_token_ids=(151645,),
        temperature=temperature,
        top_p=1.0 if temperature == 0.0 else 0.95,
        top_k=1 if temperature == 0.0 else 20,
        presence_penalty=eff_penalty,
        max_new_tokens=64,
        max_model_len=256,
        samples_per_item=samples_per_item,
    )


def _make_run_and_contexts(
    *,
    role: str,
    count: int,
    prefix: str,
    profile: EvaluationProfile,
    prompt_template: str | None = None,
) -> tuple[EvaluationRunIdentity, dict[str, tuple[tuple[int, ...], bool]]]:
    role_templates = {
        "development": "Algebraic development drill #{idx}: evaluate the sum {a} plus {b} and show intermediate steps.",
        "confirmation": "Held-out arithmetic verification task {idx} ({prefix}): find the exact total of {a} apples and {b} oranges.",
        "clean_reference": "Clean reference benchmark question {idx}: calculate {a} added to {b} concisely.",
    }
    template = prompt_template or role_templates.get(
        role,
        "Standalone synthetic exercise {prefix}-{idx}: sum integers {a} and {b}.",
    )
    items = tuple(
        EvaluationItem(
            item_id=f"{prefix}-{idx:03d}",
            source="unit-test/synthetic-gsm8k",
            source_revision="1" * 40,
            role=role,  # type: ignore[arg-type]
            prompt=template.format(prefix=prefix, idx=idx, a=idx, b=idx + 1),
            reference_answer=str(2 * idx + 1),
            evaluator_id="math-verify",
        )
        for idx in range(count)
    )
    run = EvaluationRunIdentity(DatasetManifest(items), profile, "2" * 40)
    contexts = {
        item.item_id: ((100 + idx, 200 + idx, 300 + idx, 400 + idx), True)
        for idx, item in enumerate(items)
    }
    return run, contexts


def _make_graded_record(
    run: EvaluationRunIdentity,
    item: EvaluationItem,
    *,
    candidate_id: str,
    prompt_ids: tuple[int, ...],
    correct: bool,
    text: str | None = None,
    tail_degen: bool = False,
    finish_reason: str = "stop",
    usable: bool = True,
) -> GenerationRecord:
    if text is None:
        text = f"Step 1. </think> \\boxed{{{item.reference_answer if correct else '999999'}}}"
    thinking_obs = ThinkingObservation(
        required=run.profile.thinking,
        opening_from_prompt=True,
        open_delimiter_observed=("<think>" in text),
        close_delimiter_observed=("</think>" in text),
        closure_complete=("</think>" in text and "<think>" not in text),
        malformed=("<think>" in text),
    )
    health = GenerationHealth(
        cap_hit=(finish_reason == "length"),
        thinking=thinking_obs,
        repetition_detected=tail_degen,
        tail_degeneration_detected=tail_degen,
        observation_version="finish-thinking-v1",
    )
    quality = QualityObservation(
        extractor_id="math-boxed-v1",
        grader_id="math-verify:0.9.0",
        extracted_answer=(item.reference_answer if correct else "999999") if usable else None,
        usability="usable" if usable else "empty",
        correctness=correct if usable else False,
        grader_status="graded",
    )
    gen_tokens = (11, 22, 33, 151645) if finish_reason == "stop" else (11, 22, 33, 44)
    return GenerationRecord(
        experiment_id=run.sha256,
        candidate_id=candidate_id,
        profile_id=run.profile.sha256,
        key=SampleKey(item.item_id, 0, run.profile.sampling_seed),
        prompt_tokens=len(prompt_ids),
        generated_token_ids=gen_tokens,
        generated_text=text,
        finish_reason=finish_reason,  # type: ignore[arg-type]
        quality=quality,
        thinking_open_from_prompt=True,
        health=health,
        prompt_token_ids=prompt_ids,
        backend_request_id=f"{run.sha256[:12]}:{candidate_id}:{item.item_id}",
        backend_finish_reason=finish_reason,
        backend_stop_reason=151645 if finish_reason == "stop" else None,
    )


class _MockLlamaServer:
    """Thread-safe ephemeral localhost HTTP server simulating llama.cpp llama-server."""

    def __init__(self, state: dict[str, Any]) -> None:
        self.state = state
        self.requests_seen: list[dict[str, Any]] = []
        state_ref = self.state
        seen_ref = self.requests_seen

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def _send_json(self, code: int, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                if self.path == "/health":
                    code = int(state_ref.get("health_code", 200))
                    self._send_json(code, {"status": state_ref.get("health_status", "ok")})
                    return
                if self.path == "/props":
                    props: dict[str, Any] = {
                        "model_path": state_ref.get("model_path", "/models/qwen4-35b-q4_q8pinned.gguf"),
                        "model_alias": state_ref.get("model_alias", "qwen4-pinned"),
                        "total_slots": 4,
                        "build_info": "b13024-mock",
                        "default_generation_settings": {"n_ctx": int(state_ref.get("n_ctx", 8192))},
                    }
                    if "chat_template" in state_ref:
                        props["chat_template"] = state_ref["chat_template"]
                    self._send_json(200, props)
                    return
                self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                seen_ref.append({"path": self.path, "body": body})

                if self.path == "/tokenize":
                    text = str(body.get("content", ""))
                    self._send_json(200, {"tokens": [10 + idx for idx in range(max(1, len(text.split())))]})
                    return

                if self.path == "/completion":
                    fail_after = state_ref.get("fail_after_completions")
                    comp_count = int(state_ref.get("completion_count", 0))
                    if fail_after is not None and comp_count >= int(fail_after):
                        self._send_json(503, {"error": "simulated crash mid-run"})
                        return
                    state_ref["completion_count"] = comp_count + 1

                    prompt = body.get("prompt")
                    if not isinstance(prompt, list) or not all(type(t) is int for t in prompt):
                        self._send_json(400, {"error": "prompt must be raw integer token IDs"})
                        return

                    if int(body.get("n_predict", 0)) == 0:
                        mode = state_ref.get("ppl_mode", "completion_probabilities")
                        lp_val = float(state_ref.get("fixed_logprob", -math.log(2.5)))
                        if mode == "prompt_logprobs":
                            self._send_json(
                                200,
                                {
                                    "content": "",
                                    "prompt_logprobs": [None] + [lp_val for _ in prompt[1:]],
                                },
                            )
                        else:
                            series = [
                                {"id": tok, "logprob": 0.0 if idx == 0 else lp_val}
                                for idx, tok in enumerate(prompt)
                            ]
                            self._send_json(
                                200,
                                {
                                    "content": "",
                                    "completion_probabilities": series,
                                },
                            )
                        return

                    seed = int(body.get("seed", 0))
                    if state_ref.get("force_limit", False):
                        self._send_json(
                            200,
                            {
                                "content": f"truncated seed={seed}",
                                "tokens": [71, 72, 73, 74],
                                "stop_type": "limit",
                                "stopped_limit": True,
                            },
                        )
                    else:
                        self._send_json(
                            200,
                            {
                                "content": f"done seed={seed} </think> \\boxed{{42}}",
                                "tokens": [51, 52, 151645],
                                "stop_type": "eos",
                                "stopped_eos": True,
                            },
                        )
                    return

                self._send_json(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> "_MockLlamaServer":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5.0)


def _build_confirmed_bf16_report(
    *,
    num_problems: int = 32,
    bf16_rescues: int = 8,
) -> tuple[dict[str, Any], EvaluationRunIdentity, dict[str, tuple[tuple[int, ...], bool]]]:
    bf16_profile = _make_profile(backend="vllm", backend_version="0.20.1", dtype="bfloat16", samples_per_item=1)
    dev_run, dev_ctx = _make_run_and_contexts(role="development", count=16, prefix="dev", profile=bf16_profile)
    conf_run, conf_ctx = _make_run_and_contexts(role="confirmation", count=num_problems, prefix="conf", profile=bf16_profile)

    dev_base = [
        _make_graded_record(dev_run, item, candidate_id="bf16_base", prompt_ids=dev_ctx[item.item_id][0], correct=(idx >= 6))
        for idx, item in enumerate(dev_run.dataset.items)
    ]
    dev_cand = [
        _make_graded_record(dev_run, item, candidate_id="bf16_patch", prompt_ids=dev_ctx[item.item_id][0], correct=(idx >= 2))
        for idx, item in enumerate(dev_run.dataset.items)
    ]
    selection = select_development_candidate(
        dev_run,
        dev_base,
        baseline_candidate_id="bf16_base",
        candidates=[(CandidateSelectionSpec(candidate_id="bf16_patch", alpha=3.0, proposal_sha256="c" * 64), dev_cand)],
        policy=DevelopmentSelectionPolicy(min_net_accuracy_gain=0.05),
        expected_prompt_contexts=dev_ctx,
        limits=BatchLimits.for_run(dev_run),
    )
    assert selection.outcome == "selected"

    conf_base = [
        _make_graded_record(
            conf_run,
            item,
            candidate_id="bf16_base",
            prompt_ids=conf_ctx[item.item_id][0],
            correct=(idx >= bf16_rescues),
        )
        for idx, item in enumerate(conf_run.dataset.items)
    ]
    conf_cand = [
        _make_graded_record(
            conf_run,
            item,
            candidate_id="bf16_patch",
            prompt_ids=conf_ctx[item.item_id][0],
            correct=True,
        )
        for item in conf_run.dataset.items
    ]
    report = evaluate_confirmation_gate(
        selection,
        development_run=dev_run,
        confirmation_run=conf_run,
        confirmation_baseline_records=conf_base,
        confirmation_candidate_records=conf_cand,
        policy=ConfirmationPolicy(
            min_problems=num_problems,
            require_clean_preservation=False,
            permutation_replicates=1024,
        ),
        confirmation_prompt_contexts=conf_ctx,
        limits=BatchLimits.for_run(conf_run),
    )
    assert report.outcome == "confirmed", report.failure_reasons
    return json.loads(report.to_json()), conf_run, conf_ctx


def test_llama_server_admission_and_template_audit() -> None:
    clean_template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    clean_sha = hashlib.sha256(clean_template.encode("utf-8")).hexdigest()
    state: dict[str, Any] = {
        "health_status": "ok",
        "n_ctx": 16384,
        "model_path": "/weights/Qwen4-35B-IQ3_XXS-Q8pinned.gguf",
        "chat_template": clean_template,
    }
    with _MockLlamaServer(state) as srv:
        receipt = admit_llama_server_runtime(
            srv.url,
            expected_min_ctx=8192,
            expected_model_substring="Q8pinned",
            expected_chat_template_sha256=clean_sha,
            reject_suspicious_embedded_template=True,
            probe_tokenize_text="Hello world test",
        )
        assert receipt.schema == LLAMA_SERVER_ADMISSION_SCHEMA
        assert receipt.health_status == "ok"
        assert receipt.n_ctx == 16384
        assert receipt.raw_token_id_prompting_enforced is True
        assert receipt.embedded_chat_template_audit["suspicious"] is False
        assert receipt.tokenize_probe_ok is True
        assert receipt.tokenize_probe_token_count == 3

        # Reject insufficient n_ctx
        try:
            admit_llama_server_runtime(srv.url, expected_min_ctx=65536)
            raise AssertionError("Expected n_ctx mismatch ValueError")
        except ValueError as exc:
            assert "n_ctx" in str(exc)

        # Detect and optionally reject suspicious {REASON:...} in-band prompt-injection template
        state["chat_template"] = "{% if '{REASON:' in msg %}...AI Construct...{% endif %}"
        warn_receipt = admit_llama_server_runtime(srv.url, reject_suspicious_embedded_template=False)
        assert warn_receipt.embedded_chat_template_audit["suspicious"] is True
        assert "in_band_reason_control_marker" in warn_receipt.embedded_chat_template_audit["warnings"]
        assert "embedded_persona_construct_marker" in warn_receipt.embedded_chat_template_audit["warnings"]

        try:
            admit_llama_server_runtime(srv.url, reject_suspicious_embedded_template=True)
            raise AssertionError("Expected suspicious embedded template rejection")
        except ValueError as exc:
            assert "zero-trust audit" in str(exc)

        # Reject unhealthy server
        state["health_status"] = "loading model"
        try:
            admit_llama_server_runtime(srv.url)
            raise AssertionError("Expected unhealthy runtime rejection")
        except RuntimeError as exc:
            assert "not ready" in str(exc)

    # Reject non-HTTP URL schemes
    try:
        admit_llama_server_runtime("file:///etc/passwd")
        raise AssertionError("Expected non-HTTP URL rejection")
    except ValueError as exc:
        assert "http://" in str(exc)


def test_llama_server_resumable_generation_and_crash_recovery() -> None:
    profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024", samples_per_item=2)
    run, contexts = _make_run_and_contexts(role="confirmation", count=4, prefix="gguf", profile=profile)

    # Crash after 2 items x 2 samples = 4 completions
    state: dict[str, Any] = {"fail_after_completions": 4, "completion_count": 0}
    with tempfile.TemporaryDirectory() as tmp:
        out_jsonl = Path(tmp) / "gguf_pinned.jsonl"
        telem_json = Path(tmp) / "gguf_pinned.telemetry.json"
        with _MockLlamaServer(state) as srv:
            try:
                run_resumable_llama_server_generation(
                    run,
                    candidate_id="q4_pinned_q8",
                    expected_prompt_contexts=contexts,
                    output_jsonl_path=out_jsonl,
                    server_url=srv.url,
                    backend_version="llama.cpp-b13024",
                    telemetry_path=telem_json,
                )
                raise AssertionError("Expected simulated HTTP 503 crash")
            except RuntimeError as exc:
                assert "HTTP 503" in str(exc)

            # Verify first 2 items (4 records) were fsynced cleanly
            partial_records = load_generation_records_jsonl(out_jsonl, limits=BatchLimits.for_run(run))
            assert len(partial_records) == 4

            # Recover server and resume without duplicating items 0 and 1
            state["fail_after_completions"] = None
            summary = run_resumable_llama_server_generation(
                run,
                candidate_id="q4_pinned_q8",
                expected_prompt_contexts=contexts,
                output_jsonl_path=out_jsonl,
                server_url=srv.url,
                backend_version="llama.cpp-b13024",
                telemetry_path=telem_json,
            )
            assert summary.total_items == 4
            assert summary.resumed_items == 2
            assert summary.newly_generated_items == 2
            assert summary.total_records == 8

            # Verify every /completion request sent raw integer prompt_token_ids and cache_prompt=False
            comp_reqs = [r["body"] for r in srv.requests_seen if r["path"] == "/completion"]
            assert len(comp_reqs) == 9  # 4 ok + 1 failed 503 + 4 resumed ok
            for req in comp_reqs:
                assert isinstance(req["prompt"], list) and all(type(t) is int for t in req["prompt"])
                assert req["return_tokens"] is True
                assert req["cache_prompt"] is False

        final_records = load_generation_records_jsonl(out_jsonl, limits=BatchLimits.for_run(run))
        validated = run.validate_generations(
            final_records,
            candidate_id="q4_pinned_q8",
            expected_prompt_contexts=contexts,
            limits=BatchLimits.for_run(run),
        )
        assert len(validated) == 8
        telem = json.loads(telem_json.read_text(encoding="utf-8"))
        assert telem["status"] == "completed"
        assert telem["raw_token_id_prompting_enforced"] is True


def test_llama_server_greedy_preserves_nonzero_presence_penalty() -> None:
    profile = _make_profile(
        backend="llama_server",
        backend_version="llama.cpp-b13024",
        samples_per_item=1,
        temperature=0.0,
        presence_penalty=1.5,
    )
    run, contexts = _make_run_and_contexts(role="confirmation", count=2, prefix="greedy_pp", profile=profile)
    state: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        out_jsonl = Path(tmp) / "greedy_pp.jsonl"
        with _MockLlamaServer(state) as srv:
            run_resumable_llama_server_generation(
                run,
                candidate_id="greedy_pp_cand",
                expected_prompt_contexts=contexts,
                output_jsonl_path=out_jsonl,
                server_url=srv.url,
                backend_version="llama.cpp-b13024",
            )
            comp_reqs = [r["body"] for r in srv.requests_seen if r["path"] == "/completion"]
            assert len(comp_reqs) == 2
            for req in comp_reqs:
                assert req["temperature"] == 0.0
                assert req["top_p"] == 1.0
                assert req["top_k"] == 1
                assert math.isclose(req["presence_penalty"], 1.5, rel_tol=1e-9)


def test_llama_server_clean_perplexity_exact_math() -> None:
    profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024", samples_per_item=1)
    clean_run, clean_ctx = _make_run_and_contexts(role="clean_reference", count=3, prefix="clean", profile=profile)

    expected_ppl = 3.25
    state: dict[str, Any] = {
        "ppl_mode": "completion_probabilities",
        "fixed_logprob": -math.log(expected_ppl),
    }
    with _MockLlamaServer(state) as srv:
        receipt = measure_llama_server_clean_perplexity(
            clean_run,
            clean_ctx,
            server_url=srv.url,
            model_label="qwen4-iq3_xxs-q8pinned",
            dtype="IQ3_XXS+Q8_0",
        )
        assert receipt.schema == LLAMA_SERVER_PERPLEXITY_SCHEMA
        assert receipt.sequence_count == 3
        assert receipt.total_predicted_tokens == 9  # 3 items * (4 - 1) tokens
        assert math.isclose(receipt.clean_perplexity, expected_ppl, rel_tol=1e-9)

        # Also verify prompt_logprobs response format
        state["ppl_mode"] = "prompt_logprobs"
        state["fixed_logprob"] = -math.log(4.5)
        receipt2 = measure_llama_server_clean_perplexity(
            clean_run,
            clean_ctx,
            server_url=srv.url,
            model_label="qwen4-iq3_xxs-q8pinned",
        )
        assert math.isclose(receipt2.clean_perplexity, 4.5, rel_tol=1e-9)


_FRESH_QUANT_CONFIRM_TEMPLATE = (
    "Fresh quantized survival geometry problem #{idx} [{prefix}]: "
    "a warehouse stacks {a} steel beams beside {b} copper pipes; compute the combined inventory count."
)


def test_gate_g2_pass_with_unpinned_ablation() -> None:
    bf16_report, bf16_conf_run, _ = _build_confirmed_bf16_report(num_problems=32, bf16_rescues=8)
    quant_profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024", dtype="IQ3_XXS+Q8_0")
    quant_run, quant_ctx = _make_run_and_contexts(
        role="confirmation",
        count=32,
        prefix="qconf",
        profile=quant_profile,
        prompt_template=_FRESH_QUANT_CONFIRM_TEMPLATE,
    )

    # Quantized baseline: 24/32 correct, 8 looping with repeated "Wait, but wait..." backtracks
    q_base = [
        _make_graded_record(
            quant_run,
            item,
            candidate_id="iq3_base",
            prompt_ids=quant_ctx[item.item_id][0],
            correct=(idx >= 8),
            text=(
                "Wait, let me double-check. But wait, hold on. </think> \\boxed{999999}"
                if idx < 8
                else f"Direct solution. </think> \\boxed{{{item.reference_answer}}}"
            ),
            tail_degen=(idx < 8),
        )
        for idx, item in enumerate(quant_run.dataset.items)
    ]
    # Pinned Q8_0 arm: rescues all 8/8 (100% BF16 retention), cuts backtracks from 32 -> 1 (96.9% >= 70%)
    q_pinned = [
        _make_graded_record(
            quant_run,
            item,
            candidate_id="iq3_q8_pinned",
            prompt_ids=quant_ctx[item.item_id][0],
            correct=True,
            text=(
                f"Wait once, solved. </think> \\boxed{{{item.reference_answer}}}"
                if idx == 0
                else f"Clean direct solution. </think> \\boxed{{{item.reference_answer}}}"
            ),
            tail_degen=False,
        )
        for idx, item in enumerate(quant_run.dataset.items)
    ]
    # Unpinned Q4/IQ3 arm: collapses to only 3/8 rescued (37.5% retention -> loses 62.5% > 25%)
    q_unpinned = [
        _make_graded_record(
            quant_run,
            item,
            candidate_id="iq3_unpinned",
            prompt_ids=quant_ctx[item.item_id][0],
            correct=(idx >= 5),
            tail_degen=(idx < 5),
        )
        for idx, item in enumerate(quant_run.dataset.items)
    ]

    policy = QuantSurvivalGateG2Policy(
        min_problems=32,
        min_bf16_rescue_retention_ratio=0.95,
        max_permutation_p_value=0.05,
        require_clean_perplexity=True,
        max_clean_perplexity_ratio=1.03,
        min_backtrack_reduction_fraction=0.70,
        permutation_replicates=1024,
    )
    report = evaluate_quant_survival_gate_g2(
        bf16_report,
        bf16_confirmation_run=bf16_conf_run,
        quant_confirmation_run=quant_run,
        quant_baseline_records=q_base,
        quant_pinned_records=q_pinned,
        baseline_candidate_id="iq3_base",
        pinned_candidate_id="iq3_q8_pinned",
        quant_format_label="GSQ-RCO_IQ3_XXS+Q8_0_pinned",
        policy=policy,
        quant_prompt_contexts=quant_ctx,
        baseline_clean_perplexity=4.00,
        candidate_clean_perplexity=4.04,  # 1.01x <= 1.03x
        quant_unpinned_records=q_unpinned,
        unpinned_candidate_id="iq3_unpinned",
    )
    assert report.schema == QUANT_SURVIVAL_GATE_G2_SCHEMA
    assert report.outcome == "confirmed_quant_survival", report.failure_reasons
    assert report.empirical_quant_gate_g2_passed is True
    assert report.overlap_disjoint is True
    assert report.bf16_confirmation_run_sha256 == bf16_conf_run.sha256
    assert report.bf16_confirmation_dataset_sha256 == bf16_conf_run.dataset.sha256
    assert report.quant_confirmation_dataset_sha256 == quant_run.dataset.sha256
    assert report.failure_reasons == ()
    assert math.isclose(report.bf16_rescue_retention_ratio or 0.0, 1.0, rel_tol=1e-9)
    assert report.clean_perplexity_ratio is not None and math.isclose(report.clean_perplexity_ratio, 1.01, rel_tol=1e-9)
    assert report.pinned_backtrack_metrics is not None
    assert (report.pinned_backtrack_metrics["backtrack_reduction_fraction"] or 0.0) >= 0.90

    # Verify unpinned ablation caught the collapse (>25% rescue loss)
    assert report.unpinned_ablation is not None
    assert report.unpinned_ablation["unpinned_collapsed"] is True
    assert report.unpinned_ablation["unpinned_verdict"] == "rejected_collapse_gt_25pct"
    assert math.isclose(report.unpinned_ablation["bf16_rescue_retention_ratio"], 0.375, rel_tol=1e-9)
    assert report.unpinned_ablation["pinning_recovery_delta"] > 0.15

    # Verify fail-closed report validator passes and rejects tampering
    parsed = json.loads(report.to_json())
    validated = validate_quant_survival_gate_g2_report(parsed, expected_report_sha256=report.sha256)
    assert validated["empirical_quant_gate_g2_passed"] is True

    tampered = dict(parsed)
    tampered["bf16_rescue_retention_ratio"] = 0.50
    try:
        validate_quant_survival_gate_g2_report(tampered)
        raise AssertionError("Expected tampered Gate G2 report rejection")
    except ValueError as exc:
        assert "integrity mismatch" in str(exc)


def test_gate_g2_fail_closed_rejections() -> None:
    bf16_report, bf16_conf_run, _ = _build_confirmed_bf16_report(num_problems=32, bf16_rescues=8)
    quant_profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024")
    quant_run, quant_ctx = _make_run_and_contexts(
        role="confirmation",
        count=32,
        prefix="qfail",
        profile=quant_profile,
        prompt_template=_FRESH_QUANT_CONFIRM_TEMPLATE,
    )

    q_base = [
        _make_graded_record(
            quant_run,
            item,
            candidate_id="q_base",
            prompt_ids=quant_ctx[item.item_id][0],
            correct=(idx >= 8),
            text="Wait, hold on. </think> \\boxed{999999}" if idx < 8 else f"</think> \\boxed{{{item.reference_answer}}}",
        )
        for idx, item in enumerate(quant_run.dataset.items)
    ]
    # Only 7/8 rescued (87.5% < 95% retention), 1 new tail degeneration, high PPL (1.05 > 1.03), poor backtrack cut (50% < 70%)
    q_weak = [
        _make_graded_record(
            quant_run,
            item,
            candidate_id="q_weak",
            prompt_ids=quant_ctx[item.item_id][0],
            correct=(idx != 0),
            text="Wait, hold on. </think> \\boxed{999999}" if idx < 4 else f"</think> \\boxed{{{item.reference_answer}}}",
            tail_degen=(idx == 10),
        )
        for idx, item in enumerate(quant_run.dataset.items)
    ]

    policy = QuantSurvivalGateG2Policy(
        min_problems=32,
        require_clean_perplexity=True,
        max_clean_perplexity_ratio=1.03,
        min_backtrack_reduction_fraction=0.70,
        permutation_replicates=1024,
    )
    report = evaluate_quant_survival_gate_g2(
        bf16_report,
        bf16_confirmation_run=bf16_conf_run,
        quant_confirmation_run=quant_run,
        quant_baseline_records=q_base,
        quant_pinned_records=q_weak,
        baseline_candidate_id="q_base",
        pinned_candidate_id="q_weak",
        policy=policy,
        quant_prompt_contexts=quant_ctx,
        baseline_clean_perplexity=4.0,
        candidate_clean_perplexity=4.20,  # 1.05 > 1.03
    )
    assert report.outcome == "rejected_quant_survival"
    assert report.empirical_quant_gate_g2_passed is False
    assert "quant_bf16_rescue_retention_below_threshold" in report.failure_reasons
    assert "quant_new_tail_degeneration_exceeded" in report.failure_reasons
    assert "quant_clean_perplexity_ratio_exceeded" in report.failure_reasons
    assert "quant_backtrack_reduction_below_threshold" in report.failure_reasons

    # Reject unconfirmed / tampered BF16 reference report
    bad_bf16 = dict(bf16_report)
    bad_bf16["outcome"] = "no_patch"
    try:
        evaluate_quant_survival_gate_g2(
            bad_bf16,
            bf16_confirmation_run=bf16_conf_run,
            quant_confirmation_run=quant_run,
            quant_baseline_records=q_base,
            quant_pinned_records=q_weak,
            baseline_candidate_id="q_base",
            pinned_candidate_id="q_weak",
        )
        raise AssertionError("Expected tampered BF16 confirmation report rejection")
    except ValueError:
        pass

    # Insufficient problem count
    small_run, small_ctx = _make_run_and_contexts(
        role="confirmation",
        count=8,
        prefix="qsmall",
        profile=quant_profile,
        prompt_template=_FRESH_QUANT_CONFIRM_TEMPLATE,
    )
    small_base = [
        _make_graded_record(small_run, item, candidate_id="q_base", prompt_ids=small_ctx[item.item_id][0], correct=False)
        for item in small_run.dataset.items
    ]
    small_cand = [
        _make_graded_record(small_run, item, candidate_id="q_cand", prompt_ids=small_ctx[item.item_id][0], correct=True)
        for item in small_run.dataset.items
    ]
    insuff = evaluate_quant_survival_gate_g2(
        bf16_report,
        bf16_confirmation_run=bf16_conf_run,
        quant_confirmation_run=small_run,
        quant_baseline_records=small_base,
        quant_pinned_records=small_cand,
        baseline_candidate_id="q_base",
        pinned_candidate_id="q_cand",
        quant_prompt_contexts=small_ctx,
    )
    assert insuff.outcome == "insufficient_evidence"
    assert "below_min_quant_confirmation_problems" in insuff.failure_reasons


def test_gate_g2_rejects_spent_or_overlapping_bf16_holdout() -> None:
    bf16_report, bf16_conf_run, _ = _build_confirmed_bf16_report(num_problems=32, bf16_rescues=8)
    quant_profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024", dtype="Q4_K_M+Q8_0")

    def _run_g2_with_run(q_run: EvaluationRunIdentity) -> Any:
        q_ctx = {
            item.item_id: ((100 + idx, 200 + idx, 300 + idx, 400 + idx), True)
            for idx, item in enumerate(q_run.dataset.items)
        }
        q_base = [
            _make_graded_record(q_run, item, candidate_id="q_base", prompt_ids=q_ctx[item.item_id][0], correct=(idx >= 8))
            for idx, item in enumerate(q_run.dataset.items)
        ]
        q_pin = [
            _make_graded_record(q_run, item, candidate_id="q_pin", prompt_ids=q_ctx[item.item_id][0], correct=True)
            for item in q_run.dataset.items
        ]
        return evaluate_quant_survival_gate_g2(
            bf16_report,
            bf16_confirmation_run=bf16_conf_run,
            quant_confirmation_run=q_run,
            quant_baseline_records=q_base,
            quant_pinned_records=q_pin,
            baseline_candidate_id="q_base",
            pinned_candidate_id="q_pin",
            quant_prompt_contexts=q_ctx,
        )

    # 1. Exact reuse of the spent BF16 confirmation dataset under a different quantized backend profile
    # (quant_run.sha256 != bf16_conf_run.sha256, but dataset.sha256 is identical!).
    reused_dataset_run = EvaluationRunIdentity(bf16_conf_run.dataset, quant_profile, "2" * 40)
    assert reused_dataset_run.sha256 != bf16_conf_run.sha256
    rep_reused = _run_g2_with_run(reused_dataset_run)
    assert rep_reused.outcome == "validation_failed"
    assert rep_reused.empirical_quant_gate_g2_passed is False
    assert rep_reused.overlap_disjoint is False
    assert "bf16_quant_confirmation_dataset_reused" in rep_reused.failure_reasons

    # 2. Item-ID overlap (fresh prompts, but reuses item_id from BF16 confirmation split)
    fresh_run, _ = _make_run_and_contexts(
        role="confirmation",
        count=32,
        prefix="qfresh_id",
        profile=quant_profile,
        prompt_template=_FRESH_QUANT_CONFIRM_TEMPLATE,
    )
    id_overlap_items = (
        EvaluationItem(
            item_id=bf16_conf_run.dataset.items[0].item_id,
            source="unit-test/synthetic-gsm8k",
            source_revision="1" * 40,
            role="confirmation",
            prompt="Completely new distinct question about 19 bicycles and 23 helmets.",
            reference_answer="42",
            evaluator_id="math-verify",
        ),
    ) + fresh_run.dataset.items[1:]
    rep_id = _run_g2_with_run(EvaluationRunIdentity(DatasetManifest(id_overlap_items), quant_profile, "2" * 40))
    assert rep_id.outcome == "validation_failed"
    assert rep_id.overlap_disjoint is False
    assert "bf16_quant_confirmation_item_id_overlap" in rep_id.failure_reasons

    # 3. Near-duplicate prompt overlap with brand-new item IDs (default template differs only by prefix)
    near_dup_run, _ = _make_run_and_contexts(
        role="confirmation",
        count=32,
        prefix="qnear",
        profile=quant_profile,
    )
    rep_near = _run_g2_with_run(near_dup_run)
    assert rep_near.outcome == "validation_failed"
    assert rep_near.overlap_disjoint is False
    assert "bf16_quant_confirmation_prompt_overlap" in rep_near.failure_reasons

    # 4. Passing a mismatched bf16_confirmation_run (does not match report.confirmation_run_sha256) fails closed
    try:
        evaluate_quant_survival_gate_g2(
            bf16_report,
            bf16_confirmation_run=fresh_run,
            quant_confirmation_run=near_dup_run,
            quant_baseline_records=[],
            quant_pinned_records=[],
            baseline_candidate_id="q_base",
            pinned_candidate_id="q_pin",
        )
        raise AssertionError("Expected mismatched bf16_confirmation_run rejection")
    except ValueError as exc:
        assert "does not match" in str(exc)


def _run_cli(argv: list[str]) -> dict[str, Any]:
    buf = io.StringIO()
    old_argv = sys.argv
    try:
        sys.argv = ["llm-loop-fix", *argv]
        with contextlib.redirect_stdout(buf):
            cli_main()
    finally:
        sys.argv = old_argv
    return json.loads(buf.getvalue().strip())


def test_wp13_slice3_cli_end_to_end() -> None:
    bf16_report, bf16_conf_run, _ = _build_confirmed_bf16_report(num_problems=32, bf16_rescues=8)
    profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024")
    gen_run, gen_ctx = _make_run_and_contexts(role="confirmation", count=2, prefix="cligen", profile=profile)
    clean_run, clean_ctx = _make_run_and_contexts(role="clean_reference", count=2, prefix="clicln", profile=profile)
    q_run, q_ctx = _make_run_and_contexts(
        role="confirmation",
        count=32,
        prefix="clig2",
        profile=profile,
        prompt_template=_FRESH_QUANT_CONFIRM_TEMPLATE,
    )

    state: dict[str, Any] = {"n_ctx": 8192, "fixed_logprob": -math.log(3.0)}
    with tempfile.TemporaryDirectory() as tmp, _MockLlamaServer(state) as srv:
        tmp_path = Path(tmp)

        # 1. admit-llama-server
        adm_out = tmp_path / "admit.json"
        adm_payload = _run_cli([
            "admit-llama-server",
            "--server-url", srv.url,
            "--expected-min-ctx", "4096",
            "--output-json", str(adm_out),
        ])
        assert adm_payload["schema"] == LLAMA_SERVER_ADMISSION_SCHEMA
        assert adm_out.is_file()

        # 2. generate-gguf-records
        gen_manifest = tmp_path / "gen_run.json"
        gen_manifest.write_text(gen_run.to_json(), encoding="utf-8")
        gen_prompts_raw = json.dumps(
            {k: [list(v[0]), v[1]] for k, v in gen_ctx.items()}, sort_keys=True, separators=(",", ":")
        )
        gen_prompts = tmp_path / "gen_prompts.json"
        gen_prompts.write_text(gen_prompts_raw, encoding="utf-8")
        gen_prompts_sha = hashlib.sha256(gen_prompts_raw.encode("utf-8")).hexdigest()
        gen_jsonl = tmp_path / "gen.jsonl"
        gen_summary = _run_cli([
            "generate-gguf-records",
            "--run-manifest", str(gen_manifest),
            "--expected-run-sha256", gen_run.sha256,
            "--expected-prompt-contexts", str(gen_prompts),
            "--expected-prompt-contexts-sha256", gen_prompts_sha,
            "--candidate-id", "gguf_pinned",
            "--server-url", srv.url,
            "--backend-version", "llama.cpp-b13024",
            "--output-jsonl", str(gen_jsonl),
        ])
        assert gen_summary["total_records"] == 2

        # 3. measure-gguf-perplexity (baseline and candidate)
        cln_manifest = tmp_path / "clean_run.json"
        cln_manifest.write_text(clean_run.to_json(), encoding="utf-8")
        cln_prompts_raw = json.dumps(
            {k: [list(v[0]), v[1]] for k, v in clean_ctx.items()}, sort_keys=True, separators=(",", ":")
        )
        cln_prompts = tmp_path / "clean_prompts.json"
        cln_prompts.write_text(cln_prompts_raw, encoding="utf-8")
        cln_prompts_sha = hashlib.sha256(cln_prompts_raw.encode("utf-8")).hexdigest()

        base_ppl_path = tmp_path / "base_ppl.json"
        _run_cli([
            "measure-gguf-perplexity",
            "--run-manifest", str(cln_manifest),
            "--expected-run-sha256", clean_run.sha256,
            "--expected-prompt-contexts", str(cln_prompts),
            "--expected-prompt-contexts-sha256", cln_prompts_sha,
            "--server-url", srv.url,
            "--output-json", str(base_ppl_path),
        ])
        state["fixed_logprob"] = -math.log(3.03)  # 1.01x ratio <= 1.03x
        cand_ppl_path = tmp_path / "cand_ppl.json"
        _run_cli([
            "measure-gguf-perplexity",
            "--run-manifest", str(cln_manifest),
            "--expected-run-sha256", clean_run.sha256,
            "--expected-prompt-contexts", str(cln_prompts),
            "--expected-prompt-contexts-sha256", cln_prompts_sha,
            "--server-url", srv.url,
            "--output-json", str(cand_ppl_path),
        ])

        # 4. confirm-quant-survival using the PPL JSON receipts
        bf16_path = tmp_path / "bf16_confirm.json"
        bf16_path.write_text(json.dumps(bf16_report), encoding="utf-8")
        bf16_run_manifest = tmp_path / "bf16_conf_run.json"
        bf16_run_manifest.write_text(bf16_conf_run.to_json(), encoding="utf-8")
        q_manifest = tmp_path / "q_run.json"
        q_manifest.write_text(q_run.to_json(), encoding="utf-8")
        q_base_jsonl = tmp_path / "q_base.jsonl"
        q_pin_jsonl = tmp_path / "q_pin.jsonl"
        q_base_jsonl.write_text(
            "\n".join(
                record_to_json(
                    _make_graded_record(
                        q_run, item, candidate_id="q_base", prompt_ids=q_ctx[item.item_id][0], correct=(idx >= 8)
                    )
                )
                for idx, item in enumerate(q_run.dataset.items)
            )
            + "\n",
            encoding="utf-8",
        )
        q_pin_jsonl.write_text(
            "\n".join(
                record_to_json(
                    _make_graded_record(
                        q_run, item, candidate_id="q_pin", prompt_ids=q_ctx[item.item_id][0], correct=True
                    )
                )
                for item in q_run.dataset.items
            )
            + "\n",
            encoding="utf-8",
        )
        g2_out = tmp_path / "gate_g2.json"
        g2_payload = _run_cli([
            "confirm-quant-survival",
            "--bf16-confirmation-report", str(bf16_path),
            "--bf16-confirmation-run-manifest", str(bf16_run_manifest),
            "--quant-confirmation-run-manifest", str(q_manifest),
            "--expected-quant-confirmation-run-sha256", q_run.sha256,
            "--quant-baseline-generations", str(q_base_jsonl),
            "--baseline-candidate-id", "q_base",
            "--quant-pinned-generations", str(q_pin_jsonl),
            "--pinned-candidate-id", "q_pin",
            "--baseline-clean-perplexity-json", str(base_ppl_path),
            "--candidate-clean-perplexity-json", str(cand_ppl_path),
            "--require-clean-perplexity",
            "--permutation-replicates", "1024",
            "--output-json", str(g2_out),
        ])
        assert g2_payload["outcome"] == "confirmed_quant_survival"
        assert g2_payload["empirical_quant_gate_g2_passed"] is True
        assert g2_out.is_file()
        validate_quant_survival_gate_g2_report(json.loads(g2_out.read_text(encoding="utf-8")))


def test_perplexity_rejects_mismatched_top1_token_id() -> None:
    profile = _make_profile(backend="llama_server", backend_version="llama.cpp-b13024")
    clean_run, clean_ctx = _make_run_and_contexts(
        role="clean_reference", count=1, prefix="clean_mismatch", profile=profile
    )

    class _Resp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._raw = json.dumps(payload).encode("utf-8")

        def read(self, _n: int = -1) -> bytes:
            return self._raw

        def __enter__(self) -> "_Resp":
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def _mismatched_opener(req, timeout=0):
        body = json.loads(req.data.decode("utf-8"))
        prompt = body["prompt"]
        # Return only a single top_logprobs entry whose token id != target token id
        series = [{"top_logprobs": [{"id": tok + 9999, "logprob": -0.05}]} for tok in prompt]
        return _Resp({"completion_probabilities": series})

    try:
        measure_llama_server_clean_perplexity(
            clean_run,
            clean_ctx,
            server_url="http://127.0.0.1:8080",
            http_opener=_mismatched_opener,
        )
        raise AssertionError("Expected mismatched top-1 token id to fail closed")
    except ValueError as exc:
        assert "not target prompt token" in str(exc)


def test_prepare_cli_accepts_llama_server_backend(tmp_path: Path) -> None:
    from llm_loop_fix.prepare import prepare_gsm8k_pilot

    for subcmd in (
        "prepare-gsm8k",
        "prepare-deepmath",
        "prepare-polaris",
        "prepare-bigcodebench",
        "prepare-clean-corpus",
    ):
        stdout = io.StringIO()
        old_argv = sys.argv
        try:
            sys.argv = ["llm-loop-fix", subcmd, "--help"]
            with contextlib.redirect_stdout(stdout):
                try:
                    cli_main()
                except SystemExit as exc:
                    assert exc.code == 0
        finally:
            sys.argv = old_argv
        assert "llama_server" in stdout.getvalue(), f"{subcmd} --help missing llama_server"

    gsm_jsonl = tmp_path / "gsm.jsonl"
    gsm_jsonl.write_text(
        json.dumps({"question": "What is 2 + 2?", "answer": "2 + 2 = 4.\n#### 4"}) + "\n",
        encoding="utf-8",
    )
    receipt = prepare_gsm8k_pilot(
        gsm_jsonl,
        tmp_path / "pilot_llama",
        render_prompt_fn=lambda _text: ([1, 2, 3], True),
        backend="llama_server",
        backend_version="llama.cpp-b13024",
        track="validated_repair",
        item_count=1,
        samples_per_item=1,
    )
    assert "generate-gguf-records" in receipt.commands["ngc_generate_base"]
    assert "generate-gguf-records" in receipt.commands["ngc_generate_edit"]
    assert "--server-url" in receipt.commands["ngc_generate_base"]

