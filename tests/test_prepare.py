"""Pure-Python unit tests for MIT GSM8K pilot and disjoint train-split preparation."""

import hashlib
import json
import sys

import pytest

from llm_loop_fix.cli import _load_prompt_contexts, main as cli_main
from llm_loop_fix.prepare import (
    load_gsm8k_jsonl,
    prepare_gsm8k_pilot,
    prepare_gsm8k_train_splits,
)
from llm_loop_fix.records import BatchLimits, EvaluationRunIdentity


def _write_gsm8k_rows(path, rows: list[tuple[str, str]]) -> None:
    lines = [json.dumps({"question": q, "answer": a}, separators=(",", ":")) for q, a in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _fake_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    tokens = (100, 101 + (digest[0] % 50), 200 + (digest[1] % 50), 300)
    return tokens, True


def test_prepare_gsm8k_pilot_deterministic_and_cli_compatible(tmp_path):
    src = tmp_path / "gsm8k_test.jsonl"
    rows = [(f"What is {idx} + {idx}?", f"Compute {idx} + {idx}.\n#### {idx * 2}") for idx in range(40)]
    _write_gsm8k_rows(src, rows)

    out_a = tmp_path / "pilot_a"
    out_b = tmp_path / "pilot_b"
    receipt_a = prepare_gsm8k_pilot(
        src, out_a, render_prompt_fn=_fake_renderer, item_count=16, seed=7, samples_per_item=2,
    )
    receipt_b = prepare_gsm8k_pilot(
        src, out_b, render_prompt_fn=_fake_renderer, item_count=16, seed=7, samples_per_item=2,
    )
    assert receipt_a.artifact.run_sha256 == receipt_b.artifact.run_sha256
    assert receipt_a.artifact.prompts_sha256 == receipt_b.artifact.prompts_sha256
    assert receipt_a.artifact.item_count == 16
    assert receipt_a.artifact.sample_count == 32
    assert receipt_a.source_rows_total == 40
    assert "--envelope profile --allow-gsm8k-projection-bridge" in receipt_a.commands["cpu_compare"]
    assert receipt_a.artifact.run_sha256 in receipt_a.commands["ngc_generate_base"]

    # Reload run.json and prompts.json using the exact production contracts and CLI loader.
    run_text = (out_a / "run.json").read_text(encoding="utf-8")
    identity = EvaluationRunIdentity.from_json(
        run_text, expected_sha256=receipt_a.artifact.run_sha256, max_bytes=64 * 1048576,
    )
    limits = BatchLimits.for_run(identity)
    assert identity.profile.track == "source_reproduction"
    assert all(item.evaluator_id == "source-mathqa-is-correct" for item in identity.dataset.items)
    contexts = _load_prompt_contexts(
        str(out_a / "prompts.json"), receipt_a.artifact.prompts_sha256, identity, limits=limits,
    )
    assert len(contexts) == 16
    assert all(open_flag is True for _, open_flag in contexts.values())

    saved_receipt = json.loads((out_a / "pilot_receipt.json").read_text(encoding="utf-8"))
    assert saved_receipt["artifact"]["run_sha256"] == receipt_a.artifact.run_sha256


def test_prepare_gsm8k_pilot_quarantine_and_security_refusals(tmp_path):
    real = tmp_path / "real.jsonl"
    _write_gsm8k_rows(real, [
        ("What is 2 + 2?", "Add 2 and 2.\n#### 4"),
        ("What is 3 + 5?", "Add 3 and 5.\n#### 8"),
    ])
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    with pytest.raises(OSError):
        load_gsm8k_jsonl(link)

    bad_delim = tmp_path / "bad.jsonl"
    _write_gsm8k_rows(bad_delim, [("No delimiter?", "Answer is 4")])
    with pytest.raises(ValueError, match="####"):
        load_gsm8k_jsonl(bad_delim)

    raw_digest = hashlib.sha256(b"What is 2 + 2?").hexdigest()
    with pytest.raises(ValueError, match="quarantined raw SHA-256"):
        prepare_gsm8k_pilot(
            real, tmp_path / "q_raw", render_prompt_fn=_fake_renderer,
            item_count=2, quarantined_prompt_sha256=(raw_digest,),
        )

    norm_digest = hashlib.sha256(b"what is 3 + 5?").hexdigest()
    with pytest.raises(ValueError, match="quarantined normalized SHA-256"):
        prepare_gsm8k_pilot(
            real, tmp_path / "q_norm", render_prompt_fn=_fake_renderer,
            item_count=2, quarantined_normalized_prompt_sha256=(norm_digest,),
        )

    with pytest.raises(ValueError, match="<think>"):
        prepare_gsm8k_pilot(
            real, tmp_path / "no_think",
            render_prompt_fn=lambda _p: ((1, 2, 3), False),
            item_count=2,
        )


def test_prepare_gsm8k_train_splits_order_invariant_and_strictly_disjoint(tmp_path):
    base_rows = [(f"Train problem {idx}: compute {idx} + 1.", f"Step.\n#### {idx + 1}") for idx in range(30)]
    # Add a normalized duplicate with different case/whitespace to verify deduplication.
    rows_fwd = base_rows + [("  TRAIN   problem 0: compute 0 + 1. ", "Dup.\n#### 1")]
    rows_rev = list(reversed(rows_fwd))

    src_fwd = tmp_path / "train_fwd.jsonl"
    src_rev = tmp_path / "train_rev.jsonl"
    _write_gsm8k_rows(src_fwd, rows_fwd)
    _write_gsm8k_rows(src_rev, rows_rev)

    out_fwd = tmp_path / "splits_fwd"
    out_rev = tmp_path / "splits_rev"
    rec_fwd = prepare_gsm8k_train_splits(
        src_fwd, out_fwd, diagnostic_count=6, development_count=8, confirmation_count=10,
        render_prompt_fn=_fake_renderer, seed=42, samples_per_item=2,
    )
    rec_rev = prepare_gsm8k_train_splits(
        src_rev, out_rev, diagnostic_count=6, development_count=8, confirmation_count=10,
        render_prompt_fn=_fake_renderer, seed=42, samples_per_item=2,
    )
    assert rec_fwd.disjoint_verified is True
    assert rec_fwd.unique_rows_available == 30
    assert rec_fwd.source_rows_total == 31

    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    for role, expected_n in (("diagnostic", 6), ("development", 8), ("confirmation", 10)):
        art_f = rec_fwd.artifacts[role]
        art_r = rec_rev.artifacts[role]
        # Order-invariant hash equality across shuffled inputs.
        assert art_f.run_sha256 == art_r.run_sha256
        assert art_f.prompts_sha256 == art_r.prompts_sha256
        assert art_f.item_count == expected_n
        assert art_f.sample_count == expected_n * 2

        identity = EvaluationRunIdentity.from_json(
            (out_fwd / role / "run.json").read_text(encoding="utf-8"),
            expected_sha256=art_f.run_sha256,
            max_bytes=64 * 1048576,
        )
        assert identity.profile.track == "validated_repair"
        for item in identity.dataset.items:
            assert item.role == role
            assert item.evaluator_id == "math-verify"
            assert item.item_id not in seen_ids
            norm_prompt = " ".join(item.prompt.lower().split())
            assert norm_prompt not in seen_prompts
            seen_ids.add(item.item_id)
            seen_prompts.add(norm_prompt)


def test_prepare_gsm8k_train_splits_refuses_oversized_or_quarantined(tmp_path):
    src = tmp_path / "small.jsonl"
    _write_gsm8k_rows(src, [(f"Q{i}?", f"#### {i}") for i in range(5)])
    with pytest.raises(ValueError, match="exceeds unique available"):
        prepare_gsm8k_train_splits(
            src, tmp_path / "out", diagnostic_count=2, development_count=2, confirmation_count=2,
            render_prompt_fn=_fake_renderer,
        )

    q_hash = hashlib.sha256(b"q2?").hexdigest()
    with pytest.raises(ValueError, match="quarantined normalized SHA-256"):
        prepare_gsm8k_train_splits(
            src, tmp_path / "out_q", diagnostic_count=1, development_count=1, confirmation_count=1,
            render_prompt_fn=_fake_renderer, quarantined_normalized_prompt_sha256=(q_hash,),
        )


def test_prepare_gsm8k_cli_pilot_and_train_splits(tmp_path, monkeypatch, capsys):
    import llm_loop_fix.prepare as prep_mod

    monkeypatch.setattr(prep_mod, "_build_local_tokenizer_renderer", lambda *_a, **_kw: _fake_renderer)
    src = tmp_path / "gsm8k.jsonl"
    _write_gsm8k_rows(src, [(f"Problem {i}: {i} + 2?", f"Work.\n#### {i + 2}") for i in range(20)])

    pilot_dir = tmp_path / "cli_pilot"
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "prepare-gsm8k",
        "--mode", "pilot",
        "--input-jsonl", str(src),
        "--output-dir", str(pilot_dir),
        "--tokenizer", "/tmp/fake-tok",
        "--item-count", "8",
        "--seed", "3",
    ])
    cli_main()
    pilot_out = json.loads(capsys.readouterr().out)
    assert pilot_out["record_type"] == "prepared_gsm8k_pilot"
    assert pilot_out["selected_item_count"] == 8
    assert (pilot_dir / "run.json").is_file() and (pilot_dir / "prompts.json").is_file()

    splits_dir = tmp_path / "cli_splits"
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "prepare-gsm8k",
        "--mode", "train-splits",
        "--input-jsonl", str(src),
        "--output-dir", str(splits_dir),
        "--tokenizer", "/tmp/fake-tok",
        "--diagnostic-count", "4",
        "--development-count", "5",
        "--confirmation-count", "6",
        "--seed", "9",
    ])
    cli_main()
    splits_out = json.loads(capsys.readouterr().out)
    assert splits_out["record_type"] == "prepared_gsm8k_train_splits"
    assert splits_out["disjoint_verified"] is True
    for role in ("diagnostic", "development", "confirmation"):
        assert (splits_dir / role / "run.json").is_file()


def test_prepare_wraps_math_qwen_boxed_v1_prompt_and_unwraps_batch_encoding(tmp_path, monkeypatch):
    import types
    from llm_loop_fix.evaluation import MATH_INSTRUCTION, build_math_prompt
    import llm_loop_fix.prepare as prep_mod

    src = tmp_path / "gsm8k_wrap.jsonl"
    raw_q = "If a train travels 60 miles in 1 hour, how far in 2 hours?"
    _write_gsm8k_rows(src, [(raw_q, "60 * 2 = 120.\n#### 120")])

    seen_prompts: list[str] = []

    def _recording_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
        seen_prompts.append(prompt)
        return _fake_renderer(prompt)

    prepare_gsm8k_pilot(
        src, tmp_path / "pilot_wrap", render_prompt_fn=_recording_renderer, item_count=1, seed=0,
    )
    assert len(seen_prompts) == 1
    assert seen_prompts[0] == build_math_prompt(raw_q)
    assert MATH_INSTRUCTION in seen_prompts[0]

    # Verify _build_local_tokenizer_renderer unwraps BatchEncoding-like dict outputs.
    class _FakeBatchEncodingTokenizer:
        chat_template = "fake-template"

        def apply_chat_template(self, messages, *, tokenize, **_kwargs):
            if not tokenize:
                return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            return {"input_ids": [10, 20, 30]}

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *_a, **_kw: _FakeBatchEncodingTokenizer()
    )
    tok_dir = tmp_path / "fake_tok"
    tok_dir.mkdir()
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    renderer = prep_mod._build_local_tokenizer_renderer(
        tok_dir, expected_chat_template_sha256=hashlib.sha256(b"fake-template").hexdigest(),
    )
    assert renderer("hello") == ((10, 20, 30), True)



def test_prepare_wraps_math_qwen_boxed_v1_prompt_and_unwraps_batch_encoding(tmp_path, monkeypatch):
    import types
    from llm_loop_fix.evaluation import MATH_INSTRUCTION, build_math_prompt
    import llm_loop_fix.prepare as prep_mod

    src = tmp_path / "gsm8k_wrap.jsonl"
    raw_q = "If a train travels 60 miles in 1 hour, how far in 2 hours?"
    _write_gsm8k_rows(src, [(raw_q, "60 * 2 = 120.\n#### 120")])

    seen_prompts: list[str] = []

    def _recording_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
        seen_prompts.append(prompt)
        return _fake_renderer(prompt)

    prepare_gsm8k_pilot(
        src, tmp_path / "pilot_wrap", render_prompt_fn=_recording_renderer, item_count=1, seed=0,
    )
    assert len(seen_prompts) == 1
    assert seen_prompts[0] == build_math_prompt(raw_q)
    assert MATH_INSTRUCTION in seen_prompts[0]

    # Verify _build_local_tokenizer_renderer unwraps BatchEncoding-like dict outputs.
    class _FakeBatchEncodingTokenizer:
        chat_template = "fake-template"

        def apply_chat_template(self, messages, *, tokenize, **_kwargs):
            if not tokenize:
                return f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n<|im_start|>assistant\n<think>\n"
            return {"input_ids": [10, 20, 30]}

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda *_a, **_kw: _FakeBatchEncodingTokenizer()
    )
    tok_dir = tmp_path / "fake_tok"
    tok_dir.mkdir()
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    renderer = prep_mod._build_local_tokenizer_renderer(
        tok_dir, expected_chat_template_sha256=hashlib.sha256(b"fake-template").hexdigest(),
    )
    assert renderer("hello") == ((10, 20, 30), True)

