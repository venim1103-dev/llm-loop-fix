"""Pure-Python unit tests for WP12 Apache-2.0 BigCodeBench Python coding support."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from llm_loop_fix.cli import main as cli_main
from llm_loop_fix.discovery import write_wp07_budget_contract
from llm_loop_fix.evaluation import (
    build_agentic_coding_prompt,
    build_run_chat_template_input,
    evaluate_coding_generation,
    evaluate_generation_batch,
    extract_python_code,
    format_agentic_coding_prompt_template,
    parse_agentic_coding_context_tokens,
)
from llm_loop_fix.pilot import (
    APACHE_BIGCODEBENCH_HF_REPO,
    APACHE_BIGCODEBENCH_HF_REVISION,
    export_apache_bigcodebench_jsonl,
)
from llm_loop_fix.prepare import (
    QWEN35_EXPECTED_EOS_TOKEN_IDS,
    prepare_bigcodebench_train_splits,
    prepare_clean_corpus,
)
from llm_loop_fix.records import (
    SOURCE_CHAT_TEMPLATE_SHA256,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
    BatchLimits,
    DatasetManifest,
    EvaluationItem,
    EvaluationProfile,
    EvaluationRunIdentity,
    GenerationRecord,
    SampleKey,
)


def _thinking_renderer(text: str) -> tuple[tuple[int, ...], bool]:
    tokens = tuple(range(1, min(len(text.split()) + 4, 64)))
    return tokens, True


def _nothink_renderer(text: str) -> tuple[tuple[int, ...], bool]:
    tokens = tuple(range(10, min(len(text.split()) + 14, 74)))
    return tokens, False


def _make_coding_profile(
    *,
    track: str = "validated_repair",
    thinking: bool = True,
) -> EvaluationProfile:
    return EvaluationProfile(
        track=track,  # type: ignore[arg-type]
        task="bigcodebench",
        model_repo=SOURCE_MODEL_REPO,
        model_revision=SOURCE_MODEL_REVISION,
        tokenizer_repo=SOURCE_MODEL_REPO,
        tokenizer_revision=SOURCE_MODEL_REVISION,
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version="0.35.0",
        grader="python-unittest",
        grader_version="1.0",
        dependency_lock_sha256="0" * 64,
        eos_token_ids=QWEN35_EXPECTED_EOS_TOKEN_IDS,
        thinking=thinking,
        presence_penalty=0.0,
        prompt_template="coding_python_v1",
        extraction_version="code-fenced-v1",
        samples_per_item=2,
    )


def _make_coding_item(item_id: str = "bigcodebench-0", *, multiplier: int = 2) -> EvaluationItem:
    code_prompt = "def task_func(x: int) -> int:\n"
    test_code = (
        "class TestCases(unittest.TestCase):\n"
        "    def test_basic(self):\n"
        f"        self.assertEqual(task_func(3), {3 * multiplier})\n"
        f"        self.assertEqual(task_func(0), 0)\n"
    )
    ref = json.dumps(
        {
            "test": test_code,
            "entry_point": "task_func",
            "code_prompt": code_prompt,
            "libs": ["math"],
        },
        sort_keys=True,
    )
    return EvaluationItem(
        item_id,
        f"{APACHE_BIGCODEBENCH_HF_REPO}:v0.1.4",
        APACHE_BIGCODEBENCH_HF_REVISION,
        "diagnostic",
        f"Write a Python function `task_func(x: int) -> int` that returns `x * {multiplier}`.",
        ref,
        evaluator_id="python-unittest",
    )


def _write_synthetic_bigcodebench_jsonl(path: Path, count: int = 48) -> Path:
    lines: list[str] = []
    lib_variants = [
        ["math", "json"],  # stdlib
        ["collections", "re"],  # stdlib
        ["pytest"],  # installed third-party in test env
        ["definitely_nonexistent_pkg_xyz_999"],  # unavailable
    ]
    for idx in range(count):
        libs = lib_variants[idx % len(lib_variants)]
        mult = (idx % 5) + 2
        row = {
            "task_id": f"BigCodeBench/{idx}",
            "instruct_prompt": (
                f"Task #{idx}: implement `task_func(x: int) -> int` returning `x * {mult}`.\n"
                "```python\ndef task_func(x: int) -> int:\n    pass\n```"
            ),
            "code_prompt": "def task_func(x: int) -> int:\n",
            "test": (
                "class TestCases(unittest.TestCase):\n"
                "    def test_case(self):\n"
                f"        self.assertEqual(task_func(4), {4 * mult})\n"
            ),
            "entry_point": "task_func",
            "libs": libs,
        }
        lines.append(json.dumps(row, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_bigcodebench_profile_and_chat_input() -> None:
    profile = _make_coding_profile(track="validated_repair", thinking=True)
    assert profile.task == "bigcodebench"
    assert profile.grader == "python-unittest"
    assert profile.prompt_template == "coding_python_v1"
    assert profile.presence_penalty == 0.0

    item = _make_coding_item()
    run_identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "e" * 40)
    chat_in = build_run_chat_template_input(run_identity, item, chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256)
    assert chat_in["conversation"][0]["role"] == "user"
    assert "```python" in chat_in["conversation"][0]["content"]
    assert chat_in["enable_thinking"] is True

    nothink_profile = _make_coding_profile(track="validated_repair", thinking=False)
    nothink_identity = EvaluationRunIdentity(DatasetManifest((item,)), nothink_profile, "e" * 40)
    nothink_chat = build_run_chat_template_input(
        nothink_identity, item, chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256
    )
    assert nothink_chat["enable_thinking"] is False

    with pytest.raises(ValueError, match="source_reproduction"):
        _make_coding_profile(track="source_reproduction", thinking=True)


def test_extract_python_code_thinking_and_nonthinking() -> None:
    # Closed thinking + fenced python block
    code, body, closed = extract_python_code(
        "Let me reason.\n</think>\nHere is the solution:\n```python\ndef task_func(x):\n    return x * 2\n```\n",
        thinking=True,
    )
    assert closed is True
    assert code == "def task_func(x):\n    return x * 2"
    assert "Here is the solution" in body

    # Multiple fenced blocks picks the last non-empty code block
    code_multi, _, _ = extract_python_code(
        "Plan.\n</think>\n```python\n# draft\ndef task_func(x): return 0\n```\nFinal:\n```python\ndef task_func(x):\n    return x * 2\n```",
        thinking=True,
    )
    assert code_multi == "def task_func(x):\n    return x * 2"

    # Unclosed thinking returns None
    code_unclosed, body_unclosed, closed_unclosed = extract_python_code(
        "Still thinking... ```python\ndef task_func(x): return x * 2\n```",
        thinking=True,
    )
    assert closed_unclosed is False
    assert code_unclosed is None
    assert body_unclosed == ""

    # Non-thinking mode extracts fenced block directly without </think>
    code_nothink, _, closed_nt = extract_python_code(
        "```python\ndef task_func(x):\n    return x * 2\n```",
        thinking=False,
    )
    assert closed_nt is False
    assert code_nothink == "def task_func(x):\n    return x * 2"

    # Fallback raw def without fences
    code_raw, _, _ = extract_python_code(
        "Done.</think>\ndef task_func(x):\n    return x * 2\n",
        thinking=True,
    )
    assert code_raw == "def task_func(x):\n    return x * 2"


def test_evaluate_coding_generation_real_unittest_outcomes() -> None:
    profile = _make_coding_profile(thinking=True)
    item = _make_coding_item("bigcodebench-0", multiplier=2)
    run_identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "e" * 40)

    def _gen(text: str, *, sample_index: int = 0, finish_reason: str = "stop") -> GenerationRecord:
        return GenerationRecord(
            run_identity.sha256,
            "base",
            profile.sha256,
            SampleKey(item.item_id, sample_index, 0),
            5,
            (10, 11, 12, QWEN35_EXPECTED_EOS_TOKEN_IDS[0]),
            text,
            finish_reason,
            prompt_token_ids=(1, 2, 3, 4, 5),
            thinking_open_from_prompt=True,
        )

    # 1. Passing solution
    rec_pass = evaluate_coding_generation(
        item,
        _gen("Thought.\n</think>\n```python\ndef task_func(x: int) -> int:\n    return x * 2\n```"),
        profile,
        run_identity=run_identity,
    )
    assert rec_pass.quality is not None
    assert rec_pass.quality.grader_id == "python-unittest@1.0"
    assert rec_pass.quality.grader_status == "graded"
    assert rec_pass.quality.correctness is True
    assert rec_pass.quality.usability == "usable"
    assert rec_pass.quality.extracted_answer is not None
    assert rec_pass.quality.extracted_answer.startswith("code_sha256:")

    # 2. Body-only completion prepends code_prompt
    rec_body = evaluate_coding_generation(
        item,
        _gen("Thought.\n</think>\n```python\n    return x * 2\n```"),
        profile,
        run_identity=run_identity,
    )
    assert rec_body.quality is not None
    assert rec_body.quality.correctness is True

    # 3. Failing unittest assertion
    rec_fail = evaluate_coding_generation(
        item,
        _gen("Thought.\n</think>\n```python\ndef task_func(x: int) -> int:\n    return x * 99\n```"),
        profile,
        run_identity=run_identity,
    )
    assert rec_fail.quality is not None
    assert rec_fail.quality.grader_status == "graded"
    assert rec_fail.quality.correctness is False
    assert rec_fail.quality.usability == "usable"
    assert rec_fail.quality.reason == "unittest_failed"

    # 4. Syntax error
    rec_syntax = evaluate_coding_generation(
        item,
        _gen("Thought.\n</think>\n```python\ndef task_func(x:\n    return x * 2\n```"),
        profile,
        run_identity=run_identity,
    )
    assert rec_syntax.quality is not None
    assert rec_syntax.quality.grader_status == "graded"
    assert rec_syntax.quality.correctness is False
    assert rec_syntax.quality.reason == "syntax_error"

    # 5. Infinite loop hits subprocess timeout
    rec_timeout = evaluate_coding_generation(
        item,
        _gen("Thought.\n</think>\n```python\ndef task_func(x: int) -> int:\n    while True:\n        pass\n```"),
        profile,
        run_identity=run_identity,
        timeout_seconds=0.5,
    )
    assert rec_timeout.quality is not None
    assert rec_timeout.quality.grader_status == "graded"
    assert rec_timeout.quality.correctness is False
    assert rec_timeout.quality.reason == "unittest_timeout"

    # 6. Unclosed thinking -> no_extracted_code / empty
    rec_unclosed = evaluate_coding_generation(
        item,
        _gen("Looping in thinking without closing tag...", finish_reason="length"),
        profile,
        run_identity=run_identity,
    )
    assert rec_unclosed.quality is not None
    assert rec_unclosed.quality.grader_status == "graded"
    assert rec_unclosed.quality.correctness is False
    assert rec_unclosed.quality.usability == "empty"
    assert rec_unclosed.quality.reason == "no_extracted_code"

    # 7. Batch evaluation end-to-end
    batch = evaluate_generation_batch(
        run_identity,
        (
            _gen("ok</think>```python\ndef task_func(x):\n    return x * 2\n```", sample_index=0),
            _gen("bad</think>```python\ndef task_func(x):\n    return x + 1\n```", sample_index=1),
        ),
        candidate_id="base",
    )
    assert [r.quality.correctness for r in batch if r.quality is not None] == [True, False]


def test_export_bigcodebench_libs_filtering_and_cache(tmp_path: Path) -> None:
    src = _write_synthetic_bigcodebench_jsonl(tmp_path / "raw_bcb.jsonl", count=40)
    out = tmp_path / "bigcodebench_train.jsonl"
    rec_path = tmp_path / "bigcodebench_train.export_receipt.json"

    # stdlib: 2 out of every 4 rows = 20 rows
    rec_std = export_apache_bigcodebench_jsonl(
        out,
        local_source=src,
        libs_mode="stdlib",
        receipt_path=rec_path,
    )
    assert rec_std.record_type == "apache_bigcodebench_export_receipt"
    assert rec_std.license_id == "Apache-2.0"
    assert rec_std.source_ref == str(src)
    assert rec_std.source_revision == APACHE_BIGCODEBENCH_HF_REVISION
    assert rec_std.libs_mode == "stdlib"
    assert rec_std.from_cache is False
    assert rec_std.row_count == 20

    # Idempotent cache hit
    rec_std_cached = export_apache_bigcodebench_jsonl(
        out,
        local_source=src,
        libs_mode="stdlib",
        receipt_path=rec_path,
    )
    assert rec_std_cached.from_cache is True
    assert rec_std_cached.output_jsonl_sha256 == rec_std.output_jsonl_sha256

    # available: stdlib + pytest = 3 out of every 4 rows = 30 rows (skips nonexistent pkg)
    rec_avail = export_apache_bigcodebench_jsonl(
        out,
        local_source=src,
        libs_mode="available",
        receipt_path=rec_path,
    )
    assert rec_avail.from_cache is False
    assert rec_avail.libs_mode == "available"
    assert rec_avail.row_count == 30

    # all: all 40 rows
    rec_all = export_apache_bigcodebench_jsonl(
        out,
        local_source=src,
        libs_mode="all",
        receipt_path=rec_path,
    )
    assert rec_all.from_cache is False
    assert rec_all.libs_mode == "all"
    assert rec_all.row_count == 40


def test_prepare_bigcodebench_splits_budget_and_runner_match(tmp_path: Path) -> None:
    src = _write_synthetic_bigcodebench_jsonl(tmp_path / "raw_bcb.jsonl", count=80)
    exported_jsonl = tmp_path / "bigcodebench_train.jsonl"
    export_rec_path = tmp_path / "bigcodebench_train.export_receipt.json"
    export_rec = export_apache_bigcodebench_jsonl(
        exported_jsonl,
        local_source=src,
        libs_mode="available",
        receipt_path=export_rec_path,
    )
    assert export_rec.row_count == 60

    splits_dir = tmp_path / "splits"
    splits_rec = prepare_bigcodebench_train_splits(
        exported_jsonl,
        splits_dir,
        diagnostic_count=8,
        development_count=8,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
        libs_mode="available",
        thinking=True,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        render_prompt_fn=_thinking_renderer,
    )
    assert splits_rec.record_type == "prepared_bigcodebench_train_splits"
    assert splits_rec.disjoint_verified is True
    assert splits_rec.libs_mode == "available"

    role_ids: dict[str, set[str]] = {}
    for role in ("diagnostic", "development", "confirmation"):
        ident = EvaluationRunIdentity.from_json((splits_dir / role / "run.json").read_text(encoding="utf-8"))
        assert ident.profile.task == "bigcodebench"
        assert ident.profile.track == "validated_repair"
        assert ident.profile.grader == "python-unittest"
        assert ident.profile.presence_penalty == 0.0
        assert ident.profile.thinking is True
        ids = {item.item_id for item in ident.dataset.items}
        assert all(i.startswith("bigcodebench-") for i in ids)
        role_ids[role] = ids
    assert not (role_ids["diagnostic"] & role_ids["development"])
    assert not (role_ids["diagnostic"] & role_ids["confirmation"])
    assert not (role_ids["development"] & role_ids["confirmation"])

    # Holdout exclusion guarantees zero overlap with round 1 confirmation items
    splits_r2_dir = tmp_path / "splits_r2"
    splits_r2 = prepare_bigcodebench_train_splits(
        exported_jsonl,
        splits_r2_dir,
        diagnostic_count=8,
        development_count=8,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
        libs_mode="available",
        thinking=False,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        excluded_run_manifests=(splits_dir / "confirmation" / "run.json",),
        render_prompt_fn=_nothink_renderer,
    )
    assert splits_r2.excluded_item_count == 16
    r2_conf = EvaluationRunIdentity.from_json((splits_r2_dir / "confirmation" / "run.json").read_text(encoding="utf-8"))
    assert r2_conf.profile.thinking is False
    assert not ({item.item_id for item in r2_conf.dataset.items} & role_ids["confirmation"])

    # WP07 budget contract works with BigCodeBench splits + clean corpus
    clean_dir = tmp_path / "clean_reference"
    prepare_clean_corpus(
        clean_dir,
        use_builtin_mit_corpus=True,
        item_count=4,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        clean_profile="v2_greedy_nothink",
        render_prompt_fn=_nothink_renderer,
    )
    budget_path = tmp_path / "wp07_budget_contract.json"
    budget = write_wp07_budget_contract(
        train_splits_receipt_path=splits_dir / "splits_receipt.json",
        clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
        export_receipt_path=export_rec_path,
        output_path=budget_path,
        runtime_label="native:strict-bf16:vllm:0.35.0",
        experiment_id="wp07-bigcodebench-discovery",
        alphas=(2.0, 3.0, 4.0),
        clean_profile="v2_greedy_nothink",
    )
    assert budget.experiment_id == "wp07-bigcodebench-discovery"
    assert budget.gsm8k_train_jsonl_sha256 == export_rec.output_jsonl_sha256

    # Runner discovery_splits_match validates task + libs_mode + CODING_THINKING accurately
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "run_native_gpu.sh").read_text(encoding="utf-8")
    match = re.search(r"(discovery_splits_match\(\) \{.*?\n\})", script_text, flags=re.DOTALL)
    assert match is not None

    def _run_splits_match(task: str, libs_mode: str, thinking_flag: str) -> int:
        harness = (
            "set -euo pipefail\n"
            f"REPO_ROOT={json.dumps(str(repo_root))}\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            "DIAG_COUNT=8\nDEV_COUNT=8\nCONF_COUNT=16\nSAMPLES_PER_ITEM=2\nSEED=0\n"
            "EFFECTIVE_BACKEND=vllm\nEFFECTIVE_BACKEND_VERSION=0.35.0\n"
            "EFFECTIVE_DTYPE=bfloat16\nEFFECTIVE_MAX_NEW=32768\nEFFECTIVE_MAX_LEN=34816\n"
            "EXCLUDE_RUN_MANIFESTS=\n"
            "CLEAN_PROFILE=v2_greedy_nothink\n"
            f"DATASET_TASK={json.dumps(task)}\n"
            f"BIGCODEBENCH_LIBS_MODE={json.dumps(libs_mode)}\n"
            f"CODING_THINKING={json.dumps(thinking_flag)}\n"
            f"{match.group(1)}\n"
            f"discovery_splits_match {json.dumps(str(splits_dir))} {json.dumps(str(clean_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    assert _run_splits_match("bigcodebench", "available", "1") == 0
    assert _run_splits_match("gsm8k", "available", "1") != 0
    assert _run_splits_match("bigcodebench", "stdlib", "1") != 0
    assert _run_splits_match("bigcodebench", "available", "0") != 0


def test_cli_export_bigcodebench_and_notebook_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = _write_synthetic_bigcodebench_jsonl(tmp_path / "raw_bcb.jsonl", count=20)
    out = tmp_path / "exported.jsonl"
    rec = tmp_path / "exported.receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "export-bigcodebench",
            "--output-jsonl",
            str(out),
            "--local-source",
            str(src),
            "--libs-mode",
            "stdlib",
            "--receipt-out",
            str(rec),
        ],
    )
    cli_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["record_type"] == "apache_bigcodebench_export_receipt"
    assert payload["row_count"] == 10
    assert rec.is_file()

    # Verify Colab notebook has valid syntax and exposes bigcodebench params
    repo_root = Path(__file__).resolve().parents[1]
    nb = json.loads((repo_root / "notebooks" / "colab_l4_a100_runner.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"]
    for cell_src in code_cells:
        ast.parse(cell_src)
    joined = "\n".join(code_cells)
    assert '"bigcodebench"' in joined
    assert "BIGCODEBENCH_LIBS_MODE" in joined
    assert "CODING_THINKING" in joined


def test_export_bigcodebench_hf_symlinked_parquet_blob(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HF Hub caches parquet shards as symlinks to extensionless blob hashes; must still read as Parquet."""
    import llm_loop_fix.pilot as pilot_mod

    blob = tmp_path / "blobs" / ("a" * 64)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"PAR1\x00\x00\x00\xff\xfeinvalid-utf8-parquet-body")
    snap = tmp_path / "snapshots" / "rev" / "data" / "v0.1.4-00000-of-00001.parquet"
    snap.parent.mkdir(parents=True)
    snap.symlink_to(blob)

    called_with: list[Path] = []

    def _fake_read_parquet(path: Path) -> list[dict[str, object]]:
        called_with.append(path)
        return [
            {
                "task_id": "BigCodeBench/0",
                "instruct_prompt": "Implement task_func(x) returning x + 1.",
                "code_prompt": "def task_func(x):\n",
                "test": "class T(unittest.TestCase):\n    def test_a(self): self.assertEqual(task_func(1), 2)\n",
                "entry_point": "task_func",
                "libs": ["math"],
            }
        ]

    monkeypatch.setattr(pilot_mod, "_read_bigcodebench_parquet_rows", _fake_read_parquet)

    out = tmp_path / "out.jsonl"
    rec = export_apache_bigcodebench_jsonl(
        out,
        libs_mode="available",
        fetch_file_fn=lambda: snap,
    )
    assert called_with == [blob.resolve()]
    assert rec.source_kind == "hf_parquet"
    assert rec.row_count == 1


def test_agentic_long_context_prompt_template_and_builder() -> None:
    tpl = format_agentic_coding_prompt_template(65536)
    assert tpl == "coding_agentic_long_65536tok_v1"
    assert parse_agentic_coding_context_tokens(tpl) == 65536
    assert parse_agentic_coding_context_tokens("coding_python_v1") is None
    assert parse_agentic_coding_context_tokens("coding_agentic_long_512tok_v1") is None
    assert parse_agentic_coding_context_tokens("coding_agentic_long_300000tok_v1") is None
    with pytest.raises(ValueError):
        format_agentic_coding_prompt_template(512)
    with pytest.raises(ValueError):
        format_agentic_coding_prompt_template(250000)

    spec = "Write `task_func(x: int) -> int` returning x * 2."
    p_small = build_agentic_coding_prompt(spec, target_tokens=2048, seed_key="bigcodebench-item-1")
    p_small_again = build_agentic_coding_prompt(spec, target_tokens=2048, seed_key="bigcodebench-item-1")
    p_other = build_agentic_coding_prompt(spec, target_tokens=2048, seed_key="bigcodebench-item-2")
    p_large = build_agentic_coding_prompt(spec, target_tokens=8192, seed_key="bigcodebench-item-1")

    assert p_small == p_small_again
    assert p_small != p_other
    assert len(p_large) > len(p_small) * 3
    assert "Tool Call: read_file(" in p_small
    assert "ACTIVE TASK" in p_small
    assert "FAILED tests/" in p_small
    assert spec in p_small[-512:]
    assert "```python" in p_small[-512:]


def test_prepare_bigcodebench_agentic_long_context_greedy_and_200k_envelope(tmp_path: Path) -> None:
    src = _write_synthetic_bigcodebench_jsonl(tmp_path / "raw_bcb.jsonl", count=40)
    exported = tmp_path / "bigcodebench_train.jsonl"
    export_apache_bigcodebench_jsonl(exported, local_source=src, libs_mode="available")

    captured_lengths: list[int] = []

    def _counting_renderer(prompt_text: str) -> tuple[tuple[int, ...], bool]:
        captured_lengths.append(len(prompt_text))
        return (101, 102, 103, 104), True

    splits_dir = tmp_path / "splits_long"
    rec = prepare_bigcodebench_train_splits(
        exported,
        splits_dir,
        diagnostic_count=4,
        development_count=4,
        confirmation_count=4,
        samples_per_item=2,
        seed=0,
        libs_mode="available",
        context_target_tokens=65536,
        temperature=0.0,
        thinking=True,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        max_new_tokens=8192,
        max_model_len=34816,
        render_prompt_fn=_counting_renderer,
    )
    assert rec.context_target_tokens == 65536
    assert rec.coding_temperature == 0.0
    assert len(captured_lengths) == 12
    assert all(length > 200_000 for length in captured_lengths)

    diag_ident = EvaluationRunIdentity.from_json((splits_dir / "diagnostic" / "run.json").read_text(encoding="utf-8"))
    expected_max_len = 65536 + (65536 // 6) + 8192
    assert diag_ident.profile.prompt_template == "coding_agentic_long_65536tok_v1"
    assert diag_ident.profile.max_new_tokens == 8192
    assert diag_ident.profile.max_model_len == expected_max_len
    assert diag_ident.profile.temperature == 0.0
    assert diag_ident.profile.top_p == 1.0
    assert diag_ident.profile.top_k == 1
    vllm_kw = diag_ident.profile.vllm_sampling_kwargs(backend_version="0.35.0")
    assert vllm_kw["temperature"] == 0.0
    assert vllm_kw["top_p"] == 1.0
    assert vllm_kw["top_k"] == -1

    # Verify build_run_chat_template_input expands agentic prompt cleanly without hitting 64KiB cap
    item0 = diag_ident.dataset.items[0]
    chat_in = build_run_chat_template_input(
        diag_ident, item0, chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256
    )
    assert len(chat_in["conversation"]) == 1 and chat_in["conversation"][0]["role"] == "user"
    assert len(chat_in["conversation"][0]["content"]) > 200_000
    assert item0.prompt is not None and item0.prompt in chat_in["conversation"][0]["content"]

    # Verify 200K validated_repair prompt snapshot + BatchLimits envelope work while source_reproduction stays capped at 65536
    long_profile = EvaluationProfile(
        track="validated_repair",
        task="bigcodebench",
        model_repo=SOURCE_MODEL_REPO,
        model_revision=SOURCE_MODEL_REVISION,
        tokenizer_repo=SOURCE_MODEL_REPO,
        tokenizer_revision=SOURCE_MODEL_REVISION,
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        thinking=True,
        temperature=0.2,
        top_p=0.95,
        top_k=20,
        presence_penalty=0.0,
        max_new_tokens=8192,
        max_model_len=241525,
        grader="python-unittest",
        grader_version="1.0",
        prompt_template="coding_agentic_long_200000tok_v1",
        extraction_version="code-fenced-v1",
        dependency_lock_sha256="0" * 64,
        eos_token_ids=QWEN35_EXPECTED_EOS_TOKEN_IDS,
        samples_per_item=2,
    )
    long_run = EvaluationRunIdentity(DatasetManifest((item0,)), long_profile, "e" * 40)
    long_limits = BatchLimits.for_run(long_run)
    assert long_limits.max_prompt_context_bytes > 2_000_000
    snap = long_run.snapshot_prompt_contexts(
        {item0.item_id: (tuple(range(200_000)), True)},
        limits=long_limits,
    )
    assert snap is not None and len(snap[item0.item_id][0]) == 200_000

    # Verify discovery_splits_match catches CODING_CONTEXT_TOKENS and CODING_TEMPERATURE mismatches
    clean_dir = tmp_path / "clean_reference"
    prepare_clean_corpus(
        clean_dir,
        use_builtin_mit_corpus=True,
        item_count=4,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        max_new_tokens=8192,
        max_model_len=34816,
        clean_profile="v2_greedy_nothink",
        render_prompt_fn=_nothink_renderer,
    )
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "run_native_gpu.sh").read_text(encoding="utf-8")
    match = re.search(r"(discovery_splits_match\(\) \{.*?\n\})", script_text, flags=re.DOTALL)
    assert match is not None

    def _run_long_match(ctx_tokens: int, temp: str, clean_max_len: int = 34816) -> int:
        harness = (
            "set -euo pipefail\n"
            f"REPO_ROOT={json.dumps(str(repo_root))}\n"
            f"PYTHON_BIN={json.dumps(sys.executable)}\n"
            "DIAG_COUNT=4\nDEV_COUNT=4\nCONF_COUNT=4\nSAMPLES_PER_ITEM=2\nSEED=0\n"
            "EFFECTIVE_BACKEND=vllm\nEFFECTIVE_BACKEND_VERSION=0.35.0\n"
            f"EFFECTIVE_DTYPE=bfloat16\nEFFECTIVE_MAX_NEW=8192\nEFFECTIVE_MAX_LEN={expected_max_len}\n"
            f"EFFECTIVE_CLEAN_MAX_LEN={clean_max_len}\n"
            "EXCLUDE_RUN_MANIFESTS=\n"
            "CLEAN_PROFILE=v2_greedy_nothink\n"
            "DATASET_TASK=bigcodebench\n"
            "BIGCODEBENCH_LIBS_MODE=available\n"
            "CODING_THINKING=1\n"
            f"CODING_CONTEXT_TOKENS={ctx_tokens}\n"
            f"CODING_TEMPERATURE={temp}\n"
            f"{match.group(1)}\n"
            f"discovery_splits_match {json.dumps(str(splits_dir))} {json.dumps(str(clean_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    assert _run_long_match(65536, "0.0") == 0
    assert _run_long_match(0, "0.0") != 0
    assert _run_long_match(32768, "0.0") != 0
    assert _run_long_match(65536, "0.6") != 0

    # Verify Colab notebook exposes all long-context coding + chunked probing controls
    nb = json.loads((repo_root / "notebooks" / "colab_l4_a100_runner.ipynb").read_text(encoding="utf-8"))
    code_cells = ["".join(cell.get("source", [])) for cell in nb["cells"] if cell.get("cell_type") == "code"]
    joined = "\n".join(code_cells)
    for key in ("CODING_CONTEXT_TOKENS", "CODING_TEMPERATURE", "CODING_MAX_NEW_TOKENS", "PROBE_CHUNK_SIZE"):
        assert key in joined


def test_torch_chunked_prefill_matches_single_pass_exact() -> None:
    torch = pytest.importorskip("torch")
    nn = torch.nn
    from dataclasses import replace
    from types import SimpleNamespace

    from llm_loop_fix.detector import RepetitionSpec, observe_generation_health
    from llm_loop_fix.probe import collect_recorded_contrastive_activations

    class _CausalPrefixLayer(nn.Module):
        def __init__(self, hidden: int):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(hidden, hidden, bias=False)
            self.mlp.down_proj = nn.Linear(hidden, hidden, bias=False)

        def forward(self, x, past_sum=None):
            # Stateful causal cumulative sum so chunked prefill strictly depends on past_key_values!
            csum = torch.cumsum(x, dim=1)
            if past_sum is not None:
                csum = csum + past_sum
            next_sum = csum[:, -1:, :].detach()
            h = self.mlp.down_proj(torch.relu(self.mlp.up_proj(csum)))
            return x + 0.1 * h, next_sum

    class _CausalChunkableModel(nn.Module):
        def __init__(self, vocab: int = 32, hidden: int = 8):
            super().__init__()
            self.config = SimpleNamespace(model_type="qwen3_5_text")
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, hidden)
            self.model.layers = nn.ModuleList([_CausalPrefixLayer(hidden), _CausalPrefixLayer(hidden)])
            self.lm_head = nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids, use_cache=False, past_key_values=None, logits_to_keep=None):
            h = self.model.embed_tokens(input_ids)
            next_past = []
            for idx, layer in enumerate(self.model.layers):
                p = None if past_key_values is None else past_key_values[idx]
                h, new_p = layer(h, past_sum=p)
                next_past.append(new_p)
            logits = self.lm_head(h[:, -logits_to_keep:, :] if logits_to_keep else h)
            return SimpleNamespace(logits=logits, past_key_values=tuple(next_past) if use_cache else None)

    torch.manual_seed(7)
    model = _CausalChunkableModel().eval()
    profile = replace(_make_coding_profile(thinking=True), eos_token_ids=(30, 31))
    item = _make_coding_item("bigcodebench-chunk-0")
    run_id = EvaluationRunIdentity(DatasetManifest((item,)), profile, "f" * 40)
    rep_spec = RepetitionSpec()

    prompt_ids = tuple((i % 15) + 1 for i in range(18))
    clean_gen = (16, 17, 18, 19, 20, 21, 30)
    loop_gen = (16, 17, 18, 19) + (22, 23, 24) * 5

    def _mk_rec(s_idx: int, gen_ids: tuple[int, ...], finish: str) -> GenerationRecord:
        base = GenerationRecord(
            experiment_id=run_id.sha256,
            candidate_id="base",
            profile_id=profile.sha256,
            key=SampleKey(item.item_id, s_idx, 0),
            prompt_tokens=len(prompt_ids),
            generated_token_ids=gen_ids,
            generated_text="ok",
            finish_reason=finish,
            thinking_open_from_prompt=True,
            prompt_token_ids=prompt_ids,
        )
        health = observe_generation_health(
            base,
            thinking_required=True,
            profile=profile,
            repetition_spec=rep_spec,
        )
        return GenerationRecord(
            **{**base.__dict__, "health": health}
        )

    records = (
        _mk_rec(0, clean_gen, "stop"),
        _mk_rec(1, loop_gen, "length"),
    )

    ref = collect_recorded_contrastive_activations(
        model,
        records,
        convention="observed_token",
        prefill_chunk_size=None,
    )
    chunked = collect_recorded_contrastive_activations(
        model,
        records,
        convention="observed_token",
        prefill_chunk_size=5,
    )

    assert ref.module_input_loop_sum and ref.module_input_clean_sum
    assert ref.residual_loop_sum and ref.residual_clean_sum
    assert chunked.module_input_clean_count == ref.module_input_clean_count
    assert chunked.module_input_loop_count == ref.module_input_loop_count
    assert chunked.residual_clean_count == ref.residual_clean_count
    assert chunked.residual_loop_count == ref.residual_loop_count
    for name in ref.module_input_loop_sum:
        assert torch.allclose(chunked.module_input_loop_sum[name], ref.module_input_loop_sum[name], atol=1e-5)
        assert torch.allclose(chunked.module_input_clean_sum[name], ref.module_input_clean_sum[name], atol=1e-5)
    for layer_idx in ref.residual_loop_sum:
        assert torch.allclose(chunked.residual_loop_sum[layer_idx], ref.residual_loop_sum[layer_idx], atol=1e-5)
        assert torch.allclose(chunked.residual_clean_sum[layer_idx], ref.residual_clean_sum[layer_idx], atol=1e-5)
