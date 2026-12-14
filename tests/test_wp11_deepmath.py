"""Pure-Python unit tests for WP11 MIT DeepMath-103K benchmark support."""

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
    build_run_chat_template_input,
    evaluate_math_generation,
)
from llm_loop_fix.pilot import (
    MIT_DEEPMATH_HF_REPO,
    MIT_DEEPMATH_HF_REVISION,
    export_mit_deepmath_jsonl,
)
from llm_loop_fix.prepare import (
    QWEN35_EXPECTED_EOS_TOKEN_IDS,
    prepare_clean_corpus,
    prepare_deepmath_train_splits,
)
from llm_loop_fix.records import (
    SOURCE_CHAT_TEMPLATE_SHA256,
    SOURCE_MODEL_REPO,
    SOURCE_MODEL_REVISION,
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


def _make_profile(track: str = "validated_repair", task: str = "deepmath") -> EvaluationProfile:
    return EvaluationProfile(
        track=track,  # type: ignore[arg-type]
        task=task,  # type: ignore[arg-type]
        model_repo=SOURCE_MODEL_REPO,
        model_revision=SOURCE_MODEL_REVISION,
        tokenizer_repo=SOURCE_MODEL_REPO,
        tokenizer_revision=SOURCE_MODEL_REVISION,
        chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256,
        backend="vllm",
        backend_version="0.35.0",
        grader="math-verify",
        grader_version="0.9.0",
        dependency_lock_sha256="0" * 64,
        eos_token_ids=QWEN35_EXPECTED_EOS_TOKEN_IDS,
        samples_per_item=2,
    )


def _write_synthetic_deepmath_jsonl(path: Path, count: int = 40) -> Path:
    lines: list[str] = []
    difficulties = [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5, 10.0]
    for idx in range(count):
        diff = difficulties[idx % len(difficulties)]
        row = {
            "question": f"Compute the integer value of {idx + 2}^2 + {idx + 1}.",
            "final_answer": str((idx + 2) ** 2 + (idx + 1)),
            "difficulty": diff,
            "topic": "Mathematics -> Algebra",
        }
        lines.append(json.dumps(row, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_deepmath_profile_allowed_for_validated_repair_only() -> None:
    profile = _make_profile(track="validated_repair", task="deepmath")
    assert profile.task == "deepmath"
    item = EvaluationItem(
        "deepmath-train-0001",
        "zwhe99/DeepMath-103K:train",
        MIT_DEEPMATH_HF_REVISION,
        "diagnostic",
        "Compute 2 + 2.",
        "4",
        evaluator_id="math-verify",
    )
    run_identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "e" * 40)
    chat_in = build_run_chat_template_input(run_identity, item, chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256)
    assert chat_in["conversation"][0]["role"] == "user"
    assert "\\boxed{}" in chat_in["conversation"][0]["content"]

    with pytest.raises(ValueError, match="source_reproduction"):
        _make_profile(track="source_reproduction", task="deepmath")


def test_deepmath_grading_accepts_deepmath_task() -> None:
    profile = _make_profile(track="validated_repair", task="deepmath")
    item = EvaluationItem(
        "deepmath-train-0001",
        "zwhe99/DeepMath-103K:train",
        MIT_DEEPMATH_HF_REVISION,
        "diagnostic",
        "What is 3 + 4?",
        "7",
        evaluator_id="math-verify",
    )
    run_identity = EvaluationRunIdentity(DatasetManifest((item,)), profile, "e" * 40)
    generation = GenerationRecord(
        run_identity.sha256,
        "base",
        profile.sha256,
        SampleKey(item.item_id, 0, 0),
        3,
        (4, 5, 6, QWEN35_EXPECTED_EOS_TOKEN_IDS[0]),
        "3+4=7</think>The answer is \\boxed{7}.",
        "stop",
        thinking_open_from_prompt=True,
    )
    graded = evaluate_math_generation(item, generation, profile, run_identity=run_identity)
    assert graded.quality is not None
    assert graded.quality.extracted_answer == "7"
    assert graded.quality.usability == "usable"
    assert graded.quality.grader_status in ("graded", "unavailable")


def test_export_deepmath_filtering_and_cache_reuse(tmp_path: Path) -> None:
    src = _write_synthetic_deepmath_jsonl(tmp_path / "raw_deepmath.jsonl", count=40)
    out = tmp_path / "deepmath_train.jsonl"
    rec_path = tmp_path / "deepmath_train.export_receipt.json"

    receipt = export_mit_deepmath_jsonl(
        out,
        local_source=src,
        min_difficulty=7.0,
        max_difficulty=9.0,
        receipt_path=rec_path,
    )
    assert receipt.record_type == "mit_deepmath_export_receipt"
    assert receipt.license_id == "MIT"
    assert receipt.split == "train"
    assert receipt.from_cache is False
    # Difficulties [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 9.5, 10.0]: 3 out of every 8 rows are in [7.0, 9.0]
    assert receipt.row_count == 15
    assert receipt.min_difficulty == 7.0
    assert receipt.max_difficulty == 9.0

    # Re-running with identical bounds reuses cache
    cached = export_mit_deepmath_jsonl(
        out,
        local_source=src,
        min_difficulty=7.0,
        max_difficulty=9.0,
        receipt_path=rec_path,
    )
    assert cached.from_cache is True
    assert cached.output_jsonl_sha256 == receipt.output_jsonl_sha256

    # Changing bounds invalidates cache and re-exports
    wider = export_mit_deepmath_jsonl(
        out,
        local_source=src,
        min_difficulty=5.0,
        max_difficulty=9.5,
        receipt_path=rec_path,
    )
    assert wider.from_cache is False
    assert wider.row_count == 30

    with pytest.raises(ValueError, match="min_difficulty must not exceed max_difficulty"):
        export_mit_deepmath_jsonl(out, local_source=src, min_difficulty=9.0, max_difficulty=6.0)


def test_prepare_deepmath_splits_budget_and_runner_match(tmp_path: Path) -> None:
    src = _write_synthetic_deepmath_jsonl(tmp_path / "raw_deepmath.jsonl", count=64)
    exported_jsonl = tmp_path / "deepmath_train.jsonl"
    export_rec_path = tmp_path / "deepmath_train.export_receipt.json"
    export_rec = export_mit_deepmath_jsonl(
        exported_jsonl,
        local_source=src,
        min_difficulty=5.0,
        max_difficulty=9.5,
        receipt_path=export_rec_path,
    )
    assert export_rec.row_count == 48

    splits_dir = tmp_path / "splits"
    splits_rec = prepare_deepmath_train_splits(
        exported_jsonl,
        splits_dir,
        diagnostic_count=8,
        development_count=8,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
        min_difficulty=5.0,
        max_difficulty=9.5,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        render_prompt_fn=_thinking_renderer,
    )
    assert splits_rec.record_type == "prepared_deepmath_train_splits"
    assert splits_rec.disjoint_verified is True
    assert splits_rec.min_difficulty == 5.0
    assert splits_rec.max_difficulty == 9.5

    role_ids: dict[str, set[str]] = {}
    for role in ("diagnostic", "development", "confirmation"):
        ident = EvaluationRunIdentity.from_json((splits_dir / role / "run.json").read_text(encoding="utf-8"))
        assert ident.profile.task == "deepmath"
        assert ident.profile.track == "validated_repair"
        ids = {item.item_id for item in ident.dataset.items}
        assert all(i.startswith("deepmath-train-") for i in ids)
        role_ids[role] = ids
    assert not (role_ids["diagnostic"] & role_ids["development"])
    assert not (role_ids["diagnostic"] & role_ids["confirmation"])
    assert not (role_ids["development"] & role_ids["confirmation"])

    # Holdout exclusion guarantees zero overlap with round 1 confirmation items
    splits_r2_dir = tmp_path / "splits_r2"
    splits_r2 = prepare_deepmath_train_splits(
        exported_jsonl,
        splits_r2_dir,
        diagnostic_count=8,
        development_count=8,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
        min_difficulty=5.0,
        max_difficulty=9.5,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        excluded_run_manifests=(splits_dir / "confirmation" / "run.json",),
        render_prompt_fn=_thinking_renderer,
    )
    assert splits_r2.excluded_item_count == 16
    r2_conf = EvaluationRunIdentity.from_json((splits_r2_dir / "confirmation" / "run.json").read_text(encoding="utf-8"))
    r2_conf_ids = {item.item_id for item in r2_conf.dataset.items}
    assert not (r2_conf_ids & role_ids["confirmation"])

    # Clean preservation corpus works seamlessly alongside DeepMath splits in WP07 budget contract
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
        experiment_id="wp07-deepmath-discovery",
        alphas=(3.0, 4.0),
        clean_profile="v2_greedy_nothink",
    )
    assert budget.experiment_id == "wp07-deepmath-discovery"
    assert budget.gsm8k_train_jsonl_sha256 == export_rec.output_jsonl_sha256

    # Runner discovery_splits_match validates task + difficulty band accurately
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "run_native_gpu.sh").read_text(encoding="utf-8")
    match = re.search(r"(discovery_splits_match\(\) \{.*?\n\})", script_text, flags=re.DOTALL)
    assert match is not None

    def _run_splits_match(task: str, min_d: str, max_d: str) -> int:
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
            f"DEEPMATH_MIN_DIFFICULTY={json.dumps(min_d)}\n"
            f"DEEPMATH_MAX_DIFFICULTY={json.dumps(max_d)}\n"
            f"{match.group(1)}\n"
            f"discovery_splits_match {json.dumps(str(splits_dir))} {json.dumps(str(clean_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    assert _run_splits_match("deepmath", "5.0", "9.5") == 0
    assert _run_splits_match("gsm8k", "5.0", "9.5") != 0
    assert _run_splits_match("deepmath", "7.0", "9.5") != 0


def test_cli_export_deepmath_and_notebook_deepmath_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src = _write_synthetic_deepmath_jsonl(tmp_path / "raw_deepmath.jsonl", count=24)
    out = tmp_path / "exported.jsonl"
    rec = tmp_path / "exported.receipt.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "export-deepmath",
            "--output-jsonl",
            str(out),
            "--local-source",
            str(src),
            "--min-difficulty",
            "6.0",
            "--max-difficulty",
            "9.0",
            "--receipt-out",
            str(rec),
        ],
    )
    cli_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["record_type"] == "mit_deepmath_export_receipt"
    assert payload["row_count"] == 12
    assert MIT_DEEPMATH_HF_REPO == "zwhe99/DeepMath-103K"

    # Verify Colab notebook parses cleanly and exposes DATASET_TASK + LOCAL_RUN_DIR guard
    repo_root = Path(__file__).resolve().parents[1]
    nb = json.loads((repo_root / "notebooks" / "colab_l4_a100_runner.ipynb").read_text(encoding="utf-8"))
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"colab_cell_{idx}")
    cell1 = "".join(nb["cells"][1]["source"])
    cell5 = "".join(nb["cells"][5]["source"])
    assert 'DATASET_TASK = "gsm8k"' in cell1
    assert "DEEPMATH_MIN_DIFFICULTY" in cell1
    assert "DEEPMATH_MAX_DIFFICULTY" in cell1
    assert "POLARIS_MAX_PASS_RATE" in cell1
    assert "LOCAL_RUN_DIR must be a separate directory from LOCAL_WORKSPACE" in cell1
    assert '"DATASET_TASK": DATASET_TASK' in cell5
    assert '"POLARIS_MAX_PASS_RATE": str(POLARIS_MAX_PASS_RATE)' in cell5


def _write_synthetic_polaris_jsonl(path: Path, count: int = 80) -> Path:
    lines: list[str] = []
    tiers = ["0/8", "0/8", "0/8", "0/8", "1/8", "2/8", "5/8", "7/8"]
    for idx in range(count):
        row = {
            "problem": f"Find the smallest prime dividing {idx + 5}^2 + {idx + 3}.",
            "answer": str(idx + 5),
            "difficulty": tiers[idx % len(tiers)],
        }
        lines.append(json.dumps(row, sort_keys=True))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_polaris_export_splits_budget_runner_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from llm_loop_fix.pilot import (
        APACHE_POLARIS_HF_REPO,
        APACHE_POLARIS_HF_REVISION,
        export_apache_polaris_jsonl,
    )
    from llm_loop_fix.prepare import prepare_polaris_train_splits

    assert APACHE_POLARIS_HF_REPO == "POLARIS-Project/Polaris-Dataset-53K"
    with pytest.raises(ValueError, match="source_reproduction"):
        _make_profile(track="source_reproduction", task="polaris")

    prof = _make_profile(track="validated_repair", task="polaris")
    item = EvaluationItem(
        "polaris-train-0001",
        "POLARIS-Project/Polaris-Dataset-53K:train",
        APACHE_POLARIS_HF_REVISION,
        "diagnostic",
        "Compute 7 * 8.",
        "56",
        evaluator_id="math-verify",
    )
    run_id = EvaluationRunIdentity(DatasetManifest((item,)), prof, "e" * 40)
    chat_in = build_run_chat_template_input(run_id, item, chat_template_sha256=SOURCE_CHAT_TEMPLATE_SHA256)
    assert "\\boxed{}" in chat_in["conversation"][0]["content"]

    raw_src = _write_synthetic_polaris_jsonl(tmp_path / "raw_polaris.jsonl", count=80)
    out_jsonl = tmp_path / "polaris_train.jsonl"
    rec_path = tmp_path / "polaris_train.export_receipt.json"

    exp = export_apache_polaris_jsonl(
        out_jsonl,
        local_source=raw_src,
        min_pass_rate=0,
        max_pass_rate=0,
        receipt_path=rec_path,
    )
    assert exp.record_type == "apache_polaris_export_receipt"
    assert exp.license_id == "Apache-2.0"
    assert exp.row_count == 40
    assert exp.from_cache is False

    exp_cached = export_apache_polaris_jsonl(
        out_jsonl,
        local_source=raw_src,
        min_pass_rate=0,
        max_pass_rate=0,
        receipt_path=rec_path,
    )
    assert exp_cached.from_cache is True

    splits_dir = tmp_path / "polaris_splits"
    splits_rec = prepare_polaris_train_splits(
        out_jsonl,
        splits_dir,
        diagnostic_count=8,
        development_count=8,
        confirmation_count=16,
        samples_per_item=2,
        seed=0,
        min_pass_rate=0,
        max_pass_rate=0,
        backend="vllm",
        backend_version="0.35.0",
        dtype="bfloat16",
        render_prompt_fn=_thinking_renderer,
    )
    assert splits_rec.record_type == "prepared_polaris_train_splits"
    assert splits_rec.disjoint_verified is True
    assert splits_rec.min_pass_rate == 0
    assert splits_rec.max_pass_rate == 0

    clean_dir = tmp_path / "clean_ref"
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
    budget = write_wp07_budget_contract(
        train_splits_receipt_path=splits_dir / "splits_receipt.json",
        clean_corpus_receipt_path=clean_dir / "clean_corpus_receipt.json",
        export_receipt_path=rec_path,
        output_path=tmp_path / "wp07_budget.json",
        runtime_label="native:strict-bf16:vllm:0.35.0",
        experiment_id="wp07-polaris-discovery",
        alphas=(2.0, 3.0),
        clean_profile="v2_greedy_nothink",
    )
    assert budget.experiment_id == "wp07-polaris-discovery"

    # Runner discovery_splits_match validates polaris task & pass_rate tier
    repo_root = Path(__file__).resolve().parents[1]
    script_text = (repo_root / "scripts" / "run_native_gpu.sh").read_text(encoding="utf-8")
    match = re.search(r"(discovery_splits_match\(\) \{.*?\n\})", script_text, flags=re.DOTALL)
    assert match is not None

    def _run_match(task: str, min_p: str, max_p: str) -> int:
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
            f"POLARIS_MIN_PASS_RATE={json.dumps(min_p)}\n"
            f"POLARIS_MAX_PASS_RATE={json.dumps(max_p)}\n"
            f"{match.group(1)}\n"
            f"discovery_splits_match {json.dumps(str(splits_dir))} {json.dumps(str(clean_dir))}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False).returncode

    assert _run_match("polaris", "0", "0") == 0
    assert _run_match("polaris", "0", "1") != 0
    assert _run_match("deepmath", "0", "0") != 0

    # CLI export-polaris smoke
    cli_out = tmp_path / "cli_polaris.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "export-polaris",
            "--output-jsonl",
            str(cli_out),
            "--local-source",
            str(raw_src),
            "--min-pass-rate",
            "0",
            "--max-pass-rate",
            "1",
        ],
    )
    cli_main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["record_type"] == "apache_polaris_export_receipt"
    assert payload["row_count"] == 50
