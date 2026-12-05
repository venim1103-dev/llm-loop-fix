"""Pure-Python unit tests for the turnkey WP02a MIT GSM8K exporter, budget contract, and pilot summarizer."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from llm_loop_fix.cli import main as cli_main
from llm_loop_fix.pilot import (
    PINNED_GSM8K_UPSTREAM_COMMIT,
    export_mit_gsm8k_jsonl,
    read_pinned_ngc_image,
    summarize_wp02a_pilot,
    write_wp02a_budget_contract,
)
from llm_loop_fix.prepare import prepare_gsm8k_pilot

_REPO_ROOT = Path(__file__).resolve().parents[1]
_RUNNER_SCRIPT = _REPO_ROOT / "scripts" / "run_wp02a_pilot.sh"


def _sample_rows(count: int = 20) -> list[dict[str, str]]:
    return [
        {"question": f"Store {i} sells {i + 2} boxes of 3 apples. How many apples?", "answer": f"Multiply.\n#### {(i + 2) * 3}"}
        for i in range(count)
    ]


def _fake_renderer(prompt: str) -> tuple[tuple[int, ...], bool]:
    digest = hashlib.sha256(prompt.encode("utf-8")).digest()
    return tuple(100 + b for b in digest[:8]), True


def test_export_mit_gsm8k_jsonl_fetch_cache_and_fail_closed(tmp_path: Path):
    rows = _sample_rows(20)
    raw_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    fetch_calls: list[str] = []

    def _fake_fetch(url: str, max_bytes: int) -> bytes:
        assert PINNED_GSM8K_UPSTREAM_COMMIT in url
        assert max_bytes > len(raw_bytes)
        fetch_calls.append(url)
        return raw_bytes

    out_jsonl = tmp_path / "gsm8k_test.jsonl"
    receipt = export_mit_gsm8k_jsonl(
        out_jsonl,
        split="test",
        source_mode="github_jsonl",
        expected_row_count=20,
        expected_source_sha256=raw_sha,
        fetch_bytes_fn=_fake_fetch,
    )
    assert receipt.license_id == "MIT"
    assert receipt.row_count == 20
    assert receipt.source_sha256 == raw_sha
    assert receipt.from_cache is False
    assert len(fetch_calls) == 1
    assert out_jsonl.is_file()
    assert out_jsonl.with_suffix(".export_receipt.json").is_file()

    # Second call reuses verified cache with zero fetches.
    cached = export_mit_gsm8k_jsonl(
        out_jsonl,
        split="test",
        source_mode="github_jsonl",
        expected_row_count=20,
        fetch_bytes_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("should not fetch cached file")),
    )
    assert cached.from_cache is True
    assert cached.output_jsonl_sha256 == receipt.output_jsonl_sha256

    # Reject wrong row count, missing #### delimiter, bad SHA-256, and symlink source.
    with pytest.raises(ValueError, match="row count mismatch"):
        export_mit_gsm8k_jsonl(
            tmp_path / "wrong_count.jsonl",
            expected_row_count=19,
            fetch_bytes_fn=_fake_fetch,
        )

    bad_delim = (json.dumps({"question": "No hash?", "answer": "42"}) + "\n").encode("utf-8")
    with pytest.raises(ValueError, match="####"):
        export_mit_gsm8k_jsonl(
            tmp_path / "bad_delim.jsonl",
            expected_row_count=1,
            fetch_bytes_fn=lambda *_a: bad_delim,
        )

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_mit_gsm8k_jsonl(
            tmp_path / "bad_sha.jsonl",
            expected_row_count=20,
            expected_source_sha256="0" * 64,
            fetch_bytes_fn=_fake_fetch,
        )

    link = tmp_path / "link.jsonl"
    link.symlink_to(out_jsonl)
    with pytest.raises(OSError):
        export_mit_gsm8k_jsonl(tmp_path / "from_link.jsonl", local_source=link, expected_row_count=20)


def test_budget_contract_and_pinned_ngc_image_validation(tmp_path: Path):
    podman_profile = _REPO_ROOT / ".devcontainer" / "gpu-ngc-podman" / "devcontainer.json"
    pinned_image = read_pinned_ngc_image(podman_profile)
    assert pinned_image.startswith("nvcr.io/nvidia/vllm@sha256:")

    contract_path = tmp_path / "wp02a_budget_contract.json"
    contract = write_wp02a_budget_contract(
        contract_path,
        ngc_image=pinned_image,
        dataset_jsonl_sha256="a" * 64,
        run_sha256="b" * 64,
        prompts_sha256="c" * 64,
        item_count=16,
        samples_per_item=2,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
    )
    assert contract.experiment_id == "wp02a-gsm8k-pilot-16x2"
    assert contract.max_samples_per_arm == 32
    assert contract.max_total_samples == 64
    assert contract.max_total_generated_tokens == 64 * 32768
    assert contract.repair_acceptance_validated is False
    assert contract_path.is_file()

    # Reject unpinned tag, non-MIT license, oversized pilot, or out-of-range VRAM utilization.
    with pytest.raises(ValueError, match="digest-pinned"):
        write_wp02a_budget_contract(
            tmp_path / "bad_img.json",
            ngc_image="nvcr.io/nvidia/vllm:26.05-py3",
            dataset_jsonl_sha256="a" * 64,
            run_sha256="b" * 64,
            prompts_sha256="c" * 64,
        )
    with pytest.raises(ValueError, match="MIT"):
        write_wp02a_budget_contract(
            tmp_path / "bad_lic.json",
            ngc_image=pinned_image,
            dataset_jsonl_sha256="a" * 64,
            run_sha256="b" * 64,
            prompts_sha256="c" * 64,
            dataset_license="Apache-2.0",
        )
    with pytest.raises(ValueError, match="item_count"):
        write_wp02a_budget_contract(
            tmp_path / "bad_n.json",
            ngc_image=pinned_image,
            dataset_jsonl_sha256="a" * 64,
            run_sha256="b" * 64,
            prompts_sha256="c" * 64,
            item_count=128,
        )
    with pytest.raises(ValueError, match="gpu_memory_utilization"):
        write_wp02a_budget_contract(
            tmp_path / "bad_vram.json",
            ngc_image=pinned_image,
            dataset_jsonl_sha256="a" * 64,
            run_sha256="b" * 64,
            prompts_sha256="c" * 64,
            gpu_memory_utilization=0.99,
        )


def test_summarize_wp02a_pilot_end_to_end_and_cli_roundtrip(tmp_path: Path, monkeypatch, capsys):
    raw_src = tmp_path / "raw_gsm8k.jsonl"
    raw_src.write_text("\n".join(json.dumps(r) for r in _sample_rows(20)) + "\n", encoding="utf-8")

    # Stage 0 via CLI export-gsm8k (local_source -> 100% offline).
    exported_jsonl = tmp_path / "data" / "gsm8k_test.jsonl"
    export_receipt_path = tmp_path / "data" / "gsm8k_test.export_receipt.json"
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "export-gsm8k",
        "--output-jsonl", str(exported_jsonl),
        "--local-source", str(raw_src),
        "--expected-row-count", "20",
        "--receipt-out", str(export_receipt_path),
    ])
    cli_main()
    exp_out = json.loads(capsys.readouterr().out)
    assert exp_out["license_id"] == "MIT" and exp_out["row_count"] == 20

    # Stage 1: prepare 16x2 pilot + write-pilot-budget via CLI.
    bundle_dir = tmp_path / "bundle"
    pilot_receipt = prepare_gsm8k_pilot(
        exported_jsonl, bundle_dir, render_prompt_fn=_fake_renderer, item_count=16, seed=0, samples_per_item=2,
    )
    budget_path = tmp_path / "wp02a_budget_contract.json"
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "write-pilot-budget",
        "--pilot-receipt", str(bundle_dir / "pilot_receipt.json"),
        "--export-receipt", str(export_receipt_path),
        "--output-json", str(budget_path),
        "--devcontainer-json", str(_REPO_ROOT / ".devcontainer" / "gpu-ngc-podman" / "devcontainer.json"),
    ])
    cli_main()
    budget_out = json.loads(capsys.readouterr().out)
    assert budget_out["item_count"] == 16 and budget_out["samples_per_item"] == 2

    # Stage 2/3 synthetic receipts.
    run_sha = pilot_receipt.artifact.run_sha256
    admission_path = tmp_path / "admission_receipt.json"
    admission_path.write_text(json.dumps({
        "schema_version": 1,
        "record_type": "ngc_runtime_admission",
        "admitted": True,
        "reasons": [],
    }), encoding="utf-8")

    base_telem = tmp_path / "base.telemetry.json"
    base_telem.write_text(json.dumps({
        "schema_version": 1,
        "record_type": "resumable_generation_telemetry",
        "status": "completed",
        "run_sha256": run_sha,
        "candidate_id": "base",
        "total_items": 16,
        "completed_items": 16,
        "remaining_items": 0,
        "total_records": 32,
        "cap_hits": 8,
        "total_prompt_tokens": 1600,
        "total_generated_tokens": 32000,
        "elapsed_seconds": 360.0,
        "tokens_per_second": 88.89,
        "peak_vram_bytes": 6 * 1024 * 1024 * 1024,
        "runtime_env": {"device_name": "NVIDIA RTX A3000 12GB Laptop GPU"},
    }), encoding="utf-8")

    cand_telem = tmp_path / "wp01_replay.telemetry.json"
    cand_telem.write_text(json.dumps({
        "schema_version": 1,
        "record_type": "resumable_generation_telemetry",
        "status": "completed",
        "run_sha256": run_sha,
        "candidate_id": "wp01_replay",
        "total_items": 16,
        "completed_items": 16,
        "remaining_items": 0,
        "total_records": 32,
        "cap_hits": 2,
        "total_prompt_tokens": 1600,
        "total_generated_tokens": 18000,
        "elapsed_seconds": 180.0,
        "tokens_per_second": 100.0,
        "peak_vram_bytes": 6 * 1024 * 1024 * 1024,
        "runtime_env": {"device_name": "NVIDIA RTX A3000 12GB Laptop GPU"},
    }), encoding="utf-8")

    comp_path = tmp_path / "comparison.json"
    comp_path.write_text(json.dumps({
        "schema_version": 1,
        "record_type": "recorded_comparison",
        "run_sha256": run_sha,
        "baseline_candidate_id": "base",
        "candidate_id": "wp01_replay",
        "mean_accuracy": {"baseline": 0.5, "candidate": 0.75},
        "quality": {
            "baseline": {"correct": 16, "wrong": 16},
            "candidate": {"correct": 24, "wrong": 8},
            "transitions": {"both_correct": 15, "rescued": 9, "regressed": 1, "both_wrong": 7, "not_comparable": 0},
        },
        "gsm8k_projection_bridge_used": True,
        "repair_acceptance_validated": False,
    }), encoding="utf-8")

    summary_json = tmp_path / "summary.json"
    summary_md = tmp_path / "summary.md"
    monkeypatch.setattr(sys, "argv", [
        "llm-loop-fix", "summarize-pilot",
        "--pilot-receipt", str(bundle_dir / "pilot_receipt.json"),
        "--budget-contract", str(budget_path),
        "--admission-receipt", str(admission_path),
        "--base-telemetry", str(base_telem),
        "--candidate-telemetry", str(cand_telem),
        "--comparison-report", str(comp_path),
        "--output-json", str(summary_json),
        "--output-md", str(summary_md),
    ])
    cli_main()
    summary = json.loads(capsys.readouterr().out)
    assert summary["repair_acceptance_validated"] is False
    assert summary["behavioral"]["accuracy_delta"] == 0.25
    assert summary["behavioral"]["rescued"] == 9
    assert summary["behavioral"]["regressed"] == 1
    assert summary["hardware"]["baseline"]["peak_vram_mib"] == 6144.0
    assert summary["hardware"]["extrapolated_full_hours_baseline"] == round((360.0 * (1319 / 16.0)) / 3600.0, 3)
    assert summary_md.is_file() and "RTX A3000" in summary_md.read_text(encoding="utf-8")

    # Fail-closed when admission receipt did not pass.
    bad_adm = tmp_path / "bad_adm.json"
    bad_adm.write_text(json.dumps({
        "schema_version": 1,
        "record_type": "ngc_runtime_admission",
        "admitted": False,
        "reasons": ["probe:eos_mismatch"],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="admission receipt must pass"):
        summarize_wp02a_pilot(
            pilot_receipt_path=bundle_dir / "pilot_receipt.json",
            budget_contract_path=budget_path,
            admission_receipt_path=bad_adm,
            base_telemetry_path=base_telem,
            candidate_telemetry_path=cand_telem,
            comparison_report_path=comp_path,
            output_json_path=tmp_path / "should_fail.json",
        )


def test_run_wp02a_pilot_script_status_subcommand(tmp_path: Path):
    res = subprocess.run(
        ["bash", str(_RUNNER_SCRIPT), "status"],
        env={**os.environ, "PILOT_DIR": str(tmp_path / "pilot"), "CPU_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "WP02a Pilot Directory:" in res.stdout
    assert "Stage 0 MIT GSM8K JSONL" in res.stdout


def test_export_mit_gsm8k_cache_reuse_respects_expected_source_sha256(tmp_path: Path):
    rows = [{"question": f"Q{i}: what is {i}+1?", "answer": f"It is {i+1}.\n#### {i+1}"} for i in range(4)]
    raw_bytes = ("\n".join(json.dumps(r) for r in rows) + "\n").encode("utf-8")
    out_jsonl = tmp_path / "gsm8k_test.jsonl"
    rec_path = tmp_path / "gsm8k_test.export_receipt.json"

    first = export_mit_gsm8k_jsonl(
        out_jsonl,
        split="test",
        source_mode="github_jsonl",
        expected_row_count=4,
        receipt_path=rec_path,
        fetch_bytes_fn=lambda _url, _cap: raw_bytes,
    )
    assert first.from_cache is False

    # Matching source hash & source_mode reuses cache offline.
    cached = export_mit_gsm8k_jsonl(
        out_jsonl,
        split="test",
        source_mode="github_jsonl",
        expected_row_count=4,
        expected_source_sha256=first.source_sha256,
        receipt_path=rec_path,
        fetch_bytes_fn=lambda _url, _cap: (_ for _ in ()).throw(AssertionError("should reuse cache")),
    )
    assert cached.from_cache is True

    # Mismatched expected_source_sha256 must NOT silently reuse the cached receipt.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        export_mit_gsm8k_jsonl(
            out_jsonl,
            split="test",
            source_mode="github_jsonl",
            expected_row_count=4,
            expected_source_sha256="f" * 64,
            receipt_path=rec_path,
            fetch_bytes_fn=lambda _url, _cap: raw_bytes,
        )


def test_wp02a_budget_contract_and_summary_container_free_runtime_label(tmp_path: Path, monkeypatch, capsys):
    run_sha = "1" * 64
    prompts_sha = "2" * 64
    ds_sha = "3" * 64

    pilot_rec = tmp_path / "pilot_receipt.json"
    pilot_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "prepared_gsm8k_pilot",
            "artifact": {
                "run_sha256": run_sha,
                "prompts_sha256": prompts_sha,
                "item_count": 16,
                "sample_count": 32,
            },
        }),
        encoding="utf-8",
    )
    export_rec = tmp_path / "export_receipt.json"
    export_rec.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "mit_gsm8k_export_receipt",
            "output_jsonl_sha256": ds_sha,
            "license_id": "MIT",
        }),
        encoding="utf-8",
    )
    budget_json = tmp_path / "wp02a_budget_contract.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "llm-loop-fix",
            "write-pilot-budget",
            "--pilot-receipt",
            str(pilot_rec),
            "--export-receipt",
            str(export_rec),
            "--output-json",
            str(budget_json),
            "--runtime-label",
            "native:strict-bf16:vllm:0.20.1",
            "--retention-dir",
            str(tmp_path),
        ],
    )
    cli_main()
    contract = json.loads(capsys.readouterr().out)
    assert contract["ngc_image"] is None
    assert contract["runtime_label"] == "native:strict-bf16:vllm:0.20.1"
    assert budget_json.is_file()

    # Refuses omitting both ngc_image and runtime_label
    with pytest.raises(ValueError, match="ngc_image or runtime_label"):
        write_wp02a_budget_contract(
            tmp_path / "bad_budget.json",
            dataset_jsonl_sha256=ds_sha,
            run_sha256=run_sha,
            prompts_sha256=prompts_sha,
        )

    admit_json = tmp_path / "admission_receipt.json"
    admit_json.write_text(
        json.dumps({"schema_version": 1, "record_type": "ngc_runtime_admission", "admitted": True}),
        encoding="utf-8",
    )
    base_telem = tmp_path / "base.telemetry.json"
    cand_telem = tmp_path / "wp01_replay.telemetry.json"
    for path, cid, elapsed in ((base_telem, "base", 120.0), (cand_telem, "wp01_replay", 60.0)):
        path.write_text(
            json.dumps({
                "schema_version": 1,
                "record_type": "resumable_generation_telemetry",
                "status": "completed",
                "run_sha256": run_sha,
                "candidate_id": cid,
                "total_items": 16,
                "completed_items": 16,
                "remaining_items": 0,
                "total_records": 32,
                "cap_hits": 4 if cid == "base" else 1,
                "total_prompt_tokens": 1024,
                "total_generated_tokens": 8192,
                "elapsed_seconds": elapsed,
                "tokens_per_second": 68.2,
                "peak_vram_bytes": 6 * 1024 * 1024 * 1024,
            }),
            encoding="utf-8",
        )
    comp_json = tmp_path / "comparison_report.json"
    comp_json.write_text(
        json.dumps({
            "schema_version": 1,
            "record_type": "recorded_comparison",
            "run_sha256": run_sha,
            "repair_acceptance_validated": False,
            "baseline_candidate_id": "base",
            "candidate_id": "wp01_replay",
            "gsm8k_projection_bridge_used": True,
            "mean_accuracy": {"baseline": 0.25, "candidate": 0.5},
            "quality": {"transitions": {"both_correct": 8, "rescued": 8, "regressed": 0, "both_wrong": 16, "not_comparable": 0}},
        }),
        encoding="utf-8",
    )
    sum_json = tmp_path / "pilot_summary.json"
    sum_md = tmp_path / "pilot_summary.md"
    summary = summarize_wp02a_pilot(
        pilot_receipt_path=pilot_rec,
        budget_contract_path=budget_json,
        admission_receipt_path=admit_json,
        base_telemetry_path=base_telem,
        candidate_telemetry_path=cand_telem,
        comparison_report_path=comp_json,
        output_json_path=sum_json,
        output_md_path=sum_md,
    )
    assert summary["ngc_image"] is None
    assert summary["runtime_label"] == "native:strict-bf16:vllm:0.20.1"
    md_text = sum_md.read_text(encoding="utf-8")
    assert "native:strict-bf16:vllm:0.20.1" in md_text
    assert "## Hardware Telemetry & Full-1,319 Extrapolation" in md_text


def test_export_mit_gsm8k_auto_fallback_on_hf_failure(tmp_path: Path, monkeypatch):
    import sys
    import types

    rows_payload = ("\n".join(json.dumps(r) for r in _sample_rows(10)) + "\n").encode("utf-8")

    fake_hf = types.ModuleType("huggingface_hub")

    def _boom(**_kwargs):
        raise OSError("simulated transient HF Hub 502")

    fake_hf.hf_hub_download = _boom  # type: ignore[attr-defined]
    fake_pa = types.ModuleType("pyarrow")
    fake_pq = types.ModuleType("pyarrow.parquet")
    fake_pa.parquet = fake_pq  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf)
    monkeypatch.setitem(sys.modules, "pyarrow", fake_pa)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", fake_pq)
    monkeypatch.setattr(
        "llm_loop_fix.pilot._default_fetch_https_bytes",
        lambda url, max_bytes: rows_payload,
    )

    out_jsonl = tmp_path / "auto_fallback.jsonl"
    receipt = export_mit_gsm8k_jsonl(
        out_jsonl,
        split="test",
        source_mode="auto",
        expected_row_count=10,
    )
    assert receipt.source_kind == "github_mit_jsonl"
    assert receipt.row_count == 10
    assert out_jsonl.is_file()

    # Explicit source_mode='hf_parquet' must still fail closed.
    with pytest.raises(OSError, match="simulated transient HF Hub 502"):
        export_mit_gsm8k_jsonl(
            tmp_path / "strict_hf.jsonl",
            split="test",
            source_mode="hf_parquet",
            expected_row_count=10,
        )
