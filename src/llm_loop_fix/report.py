"""Self-contained offline HTML and Markdown paired comparison dashboard builder.

Pure-Python and torch-free: consumes a frozen EvaluationRunIdentity plus paired
baseline and candidate graded GenerationRecord JSONLs (and optional WP07
causal-control / perplexity / pilot receipts) and emits an offline-safe,
strictly HTML-escaped interactive scientific report with inline SVG charts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import html
import json
import math
import os
from pathlib import Path
import stat
import statistics
import tempfile
from typing import Any, Literal

from .records import (
    BatchLimits,
    EvaluationRunIdentity,
    GenerationRecord,
    _reject_constant,
    _unique_object,
    load_generation_records_jsonl,
    pair_generation_records,
)

_MAX_RUN_MANIFEST_BYTES = 64 * 1048576
_MAX_RECEIPT_BYTES = 16 * 1048576
_OUTCOME_ORDER: dict[str, int] = {
    "rescued": 0,
    "regressed": 1,
    "both_wrong": 2,
    "both_correct": 3,
    "ungraded": 4,
}


def _read_regular_text(path: Path, max_bytes: int) -> str:
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular non-symlink file: {path}")
        if st.st_size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes}-byte cap: {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        data = stream.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"File exceeds {max_bytes}-byte cap: {path}")
    return data.decode("utf-8")


def _read_json_object(path: str | Path, max_bytes: int = _MAX_RECEIPT_BYTES) -> dict[str, Any]:
    raw = _read_regular_text(Path(path), max_bytes)
    parsed = json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    if not isinstance(parsed, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return parsed


def _write_atomic_text(path: Path, text: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=os.fspath(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _safe_json_for_html_script(payload: Any) -> str:
    """Serialize JSON safe for embedding inside an HTML <script> tag with zero breakout risk."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _escape(text: Any) -> str:
    return html.escape("" if text is None else str(text), quote=True)


def _percentile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(math.ceil(q * len(ordered)) - 1)))
    return float(ordered[idx])


def _truncate_trace(text: str, max_chars: int) -> tuple[str, bool]:
    if len(text) <= max_chars:
        return text, False
    head = max_chars // 2
    tail = max_chars - head
    snippet = text[:head] + f"\n\n[... {len(text) - max_chars:,} characters omitted ...]\n\n" + text[-tail:]
    return snippet, True


def _has_literal_loop(rec: GenerationRecord) -> bool:
    if rec.health is None or rec.health.repetition is None:
        return False
    return rec.health.repetition.status == "complete" and bool(rec.health.repetition.spans)


def _format_spans(rec: GenerationRecord) -> str:
    if rec.health is None or rec.health.repetition is None:
        return "not observed"
    rep = rec.health.repetition
    if rep.status != "complete":
        return rep.status
    if not rep.spans:
        return "none"
    parts = [
        f"tokens {s.start}..{s.end} (period {s.period}, x{s.repeats}, {'terminal' if s.end >= rep.token_count else 'recovered'})"
        for s in rep.spans[:4]
    ]
    if len(rep.spans) > 4:
        parts.append(f"+{len(rep.spans) - 4} more")
    return "; ".join(parts)


def _thinking_label(rec: GenerationRecord) -> str:
    if rec.health is None or rec.health.thinking is None:
        return "not observed"
    th = rec.health.thinking
    if not th.required:
        return "not required"
    if th.malformed is True:
        return "malformed"
    if th.closure_complete is None:
        return "unavailable"
    return "closed" if th.closure_complete else "unclosed"


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:.2f}%"


def _fmt_delta_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100.0:+.2f} pp"


@dataclass(frozen=True)
class PairedReportReceipt:
    """Compact receipt summarizing a rendered paired comparison HTML/Markdown dashboard."""

    run_sha256: str
    task: str
    track: str
    baseline_candidate_id: str
    candidate_id: str
    paired_samples: int
    problem_count: int
    baseline_accuracy: float | None
    candidate_accuracy: float | None
    net_accuracy_gain: float | None
    rescued: int
    regressed: int
    loops_resolved: int
    new_loops: int
    output_html_path: str
    output_html_sha256: str
    output_md_path: str | None
    output_json_path: str | None
    repair_acceptance_validated: bool = field(default=False, init=False)
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="paired_comparison_report_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_json(self) -> str:
        payload = dict(self.to_dict())
        payload["receipt_sha256"] = self.sha256
        return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _render_metric_bars_svg(metrics: dict[str, Any], base_label: str, cand_label: str) -> str:
    rows = [
        ("Mean Accuracy", metrics["baseline_accuracy"], metrics["candidate_accuracy"]),
        ("Usable Answer Rate", metrics["baseline_usable_rate"], metrics["candidate_usable_rate"]),
        ("Max-Token Cap Rate", metrics["baseline_cap_rate"], metrics["candidate_cap_rate"]),
        ("Literal Loop Rate", metrics["baseline_loop_rate"], metrics["candidate_loop_rate"]),
    ]
    width = 760
    label_x = 12
    bar_x = 190
    bar_w = 430
    row_h = 54
    top_pad = 34
    height = top_pad + len(rows) * row_h + 18

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Paired rate comparison chart" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;">',
        '<g font-family="var(--font-mono)" font-size="11" fill="#475569">',
        f'<rect x="{bar_x}" y="8" width="12" height="10" rx="2" fill="#64748B" />',
        f'<text x="{bar_x + 18}" y="17">{_escape(base_label)} (Baseline)</text>',
        f'<rect x="{bar_x + 190}" y="8" width="12" height="10" rx="2" fill="#2563EB" />',
        f'<text x="{bar_x + 208}" y="17">{_escape(cand_label)} (Candidate)</text>',
        "</g>",
    ]
    # Vertical grid lines at 0, 25, 50, 75, 100%
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        gx = bar_x + tick * bar_w
        parts.append(
            f'<line x1="{gx:.1f}" y1="{top_pad - 6}" x2="{gx:.1f}" y2="{height - 16}" '
            f'stroke="#E2E8F0" stroke-width="1" />'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{height - 3}" text-anchor="middle" '
            f'font-family="var(--font-mono)" font-size="10" fill="#64748B">{int(tick * 100)}%</text>'
        )

    for idx, (label, bval, cval) in enumerate(rows):
        y = top_pad + idx * row_h
        bw = 0.0 if bval is None else max(0.0, min(1.0, float(bval))) * bar_w
        cw = 0.0 if cval is None else max(0.0, min(1.0, float(cval))) * bar_w
        parts.append(
            f'<text x="{label_x}" y="{y + 22}" font-family="var(--font-sans)" font-size="12.5" '
            f'font-weight="600" fill="#0F172A">{_escape(label)}</text>'
        )
        # Baseline bar
        parts.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bar_w}" height="14" rx="2" fill="#F1F5F9" />')
        parts.append(f'<rect x="{bar_x}" y="{y + 4}" width="{bw:.1f}" height="14" rx="2" fill="#64748B" />')
        parts.append(
            f'<text x="{bar_x + bar_w + 10}" y="{y + 15}" font-family="var(--font-mono)" font-size="11" '
            f'fill="#475569">{_escape(_fmt_pct(bval))}</text>'
        )
        # Candidate bar
        parts.append(f'<rect x="{bar_x}" y="{y + 22}" width="{bar_w}" height="14" rx="2" fill="#F1F5F9" />')
        parts.append(f'<rect x="{bar_x}" y="{y + 22}" width="{cw:.1f}" height="14" rx="2" fill="#2563EB" />')
        parts.append(
            f'<text x="{bar_x + bar_w + 10}" y="{y + 33}" font-family="var(--font-mono)" font-size="11" '
            f'font-weight="600" fill="#0F172A">{_escape(_fmt_pct(cval))}</text>'
        )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_token_distribution_svg(rows: list[dict[str, Any]], max_new_tokens: int) -> str:
    width = 760
    height = 190
    pad_l, pad_r, pad_t, pad_b = 56, 20, 22, 34
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    max_tok = max(
        [1, max_new_tokens]
        + [int(r["baseline_tokens"]) for r in rows]
        + [int(r["candidate_tokens"]) for r in rows]
    )
    cap_y = pad_t + plot_h * (1.0 - min(1.0, max_new_tokens / max_tok))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Paired generated token lengths" '
        f'style="width:100%;max-width:{width}px;height:auto;display:block;">',
        f'<rect x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="#FFFFFF" stroke="#E2E8F0" />',
    ]
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + plot_h * (1.0 - frac)
        val = int(round(max_tok * frac))
        parts.append(f'<line x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}" stroke="#E2E8F0" />')
        parts.append(
            f'<text x="{pad_l - 8}" y="{gy + 4:.1f}" text-anchor="end" '
            f'font-family="var(--font-mono)" font-size="10" fill="#64748B">{val:,}</text>'
        )
    # Cap line
    parts.append(
        f'<line x1="{pad_l}" y1="{cap_y:.1f}" x2="{pad_l + plot_w}" y2="{cap_y:.1f}" '
        f'stroke="#D97706" stroke-dasharray="4 3" stroke-width="1.2" />'
    )
    parts.append(
        f'<text x="{pad_l + plot_w - 4}" y="{max(pad_t + 11, cap_y - 4):.1f}" text-anchor="end" '
        f'font-family="var(--font-mono)" font-size="10" fill="#D97706">cap: {max_new_tokens:,} tok</text>'
    )

    sample_subset = rows[:128]
    n = max(1, len(sample_subset))
    step = plot_w / n
    for i, r in enumerate(sample_subset):
        cx = pad_l + (i + 0.5) * step
        by = pad_t + plot_h * (1.0 - min(1.0, r["baseline_tokens"] / max_tok))
        cy = pad_t + plot_h * (1.0 - min(1.0, r["candidate_tokens"] / max_tok))
        parts.append(
            f'<line x1="{cx:.1f}" y1="{by:.1f}" x2="{cx:.1f}" y2="{cy:.1f}" '
            f'stroke="#CBD5E1" stroke-width="1" />'
        )
        parts.append(f'<circle cx="{cx:.1f}" cy="{by:.1f}" r="3" fill="#64748B" />')
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="#2563EB" />')

    caption = f"Paired sample index (showing {len(sample_subset)} of {len(rows)} samples; grey = baseline, blue = candidate)"
    parts.append(
        f'<text x="{pad_l}" y="{height - 8}" font-family="var(--font-mono)" font-size="10" fill="#64748B">'
        f'{_escape(caption)}</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_causal_controls_html(causal_report: dict[str, Any] | None) -> str:
    if not isinstance(causal_report, dict):
        return ""
    verdict = str(causal_report.get("overall_verdict", "unknown"))
    alpha_groups = causal_report.get("by_alpha") or []
    rows_html: list[str] = []
    for grp in alpha_groups:
        if not isinstance(grp, dict):
            continue
        alpha = grp.get("alpha")
        arms = grp.get("arms") or {}
        for arm_key, arm_title in (
            ("targeted", "Targeted"),
            ("random_direction_control", "Random Direction Control"),
            ("random_column_control", "Random Column Control"),
        ):
            arm = arms.get(arm_key)
            if not isinstance(arm, dict):
                continue
            norm_err = arm.get("norm_relative_error")
            norm_str = f"{float(norm_err) * 100.0:.2f}%" if isinstance(norm_err, (int, float)) else "n/a"
            ppl_ratio = arm.get("clean_perplexity_ratio")
            ppl_str = f"{float(ppl_ratio):.3f}x" if isinstance(ppl_ratio, (int, float)) else "n/a"
            rows_html.append(
                "<tr>"
                f"<td class=\"mono\">{_escape(alpha)}</td>"
                f"<td>{_escape(arm_title)}</td>"
                f"<td class=\"mono\">{_escape(arm.get('candidate_id', ''))}</td>"
                f"<td class=\"mono\">{_escape(_fmt_delta_pct(arm.get('net_accuracy_gain')))}</td>"
                f"<td class=\"mono\">{_escape(arm.get('rescued', 0))} / {_escape(arm.get('regressed', 0))}</td>"
                f"<td class=\"mono\">{_escape(norm_str)}</td>"
                f"<td class=\"mono\">{_escape(ppl_str)}</td>"
                "</tr>"
            )
    if not rows_html:
        return ""
    return (
        '<section id="controls" class="section">'
        '<div class="section-head">'
        '<h2>Causal Control Specificity</h2>'
        f'<p class="meta-line">Overall verdict: <strong class="mono">{_escape(verdict)}</strong> · '
        'Post-cast stored Frobenius norm matched across arms</p>'
        "</div>"
        '<div class="table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        "<th>Alpha</th><th>Arm</th><th>Candidate ID</th><th>Net Accuracy Delta</th>"
        "<th>Rescued / Regressed</th><th>Norm Rel Error</th><th>Clean PPL Ratio</th>"
        "</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div></section>"
    )


def _render_markdown_report(
    *,
    title: str,
    meta: dict[str, Any],
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    causal_report: dict[str, Any] | None,
) -> str:
    lines: list[str] = [
        f"# {title}",
        "",
        f"- **Run SHA-256**: `{meta['run_sha256']}`",
        f"- **Task / Track**: `{meta['task']}` / `{meta['track']}`",
        f"- **Backend / Dtype**: `{meta['backend']}` (`{meta['backend_version']}`) / `{meta['dtype']}`",
        f"- **Arms**: `{meta['baseline_candidate_id']}` (baseline) vs. `{meta['candidate_id']}` (candidate)",
        "- **Validated Repair Export**: `disabled` (`repair_acceptance_validated: false`)",
        "",
        "## Aggregate Paired Comparison",
        "",
        "| Metric | Baseline | Candidate | Delta |",
        "| --- | ---: | ---: | ---: |",
        f"| Mean Accuracy | {_fmt_pct(metrics['baseline_accuracy'])} | {_fmt_pct(metrics['candidate_accuracy'])} | {_fmt_delta_pct(metrics['net_accuracy_gain'])} |",
        f"| Usable Answer Rate | {_fmt_pct(metrics['baseline_usable_rate'])} | {_fmt_pct(metrics['candidate_usable_rate'])} | {_fmt_delta_pct(metrics['candidate_usable_rate'] - metrics['baseline_usable_rate'])} |",
        f"| Max-Token Cap Rate | {_fmt_pct(metrics['baseline_cap_rate'])} | {_fmt_pct(metrics['candidate_cap_rate'])} | {_fmt_delta_pct(metrics['candidate_cap_rate'] - metrics['baseline_cap_rate'])} |",
        f"| Literal Loop Rate | {_fmt_pct(metrics['baseline_loop_rate'])} | {_fmt_pct(metrics['candidate_loop_rate'])} | {_fmt_delta_pct(metrics['candidate_loop_rate'] - metrics['baseline_loop_rate'])} |",
        f"| Median Generated Tokens | {metrics['baseline_median_tokens']:.0f} | {metrics['candidate_median_tokens']:.0f} | {metrics['candidate_median_tokens'] - metrics['baseline_median_tokens']:+.0f} |",
        f"| P95 Generated Tokens | {metrics['baseline_p95_tokens']:.0f} | {metrics['candidate_p95_tokens']:.0f} | {metrics['candidate_p95_tokens'] - metrics['baseline_p95_tokens']:+.0f} |",
        "",
        f"- **Paired Samples**: {metrics['paired_samples']} across {metrics['problem_count']} problems",
        f"- **Rescued / Regressed / Both Correct / Both Wrong**: "
        f"{metrics['rescued']} / {metrics['regressed']} / {metrics['both_correct']} / {metrics['both_wrong']}",
        f"- **Loops Resolved / New Loops**: {metrics['loops_resolved']} / {metrics['new_loops']}",
    ]
    if metrics.get("clean_perplexity_ratio") is not None:
        lines.append(
            f"- **Clean Preservation Perplexity**: baseline `{metrics['baseline_clean_perplexity']:.4f}` -> "
            f"candidate `{metrics['candidate_clean_perplexity']:.4f}` "
            f"(ratio `{metrics['clean_perplexity_ratio']:.4f}x`)"
        )

    if isinstance(causal_report, dict) and causal_report.get("by_alpha"):
        lines.extend([
            "",
            "## Causal Control Specificity",
            "",
            f"- **Overall Verdict**: `{causal_report.get('overall_verdict')}`",
            "",
            "| Alpha | Arm | Candidate ID | Net Accuracy Delta | Rescued / Regressed | Norm Rel Error |",
            "| ---: | --- | --- | ---: | ---: | ---: |",
        ])
        for grp in causal_report["by_alpha"]:
            arms = grp.get("arms") or {}
            for key, label in (
                ("targeted", "Targeted"),
                ("random_direction_control", "Random Direction"),
                ("random_column_control", "Random Column"),
            ):
                arm = arms.get(key)
                if not isinstance(arm, dict):
                    continue
                nerr = arm.get("norm_relative_error")
                nstr = f"{float(nerr) * 100.0:.2f}%" if isinstance(nerr, (int, float)) else "n/a"
                lines.append(
                    f"| {grp.get('alpha')} | {label} | `{arm.get('candidate_id')}` | "
                    f"{_fmt_delta_pct(arm.get('net_accuracy_gain'))} | "
                    f"{arm.get('rescued', 0)} / {arm.get('regressed', 0)} | {nstr} |"
                )

    rescued_rows = [r for r in rows if r["outcome"] == "rescued"][:10]
    regressed_rows = [r for r in rows if r["outcome"] == "regressed"][:10]
    if rescued_rows or regressed_rows:
        lines.extend(["", "## Notable Paired Transitions", ""])
        for label, group in (("Rescued Samples (up to 10)", rescued_rows), ("Regressed Samples (up to 10)", regressed_rows)):
            if not group:
                continue
            lines.append(f"### {label}")
            lines.append("")
            lines.append("| Item ID | Sample | Baseline Tokens | Candidate Tokens | Baseline Finish | Candidate Finish |")
            lines.append("| --- | ---: | ---: | ---: | --- | --- |")
            for r in group:
                lines.append(
                    f"| `{r['item_id']}` | {r['sample_index']} | {r['baseline_tokens']} | "
                    f"{r['candidate_tokens']} | {r['baseline_finish']} | {r['candidate_finish']} |"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _render_html_dashboard(
    *,
    title: str,
    meta: dict[str, Any],
    metrics: dict[str, Any],
    rows: list[dict[str, Any]],
    causal_report: dict[str, Any] | None,
    pilot_summary: dict[str, Any] | None,
) -> str:
    metric_svg = _render_metric_bars_svg(metrics, meta["baseline_candidate_id"], meta["candidate_candidate_id"])
    token_svg = _render_token_distribution_svg(rows, int(meta["max_new_tokens"]))
    controls_html = _render_causal_controls_html(causal_report)

    pilot_html = ""
    if isinstance(pilot_summary, dict):
        hw = pilot_summary.get("hardware_telemetry") or {}
        if isinstance(hw, dict) and hw:
            pilot_html = (
                '<p class="meta-line">Hardware telemetry: '
                f'wall time <span class="mono">{_escape(hw.get("total_wall_seconds", "n/a"))} s</span> · '
                f'peak VRAM <span class="mono">{_escape(hw.get("peak_vram_mib", "n/a"))} MiB</span> · '
                f'feasibility <span class="mono">{_escape(pilot_summary.get("feasibility_verdict", "n/a"))}</span>'
                "</p>"
            )

    ppl_card_html = ""
    if metrics.get("clean_perplexity_ratio") is not None:
        ppl_card_html = (
            '<div class="kpi">'
            '<div class="kpi-label">Clean Perplexity Ratio</div>'
            f'<div class="kpi-value mono">{metrics["clean_perplexity_ratio"]:.3f}x</div>'
            f'<div class="kpi-sub mono">{metrics["baseline_clean_perplexity"]:.3f} -> {metrics["candidate_clean_perplexity"]:.3f}</div>'
            "</div>"
        )

    outcome_labels = {
        "rescued": ("Rescued", "tone-ok"),
        "regressed": ("Regressed", "tone-err"),
        "both_correct": ("Both Correct", "tone-muted"),
        "both_wrong": ("Both Wrong", "tone-muted"),
        "ungraded": ("Ungraded", "tone-warn"),
    }

    row_blocks: list[str] = []
    for idx, r in enumerate(rows):
        out_text, out_cls = outcome_labels.get(r["outcome"], ("Other", "tone-muted"))
        loop_note = "Loop resolved" if r["loop_resolved"] else ("New loop" if r["new_loop"] else "No loop change")
        token_delta = int(r["token_delta"])
        search_blob = (
            f"{r['item_id']} {r['reference_answer']} {r['baseline_extracted']} "
            f"{r['candidate_extracted']} {r['outcome']} {r['prompt_excerpt']}"
        ).lower()

        row_blocks.append(
            f'<details class="pair-row" '
            f'data-idx="{idx}" '
            f'data-item-id="{_escape(r["item_id"])}" '
            f'data-outcome="{_escape(r["outcome"])}" '
            f'data-outcome-rank="{_OUTCOME_ORDER.get(r["outcome"], 9)}" '
            f'data-loop-resolved="{"1" if r["loop_resolved"] else "0"}" '
            f'data-cap-hit="{"1" if r["cap_hit_any"] else "0"}" '
            f'data-token-delta="{token_delta}" '
            f'data-base-tokens="{r["baseline_tokens"]}" '
            f'data-search="{_escape(search_blob)}">'
            "<summary>"
            f'<span class="pair-id mono">{_escape(r["item_id"])} #{r["sample_index"]}</span>'
            f'<span class="pair-outcome {out_cls}">{_escape(out_text)}</span>'
            f'<span class="pair-meta mono">{r["baseline_tokens"]:,} -> {r["candidate_tokens"]:,} tok '
            f'({token_delta:+,})</span>'
            f'<span class="pair-meta">{_escape(r["baseline_finish"])} -> {_escape(r["candidate_finish"])} · '
            f'{_escape(loop_note)}</span>'
            "</summary>"
            '<div class="pair-body">'
            '<div class="prompt-block">'
            '<div class="block-label">Prompt &amp; Reference Answer</div>'
            f'<pre class="trace">{_escape(r["prompt_text"])}</pre>'
            f'<div class="meta-line">Reference: <strong class="mono">{_escape(r["reference_answer"] or "n/a")}</strong></div>'
            "</div>"
            '<div class="diff-grid">'
            '<div class="arm-col">'
            f'<div class="block-label">Baseline ({_escape(meta["baseline_candidate_id"])})</div>'
            f'<div class="meta-line mono">Extracted: {_escape(r["baseline_extracted"] or "n/a")} · '
            f'Correct: {_escape(r["baseline_correct_label"])} · Usable: {_escape(r["baseline_usability"])} · '
            f'Finish: {_escape(r["baseline_finish"])} · Thinking: {_escape(r["baseline_thinking"])}</div>'
            f'<div class="meta-line mono">Repetition spans: {_escape(r["baseline_spans"])}</div>'
            f'<pre class="trace">{_escape(r["baseline_text"])}</pre>'
            "</div>"
            '<div class="arm-col">'
            f'<div class="block-label">Candidate ({_escape(meta["candidate_candidate_id"])})</div>'
            f'<div class="meta-line mono">Extracted: {_escape(r["candidate_extracted"] or "n/a")} · '
            f'Correct: {_escape(r["candidate_correct_label"])} · Usable: {_escape(r["candidate_usability"])} · '
            f'Finish: {_escape(r["candidate_finish"])} · Thinking: {_escape(r["candidate_thinking"])}</div>'
            f'<div class="meta-line mono">Repetition spans: {_escape(r["candidate_spans"])}</div>'
            f'<pre class="trace">{_escape(r["candidate_text"])}</pre>'
            "</div>"
            "</div></div></details>"
        )

    export_payload = {
        "schema_version": 1,
        "record_type": "paired_comparison_summary",
        "repair_acceptance_validated": False,
        "meta": meta,
        "metrics": metrics,
        "causal_controls": causal_report,
        "samples": [
            {
                "item_id": r["item_id"],
                "sample_index": r["sample_index"],
                "outcome": r["outcome"],
                "baseline_tokens": r["baseline_tokens"],
                "candidate_tokens": r["candidate_tokens"],
                "token_delta": r["token_delta"],
                "baseline_finish": r["baseline_finish"],
                "candidate_finish": r["candidate_finish"],
                "loop_resolved": r["loop_resolved"],
                "new_loop": r["new_loop"],
                "baseline_extracted": r["baseline_extracted"],
                "candidate_extracted": r["candidate_extracted"],
            }
            for r in rows
        ],
    }

    nav_controls = '<a href="#controls">Controls</a>' if controls_html else ""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_escape(title)}</title>
<style>
:root {{
  --bg-page: #F8FAFC;
  --bg-surface: #FFFFFF;
  --bg-panel: #F1F5F9;
  --border: #E2E8F0;
  --border-strong: #CBD5E1;
  --ink: #0F172A;
  --ink-muted: #475569;
  --ink-subtle: #64748B;
  --accent: #2563EB;
  --accent-hover: #1D4ED8;
  --ok: #059669;
  --err: #DC2626;
  --warn: #D97706;
  --font-sans: "IBM Plex Sans", "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
  --font-mono: "IBM Plex Mono", "JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}}
* {{ box-sizing: border-box; }}
html {{ scroll-behavior: smooth; }}
@media (prefers-reduced-motion: reduce) {{
  html {{ scroll-behavior: auto; }}
  *, *::before, *::after {{ transition: none !important; }}
}}
body {{
  margin: 0;
  background: var(--bg-page);
  color: var(--ink);
  font-family: var(--font-sans);
  font-size: 15px;
  line-height: 1.55;
}}
.mono {{ font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
.topbar {{
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border);
}}
.topbar-inner {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 12px 24px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 32px;
}}
.brand {{
  font-size: 15px;
  font-weight: 600;
  color: var(--ink);
  text-decoration: none;
  white-space: nowrap;
  flex-shrink: 0;
}}
.nav-links {{
  display: flex;
  align-items: center;
  gap: 24px;
}}
.nav-links a {{
  color: var(--ink-muted);
  text-decoration: none;
  font-size: 13.5px;
  font-weight: 500;
  white-space: nowrap;
  flex-shrink: 0;
  transition: color 120ms ease;
}}
.nav-links a:hover {{ color: var(--ink); text-decoration: underline; text-underline-offset: 4px; }}
.btn-primary {{
  background: var(--accent);
  color: #FFFFFF;
  border: 1px solid var(--accent);
  border-radius: 6px;
  padding: 7px 14px;
  font-family: var(--font-sans);
  font-size: 13px;
  font-weight: 600;
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
  transition: background-color 120ms ease;
}}
.btn-primary:hover {{ background: var(--accent-hover); }}
.btn-secondary {{
  background: var(--bg-surface);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  padding: 6px 12px;
  font-family: var(--font-sans);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
}}
.btn-secondary:hover {{ background: var(--bg-panel); }}
button:focus-visible, a:focus-visible, input:focus-visible, select:focus-visible, summary:focus-visible {{
  outline: 2px solid var(--accent);
  outline-offset: 2px;
}}
.container {{
  max-width: 1240px;
  margin: 0 auto;
  padding: 28px 24px 64px;
}}
.hero {{
  padding-bottom: 24px;
  border-bottom: 1px solid var(--border);
}}
.hero h1 {{
  margin: 0 0 8px;
  font-size: clamp(1.5rem, 2.5vw, 2.05rem);
  line-height: 1.2;
  font-weight: 600;
  text-wrap: balance;
}}
.meta-line {{
  margin: 6px 0 0;
  font-size: 12.5px;
  color: var(--ink-muted);
}}
.kpi-strip {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 16px;
  margin-top: 24px;
}}
.kpi {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 16px 18px;
}}
.kpi-label {{
  font-size: 12px;
  color: var(--ink-subtle);
  margin-bottom: 6px;
}}
.kpi-value {{
  font-size: 26px;
  line-height: 1.15;
  font-weight: 600;
  color: var(--ink);
}}
.kpi-sub {{
  font-size: 12px;
  color: var(--ink-muted);
  margin-top: 6px;
}}
.section {{
  margin-top: 36px;
}}
.section-head {{
  margin-bottom: 16px;
}}
.section-head h2 {{
  margin: 0 0 4px;
  font-size: 18px;
  font-weight: 600;
}}
.chart-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 20px;
}}
.panel {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 18px 20px;
}}
.panel-title {{
  font-size: 13.5px;
  font-weight: 600;
  margin: 0 0 12px;
  color: var(--ink);
}}
.table-wrap {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  overflow-x: auto;
}}
.data-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}}
.data-table th, .data-table td {{
  padding: 10px 14px;
  text-align: left;
  border-bottom: 1px solid var(--border);
}}
.data-table th {{
  background: var(--bg-panel);
  color: var(--ink-muted);
  font-weight: 600;
  font-size: 12px;
}}
.data-table tr:last-child td {{ border-bottom: none; }}
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  margin-bottom: 14px;
}}
.segmented {{
  display: inline-flex;
  flex-wrap: wrap;
  gap: 4px;
  padding: 4px;
  background: var(--bg-panel);
  border: 1px solid var(--border);
  border-radius: 6px;
}}
.segmented button {{
  background: transparent;
  color: var(--ink-muted);
  border: none;
  border-radius: 4px;
  padding: 6px 10px;
  font-family: var(--font-sans);
  font-size: 12.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: background-color 120ms ease, color 120ms ease;
}}
.segmented button[aria-pressed="true"] {{
  background: var(--bg-surface);
  color: var(--accent);
  font-weight: 600;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08);
}}
.toolbar-right {{
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
}}
.input-field, .select-field {{
  background: var(--bg-surface);
  color: var(--ink);
  border: 1px solid var(--border-strong);
  border-radius: 6px;
  padding: 6px 10px;
  font-family: var(--font-sans);
  font-size: 13px;
}}
.input-field {{ min-width: 210px; }}
.pair-list {{
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.pair-row {{
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 6px;
}}
.pair-row summary {{
  list-style: none;
  cursor: pointer;
  padding: 12px 16px;
  display: grid;
  grid-template-columns: minmax(150px, 1.1fr) 115px minmax(180px, 1.2fr) minmax(180px, 1.4fr);
  gap: 12px;
  align-items: center;
  font-size: 13px;
}}
.pair-row summary::-webkit-details-marker {{ display: none; }}
.pair-row[open] summary {{ border-bottom: 1px solid var(--border); background: var(--bg-panel); }}
.pair-id {{ font-weight: 600; color: var(--ink); }}
.pair-outcome {{ font-weight: 600; }}
.pair-meta {{ color: var(--ink-muted); font-size: 12.5px; }}
.tone-ok {{ color: var(--ok); }}
.tone-err {{ color: var(--err); }}
.tone-warn {{ color: var(--warn); }}
.tone-muted {{ color: var(--ink-muted); }}
.pair-body {{ padding: 16px; }}
.prompt-block {{ margin-bottom: 16px; padding-bottom: 14px; border-bottom: 1px solid var(--border); }}
.diff-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 16px;
}}
.arm-col {{ min-width: 0; }}
.block-label {{
  font-size: 12.5px;
  font-weight: 600;
  color: var(--ink);
  margin-bottom: 4px;
}}
pre.trace {{
  margin: 8px 0 0;
  padding: 12px;
  background: var(--bg-page);
  border: 1px solid var(--border);
  border-radius: 4px;
  font-family: var(--font-mono);
  font-size: 12px;
  line-height: 1.5;
  white-space: pre-wrap;
  word-break: break-word;
  max-height: 360px;
  overflow-y: auto;
}}
.empty-state {{
  display: none;
  background: var(--bg-surface);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 28px;
  text-align: center;
  color: var(--ink-muted);
}}
.footer {{
  margin-top: 48px;
  padding-top: 16px;
  border-top: 1px solid var(--border);
  font-size: 12px;
  color: var(--ink-subtle);
}}
@media (max-width: 780px) {{
  .topbar-inner {{ gap: 12px; padding: 10px 16px; }}
  .nav-links {{ display: none; }}
  .pair-row summary {{ grid-template-columns: 1fr 1fr; }}
}}
</style>
</head>
<body>
<header class="topbar">
  <div class="topbar-inner">
    <a class="brand" href="#summary">llm-loop-fix Paired Report</a>
    <nav class="nav-links" aria-label="Report sections">
      <a href="#summary">Summary</a>
      <a href="#distributions">Distributions</a>
      {nav_controls}
      <a href="#inspector">Inspector</a>
    </nav>
    <button type="button" id="download-json-btn" class="btn-primary">Download JSON</button>
  </div>
</header>

<main class="container">
  <section id="summary" class="hero">
    <h1>{_escape(title)}</h1>
    <p class="meta-line">
      Task: <span class="mono">{_escape(meta["task"])}</span> ·
      Track: <span class="mono">{_escape(meta["track"])}</span> ·
      Backend: <span class="mono">{_escape(meta["backend"])} ({_escape(meta["backend_version"])})</span> ·
      Dtype: <span class="mono">{_escape(meta["dtype"])}</span> ·
      Run SHA: <span class="mono">{_escape(meta["run_sha256"][:16])}</span> ·
      Validated Export: <span class="mono">disabled</span>
    </p>
    {pilot_html}
    <div class="kpi-strip">
      <div class="kpi">
        <div class="kpi-label">Candidate Mean Accuracy</div>
        <div class="kpi-value mono">{_escape(_fmt_pct(metrics["candidate_accuracy"]))}</div>
        <div class="kpi-sub mono">Baseline {_escape(_fmt_pct(metrics["baseline_accuracy"]))} ({_escape(_fmt_delta_pct(metrics["net_accuracy_gain"]))})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Rescued vs. Regressed</div>
        <div class="kpi-value mono"><span class="tone-ok">+{metrics["rescued"]}</span> / <span class="tone-err">-{metrics["regressed"]}</span></div>
        <div class="kpi-sub mono">{metrics["paired_samples"]} paired samples ({metrics["problem_count"]} problems)</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Max-Token Cap Rate</div>
        <div class="kpi-value mono">{_escape(_fmt_pct(metrics["candidate_cap_rate"]))}</div>
        <div class="kpi-sub mono">Baseline {_escape(_fmt_pct(metrics["baseline_cap_rate"]))} ({_escape(_fmt_delta_pct(metrics["candidate_cap_rate"] - metrics["baseline_cap_rate"]))})</div>
      </div>
      <div class="kpi">
        <div class="kpi-label">Literal Loops Resolved</div>
        <div class="kpi-value mono">{metrics["loops_resolved"]}</div>
        <div class="kpi-sub mono">New loops: {metrics["new_loops"]} · Median tok: {metrics["baseline_median_tokens"]:.0f} -&gt; {metrics["candidate_median_tokens"]:.0f}</div>
      </div>
      {ppl_card_html}
    </div>
  </section>

  <section id="distributions" class="section">
    <div class="section-head">
      <h2>Outcome &amp; Token Distributions</h2>
      <p class="meta-line">Paired comparison between <span class="mono">{_escape(meta["baseline_candidate_id"])}</span> and <span class="mono">{_escape(meta["candidate_candidate_id"])}</span> on identical frozen keys</p>
    </div>
    <div class="chart-grid">
      <div class="panel">
        <h3 class="panel-title">Paired Rates</h3>
        {metric_svg}
      </div>
      <div class="panel">
        <h3 class="panel-title">Generated Token Lengths</h3>
        {token_svg}
      </div>
    </div>
  </section>

  {controls_html}

  <section id="inspector" class="section">
    <div class="section-head">
      <h2>Paired Sample Inspector</h2>
      <p class="meta-line" id="match-count">Showing {len(rows)} of {len(rows)} paired samples</p>
    </div>
    <div class="toolbar">
      <div class="segmented" role="group" aria-label="Filter paired outcomes">
        <button type="button" data-filter="all" aria-pressed="true">All ({len(rows)})</button>
        <button type="button" data-filter="rescued" aria-pressed="false">Rescued ({metrics["rescued"]})</button>
        <button type="button" data-filter="regressed" aria-pressed="false">Regressed ({metrics["regressed"]})</button>
        <button type="button" data-filter="loop_resolved" aria-pressed="false">Loop Resolved ({metrics["loops_resolved"]})</button>
        <button type="button" data-filter="cap_hit" aria-pressed="false">Cap Hit ({metrics["cap_hit_any_count"]})</button>
        <button type="button" data-filter="both_correct" aria-pressed="false">Both Correct ({metrics["both_correct"]})</button>
        <button type="button" data-filter="both_wrong" aria-pressed="false">Both Wrong ({metrics["both_wrong"]})</button>
      </div>
      <div class="toolbar-right">
        <input type="search" id="search-input" class="input-field" placeholder="Filter by item ID or answer..." aria-label="Search paired samples">
        <select id="sort-select" class="select-field" aria-label="Sort paired samples">
          <option value="outcome">Sort: Outcome Priority</option>
          <option value="item">Sort: Item ID</option>
          <option value="token_drop">Sort: Largest Token Reduction</option>
          <option value="base_len">Sort: Longest Baseline</option>
        </select>
        <button type="button" id="expand-all-btn" class="btn-secondary">Expand All</button>
        <button type="button" id="collapse-all-btn" class="btn-secondary">Collapse All</button>
        <button type="button" id="reset-filters-btn" class="btn-secondary">Reset</button>
      </div>
    </div>
    <div id="pair-list" class="pair-list">
      {"".join(row_blocks)}
    </div>
    <div id="empty-state" class="empty-state">
      <p>No paired samples match the active filter and search criteria.</p>
      <button type="button" id="empty-reset-btn" class="btn-secondary">Reset Filters</button>
    </div>
  </section>

  <footer class="footer">
    Generated offline by llm-loop-fix · Validated repair acceptance remains disabled pending full confirmation gates ·
    Run manifest SHA-256: <span class="mono">{_escape(meta["run_sha256"])}</span>
  </footer>
</main>

<script id="report-data" type="application/json">{_safe_json_for_html_script(export_payload)}</script>
<script>
(function () {{
  var listEl = document.getElementById("pair-list");
  var rows = Array.prototype.slice.call(listEl.querySelectorAll(".pair-row"));
  var filterBtns = Array.prototype.slice.call(document.querySelectorAll("[data-filter]"));
  var searchEl = document.getElementById("search-input");
  var sortEl = document.getElementById("sort-select");
  var countEl = document.getElementById("match-count");
  var emptyEl = document.getElementById("empty-state");
  var activeFilter = "all";

  function matchesFilter(row) {{
    if (activeFilter === "all") return true;
    if (activeFilter === "loop_resolved") return row.getAttribute("data-loop-resolved") === "1";
    if (activeFilter === "cap_hit") return row.getAttribute("data-cap-hit") === "1";
    return row.getAttribute("data-outcome") === activeFilter;
  }}

  function applyState() {{
    var q = (searchEl.value || "").trim().toLowerCase();
    var mode = sortEl.value;
    var sorted = rows.slice().sort(function (a, b) {{
      if (mode === "item") {{
        return a.getAttribute("data-item-id").localeCompare(b.getAttribute("data-item-id"));
      }}
      if (mode === "token_drop") {{
        return Number(a.getAttribute("data-token-delta")) - Number(b.getAttribute("data-token-delta"));
      }}
      if (mode === "base_len") {{
        return Number(b.getAttribute("data-base-tokens")) - Number(a.getAttribute("data-base-tokens"));
      }}
      var ra = Number(a.getAttribute("data-outcome-rank"));
      var rb = Number(b.getAttribute("data-outcome-rank"));
      if (ra !== rb) return ra - rb;
      return Number(a.getAttribute("data-idx")) - Number(b.getAttribute("data-idx"));
    }});

    var visible = 0;
    sorted.forEach(function (row) {{
      var hay = row.getAttribute("data-search") || "";
      var show = matchesFilter(row) && (!q || hay.indexOf(q) !== -1);
      row.style.display = show ? "" : "none";
      if (show) visible += 1;
      listEl.appendChild(row);
    }});
    countEl.textContent = "Showing " + visible + " of " + rows.length + " paired samples";
    emptyEl.style.display = visible === 0 ? "block" : "none";
  }}

  filterBtns.forEach(function (btn) {{
    btn.addEventListener("click", function () {{
      activeFilter = btn.getAttribute("data-filter") || "all";
      filterBtns.forEach(function (b) {{
        b.setAttribute("aria-pressed", b === btn ? "true" : "false");
      }});
      applyState();
    }});
  }});

  searchEl.addEventListener("input", applyState);
  sortEl.addEventListener("change", applyState);

  document.getElementById("expand-all-btn").addEventListener("click", function () {{
    rows.forEach(function (r) {{ if (r.style.display !== "none") r.open = true; }});
  }});
  document.getElementById("collapse-all-btn").addEventListener("click", function () {{
    rows.forEach(function (r) {{ r.open = false; }});
  }});
  function resetFilters() {{
    activeFilter = "all";
    searchEl.value = "";
    sortEl.value = "outcome";
    filterBtns.forEach(function (b) {{
      b.setAttribute("aria-pressed", b.getAttribute("data-filter") === "all" ? "true" : "false");
    }});
    applyState();
  }}
  document.getElementById("reset-filters-btn").addEventListener("click", resetFilters);
  document.getElementById("empty-reset-btn").addEventListener("click", resetFilters);

  document.getElementById("download-json-btn").addEventListener("click", function () {{
    var raw = document.getElementById("report-data").textContent || "{{}}";
    var blob = new Blob([raw], {{ type: "application/json;charset=utf-8" }});
    var url = URL.createObjectURL(blob);
    var a = document.createElement("a");
    a.href = url;
    a.download = "paired_comparison_summary.json";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }});

  applyState();
}})();
</script>
</body>
</html>
"""


def build_paired_comparison_report(
    *,
    run_manifest_path: str | Path,
    expected_run_sha256: str,
    baseline_generations_path: str | Path,
    baseline_candidate_id: str,
    candidate_generations_path: str | Path,
    candidate_id: str,
    output_html_path: str | Path,
    output_md_path: str | Path | None = None,
    output_json_path: str | Path | None = None,
    expected_prompt_contexts_path: str | Path | None = None,
    expected_prompt_contexts_sha256: str | None = None,
    causal_report_path: str | Path | None = None,
    pilot_summary_path: str | Path | None = None,
    baseline_perplexity_path: str | Path | None = None,
    candidate_perplexity_path: str | Path | None = None,
    title: str | None = None,
    envelope: Literal["strict", "profile"] = "profile",
    max_trace_chars: int = 8000,
) -> PairedReportReceipt:
    """Render a self-contained offline HTML (+ optional Markdown/JSON) paired comparison dashboard."""
    if envelope not in ("strict", "profile"):
        raise ValueError("envelope must be 'strict' or 'profile'")
    if type(max_trace_chars) is not int or not 256 <= max_trace_chars <= 65536:
        raise ValueError("max_trace_chars must be an integer between 256 and 65536")
    if (expected_prompt_contexts_path is None) != (expected_prompt_contexts_sha256 is None):
        raise ValueError("expected_prompt_contexts_path and expected_prompt_contexts_sha256 must be provided together")

    run_text = _read_regular_text(Path(run_manifest_path), _MAX_RUN_MANIFEST_BYTES)
    run_identity = EvaluationRunIdentity.from_json(
        run_text,
        expected_sha256=expected_run_sha256,
        max_bytes=_MAX_RUN_MANIFEST_BYTES,
    )
    limits = BatchLimits.for_run(run_identity) if envelope == "profile" else BatchLimits.strict_default()

    prompt_contexts: dict[str, tuple[tuple[int, ...], bool]] | None = None
    if expected_prompt_contexts_path is not None and expected_prompt_contexts_sha256 is not None:
        raw_ctx = _read_regular_text(Path(expected_prompt_contexts_path), limits.max_prompt_context_bytes)
        if hashlib.sha256(raw_ctx.encode("utf-8")).hexdigest() != expected_prompt_contexts_sha256:
            raise ValueError("expected_prompt_contexts_sha256 mismatch")
        parsed_ctx = json.loads(raw_ctx, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
        prompt_contexts = {k: (tuple(v[0]), bool(v[1])) for k, v in parsed_ctx.items()}

    raw_base = load_generation_records_jsonl(baseline_generations_path, limits=limits)
    raw_cand = load_generation_records_jsonl(candidate_generations_path, limits=limits)
    base_records = run_identity.validate_generations(
        raw_base,
        candidate_id=baseline_candidate_id,
        expected_prompt_contexts=prompt_contexts,
        limits=limits,
    )
    cand_records = run_identity.validate_generations(
        raw_cand,
        candidate_id=candidate_id,
        expected_prompt_contexts=prompt_contexts,
        limits=limits,
    )
    pairs = pair_generation_records(base_records, cand_records, expected_keys=run_identity.expected_keys)
    items_by_id = {item.item_id: item for item in run_identity.dataset.items}

    causal_report = (
        _read_json_object(causal_report_path)
        if causal_report_path is not None and Path(causal_report_path).is_file()
        else None
    )
    pilot_summary = (
        _read_json_object(pilot_summary_path)
        if pilot_summary_path is not None and Path(pilot_summary_path).is_file()
        else None
    )
    base_ppl: float | None = None
    cand_ppl: float | None = None
    if baseline_perplexity_path is not None and Path(baseline_perplexity_path).is_file():
        base_ppl = float(_read_json_object(baseline_perplexity_path)["clean_perplexity"])
    if candidate_perplexity_path is not None and Path(candidate_perplexity_path).is_file():
        cand_ppl = float(_read_json_object(candidate_perplexity_path)["clean_perplexity"])
    ppl_ratio = (cand_ppl / base_ppl) if (base_ppl is not None and cand_ppl is not None and base_ppl > 0.0) else None

    rescued = 0
    regressed = 0
    both_correct = 0
    both_wrong = 0
    not_comparable = 0
    base_correct = 0
    cand_correct = 0
    base_usable = 0
    cand_usable = 0
    base_caps = 0
    cand_caps = 0
    cap_hit_any_count = 0
    base_loops = 0
    cand_loops = 0
    loops_resolved = 0
    new_loops = 0
    base_tok_list: list[int] = []
    cand_tok_list: list[int] = []
    rows: list[dict[str, Any]] = []

    for orig, edit in pairs:
        item = items_by_id[orig.key.item_id]
        b_tok = len(orig.generated_token_ids)
        c_tok = len(edit.generated_token_ids)
        base_tok_list.append(b_tok)
        cand_tok_list.append(c_tok)

        b_cap = orig.finish_reason == "length"
        c_cap = edit.finish_reason == "length"
        base_caps += int(b_cap)
        cand_caps += int(c_cap)
        cap_any = b_cap or c_cap
        cap_hit_any_count += int(cap_any)

        b_loop = _has_literal_loop(orig)
        c_loop = _has_literal_loop(edit)
        base_loops += int(b_loop)
        cand_loops += int(c_loop)
        loop_res = b_loop and (not c_loop)
        loop_new = (not b_loop) and c_loop
        loops_resolved += int(loop_res)
        new_loops += int(loop_new)

        oq, eq = orig.quality, edit.quality
        if oq is not None and oq.usability == "usable":
            base_usable += 1
        if eq is not None and eq.usability == "usable":
            cand_usable += 1

        if (
            oq is None
            or eq is None
            or oq.grader_status != "graded"
            or eq.grader_status != "graded"
            or oq.correctness is None
            or eq.correctness is None
        ):
            outcome = "ungraded"
            not_comparable += 1
        else:
            oc = bool(oq.correctness)
            ec = bool(eq.correctness)
            base_correct += int(oc)
            cand_correct += int(ec)
            if (not oc) and ec:
                outcome = "rescued"
                rescued += 1
            elif oc and (not ec):
                outcome = "regressed"
                regressed += 1
            elif oc and ec:
                outcome = "both_correct"
                both_correct += 1
            else:
                outcome = "both_wrong"
                both_wrong += 1

        b_text, _ = _truncate_trace(orig.generated_text, max_trace_chars)
        c_text, _ = _truncate_trace(edit.generated_text, max_trace_chars)
        p_text, _ = _truncate_trace(item.prompt, max_trace_chars // 2)
        rows.append(
            {
                "item_id": orig.key.item_id,
                "sample_index": orig.key.sample_index,
                "outcome": outcome,
                "baseline_tokens": b_tok,
                "candidate_tokens": c_tok,
                "token_delta": c_tok - b_tok,
                "baseline_finish": orig.finish_reason,
                "candidate_finish": edit.finish_reason,
                "cap_hit_any": cap_any,
                "loop_resolved": loop_res,
                "new_loop": loop_new,
                "prompt_text": p_text,
                "prompt_excerpt": item.prompt[:160],
                "reference_answer": item.reference_answer or "",
                "baseline_extracted": (oq.extracted_answer or "") if oq is not None else "",
                "candidate_extracted": (eq.extracted_answer or "") if eq is not None else "",
                "baseline_correct_label": (
                    "yes" if (oq is not None and oq.correctness is True)
                    else "no" if (oq is not None and oq.correctness is False)
                    else "n/a"
                ),
                "candidate_correct_label": (
                    "yes" if (eq is not None and eq.correctness is True)
                    else "no" if (eq is not None and eq.correctness is False)
                    else "n/a"
                ),
                "baseline_usability": oq.usability if oq is not None else "unavailable",
                "candidate_usability": eq.usability if eq is not None else "unavailable",
                "baseline_thinking": _thinking_label(orig),
                "candidate_thinking": _thinking_label(edit),
                "baseline_spans": _format_spans(orig),
                "candidate_spans": _format_spans(edit),
                "baseline_text": b_text,
                "candidate_text": c_text,
            }
        )

    total = len(pairs)
    quality_complete = not_comparable == 0 and total > 0
    base_acc = (base_correct / total) if quality_complete else None
    cand_acc = (cand_correct / total) if quality_complete else None
    net_gain = (cand_acc - base_acc) if (base_acc is not None and cand_acc is not None) else None

    metrics: dict[str, Any] = {
        "paired_samples": total,
        "problem_count": len(items_by_id),
        "quality_complete": quality_complete,
        "baseline_accuracy": base_acc,
        "candidate_accuracy": cand_acc,
        "net_accuracy_gain": net_gain,
        "rescued": rescued,
        "regressed": regressed,
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "not_comparable": not_comparable,
        "baseline_usable_rate": base_usable / total if total else 0.0,
        "candidate_usable_rate": cand_usable / total if total else 0.0,
        "baseline_cap_hits": base_caps,
        "candidate_cap_hits": cand_caps,
        "baseline_cap_rate": base_caps / total if total else 0.0,
        "candidate_cap_rate": cand_caps / total if total else 0.0,
        "cap_hit_any_count": cap_hit_any_count,
        "baseline_loop_count": base_loops,
        "candidate_loop_count": cand_loops,
        "baseline_loop_rate": base_loops / total if total else 0.0,
        "candidate_loop_rate": cand_loops / total if total else 0.0,
        "loops_resolved": loops_resolved,
        "new_loops": new_loops,
        "baseline_median_tokens": float(statistics.median(base_tok_list)) if base_tok_list else 0.0,
        "candidate_median_tokens": float(statistics.median(cand_tok_list)) if cand_tok_list else 0.0,
        "baseline_p95_tokens": _percentile(base_tok_list, 0.95),
        "candidate_p95_tokens": _percentile(cand_tok_list, 0.95),
        "baseline_clean_perplexity": base_ppl,
        "candidate_clean_perplexity": cand_ppl,
        "clean_perplexity_ratio": ppl_ratio,
    }

    profile = run_identity.profile
    report_title = title or f"{profile.task.upper()} Paired Comparison: {baseline_candidate_id} vs. {candidate_id}"
    meta: dict[str, Any] = {
        "run_sha256": run_identity.sha256,
        "task": profile.task,
        "track": profile.track,
        "backend": profile.backend,
        "backend_version": profile.backend_version,
        "dtype": profile.dtype,
        "max_new_tokens": profile.max_new_tokens,
        "baseline_candidate_id": baseline_candidate_id,
        "candidate_id": candidate_id,
        "candidate_candidate_id": candidate_id,
    }

    html_text = _render_html_dashboard(
        title=report_title,
        meta=meta,
        metrics=metrics,
        rows=rows,
        causal_report=causal_report,
        pilot_summary=pilot_summary,
    )
    html_path = Path(output_html_path)
    _write_atomic_text(html_path, html_text)
    html_sha = hashlib.sha256(html_text.encode("utf-8")).hexdigest()

    md_path_str: str | None = None
    if output_md_path is not None:
        md_text = _render_markdown_report(
            title=report_title,
            meta=meta,
            metrics=metrics,
            rows=rows,
            causal_report=causal_report,
        )
        _write_atomic_text(Path(output_md_path), md_text)
        md_path_str = str(output_md_path)

    json_path_str: str | None = None
    receipt = PairedReportReceipt(
        run_sha256=run_identity.sha256,
        task=profile.task,
        track=profile.track,
        baseline_candidate_id=baseline_candidate_id,
        candidate_id=candidate_id,
        paired_samples=total,
        problem_count=len(items_by_id),
        baseline_accuracy=base_acc,
        candidate_accuracy=cand_acc,
        net_accuracy_gain=net_gain,
        rescued=rescued,
        regressed=regressed,
        loops_resolved=loops_resolved,
        new_loops=new_loops,
        output_html_path=str(html_path),
        output_html_sha256=html_sha,
        output_md_path=md_path_str,
        output_json_path=str(output_json_path) if output_json_path is not None else None,
    )
    if output_json_path is not None:
        _write_atomic_text(Path(output_json_path), receipt.to_json() + "\n")
        json_path_str = str(output_json_path)

    return PairedReportReceipt(
        run_sha256=receipt.run_sha256,
        task=receipt.task,
        track=receipt.track,
        baseline_candidate_id=receipt.baseline_candidate_id,
        candidate_id=receipt.candidate_id,
        paired_samples=receipt.paired_samples,
        problem_count=receipt.problem_count,
        baseline_accuracy=receipt.baseline_accuracy,
        candidate_accuracy=receipt.candidate_accuracy,
        net_accuracy_gain=receipt.net_accuracy_gain,
        rescued=receipt.rescued,
        regressed=receipt.regressed,
        loops_resolved=receipt.loops_resolved,
        new_loops=receipt.new_loops,
        output_html_path=receipt.output_html_path,
        output_html_sha256=receipt.output_html_sha256,
        output_md_path=receipt.output_md_path,
        output_json_path=json_path_str,
    )
