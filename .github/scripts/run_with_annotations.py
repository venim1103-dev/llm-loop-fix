"""Run a CI command, stream output live, and emit GitHub Actions error annotations on failure."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys

_MAX_ANNOTATIONS = 8
_MAX_CHUNK_CHARS = 3500


def _escape_workflow_data(text: str) -> str:
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _escape_workflow_property(text: str) -> str:
    return (
        _escape_workflow_data(text)
        .replace(":", "%3A")
        .replace(",", "%2C")
    )


def extract_failure_chunks(
    output: str,
    *,
    max_chunks: int = _MAX_ANNOTATIONS,
    max_chunk_chars: int = _MAX_CHUNK_CHARS,
) -> list[str]:
    """Select the highest-signal failure lines and split them into bounded annotation chunks."""
    text = output.strip()
    if not text:
        return ["Command failed with empty output."]

    # Prefer pytest FAILURES/ERRORS/summary tail over dot progress lines.
    marker = re.search(r"^={5,}\s+(?:ERRORS|FAILURES)\s+={5,}$", text, flags=re.MULTILINE)
    if marker is not None:
        focused = text[marker.start():]
    else:
        lines = text.splitlines()
        focused = "\n".join(lines[-200:])

    # Trim excessively long single lines (e.g. 1 MiB parametrized pytest headers).
    cleaned_lines: list[str] = []
    for line in focused.splitlines():
        if len(line) > 300:
            cleaned_lines.append(line[:280] + "... [truncated]")
        else:
            cleaned_lines.append(line)
    cleaned = "\n".join(cleaned_lines)

    max_total = max_chunks * max_chunk_chars
    if len(cleaned) > max_total:
        head_budget = int(max_total * 0.7)
        tail_budget = max_total - head_budget - 40
        cleaned = (
            cleaned[:head_budget]
            + "\n... [middle truncated] ...\n"
            + cleaned[-tail_budget:]
        )

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in cleaned.splitlines():
        addition = len(line) + (1 if current else 0)
        if current and current_len + addition > max_chunk_chars:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += addition
    if current:
        chunks.append("\n".join(current))
    return chunks[:max_chunks]


def format_error_annotations(title: str, output: str) -> list[str]:
    """Format GitHub Actions ::error:: lines for a failed command."""
    chunks = extract_failure_chunks(output)
    total = len(chunks)
    lines: list[str] = []
    for idx, chunk in enumerate(chunks, 1):
        label = f"{title} ({idx}/{total})" if total > 1 else title
        lines.append(
            f"::error title={_escape_workflow_property(label)}::{_escape_workflow_data(chunk)}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a command and emit GitHub Actions ::error:: annotations on failure."
    )
    parser.add_argument("--title", required=True, help="Annotation title for this step")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to execute (prefix with --)")
    args = parser.parse_args(argv)

    cmd = list(args.cmd)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("A command to run is required after --")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    captured: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        captured.append(line)
    returncode = proc.wait()

    if returncode != 0:
        combined = "".join(captured)
        for annotation in format_error_annotations(args.title, combined):
            sys.stdout.write(annotation + "\n")
        sys.stdout.flush()
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
