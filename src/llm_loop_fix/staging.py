"""Automated, hash-pinned Qwen3.5-0.8B acquisition and exact WP01 sparse BF16 replay staging.

Pure-Python at import time: `huggingface_hub` and `llm_loop_fix.replay` (which
depends on `numpy` and `safetensors`) are imported lazily only when downloading
or replaying weights, so this module stays import-safe in minimal CPU/packaging
environments while enforcing strict SHA-256 parity on real Colab/cloud/WSL2 runs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import ssl
import stat
import tempfile
from typing import Any, Callable
import urllib.request

from .records import SOURCE_MODEL_REPO, SOURCE_MODEL_REVISION

WP01_BASE_REPO = SOURCE_MODEL_REPO
WP01_BASE_REVISION = SOURCE_MODEL_REVISION
WP01_BASE_LICENSE = "Apache-2.0"
WP01_BASE_SAFETENSORS_FILENAME = "model.safetensors-00001-of-00001.safetensors"
WP01_BASE_SAFETENSORS_SHA256 = "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696"
WP01_BASE_SAFETENSORS_SIZE_BYTES = 1746942600

WP01_SOURCE_REPO = "RikiyaT/lm_understand-logs"
WP01_SOURCE_REVISION = "4d09ba6d6a7e891dd8063974dfe81b3d78e3494f"
WP01_EDIT_SUBPATH = "exp8_math/runs/p50c/edit/edit.npz"
WP01_MANIFEST_SUBPATH = "exp8_math/runs/p50c/edit/manifest.json"
WP01_EDIT_SHA256 = "e92a92aafd1f1068b4fd94aa0fbe081ba3ddea2047ee7bcac7161d861be299e7"
WP01_MANIFEST_SHA256 = "83185c1db46e3dafb34af645f8c5ce033c09cc99d4512b9e1b8e3aba9d269225"
WP01_REPLAY_OUTPUT_SHA256 = "bd5c223dc7d0ed48a6857f798a94da6ec46c40b9ff4e7bc31872dba10f943ae5"
WP01_SOURCE_ARTIFACT_LICENSE = "CC-BY-4.0"
WP01_ATTRIBUTION = (
    "Rikiya Takehi, Jayden Teoh, Alex Zhang, Omar Khattab; "
    "Sparks of Weight-Space Programming (2026)"
)

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
_WEIGHT_SUFFIXES: frozenset[str] = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf"})
_MAX_METADATA_COPY_BYTES = 64 * 1048576
_MAX_SOURCE_ARTIFACT_BYTES = 8 * 1048576
_STREAM_CHUNK_BYTES = 4 * 1048576


def _validate_sha256(value: str, label: str) -> str:
    if type(value) is not str or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 64-character lowercase hex SHA-256")
    return value


def _validate_commit(value: str, label: str) -> str:
    if type(value) is not str or not _COMMIT_RE.fullmatch(value):
        raise ValueError(f"{label} must be a 40-character lowercase hex commit SHA")
    return value


def _stream_file_sha256(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"Refusing symlinked file during SHA-256 verification: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Expected regular non-symlink file: {path}")
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    digest = hashlib.sha256()
    with stream:
        while True:
            chunk = stream.read(_STREAM_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _write_atomic_bytes(path: Path, payload: bytes) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _canonical_json_bytes(payload: dict[str, Any]) -> bytes:
    return (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    ).encode("utf-8")


def _default_fetch_base_checkpoint(repo_id: str, revision: str, dest_dir: Path) -> None:
    """Download a pinned Hugging Face model revision into a concrete local directory."""
    import inspect

    if os.environ.get("HF_HUB_OFFLINE") == "1" or os.environ.get("TRANSFORMERS_OFFLINE") == "1":
        raise RuntimeError(
            f"Offline mode is active (HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE=1) and base checkpoint is missing: {dest_dir}"
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is required to download the pinned base checkpoint automatically "
            "(install via `pip install huggingface_hub` or point --base-dir at an existing local copy)"
        ) from exc
    dest_dir.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "revision": revision,
        "local_dir": os.fspath(dest_dir),
    }
    if "local_dir_use_symlinks" in inspect.signature(snapshot_download).parameters:
        kwargs["local_dir_use_symlinks"] = False
    snapshot_download(**kwargs)


def _default_fetch_github_raw_file(
    source_repo: str,
    source_revision: str,
    subpath: str,
    dest_path: Path,
    max_bytes: int = _MAX_SOURCE_ARTIFACT_BYTES,
) -> None:
    """Fetch a single pinned raw file from GitHub over verified TLS with strict size caps."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError(
            f"Offline mode is active (HF_HUB_OFFLINE=1) and pinned artifact is missing: {dest_path}"
        )
    url = f"https://raw.githubusercontent.com/{source_repo}/{source_revision}/{subpath.lstrip('/')}"
    ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers={"User-Agent": "llm-loop-fix/wp01-staging"})
    with urllib.request.urlopen(req, timeout=60, context=ctx) as resp:
        data = resp.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise ValueError(f"Downloaded artifact exceeds {max_bytes}-byte cap: {url}")
    if not data:
        raise ValueError(f"Downloaded artifact is empty: {url}")
    _write_atomic_bytes(dest_path, data)


def _resolve_single_safetensors_file(checkpoint_dir: Path, preferred_name: str | None) -> Path:
    if preferred_name is not None:
        candidate = checkpoint_dir / preferred_name
        if candidate.is_symlink():
            raise ValueError(f"Safetensors weight file must not be a symlink: {candidate}")
        if candidate.is_file():
            return candidate
    found = sorted(
        p for p in checkpoint_dir.iterdir()
        if p.name.endswith(".safetensors") and not p.name.startswith(".")
    )
    if len(found) == 1:
        if found[0].is_symlink():
            raise ValueError(f"Safetensors weight file must not be a symlink: {found[0]}")
        return found[0]
    if not found:
        raise ValueError(f"No .safetensors weight file found in {checkpoint_dir}")
    raise ValueError(
        f"Expected single .safetensors shard in {checkpoint_dir}, found {[p.name for p in found]}"
    )


def _copy_checkpoint_metadata(base_dir: Path, replay_dir: Path) -> tuple[str, ...]:
    """Copy non-weight tokenizer/config/index metadata files atomically to the replay directory."""
    if not (base_dir / "config.json").is_file() or (base_dir / "config.json").is_symlink():
        raise ValueError(f"Base checkpoint directory missing regular config.json: {base_dir}")
    replay_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
        name = entry.name
        if name.startswith("."):
            continue
        if entry.is_symlink():
            # Allow huggingface cache symlinks only if resolved? No: fail closed on symlinks inside staging.
            raise ValueError(f"Refusing symlink inside base checkpoint directory: {entry}")
        if not entry.is_file():
            continue
        if entry.suffix.lower() in _WEIGHT_SUFFIXES:
            continue
        size = entry.stat().st_size
        if size > _MAX_METADATA_COPY_BYTES:
            continue
        dest = replay_dir / name
        if dest.is_symlink():
            raise ValueError(f"Refusing to overwrite symlink in replay directory: {dest}")
        src_bytes = entry.read_bytes()
        if dest.is_file() and hashlib.sha256(dest.read_bytes()).hexdigest() == hashlib.sha256(src_bytes).hexdigest():
            copied.append(name)
            continue
        _write_atomic_bytes(dest, src_bytes)
        copied.append(name)
    return tuple(copied)


@dataclass(frozen=True)
class Wp01StageReceipt:
    """Hash-pinned receipt for staged base and WP01 replayed checkpoints."""

    base_dir: str
    replay_dir: str | None
    artifacts_dir: str | None
    base_repo: str
    base_revision: str
    base_license: str
    base_safetensors_filename: str
    base_safetensors_sha256: str
    source_repo: str | None
    source_revision: str | None
    source_artifact_license: str | None
    attribution: str | None
    edit_sha256: str | None
    manifest_sha256: str | None
    replay_safetensors_sha256: str | None
    tensor_count: int | None
    changed_tensors: int | None
    unchanged_tensors: int | None
    changed_entries_total: int | None
    copied_metadata_files: tuple[str, ...]
    base_reused: bool
    replay_reused: bool
    claim_scope: str = field(default="published_tensor_artifact_parity_only", init=False)
    repair_acceptance_validated: bool = field(default=False, init=False)
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="wp01_stage_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["copied_metadata_files"] = list(self.copied_metadata_files)
        return payload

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


def stage_wp01_checkpoints(
    *,
    base_dir: str | Path,
    replay_dir: str | Path | None = None,
    artifacts_dir: str | Path | None = None,
    receipt_path: str | Path | None = None,
    stage_replay: bool = True,
    base_repo: str = WP01_BASE_REPO,
    base_revision: str = WP01_BASE_REVISION,
    weight_filename: str | None = WP01_BASE_SAFETENSORS_FILENAME,
    expected_base_sha256: str = WP01_BASE_SAFETENSORS_SHA256,
    source_repo: str = WP01_SOURCE_REPO,
    source_revision: str = WP01_SOURCE_REVISION,
    edit_subpath: str = WP01_EDIT_SUBPATH,
    manifest_subpath: str = WP01_MANIFEST_SUBPATH,
    expected_edit_sha256: str = WP01_EDIT_SHA256,
    expected_manifest_sha256: str = WP01_MANIFEST_SHA256,
    expected_replay_sha256: str | None = WP01_REPLAY_OUTPUT_SHA256,
    fetch_base_fn: Callable[[str, str, Path], None] | None = None,
    fetch_source_file_fn: Callable[[str, str, str, Path], None] | None = None,
    replay_fn: Callable[..., dict[str, Any]] | None = None,
) -> Wp01StageReceipt:
    """Download/verify the pinned base checkpoint and optionally reconstruct the exact WP01 replay directory.

    Idempotent: existing verified base/replay checkpoints matching the exact pinned
    SHA-256 digests are reused without re-downloading or overwriting.
    """
    if type(stage_replay) is not bool:
        raise ValueError("stage_replay must be a boolean")
    _validate_commit(base_revision, "base_revision")
    _validate_sha256(expected_base_sha256, "expected_base_sha256")
    if stage_replay:
        if replay_dir is None:
            raise ValueError("replay_dir is required when stage_replay=True")
        _validate_commit(source_revision, "source_revision")
        _validate_sha256(expected_edit_sha256, "expected_edit_sha256")
        _validate_sha256(expected_manifest_sha256, "expected_manifest_sha256")
        if expected_replay_sha256 is not None:
            _validate_sha256(expected_replay_sha256, "expected_replay_sha256")

    bdir = Path(base_dir)
    if bdir.is_symlink():
        raise ValueError(f"base_dir must not be a symlink: {bdir}")
    rdir = Path(replay_dir) if replay_dir is not None else None
    if rdir is not None:
        if rdir.is_symlink():
            raise ValueError(f"replay_dir must not be a symlink: {rdir}")
        if bdir.resolve() == rdir.resolve():
            raise ValueError("replay_dir must be separate from immutable base_dir")

    adir = (
        Path(artifacts_dir)
        if artifacts_dir is not None
        else (rdir.parent / "wp01_source_artifacts" if rdir is not None else None)
    )
    if adir is not None and adir.is_symlink():
        raise ValueError(f"artifacts_dir must not be a symlink: {adir}")

    base_fetcher = _default_fetch_base_checkpoint if fetch_base_fn is None else fetch_base_fn
    source_fetcher = _default_fetch_github_raw_file if fetch_source_file_fn is None else fetch_source_file_fn

    # 1. Acquire or verify immutable base checkpoint
    base_reused = False
    existing_base_shard: Path | None = None
    if bdir.is_dir():
        try:
            existing_base_shard = _resolve_single_safetensors_file(bdir, weight_filename)
        except ValueError:
            existing_base_shard = None
    if existing_base_shard is not None and (bdir / "config.json").is_file():
        observed = _stream_file_sha256(existing_base_shard)
        if observed == expected_base_sha256:
            base_reused = True
        else:
            raise ValueError(
                f"Existing base checkpoint SHA-256 mismatch in {existing_base_shard}: "
                f"expected {expected_base_sha256}, got {observed}"
            )
    else:
        base_fetcher(base_repo, base_revision, bdir)
        existing_base_shard = _resolve_single_safetensors_file(bdir, weight_filename)
        observed = _stream_file_sha256(existing_base_shard)
        if observed != expected_base_sha256:
            raise ValueError(
                f"Downloaded base checkpoint SHA-256 mismatch in {existing_base_shard}: "
                f"expected {expected_base_sha256}, got {observed}"
            )

    if not (bdir / "config.json").is_file() or (bdir / "config.json").is_symlink():
        raise ValueError(f"Base checkpoint directory missing regular config.json: {bdir}")

    shard_name = existing_base_shard.name

    # 2. Optionally fetch pinned WP01 edit artifacts & replay exact BF16 shard
    if not stage_replay or rdir is None:
        receipt = Wp01StageReceipt(
            base_dir=str(bdir),
            replay_dir=None,
            artifacts_dir=None,
            base_repo=base_repo,
            base_revision=base_revision,
            base_license=WP01_BASE_LICENSE,
            base_safetensors_filename=shard_name,
            base_safetensors_sha256=expected_base_sha256,
            source_repo=None,
            source_revision=None,
            source_artifact_license=None,
            attribution=None,
            edit_sha256=None,
            manifest_sha256=None,
            replay_safetensors_sha256=None,
            tensor_count=None,
            changed_tensors=None,
            unchanged_tensors=None,
            changed_entries_total=None,
            copied_metadata_files=(),
            base_reused=base_reused,
            replay_reused=False,
        )
        if receipt_path is not None:
            _write_atomic_bytes(Path(receipt_path), (receipt.to_json() + "\n").encode("utf-8"))
        return receipt

    assert adir is not None
    adir.mkdir(parents=True, exist_ok=True)
    edit_local = adir / "edit.npz"
    manifest_local = adir / "manifest.json"

    for local_path, subpath, expected_hash, label in (
        (edit_local, edit_subpath, expected_edit_sha256, "edit.npz"),
        (manifest_local, manifest_subpath, expected_manifest_sha256, "manifest.json"),
    ):
        if local_path.exists():
            got = _stream_file_sha256(local_path)
            if got != expected_hash:
                raise ValueError(
                    f"Existing {label} SHA-256 mismatch at {local_path}: "
                    f"expected {expected_hash}, got {got}"
                )
        else:
            source_fetcher(source_repo, source_revision, subpath, local_path)
            got = _stream_file_sha256(local_path)
            if got != expected_hash:
                local_path.unlink(missing_ok=True)
                raise ValueError(
                    f"Downloaded {label} SHA-256 mismatch: expected {expected_hash}, got {got}"
                )

    rdir.mkdir(parents=True, exist_ok=True)
    replay_shard = rdir / shard_name
    replay_reused = False
    tensor_count: int | None = None
    changed_tensors: int | None = None
    unchanged_tensors: int | None = None
    changed_entries_total: int | None = None
    replay_sha: str

    if replay_shard.exists():
        if expected_replay_sha256 is None:
            raise ValueError(
                f"Existing replay shard at {replay_shard} cannot be reused without a pinned expected_replay_sha256"
            )
        got_replay = _stream_file_sha256(replay_shard)
        if got_replay != expected_replay_sha256:
            raise ValueError(
                f"Existing replay shard SHA-256 mismatch at {replay_shard}: "
                f"expected {expected_replay_sha256}, got {got_replay}"
            )
        replay_reused = True
        replay_sha = got_replay
        manifest_obj = json.loads(manifest_local.read_text(encoding="utf-8"))
        changed_tensors = int(manifest_obj.get("changed_tensors", 0))
        changed_entries_total = int(manifest_obj.get("changed_entries_total", 0))
        try:
            from .replay import _layout

            header, _ = _layout(replay_shard)
            tensor_count = len([k for k in header if k != "__metadata__"])
            unchanged_tensors = max(0, tensor_count - changed_tensors)
        except Exception:
            tensor_count = None
            unchanged_tensors = None
    else:
        if replay_fn is None:
            from .replay import replay_sparse_edit

            active_replay_fn = replay_sparse_edit
        else:
            active_replay_fn = replay_fn
        replay_report = active_replay_fn(
            existing_base_shard,
            edit_local,
            manifest_local,
            replay_shard,
            expected_base_sha256=expected_base_sha256,
            expected_edit_sha256=expected_edit_sha256,
            expected_manifest_sha256=expected_manifest_sha256,
        )
        replay_sha = str(replay_report["output_file_sha256"])
        if expected_replay_sha256 is not None and replay_sha != expected_replay_sha256:
            replay_shard.unlink(missing_ok=True)
            raise ValueError(
                f"Reconstructed replay shard SHA-256 mismatch: "
                f"expected {expected_replay_sha256}, got {replay_sha}"
            )
        tensor_count = int(replay_report["tensor_count"])
        unchanged_tensors = int(replay_report["unchanged_tensors"])
        changed_tensors = tensor_count - unchanged_tensors
        changed_entries_total = int(replay_report["changed_entries_total"])

    copied_metadata = _copy_checkpoint_metadata(bdir, rdir)

    receipt = Wp01StageReceipt(
        base_dir=str(bdir),
        replay_dir=str(rdir),
        artifacts_dir=str(adir),
        base_repo=base_repo,
        base_revision=base_revision,
        base_license=WP01_BASE_LICENSE,
        base_safetensors_filename=shard_name,
        base_safetensors_sha256=expected_base_sha256,
        source_repo=source_repo,
        source_revision=source_revision,
        source_artifact_license=WP01_SOURCE_ARTIFACT_LICENSE,
        attribution=WP01_ATTRIBUTION,
        edit_sha256=expected_edit_sha256,
        manifest_sha256=expected_manifest_sha256,
        replay_safetensors_sha256=replay_sha,
        tensor_count=tensor_count,
        changed_tensors=changed_tensors,
        unchanged_tensors=unchanged_tensors,
        changed_entries_total=changed_entries_total,
        copied_metadata_files=copied_metadata,
        base_reused=base_reused,
        replay_reused=replay_reused,
    )
    if receipt_path is not None:
        _write_atomic_bytes(Path(receipt_path), (receipt.to_json() + "\n").encode("utf-8"))
    return receipt


def _default_resolve_hf_revision(repo_id: str, revision: str | None) -> str:
    """Resolve a HuggingFace repo/branch/commit reference to an exact 40-char lowercase commit SHA."""
    if revision is not None and len(revision) == 40 and all(ch in "0123456789abcdef" for ch in revision):
        return revision
    from huggingface_hub import HfApi  # type: ignore[import-not-found]

    api = HfApi()
    ref = revision if (revision and revision.strip() and revision.strip().lower() != "auto") else "main"
    info = api.model_info(repo_id=repo_id, revision=ref)
    sha = getattr(info, "sha", None)
    if type(sha) is not str or len(sha) != 40 or any(ch not in "0123456789abcdef" for ch in sha):
        raise ValueError(f"Could not resolve 40-char HuggingFace commit SHA for {repo_id}@{ref!r} (got {sha!r})")
    return sha


@dataclass(frozen=True)
class ModelStageReceipt:
    """Provenance receipt for a staged HuggingFace base model checkpoint (dense or MoE)."""

    output_dir: str
    repo_id: str
    requested_revision: str | None
    resolved_revision: str
    model_type: str | None
    shard_filenames: tuple[str, ...]
    shard_count: int
    total_shard_bytes: int
    tensor_count: int
    mtp_tensor_count: int
    eos_token_ids: tuple[int, ...]
    moe_layout: dict[str, Any]
    config_sha256: str
    reused: bool
    schema_version: int = field(default=1, init=False)
    record_type: str = field(default="model_stage_receipt", init=False)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["shard_filenames"] = list(self.shard_filenames)
        payload["eos_token_ids"] = list(self.eos_token_ids)
        return payload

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


def stage_hf_model(
    *,
    repo_id: str,
    output_dir: str | Path,
    revision: str | None = None,
    receipt_path: str | Path | None = None,
    resolve_revision_fn: Callable[[str, str | None], str] | None = None,
    fetch_model_fn: Callable[[str, str, Path], None] | None = None,
) -> ModelStageReceipt:
    """Download/reuse any HuggingFace model checkpoint at a resolved 40-char commit SHA and audit its layout."""
    from .moe import MODEL_PRESETS, detect_local_checkpoint_eos_token_ids, inspect_moe_checkpoint_layout
    from .runner import inspect_safetensors_checkpoint

    if type(repo_id) is not str or not repo_id.strip() or "/" not in repo_id:
        raise ValueError(f"repo_id must be a HuggingFace 'owner/name' repository ID (got {repo_id!r})")
    clean_repo = repo_id.strip()

    out_dir = Path(output_dir)
    if out_dir.is_symlink():
        raise ValueError(f"output_dir must not be a symlink: {out_dir}")

    req_rev = revision.strip() if isinstance(revision, str) and revision.strip() else None
    if req_rev is None and clean_repo in MODEL_PRESETS and MODEL_PRESETS[clean_repo].pinned_revision is not None:
        req_rev = MODEL_PRESETS[clean_repo].pinned_revision

    resolver = _default_resolve_hf_revision if resolve_revision_fn is None else resolve_revision_fn
    fetcher = _default_fetch_base_checkpoint if fetch_model_fn is None else fetch_model_fn

    # Reuse if an existing verified staging receipt matches this exact repo & requested/resolved revision
    reused = False
    rpath = Path(receipt_path) if receipt_path is not None else (out_dir / "model_stage_receipt.json")
    existing_receipt: dict[str, Any] | None = None
    if rpath.is_file() and not rpath.is_symlink():
        try:
            loaded = json.loads(rpath.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and loaded.get("record_type") == "model_stage_receipt":
                existing_receipt = loaded
        except (OSError, UnicodeError, ValueError):
            existing_receipt = None

    resolved_rev: str | None = None
    if (
        existing_receipt is not None
        and existing_receipt.get("repo_id") == clean_repo
        and (req_rev is None or req_rev.lower() == "auto" or existing_receipt.get("resolved_revision") == req_rev)
        and out_dir.is_dir()
        and (out_dir / "config.json").is_file()
    ):
        cand_shards = sorted(p for p in out_dir.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".safetensors")
        if (
            cand_shards
            and [p.name for p in cand_shards] == existing_receipt.get("shard_filenames")
            and sum(p.stat().st_size for p in cand_shards) == existing_receipt.get("total_shard_bytes")
            and type(existing_receipt.get("resolved_revision")) is str
            and len(existing_receipt["resolved_revision"]) == 40
        ):
            resolved_rev = existing_receipt["resolved_revision"]
            reused = True

    if not reused:
        resolved_rev = resolver(clean_repo, req_rev)
        _validate_commit(resolved_rev, "resolved_revision")
        fetcher(clean_repo, resolved_rev, out_dir)

    assert resolved_rev is not None
    cfg_path = out_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.is_symlink():
        raise ValueError(f"Staged model directory missing regular config.json: {out_dir}")
    cfg_bytes = cfg_path.read_bytes()
    cfg_sha256 = hashlib.sha256(cfg_bytes).hexdigest()
    cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
    model_type = str(cfg_obj.get("model_type")) if isinstance(cfg_obj, dict) and cfg_obj.get("model_type") else None

    shard_paths = sorted(p for p in out_dir.iterdir() if p.is_file() and not p.is_symlink() and p.suffix == ".safetensors")
    if not shard_paths:
        raise ValueError(f"Staged model directory contains no .safetensors files: {out_dir}")

    tensors = inspect_safetensors_checkpoint(out_dir)
    mtp_count = sum(1 for k in tensors if k.startswith("mtp."))
    moe_layout = inspect_moe_checkpoint_layout(tensors, cfg_obj if isinstance(cfg_obj, dict) else None)
    try:
        eos_ids = detect_local_checkpoint_eos_token_ids(out_dir)
    except ValueError:
        eos_ids = ()

    receipt = ModelStageReceipt(
        output_dir=str(out_dir),
        repo_id=clean_repo,
        requested_revision=req_rev,
        resolved_revision=resolved_rev,
        model_type=model_type,
        shard_filenames=tuple(p.name for p in shard_paths),
        shard_count=len(shard_paths),
        total_shard_bytes=sum(p.stat().st_size for p in shard_paths),
        tensor_count=len(tensors),
        mtp_tensor_count=mtp_count,
        eos_token_ids=eos_ids,
        moe_layout=moe_layout,
        config_sha256=cfg_sha256,
        reused=reused,
    )
    if receipt_path is not None:
        _write_atomic_bytes(Path(receipt_path), (receipt.to_json() + "\n").encode("utf-8"))
    return receipt
