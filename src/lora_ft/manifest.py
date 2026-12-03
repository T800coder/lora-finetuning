"""Run manifest and deterministic SHA-256 hashing utilities (Requirement R7)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    file_path = Path(path)
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Sequence[Path | str], base_dir: Path | None = None) -> dict[str, str]:
    """Compute sorted mapping of path -> SHA-256 hex digest."""
    hashes: dict[str, str] = {}
    for raw_path in paths:
        p = Path(raw_path)
        key = str(p.relative_to(base_dir)) if base_dir is not None else str(p)
        hashes[key] = sha256_file(p)
    return dict(sorted(hashes.items()))


def combined_sha256(file_hashes: Mapping[str, str]) -> str:
    """Compute deterministic aggregate SHA-256 over a mapping of filename -> sha256."""
    digest = hashlib.sha256()
    for name in sorted(file_hashes.keys()):
        digest.update(name.encode("utf-8"))
        digest.update(b":")
        digest.update(file_hashes[name].encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def git_info(repo_dir: Path | None = None) -> dict[str, Any]:
    """Return current git commit, branch, and dirty state without raising if unavailable."""
    cwd = str(repo_dir) if repo_dir is not None else None

    def _run_git(args: list[str]) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=cwd,
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            return proc.returncode, proc.stdout.strip()
        except Exception:
            return 1, ""

    rc_commit, commit = _run_git(["rev-parse", "HEAD"])
    rc_branch, branch = _run_git(["branch", "--show-current"])
    rc_status, status = _run_git(["status", "--porcelain"])

    return {
        "commit": commit if rc_commit == 0 and commit else None,
        "branch": branch if rc_branch == 0 and branch else None,
        "dirty": bool(status) if rc_status == 0 else None,
    }


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def environment_info() -> dict[str, Any]:
    """Capture Python, package versions, host, and CUDA device details."""
    cuda_devices: list[dict[str, Any]] = []
    cuda_available = False
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                cuda_devices.append(
                    {
                        "index": idx,
                        "name": props.name,
                        "total_memory_bytes": int(props.total_memory),
                        "total_memory_gb": round(props.total_memory / (1024**3), 2),
                        "major": props.major,
                        "minor": props.minor,
                    }
                )
    except Exception:
        pass

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "pid": os.getpid(),
        "cuda_available": cuda_available,
        "cuda_devices": cuda_devices,
        "packages": {
            pkg: _pkg_version(pkg)
            for pkg in (
                "torch",
                "transformers",
                "peft",
                "accelerate",
                "bitsandbytes",
                "huggingface_hub",
                "scikit-learn",
                "numpy",
            )
        },
    }


def write_manifest(
    out_path: Path | str,
    *,
    run_name: str,
    phase: str,
    model_id: str | None,
    config: Mapping[str, Any],
    seed: int | None,
    data_files: Sequence[Path | str] = (),
    data_base_dir: Path | None = None,
    data_hash: str | None = None,
    repo_dir: Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write a Requirement R7 run manifest JSON atomically and return its path."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    file_hashes = sha256_files(data_files, base_dir=data_base_dir) if data_files else {}
    resolved_data_hash = data_hash or (combined_sha256(file_hashes) if file_hashes else None)
    git = git_info(repo_dir=repo_dir)

    payload: dict[str, Any] = {
        "run_name": run_name,
        "phase": phase,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git["commit"],
        "git_branch": git["branch"],
        "git_dirty": git["dirty"],
        "model_id": model_id,
        "seed": seed,
        "data_hash": resolved_data_hash,
        "data_files": file_hashes,
        "config": dict(config),
        "environment": environment_info(),
    }
    if extra is not None:
        payload["extra"] = dict(extra)

    tmp_path = target.with_suffix(target.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(target)
    return target
