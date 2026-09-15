"""Provenance helpers: git state of the repo and its submodules, SLURM context. Never raise; return what is known."""

import os, subprocess
from pathlib import Path
from typing import Any, Dict, Optional


def _git(args, cwd) -> Optional[str]:
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def git_info(repo_root: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "commit": _git(["rev-parse", "HEAD"], repo_root),
        "branch": _git(["rev-parse", "--abbrev-ref", "HEAD"], repo_root),
        "dirty": bool(_git(["status", "--porcelain", "--untracked-files=no"], repo_root)),
        "submodules": {},
    }
    status = _git(["submodule", "status"], repo_root) or ""
    for line in status.splitlines():
        parts = line.strip().lstrip("+-U").split()
        if len(parts) >= 2:
            info["submodules"][parts[1]] = parts[0]
    return info


def slurm_info() -> Dict[str, Any]:
    keys = ("SLURM_JOB_ID", "SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_JOB_NAME", "SLURM_JOB_NODELIST",
            "SLURM_CPUS_PER_TASK", "SLURM_JOB_PARTITION")
    return {k.lower().replace("slurm_", ""): os.environ[k] for k in keys if k in os.environ}
