"""Hardware and software environment records."""

from __future__ import annotations

import platform
import subprocess
from typing import Any

import timm
import torch

from ueyes_bb.utils.config import REPO_ROOT

NVIDIA_QUERY_FIELDS = (
    "name",
    "memory.total",
    "driver_version",
    "power.limit",
    "power.default_limit",
    "power.max_limit",
)


def _run(cmd: list[str]) -> str | None:
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=REPO_ROOT)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def gpu_record() -> dict[str, Any]:
    """Query nvidia-smi for GPU name, VRAM, driver and power limits."""
    out = _run(
        [
            "nvidia-smi",
            f"--query-gpu={','.join(NVIDIA_QUERY_FIELDS)}",
            "--format=csv,noheader,nounits",
        ]
    )
    if out is None:
        return {"available": False}
    values = [v.strip() for v in out.splitlines()[0].split(",")]
    return {"available": True, **dict(zip(NVIDIA_QUERY_FIELDS, values, strict=True))}


def git_commit() -> dict[str, Any]:
    """Current git commit and whether the working tree has uncommitted changes."""
    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain", "--untracked-files=no"])),
    }


def environment_record() -> dict[str, Any]:
    """GPU, CUDA and library versions for meta.json and results/hardware."""
    return {
        "gpu": gpu_record(),
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_version": torch.__version__,
        "timm_version": timm.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
    }
