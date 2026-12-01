"""Seeds, environment check, fast-mode switch and optional result logging."""
from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 0) -> None:
    """Make numpy and torch deterministic enough for a classroom."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def fast_mode() -> bool:
    """True when the environment variable SEMCOM_FAST=1 (used by CI smoke tests)."""
    return os.environ.get("SEMCOM_FAST", "0") == "1"


def scale(full: int, fast: int) -> int:
    """Pick the full value for class use, or the small value in fast mode."""
    return fast if fast_mode() else full


def env_check() -> dict:
    """Print and return the versions students should report if something breaks."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "threads": torch.get_num_threads(),
        "fast_mode": fast_mode(),
    }
    for k, v in info.items():
        print(f"{k:>14}: {v}")
    return info


def log_result(name: str, value) -> None:
    """Append a measured number to $SEMCOM_RESULTS_DIR/results.json (no-op if unset).

    The instructor uses this to record real numbers from a run. Students can ignore it.
    """
    out = os.environ.get("SEMCOM_RESULTS_DIR")
    if not out:
        return
    path = Path(out) / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(path.read_text()) if path.exists() else {}
    data[name] = value
    path.write_text(json.dumps(data, indent=2, default=float))


def check(name: str, condition) -> bool:
    """Friendly self-check for TODO cells. Prints PASS or a hint, never raises."""
    ok = bool(condition)
    print(("PASS: " if ok else "TODO not done yet: ") + name)
    return ok
