"""Small helpers for experiment directories and run documentation."""

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import platform
import subprocess
from pathlib import Path
from typing import Any

import torch


def _config_to_dict(config: Any) -> dict[str, Any]:
    """Convert a configuration object to a dictionary suitable for serialization.

    Parameters
    ----------
    config : dict, dataclass instance, or object with as_dict()
        Configuration to convert.

    Returns
    -------
    dict[str, Any]
        Configuration keys and values.
    """
    if hasattr(config, "as_dict") and callable(config.as_dict):
        return config.as_dict()
    if is_dataclass(config) and not isinstance(config, type):
        return asdict(config)
    if isinstance(config, dict):
        return dict(config)
    raise TypeError("config must be a mapping, dataclass instance, or expose .as_dict()")


def git_commit() -> str | None:
    """Read the current Git revision from the working directory.

    Returns
    -------
    str or None
        Commit hash or None when Git cannot resolve HEAD.
    """
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def prepare_run_dir(run_dir: Path, config: Any) -> None:
    """Create the run and artifact directories and write initial metadata.

    Parameters
    ----------
    run_dir : pathlib.Path
        New run directory.
    config : dict, dataclass instance, or object with as_dict()
        Run configuration to serialize.

    Returns
    -------
    None
        Creates directories and writes config.json and run_card.json.
    """
    run_dir.mkdir(parents=True, exist_ok=False)
    for name in ("checkpoints", "tensorboard"):
        (run_dir / name).mkdir()
    (run_dir / "config.json").write_text(
        json.dumps(_config_to_dict(config), indent=2) + "\n"
    )
    write_run_card(run_dir, config, "running")


def write_run_card(
    run_dir: Path,
    config: Any,
    status: str,
    artifacts: dict[str, str] | None = None,
) -> None:
    """Write human-readable metadata describing an experiment run.

    Parameters
    ----------
    run_dir : pathlib.Path
        Existing run directory.
    config : dict, dataclass instance, or object with as_dict()
        Run configuration to serialize.
    status : str
        Current run status.
    artifacts : dict[str, str] or None
        Artifact paths keyed by name, falling back to defaults if empty.

    Returns
    -------
    None
        Writes run_card.json.
    """
    card = {
        "status": status,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "config": _config_to_dict(config),
        "artifacts": artifacts
        or {
            "checkpoints": "checkpoints/",
            "tensorboard": "tensorboard/",
        },
    }
    (run_dir / "run_card.json").write_text(json.dumps(card, indent=2) + "\n")
