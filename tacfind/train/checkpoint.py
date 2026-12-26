"""Checkpoints for pause and resume.

`ckpt/latest.pt` (every `ckpt_latest_every` iterations, at the end of a stage and on Ctrl-C / SIGTERM) holds the full
training state: model, optimizer, stage, last finished iteration, global env steps and the run's elapsed time. It is
written atomically (temporary file + rename), so a crash never leaves a broken one. `resume=<run dir>` continues that
run in the same directory: the model, the optimizer and the counters come back, the iteration loop continues after
the saved iteration, and `train.stages.<stage>.iters` may be raised to extend the run. The environments start fresh
episodes (their physics state is not saved); every worker rebuilds the same object sets (they follow the run seed and
the worker rank). A run directory without latest.pt (older runs) resumes from `ckpt/last.pt`, which holds the weights
and the counters but no optimizer state: Adam starts with fresh moments.
"""

from pathlib import Path

import torch

from tacfind.envs.bin_env import REPO


def run_dir(resume: str) -> Path:
    """The run directory named by `resume` (absolute, or relative to the repository)."""
    path = Path(resume)
    return path if path.is_absolute() else REPO / path


def save_state(path: Path, **state) -> None:
    """torch.save `state` to `path` atomically."""
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_resume(resume: str, device) -> dict:
    """The state to continue from: latest.pt, else the weights-only last.pt (then "optim" is None).

    Returns:
        {"model", "optim" (or None), "stage", "iter" (last finished iteration), "env_steps", "time" (s, or None),
        "skill" (envs/tempo.py; only runs with `collect.skill`)}.
    """
    ckpt = run_dir(resume) / "ckpt"
    full = ckpt / "latest.pt"
    state = torch.load(full if full.is_file() else ckpt / "last.pt", map_location=device, weights_only=False)
    return {"optim": None, "time": None} | state
