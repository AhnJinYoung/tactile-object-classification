"""Pause and resume (tacfind/train/checkpoint.py): 2 iterations, then a resume to 4 continues in the same run
directory with the saved model, optimizer and counters."""

import json
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from tacfind.train.logger import RunLogger
from tacfind.train.trainer import Trainer

REPO = Path(__file__).resolve().parents[1]
SMALL = ["env.sim=cpu", "env.bank_size=4", "n_envs=2", "rollout_steps=8", "history=10", "scale=small",
         "optim.batch_size.ppo=8", "optim.epochs=1", "viz_every=1000", "perceive_chunk=2", "device=cpu",
         "env.objects.n_points=192", "+experiment=collector", "ckpt_latest_every=1000"]


def run(tmp_path, *overrides):
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL, f"runs_dir={tmp_path}", *overrides])
    r = torch.load(Path(cfg.resume) / "ckpt" / "latest.pt", weights_only=False) if cfg.resume else None
    log = RunLogger(cfg, None, r and r["env_steps"], r and r["time"])
    tr = Trainer(cfg, log)
    loaded = {k: v.clone() for k, v in tr.model.state_dict().items()}
    tr.run()
    log.close("done")
    tr.close()
    return log.dir, tr, loaded


def test_resume_continues_the_run(tmp_path):
    if not (REPO / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")
    run_dir, first, _ = run(tmp_path, "train.stages.collector.iters=2")
    saved = torch.load(run_dir / "ckpt" / "latest.pt", weights_only=False)
    assert saved["iter"] == 1 and saved["env_steps"] == 2 * 2 * 8 and saved["optim"]["state"]
    same_dir, second, loaded = run(tmp_path, "train.stages.collector.iters=4", f"resume={run_dir}")
    assert same_dir == run_dir and len(list(tmp_path.iterdir())) == 1  # the same run directory
    assert all(torch.equal(loaded[k], v) for k, v in saved["model"].items())  # resumed from the saved weights
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows] == [16, 32, 48, 64] and [r["iter"] for r in rows] == [0, 1, 2, 3]
    final = torch.load(run_dir / "ckpt" / "latest.pt", weights_only=False)
    assert final["iter"] == 3 and final["env_steps"] == 64 == second.env_steps
