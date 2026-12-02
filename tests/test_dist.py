"""Data-parallel training (tacfind/train/dist.py) with 2 CPU workers (gloo): the replicas stay identical and an
iteration counts the env steps of both workers."""

import json
import os
from pathlib import Path

import pytest
import torch
import torch.multiprocessing as mp
from hydra import compose, initialize_config_dir

REPO = Path(__file__).resolve().parents[1]
SMALL = ["env.sim=cpu", "env.bank_size=4", "n_envs=2", "rollout_steps=8", "history=10", "scale=small",
         "optim.batch_size.ppo=8", "optim.epochs=2", "max_iters=2", "viz_every=1000", "perceive_chunk=2",
         "device=cpu", "env.objects.n_points=192", "+experiment=collector"]


def worker(rank: int, world: int, port: int, out: str) -> None:
    os.environ |= {"RANK": str(rank), "WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    torch.set_num_threads(2)
    from tacfind.train.logger import RunLogger
    from tacfind.train.trainer import Trainer
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL, f"runs_dir={out}"])
    tr = Trainer(cfg, RunLogger(cfg) if rank == 0 else None)
    tr.run()
    params = torch.cat([p.detach().flatten() for p in tr.model.parameters()])
    torch.save({"params": params, "env_steps": tr.env_steps}, Path(out) / f"rank{rank}.pt")
    tr.close()


def test_two_workers_stay_identical(tmp_path):
    if not (REPO / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")
    from tacfind.train.dist import free_port
    mp.spawn(worker, args=(2, free_port(), str(tmp_path)), nprocs=2)
    a, b = (torch.load(tmp_path / f"rank{r}.pt") for r in range(2))
    assert torch.equal(a["params"], b["params"])  # averaged gradients: identical replicas after the updates
    assert a["env_steps"] == b["env_steps"] == 2 * 2 * 8 * 2  # iterations x n_envs x rollout_steps x workers
    rows = [json.loads(line) for line in next(tmp_path.glob("*/metrics.jsonl")).read_text().splitlines()]
    assert [r["step"] for r in rows] == [32, 64] and all("reward/sense" in r for r in rows)
    assert len(list(tmp_path.glob("*/metrics.jsonl"))) == 1  # one run directory


def contact_worker(rank: int, world: int, port: int, out: str) -> None:
    """A contact-only stage (contrastive) whose contact pools differ in size between the workers."""
    os.environ |= {"RANK": str(rank), "WORLD_SIZE": str(world), "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port)}
    torch.set_num_threads(2)
    from tacfind.train.logger import RunLogger
    from tacfind.train.trainer import Trainer
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*SMALL[:-1], f"runs_dir={out}", "run_stages=[contrastive]",
                                 "optim.batch_size.perception=3"])
    tr = Trainer(cfg, RunLogger(cfg) if rank == 0 else None)
    mask = torch.zeros(cfg.rollout_steps, cfg.n_envs, dtype=torch.bool)
    mask.view(-1)[: 16 if rank == 0 else 2] = True  # 16 vs 2 contact windows: 6 minibatches, 4 of rank 1's empty
    tr.buf.has_contact = lambda: mask
    tr.run()
    params = torch.cat([p.detach().flatten() for p in tr.model.parameters()])
    torch.save({"params": params}, Path(out) / f"rank{rank}.pt")
    tr.close()


def test_contact_only_stage_two_workers(tmp_path):
    if not (REPO / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")
    from tacfind.train.dist import free_port
    mp.spawn(contact_worker, args=(2, free_port(), str(tmp_path)), nprocs=2)
    a, b = (torch.load(tmp_path / f"rank{r}.pt") for r in range(2))
    assert torch.equal(a["params"], b["params"])
