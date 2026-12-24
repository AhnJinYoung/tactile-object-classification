"""What do the pregrasp grasp types (`env.start.pregrasp.types`, envs/pregrasp.py) yield? Builds the start bank on CPU
worlds, one process per seed, and counts per type and aimed object: explorer cycles that began to close, start states
kept (touch / loose), and cycles that lifted the object to `lift_height` for `hold_time` s under the shake.

Not part of the training pipeline: a search and calibration tool. The lift rule here is the height alone (no clamp rule,
no wedge timeout), and the explorer lifts for 5 s, so that every type gets the time to hold.
    python -m tacfind.diagnostics.start_yield --types types.yaml [--workers 14] [--worlds 8] [--steps 600] [overrides]
Writes <out>/yield.json and prints the table. `types.yaml` holds the mapping of `start.pregrasp.types`.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, BinEnv
from tacfind.envs.explorer import CLOSE
from tacfind.envs.pregrasp import PregraspBank
from tacfind.proc import set_title

COLUMNS = ("closes", "touch", "loose", "lifted", "held")  # lifted: reached the lift height; held: for hold_time


class CycleLog:
    """Wraps `env.step` during the build: per (grasp type, library object) closes begun, lifts and shaken holds."""

    def __init__(self, env: BinEnv, bank: PregraspBank):
        self.env, self.bank, self.step = env, bank, env.step
        shape = (len(bank.types), len(env.clouds))
        self.closes, self.lifted, self.held = (torch.zeros(shape, dtype=torch.long) for _ in range(3))
        self.high = torch.zeros(env.n, dtype=torch.long)  # consecutive steps of the aimed object at the lift height

    def __call__(self, action: torch.Tensor) -> tuple:
        env, ex = self.env, self.bank.ex
        slot = env.obj_slot[torch.arange(env.n), ex.aim].clamp(min=0)
        key = ex.kind, env.lib_of(ex.aim)
        begin = (ex.phase == CLOSE) & (ex.timer == 0)
        out = self.step(action)
        up = out[3]["height"][torch.arange(env.n), slot] >= env.cfg.collect.lift_height
        self.high = torch.where(up & ex.pull, self.high + 1, 0)
        for table, now in ((self.closes, begin), (self.lifted, self.high == 1),
                           (self.held, self.high == env.task.hold_steps)):
            table.index_put_(key, now.long(), accumulate=True)
        self.high = torch.where(out[2], 0, self.high)
        return out


def worker(job: tuple) -> dict:
    """One seed's bank: {"table": (types, objects, COLUMNS) counts, "types", "objects", "seconds"}."""
    seed, a = job
    torch.set_num_threads(1)
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [f"+experiment={a.preset}", "env.sim=cpu", "device=cpu", "env.n_threads=1",
                                 "env.bank_size=32", "env.hand.coupling=none", "env.stagger_start=false",
                                 "env.timeout=40", "env.collect.clamp.wedge_timeout=null", "env.collect.w_lift=0",
                                 "env.collect.clamp.success=false", "env.explorer.durations.pull=5.0",
                                 f"env.start.pregrasp.steps={a.steps}", *a.overrides])
    pg = cfg.env.start.pregrasp
    OmegaConf.set_struct(cfg, False)
    pg.types = OmegaConf.load(a.types)
    env = BinEnv(cfg.env, a.worlds, history=cfg.history, device="cpu", seed=seed)
    bank = PregraspBank(env, pg)
    env.step = log = CycleLog(env, bank)
    stats = bank.build(seed=1000 + seed)
    ids = env.lib_ids.tolist()
    table = np.stack([x[:, ids].numpy() for x in (log.closes, log.closes * 0, log.closes * 0, log.lifted, log.held)],
                     -1)
    names = [o.family for o in env.split_objects]
    for g, per in enumerate(stats.get("per_object_type", {}).values()):
        table[g, :, 1:3] = [per[n] for n in names]
    env.sim.pool.shutdown()
    return {"table": table, "types": list(bank.types), "objects": names, "seconds": stats["seconds"],
            "rejected": [stats[k] for k in ("candidates", "table", "object", "moved")]}


def show(res: dict) -> None:
    """Print totals per type, then per object the counts closes / touch / loose / held of every type."""
    t = np.array(res["table"])
    print(f"{'type':14s}" + "".join(f"{c:>9s}" for c in COLUMNS) + "   held/close  objects with a touch state")
    for g, name in enumerate(res["types"]):
        s = t[g].sum(0)
        print(f"{name:14s}" + "".join(f"{v:9d}" for v in s) + f"   {s[4] / max(s[0], 1):.2f}  {(t[g, :, 1] > 0).sum()}")
    print(f"{'object':20s}" + "".join(f"{n:>18s}" for n in res["types"]))
    for i, name in enumerate(res["objects"]):
        print(f"{name:20s}" + "".join(f"{'/'.join(str(t[g, i, c]) for c in (0, 1, 2, 4)):>18s}"
                                      for g in range(len(res["types"]))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--types", type=Path, required=True)
    ap.add_argument("--preset", default="blind_firm_grip_ycb_scratch")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--out", type=Path, default=REPO / "runs" / "dev" / "start_yield")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    set_title("start_yield")
    with get_context("spawn").Pool(a.workers) as pool:
        parts = pool.map(worker, [(s, a) for s in range(a.workers)])
    res = {"types": parts[0]["types"], "objects": parts[0]["objects"], "columns": COLUMNS,
           "table": sum(p["table"] for p in parts).tolist(), "seconds": max(p["seconds"] for p in parts),
           "rejected": dict(zip(("candidates", "table", "object", "moved"), np.sum(
               [p["rejected"] for p in parts], 0).tolist()))}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "yield.json").write_text(json.dumps(res))
    show(res)
    print(res["rejected"], f"{res['seconds']} s")


if __name__ == "__main__":
    main()
