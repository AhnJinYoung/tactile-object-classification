"""One measurement of the GPU smoke test: the real training loop (Trainer.collect + Trainer.update) of a config at one
world count, timed after a warm-up iteration (Warp graph capture, kernel compilation).

Not part of the training pipeline; started by `scripts/smoketest.py` (one process per measurement, so peak memory is
per setting). Writes one json: throughput, PPO update time, peak memory, host CPU use, buffer health, a
synchronized time split (physics / observation + reward + tactile / policy inference / PPO update / other) and
optionally the cost of one three-view training video and of the curves figure, and a GPU kernel profile.
    python -m tacfind.train.bench OUT.json n_envs=4096 [--iters 3] [--split 2] [--video] [overrides ...]
"""

import argparse
import json
import os
import re
import resource
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from tacfind.envs.bin_env import REPO  # noqa: E402
from tacfind.proc import set_title  # noqa: E402
from tacfind.train.logger import RunLogger  # noqa: E402
from tacfind.train.stages import parse_stages  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402
from tacfind.train.viz import Clip  # noqa: E402


class Bench:
    """A Trainer on the first stage of `cfg`, with helpers that time iterations and their parts."""

    def __init__(self, cfg):
        self.tr = tr = Trainer(cfg, RunLogger(cfg, {"kind": "bench"}))
        self.stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
        self.params = tr.model.set_trainable(self.stage.train)
        self.opt = torch.optim.Adam(self.params, lr=self.stage.lr)
        self.times = defaultdict(float)

    def sync(self) -> None:
        if self.tr.dev.type == "cuda":
            torch.cuda.synchronize(self.tr.dev)

    def iteration(self) -> tuple[float, float, float]:
        """One collect + update: (rollout s, update s, PPO epochs run)."""
        self.sync()
        t0 = time.perf_counter()
        self.tr.collect(self.stage, 0)
        t1 = time.perf_counter()
        upd = self.tr.update(self.stage, self.opt, self.params)
        self.sync()
        return t1 - t0, time.perf_counter() - t1, float(upd.get("ppo/epochs", 0))

    def instrument(self) -> None:
        """Wrap the parts of the loop with synchronized timers (adds a little sync overhead)."""
        tr = self.tr
        for obj, name, key in [(tr.env.sim, "step", "physics"), (tr.env.sim, "forward", "physics"),
                               (tr.env, "step", "env_step"), (tr, "_act_all", "policy_inference"),
                               (tr, "update", "ppo_update"), (tr, "collect", "rollout")]:
            setattr(obj, name, self._timed(getattr(obj, name), key))

    def _timed(self, f, key: str):
        def wrapper(*args, **kw):
            self.sync()
            t0 = time.perf_counter()
            out = f(*args, **kw)
            self.sync()
            self.times[key] += time.perf_counter() - t0
            return out
        return wrapper

    def split(self, iters: int) -> dict:
        """Seconds per iteration of each part over `iters` instrumented iterations."""
        self.times.clear()
        self.sync()
        t0 = time.perf_counter()
        for _ in range(iters):
            self.tr.collect(self.stage, 0)
            self.tr.update(self.stage, self.opt, self.params)
        total, t = time.perf_counter() - t0, self.times
        parts = {"physics": t["physics"], "obs_reward_tactile": t["env_step"] - t["physics"],
                 "policy_inference": t["policy_inference"], "ppo_update": t["ppo_update"],
                 "rollout_other": t["rollout"] - t["env_step"] - t["policy_inference"],
                 "outside": total - t["rollout"] - t["ppo_update"]}
        return {"s_per_iter": {k: v / iters for k, v in parts.items()},
                "frac": {k: v / total for k, v in parts.items()}}

    def video(self, rollout_s: float) -> dict:
        """Extra wall time of one training video (its iterations with the three-view clip active) and of curves.png."""
        tr, cfg = self.tr, self.tr.cfg
        n_it = -(-cfg.viz_steps // tr.T)
        tr.clip = Clip(tr.env, cfg.viz_world, tr.log.dir / "videos" / "bench.mp4", cfg.viz_steps)
        self.sync()
        t0 = time.perf_counter()
        for _ in range(n_it):
            tr.collect(self.stage, 0)
        tr._finish_clip()
        with_clip = (time.perf_counter() - t0) / n_it
        t0 = time.perf_counter()
        tr._plot()
        return {"iterations_per_video": n_it, "rollout_s_with_clip": with_clip,
                "extra_s_per_video": (with_clip - rollout_s) * n_it, "curves_s": time.perf_counter() - t0}


def profile(b: Bench) -> dict:
    """GPU kernel time of one rollout (torch profiler / CUPTI, also inside CUDA graphs), grouped by kernel name with
    its hash suffix removed: the 25 most expensive kernels and the share of the top ones, plus the wall time."""
    from torch.profiler import ProfilerActivity, profile as torch_profile
    b.sync()
    t0 = time.perf_counter()
    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        b.tr.collect(b.stage, 0)
        b.sync()
    wall = time.perf_counter() - t0
    groups = defaultdict(float)
    for e in prof.key_averages():
        us = getattr(e, "self_device_time_total", None) or getattr(e, "self_cuda_time_total", 0.0)
        if us > 0 and e.device_type.name == "CUDA":
            groups[re.sub(r"_[0-9a-f]{7,}", "", e.key)[:90]] += us / 1e6  # drop Warp's module hashes
    total = sum(groups.values())
    top = sorted(groups.items(), key=lambda kv: -kv[1])[:25]
    return {"rollout_wall_s": wall, "gpu_kernel_s": total,
            "top_kernels_s": {k: round(v, 4) for k, v in top}, "top_frac": {k: round(v / total, 4) for k, v in top}}


def measure(cfg, iters: int, split_iters: int, video: bool, prof: bool = False) -> dict:
    """All numbers of one setting (see the module docstring)."""
    t0 = time.time()
    b = Bench(cfg)
    tr = b.tr
    cuda = tr.dev.type == "cuda"
    res = {"n_envs": tr.N, "device": str(tr.dev), "gpu": torch.cuda.get_device_name(tr.dev) if cuda else None,
           "torch_threads": torch.get_num_threads(), "cpus_allowed": len(os.sched_getaffinity(0)),
           "construct_s": time.time() - t0, "rollout_steps": tr.T, "ppo_batch_size": b.stage.batch_size,
           "ppo_epochs_max": b.stage.epochs, "minibatches_per_epoch": -(-tr.T * tr.N // b.stage.batch_size),
           "nconmax_per_world": cfg.env.nconmax, "njmax_per_world": cfg.env.njmax}
    t0 = time.perf_counter()
    b.iteration()
    res["warmup_iter_s"] = time.perf_counter() - t0
    if cuda:
        torch.cuda.reset_peak_memory_stats(tr.dev)
    cpu0, wall0 = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter()
    runs = [b.iteration() for _ in range(iters)]
    cpu1 = resource.getrusage(resource.RUSAGE_SELF)
    cpu_s = cpu1.ru_utime + cpu1.ru_stime - cpu0.ru_utime - cpu0.ru_stime  # all threads of this process
    res |= {"cpu_cores_used": cpu_s / (time.perf_counter() - wall0),
            "cpu_cap": int(os.environ.get("OMP_NUM_THREADS", 0)) or None}
    roll, upd = sum(r[0] for r in runs), sum(r[1] for r in runs)
    steps = tr.N * tr.T * iters
    res |= {"rollout_s": [r[0] for r in runs], "update_s": [r[1] for r in runs], "ppo_epochs_run": [r[2] for r in runs],
            "rollout_steps_per_s": steps / roll, "iter_steps_per_s": steps / (roll + upd),
            "iter_s": (roll + upd) / iters,
            "torch_peak_gb": torch.cuda.max_memory_allocated(tr.dev) / 1e9 if cuda else None,
            "device_used_gb": (lambda f, total: (total - f) / 1e9)(*torch.cuda.mem_get_info(tr.dev)) if cuda else None,
            "health": tr.env.sim.health() if hasattr(tr.env.sim, "dw") else None}
    if prof:
        res["profile"] = profile(b)
    if video:
        res["video"] = b.video(roll / iters)
    if split_iters:
        b.instrument()
        res["split"] = b.split(split_iters)
    tr.log.close("done")
    tr.close()
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--split", type=int, default=2, help="instrumented iterations for the time split (0: none)")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--profile", action="store_true", help="GPU kernel times of one rollout (torch profiler)")
    ap.add_argument("--preset", default="collector")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_intermixed_args()
    set_title("gpu_smoketest")
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [f"+experiment={args.preset}", "name=gpu_smoketest", "viz_every=1000000",
                                 "live_port=null", "wandb.enabled=false", *args.overrides])
    Path(args.out).write_text(json.dumps(measure(cfg, args.iters, args.split, args.video, args.profile), indent=1))
    print(f"wrote {args.out}", flush=True)
