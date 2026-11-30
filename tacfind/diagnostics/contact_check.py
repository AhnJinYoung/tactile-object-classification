"""Physical validity of hand-object contact, CPU MuJoCo: penetration depth and contact force under the scripted
explorer or a checkpoint policy, per setting, and scripted lifts.

Not part of the training pipeline. Depth is the contacts' signed distance (pads and rigid hand links separately),
force the contact normal force and the pads' unclipped reading; "arm limited" is the share of world-steps in which
the arm compliance (`arm_force_limit`) acted.
    python -m tacfind.diagnostics.contact_check toggles [--steps 300]            # one switch at a time vs today
    python -m tacfind.diagnostics.contact_check policy --run RUN_DIR [--iters 6]  # checkpoint policy, today vs preset
    python -m tacfind.diagnostics.contact_check lifts [--objects a,b]             # scripted lifts, soft vs preset
Writes runs/dev/contact_check/<mode>.json.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, BinEnv, plain
from tacfind.envs.explorer import Explorer
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.lift_variants import variant_args
from tacfind.envs.objects import build_library, split_indices

PRESET = {"contact": "stiff", "arm_force_limit": 40.0, "pad_force_clip": 30.0, "stagger_start": True,
          "tactile_table": True}
OUT = REPO / "runs" / "dev" / "contact_check"


def stats(depth: np.ndarray) -> dict | None:
    """Depth statistics, mm."""
    if not len(depth):
        return None
    q = lambda p: round(float(np.percentile(depth, p)), 2)  # noqa: E731
    return {"n": int(len(depth)), "median": q(50), "p95": q(95), "p99": q(99), "max": round(float(depth.max()), 2),
            "frac>5mm": round(float((depth > 5).mean()), 4), "frac>10mm": round(float((depth > 10).mean()), 4)}


class Probe:
    """Wraps `env.step` and records hand-object contact depths, pad forces and the arm-limit share."""

    def __init__(self, env: BinEnv):
        m, self.env, self.step = env.mjm, env, env.step
        self.hand = np.array([m.body(int(b)).name.startswith("hand/") for b in m.geom_bodyid])
        self.pad = np.array([m.geom(g).name.endswith("_elastomer") for g in range(m.ngeom)])
        self.obj = np.array([m.body(int(b)).name.startswith("obj") for b in m.geom_bodyid])
        self.depth, self.is_pad, self.raw, self.limited, self.bad = [], [], [], [], 0
        env.step = self

    def __call__(self, action):
        out = self.step(action)
        env = self.env
        self.raw.append(env.reading["force_raw"][env.reading["valid"]].numpy())
        limited = getattr(env, "arm_limited", None)  # older env code: the flange-sensor rule it used
        if limited is None and getattr(env.cfg, "arm_force_limit", None):
            limited = env.flange_force().norm(dim=1) > env.cfg.arm_force_limit
        self.limited.append(float(limited.float().mean()) if limited is not None else 0.0)
        self.bad += int(out[3].get("bad", torch.zeros(1)).sum())
        for d in env.sim.datas:
            for c in d.contact[:d.ncon]:
                g0, g1 = int(c.geom[0]), int(c.geom[1])
                h = g0 if self.hand[g0] else g1 if self.hand[g1] else -1
                if h >= 0 and self.obj[g1 if h == g0 else g0]:
                    self.depth.append(-c.dist * 1000), self.is_pad.append(self.pad[h])
        return out

    def summary(self) -> dict:
        d, p, raw = np.array(self.depth), np.array(self.is_pad, bool), np.concatenate(self.raw or [np.zeros(0)])
        share = lambda f: round(float((raw > f).mean()), 4) if len(raw) else None  # noqa: E731
        return {"pads": stats(d[p]) if len(d) else None, "rigid": stats(d[~p]) if len(d) else None,
                "pad_readings": int(len(raw)), "pad_force>30N": share(30), "pad_force>50N": share(50),
                "arm_limited_share": round(float(np.mean(self.limited)), 4), "bad_world_steps": self.bad}


def explorer_run(opts: dict, steps: int, worlds: int = 32) -> dict:
    """The scripted explorer for `steps` in `worlds` CPU worlds with env options `opts`."""
    c = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    c.sim, c.bank_size, c.task = "cpu", 64, "collect"
    for k, v in opts.items():
        c[k] = v
    env = BinEnv(c, worlds, history=30, device="cpu", seed=0)
    probe, ex, obs = Probe(env), Explorer(env, seed=0), env.reset()
    for _ in range(steps):
        obs, *_ = env.step(ex.act(obs))
    env.sim.pool.shutdown()
    return probe.summary()


def policy_run(run: Path, iters: int, opts: dict) -> dict:
    """A run's latest checkpoint policy acting in 32 CPU worlds for `iters` rollouts (run config + `opts`)."""
    from tacfind.train.stages import parse_stages
    from tacfind.train.trainer import Trainer
    cfg = OmegaConf.merge(OmegaConf.load(run / "config.yaml"), OmegaConf.from_dotlist(
        ["n_envs=32", "env.sim=cpu", "device=cpu", "env.render.field.enabled=false"]
        + [f"env.{k}={v}" for k, v in opts.items()]))
    cfg.init_from, cfg.gpus, cfg.wandb.enabled, cfg.live_port, cfg.resume = str(run / "ckpt/latest.pt"), None, False, \
        None, None
    tr = Trainer(cfg, None)
    probe, stage = Probe(tr.env), parse_stages(cfg.train, tr.model, cfg.optim)[0]
    for _ in range(iters):
        tr.collect(stage, 0)
    tr.close()
    return probe.summary()


def lift_run(objects: list[str] | None, variant: str = "pinch") -> dict:
    """Scripted lift with grasp `variant` (2 trials per object), soft vs stiff contacts: successes and the largest net external
    contact force on the hand during the hold (what the arm compliance would see), N."""
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.randomize.enabled = False
    lv = OmegaConf.load(REPO / "configs" / "diagnostics" / "lift_variants.yaml")
    lib = build_library(cfg.objects, REPO / cfg.assets)
    idx = [i for i in split_indices(cfg.objects, "train").tolist() if objects is None or lib[i].family in objects]
    out = {}
    for contact in ("soft", "stiff"):
        cfg.contact, res = contact, {}
        for i in idx:
            trial = LiftTrial(cfg, lib[i])
            m = trial.m
            hand = {g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith("hand/")}
            peak = [0.0]

            def watch(phase, trial=trial, hand=hand, peak=peak):
                if phase == 4:  # the hold
                    f, f6 = np.zeros(3), np.zeros(6)
                    for k, c in enumerate(trial.d.contact[:trial.d.ncon]):
                        if (int(c.geom[0]) in hand) != (int(c.geom[1]) in hand):
                            mujoco.mj_contactForce(trial.m, trial.d, k, f6)
                            f += (1 if int(c.geom[1]) in hand else -1) * c.frame.reshape(3, 3).T @ f6[:3]
                    peak[0] = max(peak[0], float(np.linalg.norm(f)))

            ok = sum(trial.run(np.random.default_rng([1, i, k]), **variant_args(cfg, lv, lv.variants[variant]),
                               on_step=watch)["success"] for k in range(2))
            res[lib[i].family] = {"lifted": f"{ok}/2", "hold_net_force_max_n": round(peak[0], 1)}
        out[contact] = res
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=("toggles", "policy", "lifts"))
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--objects", default="")
    ap.add_argument("--variant", default="pinch")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.mode == "toggles":
        res = {"today": explorer_run({}, args.steps)}
        for k, v in PRESET.items():
            res[k] = explorer_run({k: v}, args.steps)
            print(k, json.dumps(res[k]), flush=True)
        res["preset"] = explorer_run(PRESET, args.steps)
    elif args.mode == "policy":
        res = {"today": policy_run(args.run, args.iters, {}), "preset": policy_run(args.run, args.iters, PRESET)}
    else:
        res = lift_run(args.objects.split(",") if args.objects else None, args.variant)
    name = args.mode if args.mode != "lifts" else f"lifts_{args.variant}"
    (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
