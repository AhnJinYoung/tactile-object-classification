"""Touch recordings for the softness experiment: roll out the scripted explorer or a trained policy (the trainer's own
`collect`) and keep, per control step and world, the tactile and proprioceptive signals, the true servo torques, the
pad forces and the rigidity of the part under each pad (`info["tip_rig"]`, softness on). Used for the press
measurement of an existing behaviour and for the decodability check (`soft_decode.py`).

    python -m tacfind.diagnostics.soft_touch <out.npz> [--run <run dir>] [--actor explorer|policy] [--iters I]
        [overrides ...]

Without --run the config is composed from `configs/` with the overrides (e.g. `+experiment=blind_pinch_lift_gso`).
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tacfind.envs.bin_env import N_ARM
from tacfind.proc import set_title
from tacfind.train.stages import Stage
from tacfind.train.trainer import Trainer

REPO = Path(__file__).resolve().parents[2]


def snapshot(env, info: dict) -> dict[str, torch.Tensor]:
    """The signals of one control step (N worlds), float16 on the CPU except labels."""
    sim, r = env.sim, env.reading
    q, qd = sim.qpos[:, env.qadr[N_ARM:]], sim.qvel[:, env.vadr[N_ARM:]]
    tgt = env.q_target[:, N_ARM:]
    tau = env.hand_tau(tgt, q, qd)  # true servo torque (no sensor noise), N m
    out = {"wrench_tip": r["wrench_tip"].flatten(1), "point_tip": r["point_tip"].flatten(1),
           "normal_tip": r["normal_tip"].flatten(1), "valid": r["valid"].float(), "hand_q": q, "hand_qd": qd,
           "hand_target": tgt, "hand_tau": tau, "pad_force": r["force"] * r["valid"]}
    out = {k: v.half().cpu() for k, v in out.items()}
    out["tip_rig"] = info.get("tip_rig", torch.full_like(r["force"], -1.0)).cpu()
    out["tip_obj"], out["first"] = info["tip_obj"].cpu(), env.t.eq(1).cpu()
    return out


def record(tr: Trainer, actor: str, iters: int, video: Path | None = None,
           world: int = 0) -> dict[str, np.ndarray]:
    """Roll out `iters` x T steps with `actor`; returns {signal: (steps, N, ...)}. `video`: also a multi-view clip of
    world `world` over the whole recording (the training videos' views)."""
    rows, env, step = [], tr.env, tr.env.step

    def wrapped(action):
        obs, reward, done, info = step(action)
        rows.append(snapshot(env, info))
        return obs, reward, done, info

    env.step = wrapped
    stage = Stage("record", actor, 0, [], {}, 0.0, 1, tr.cfg.perceive_chunk)
    tr.model.set_trainable([])
    tr.deterministic, tr.recompute, tr.augment, tr.clip = False, (False, False), False, None
    if video is not None:
        from types import SimpleNamespace

        from tacfind.train.viz import Clip
        tr.clip = Clip(env, world, video, iters * tr.T)
        tr.log = SimpleNamespace(video=lambda path, steps: print(f"video: {path}"))  # _finish_clip's only use
    with torch.no_grad():
        for it in range(iters):
            tr.collect(stage, it)
    env.step = step
    return {k: torch.stack([r[k] for r in rows]).numpy() for k in rows[0]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("--run", type=Path, help="trained run directory (its config.yaml and ckpt)")
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--actor", choices=["policy", "explorer"], default="explorer")
    ap.add_argument("--iters", type=int, default=20, help="rollouts of rollout_steps control steps")
    ap.add_argument("--video", type=int, default=None, help="world index: also a multi-view clip <out>.mp4")
    ap.add_argument("overrides", nargs="*")
    a, extra = ap.parse_known_args()
    a.overrides += extra
    set_title(f"soft_touch_{a.actor}")
    if a.run:
        cfg = OmegaConf.merge(OmegaConf.load(a.run / "config.yaml"), OmegaConf.from_dotlist(a.overrides))
        cfg.init_from, cfg.init_only = str(a.run / "ckpt" / f"{a.ckpt}.pt"), None
        for k in ("from_blind", "reset_log_std", "floor_log_std"):
            if k in cfg.policy:
                cfg.policy[k] = None
    else:
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            cfg = compose("config", a.overrides)
    torch.set_num_threads(int(cfg.env.n_threads))
    tr = Trainer(cfg, None)
    data = record(tr, a.actor, a.iters, None if a.video is None else a.out.with_suffix(".mp4"), a.video or 0)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, dt=cfg.env.timestep * cfg.env.substeps,
                        tau_scale=tr.env.hand_tau.scale.cpu().numpy(),
                        joints=np.array(tr.env.hand_tau.names), **data)
    print(f"{a.out}: {len(data['valid'])} steps x {data['valid'].shape[1]} worlds")


if __name__ == "__main__":
    main()
