"""Pre-launch check of a training run: what its worlds look like, rendered from exactly the run's configuration (the
env of data-parallel worker 0: same overrides, same seed), before the run starts.

Not part of the training pipeline. Writes to `--out`: grid.png (many worlds right after reset, overview camera),
grid.mp4 (the same worlds under random actions), worlds.mp4 (4 worlds one after the other in three views with the
sense / grab / lift traces, `preview.record`) and settings.txt (the run's settings, object sets of every worker).
    MUJOCO_GL=egl python -m tacfind.viz.prelaunch --out DIR [--grid 25] [--steps-per-s X] +experiment=... gpus=[...]
"""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from PIL import Image  # noqa: E402

from tacfind.envs.bin_env import REPO, BinEnv  # noqa: E402
from tacfind.envs.object_sets import draw_sets  # noqa: E402
from tacfind.envs.render import WorldRenderer, caption  # noqa: E402
from tacfind.proc import proc_title, run_label, set_title  # noqa: E402
from tacfind.viz.preview import record  # noqa: E402


def grid_frame(renderer: WorldRenderer, env: BinEnv, worlds: int, tile: tuple[int, int]) -> np.ndarray:
    """Worlds 0..worlds-1 from the overview camera, tiled in a square grid, each labelled with its object set."""
    side = math.ceil(math.sqrt(worlds))
    out = np.zeros((side * tile[1], side * tile[0], 3), np.uint8)
    for i in range(worlds):
        img = Image.fromarray(renderer(i)).resize(tile)
        label = f"world {i}  set {int(env.world_set[i])}  objects {int(env.slot_valid[i].sum())}"
        img = caption(np.asarray(img), [label])
        img = np.asarray(Image.fromarray(img).resize(tile))
        r, c = divmod(i, side)
        out[r * tile[1]:(r + 1) * tile[1], c * tile[0]:(c + 1) * tile[0]] = img
    return out


def settings_text(cfg, env: BinEnv, steps_per_s: float | None) -> str:
    """One page: the run's settings and the object sets of every worker."""
    gpus = list(cfg.gpus or [0])
    stage = next(iter(cfg.train.stages.values()))
    per_iter = cfg.n_envs * cfg.rollout_steps * len(gpus)
    total = per_iter * stage.iters
    c, e = cfg.env.collect, cfg.env
    names = [o.family for o in env.split_objects]
    lines = [f"run: {run_label(cfg)}  (process title {proc_title(cfg)}<suffix>, every worker)",
             f"GPUs: {gpus}  ({len(gpus)} data-parallel workers, gradients averaged every minibatch)",
             f"worlds: {cfg.n_envs} per GPU, {cfg.n_envs * len(gpus)} in total; rollout {cfg.rollout_steps} steps",
             f"iterations: {stage.iters} x {per_iter} env steps = {total / 1e6:.1f} M global env steps",
             f"PPO: lr {stage.lr}, epochs {stage.get('epochs', cfg.optim.epochs)}, minibatch "
             f"{stage.get('batch_size', cfg.optim.batch_size.ppo)} samples per worker, clip {cfg.ppo.clip}, "
             f"target_kl {cfg.ppo.target_kl}, gamma {cfg.ppo.gamma}, lambda {cfg.ppo.lam}",
             f"reward per step: sense {c.w_sense}, grab {c.w_grab} (thumb + another pad on one object for "
             f"{c.grab_time} s, lowest point {c.held_clearance} m above the table), lift {c.w_lift} x min(h / "
             f"{c.lift_height} m, 1)",
             f"episode: success = held object >= {c.lift_height} m for {c.hold_time} s, else time-out {e.timeout} s; "
             f"objects per world {e.n_active[0]}-{e.n_active[1]} of the world's set of {env.k}",
             f"start pose: random={e.start.random} (tcp over the zone, height between home and {e.start.clearance} m "
             "above the tallest object, home orientation)",
             f"videos + curves every {cfg.viz_every} iterations ({cfg.viz_steps} steps per clip, from iteration 0), "
             f"checkpoint every {cfg.ckpt_every} iterations and at the end",
             f"caps per worker: {cfg.worker_caps.cpus} cores / {cfg.worker_caps.mem_gb} GB; all our jobs "
             f"{cfg.worker_caps.total_cpus} cores / {cfg.worker_caps.total_mem_gb} GB",
             f"W&B: {'on' if cfg.wandb.enabled else 'off'}"]
    if steps_per_s:
        lines.append(f"measured {steps_per_s:.0f} global env steps/s -> about {total / steps_per_s / 3600:.1f} h")
    n_sets = len(env.object_sets)
    for rank in range(len(gpus)):
        sets = draw_sets(len(names), env.k, n_sets, cfg.seed + rank)
        lines.append(f"worker {rank} object sets (world i holds set i mod {n_sets}):")
        lines += [f"  set {v}: {', '.join(names[o] for o in s)}" for v, s in enumerate(sets)]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--grid", type=int, default=25, help="worlds in the grid")
    ap.add_argument("--seconds", type=float, default=5.0, help="random-action time of the videos, s")
    ap.add_argument("--steps-per-s", type=float, default=None, help="measured global env steps/s (wall time)")
    ap.add_argument("overrides", nargs="*", help="the run's overrides, e.g. +experiment=collector gpus=[0,1,2,3]")
    args = ap.parse_args()
    set_title("env_preview")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", args.overrides)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = BinEnv(cfg.env, cfg.n_envs, cfg.history, device, cfg.seed, "train")  # worker 0: seed + rank 0
    (out / "settings.txt").write_text(settings_text(cfg, env, args.steps_per_s) + "\nresolved config:\n"
                                      + OmegaConf.to_yaml(cfg))
    dt, gen = cfg.env.timestep * cfg.env.substeps, torch.Generator(env.device).manual_seed(1)
    env.gen.manual_seed(7)
    env.reset()
    renderer, tile = WorldRenderer(env, ["overview"]), (320, 240)
    Image.fromarray(grid_frame(renderer, env, args.grid, tile)).save(out / "grid.png")
    with imageio.get_writer(out / "grid.mp4", fps=1 / dt, macro_block_size=1) as w:
        for _ in range(round(args.seconds / dt)):
            env.step(torch.rand(env.n, 28, generator=gen, device=env.device) * 2 - 1)
            w.append_data(grid_frame(renderer, env, args.grid, tile))
    renderer.close()
    act = lambda o: torch.rand(env.n, 28, generator=gen, device=env.device) * 2 - 1  # noqa: E731
    report = record(env, act, round(args.seconds / dt), 4, out / "worlds.mp4", "random", 7)
    print(open(out / "settings.txt").read().split("\nresolved config:")[0], report, flush=True)


if __name__ == "__main__":
    main()
