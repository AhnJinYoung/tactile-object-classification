"""Field-view video (`tacfind/envs/field.py`) of a run's worlds, standalone: random actions, or the policy of a
checkpoint acting deterministically (its run directory's config, so the env is that run's).

Not part of the training pipeline (the trainer records field videos itself when `render.field.enabled`).
    MUJOCO_GL=egl python -m tacfind.viz.field_video --out DIR [--ckpt RUN_DIR_OR_PT] [--seconds 10] [overrides]
Writes DIR/field_<random|ckpt name>.mp4 and a still .png of its middle frame.
"""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tacfind.envs.bin_env import REPO, BinEnv  # noqa: E402
from tacfind.envs.field import FieldRenderer  # noqa: E402
from tacfind.envs.render import caption  # noqa: E402
from tacfind.proc import set_title  # noqa: E402
from tacfind.train.stages import parse_stages  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402


def run_config(ckpt: Path | None, overrides: list[str]):
    """The checkpoint's run config (its run directory's config.yaml) plus overrides, or the composed config."""
    if ckpt is None:
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            return compose("config", overrides)
    run = ckpt if ckpt.is_dir() else ckpt.parents[1]
    cfg = OmegaConf.merge(OmegaConf.load(run / "config.yaml"), OmegaConf.from_dotlist(overrides))
    cfg.init_from, cfg.gpus, cfg.wandb.enabled, cfg.live_port = str(ckpt), None, False, None
    return cfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", type=Path, default=None, help="run directory (-> ckpt/last.pt) or checkpoint file")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--n-envs", type=int, default=64, help="worlds simulated (the first `render.field.cells` shown)")
    ap.add_argument("overrides", nargs="*")
    args = ap.parse_args()
    set_title("field_view")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = run_config(args.ckpt, [*args.overrides, f"n_envs={args.n_envs}"])
    dt = cfg.env.timestep * cfg.env.substeps
    steps = round(args.seconds / dt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.ckpt is None:  # random actions
        env = BinEnv(cfg.env, cfg.n_envs, cfg.history, device, cfg.seed)
        env.reset()
        act = lambda: env.step(torch.rand(env.n, 28, device=env.device) * 2 - 1)  # noqa: E731
        label = "random actions"
    else:  # the checkpoint's policy, deterministic, through the trainer's own rollout
        cfg.device = device
        tr = Trainer(cfg, None)
        tr.deterministic, env = True, tr.env
        stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
        label = f"policy {args.ckpt}"
    field, frames = FieldRenderer(env), []
    step = env.step

    def step_and_render(action):
        result = step(action)
        frames.append(caption(field(), [f"{label}  t {len(frames) * dt:5.2f} s  worlds 0-{field.cells - 1}"]))
        return result

    env.step = step_and_render
    if args.ckpt is None:
        for _ in range(steps):
            act()
    else:
        for _ in range(math.ceil(steps / cfg.rollout_steps)):
            tr.collect(stage, 0)
    name = "field_random" if args.ckpt is None else f"field_{args.ckpt.stem}"
    imageio.mimwrite(out / f"{name}.mp4", frames, fps=1 / dt, macro_block_size=1)
    imageio.imwrite(out / f"{name}.png", frames[len(frames) // 2])
    field.close()
    print(f"wrote {out / name}.mp4 ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    main()
