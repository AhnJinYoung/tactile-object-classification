"""Settings preview of a training config before its real start: a multi-view video of a few reset scenes under random
actions and under the scripted explorer, with the reward terms and contact flags drawn under the views, and a sanity
table (throughput and GPU memory at the configured number of worlds, sizes, reward ranges, scene statistics).

Not part of the training pipeline: a check of scene layout, hand pose, object scale and reward firing.
    python -m tacfind.viz.preview +experiment=collector [--scenes 4] [--random-s 5] [--explorer-s 12] [overrides]
Writes runs/dev/collector_preview/{preview_random,preview_explorer}.mp4 and sanity.json.
"""

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from tacfind.envs.bin_env import REPO, BinEnv  # noqa: E402
from tacfind.envs.explorer import scripted  # noqa: E402
from tacfind.envs.render import WorldRenderer, caption  # noqa: E402
from tacfind.envs.scene import ROBOT  # noqa: E402
from tacfind.proc import set_title  # noqa: E402
from tacfind.train.logger import RunLogger  # noqa: E402
from tacfind.train.stages import parse_stages  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402

COLORS = {"r/sense": (90, 200, 255), "r/grab": (255, 120, 90), "r/lift": (120, 230, 120)}


def device_used_gb(dev: torch.device) -> float | None:
    """Memory in use on the whole device (Warp allocates outside torch's allocator), GB."""
    if dev.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(dev)
    return (total - free) / 1e9


def traces(width: int, hist: dict[str, list[float]], scale: dict[str, float], height: int = 46) -> np.ndarray:
    """Strip (height, width, 3) with one line per reward term over the clip so far, each scaled to its weight."""
    img = Image.new("RGB", (width, height), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    for k, vals in hist.items():
        if len(vals) > 1:
            xs = np.linspace(8, width - 8, len(vals)) if len(vals) > width else 8 + np.arange(len(vals)) * 4.0
            ys = height - 4 - (height - 8) * np.clip(np.asarray(vals) / max(scale[k], 1e-9), 0, 1)
            draw.line(list(zip(xs.tolist(), ys.tolist())), fill=COLORS[k], width=2)
        draw.text((width - 90, 4 + 12 * list(hist).index(k)), k[2:], fill=COLORS[k])
    return np.asarray(img)


def record(env: BinEnv, act, steps: int, scenes: int, out: Path, label: str, seed: int) -> dict:
    """Reset with `seed`, drive every world with `act(obs)` for `steps` and write worlds 0..scenes-1 one after the
    other into `out` (tiled views, caption, reward traces). Returns per-scene event counts."""
    env.gen.manual_seed(seed)  # the same scenes for every actor
    obs, renderer = env.reset(), WorldRenderer(env, list(vars(env.cfg.render.views)))
    names = [[env.split_objects[int(env.world_objs[i, j])].name for j, ok in
              zip(env.active[i].tolist(), env.slot_valid[i].tolist()) if ok]
             for i in range(scenes)]
    c, dt = env.cfg.collect, env.cfg.timestep * env.cfg.substeps
    scale = {"r/sense": c.w_sense, "r/grab": c.w_grab, "r/lift": c.w_lift}
    tmp = [out.with_name(f"{out.stem}_{i}.mp4") for i in range(scenes)]
    writers = [imageio.get_writer(p, fps=1 / dt, macro_block_size=1) for p in tmp]
    hist = [{k: [] for k in scale} for _ in range(scenes)]
    events = [dict.fromkeys(["sense", "grab", "success", "reset"], 0) for _ in range(scenes)]
    for t in range(steps):
        obs, reward, done, info = env.step(act(obs))
        for i in range(scenes):
            for k in scale:
                hist[i][k].append(float(info[k][i]))
            for k in ("sense", "grab", "success"):
                events[i][k] += int(info[k][i])
            events[i]["reset"] += int(done[i])
            frame = renderer(i)
            pads = "".join("TIMRP"[k] if info["tip_obj"][i, k] >= 0 else "." for k in range(5))
            lines = [f"{label}  scene {i}  t {(t + 1) * dt:5.2f} s  objects ({len(names[i])}): {', '.join(names[i])}",
                     "  ".join(f"{k[2:]} {float(info[k][i]):.3f}" for k in info if k.startswith("r/"))
                     + f"  reward {float(reward[i]):.3f}  pads {pads}  sense {bool(info['sense'][i])}  grab "
                     f"{bool(info['grab'][i])}  success {bool(info['success'][i])}  reset {bool(done[i])}"]
            writers[i].append_data(np.concatenate([caption(frame, lines), traces(frame.shape[1], hist[i], scale)]))
    for w in writers:
        w.close()
    with imageio.get_writer(out, fps=1 / dt, macro_block_size=1) as w:  # the scenes one after the other
        for p in tmp:
            for frame in imageio.get_reader(p):
                w.append_data(frame)
            p.unlink()
    renderer.close()
    return {"scenes": names, "events": events}


def start_check(env: BinEnv, resets: int = 5) -> dict:
    """Fresh resets of every world: tcp start height range and worlds whose robot touches an object at the start."""
    robot = torch.as_tensor(env.mjm.geom_contype == ROBOT, device=env.device)
    obj = torch.as_tensor([env.mjm.body(int(b)).name.startswith("obj") for b in env.mjm.geom_bodyid],
                          device=env.device)
    z, hit = [], 0
    for _ in range(resets):
        env.reset()
        c = env.sim.contacts()
        g = c["geom"]
        pair = c["valid"] & ((robot[g[:, 0]] & obj[g[:, 1]]) | (robot[g[:, 1]] & obj[g[:, 0]]))
        hit += int(torch.zeros(env.n, dtype=torch.bool, device=env.device).index_fill_(0, c["world"][pair], True)
                   .sum())
        z.append(env.sim.site_xpos[:, env.tcp_site, 2])
    z = torch.cat(z)
    return {"resets": resets * env.n, "robot_object_contact_at_start": hit, "tcp_start_z_min": float(z.min()),
            "tcp_start_z_max": float(z.max()), "tcp_home_z": float(env.tcp_home[2])}


def sanity(env: BinEnv, steps: int) -> dict:
    """Random actions on every world: env steps/s, device memory, reward term ranges, event rates."""
    dev, n = env.device, env.n
    gen = torch.Generator(dev).manual_seed(0)
    env.reset()
    sums, lo, hi, t0 = {}, {}, {}, 0.0
    ever = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in ("sense", "grab", "success")}
    for t in range(steps + 5):
        if t == 5:  # the first steps compile / warm up
            torch.cuda.synchronize(dev) if dev.type == "cuda" else None
            t0 = time.time()
        _, reward, done, info = env.step(torch.rand(n, env.n_arm + env.n_hand, generator=gen, device=dev) * 2 - 1)
        for k in ever:
            ever[k] |= info[k]
        for k in [k for k in info if k.startswith("r/")] + ["sense", "grab", "success"]:
            v = info[k].float()
            sums[k] = sums.get(k, 0.0) + v.mean()
            lo[k], hi[k] = torch.minimum(lo.get(k, v.min()), v.min()), torch.maximum(hi.get(k, v.max()), v.max())
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    rate = n * steps / (time.time() - t0)
    return {"env_steps_per_s_random": rate, "device_mem_gb": device_used_gb(dev),
            "terms": {k: {"mean": float(sums[k]) / (steps + 5), "min": float(lo[k]), "max": float(hi[k])}
                      for k in sums}, "worlds_ever": {k: int(v.sum()) for k, v in ever.items()},
            "health": env.sim.health()}


def iteration_timing(tr: Trainer, iters: int) -> dict:
    """`iters` training iterations of the first stage (collect + update), weights discarded: wall time of the last
    one, rollout steps/s with the networks acting, and peak memory."""
    stage = parse_stages(tr.cfg.train, tr.model, tr.cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    opt = torch.optim.Adam(params, lr=stage.lr)
    for it in range(iters):
        t0 = time.time()
        tr.collect(stage, it)
        t1 = time.time()
        upd = tr.update(stage, opt, params)
        if tr.dev.type == "cuda":
            torch.cuda.synchronize(tr.dev)
        t2 = time.time()
    return {"iter_s": t2 - t0, "rollout_s": t1 - t0, "update_s": t2 - t1, "steps_per_iter": tr.N * tr.T,
            "rollout_steps_per_s": tr.N * tr.T / (t1 - t0), "train_steps_per_s": tr.N * tr.T / (t2 - t0),
            "ppo_epochs": float(upd.get("ppo/epochs", 0)), "device_mem_gb": device_used_gb(tr.dev),
            "torch_peak_gb": torch.cuda.max_memory_allocated(tr.dev) / 1e9 if tr.dev.type == "cuda" else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scenes", type=int, default=4)
    ap.add_argument("--random-s", type=float, default=5.0)
    ap.add_argument("--explorer-s", type=float, default=12.0)
    ap.add_argument("--sanity-steps", type=int, default=100)
    ap.add_argument("--timing-iters", type=int, default=2, help="training iterations timed (0 = none)")
    ap.add_argument("--out", default=str(REPO / "runs" / "dev" / "collector_preview"))
    ap.add_argument("overrides", nargs="*", help="config overrides, e.g. +experiment=collector n_envs=4096")
    args = ap.parse_args()
    set_title("preview")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [*args.overrides, f"runs_dir={out / 'timing'}", "live_port=null"])
    t0 = time.time()
    tr = Trainer(cfg, RunLogger(cfg))  # its env serves the timing, the sanity table and the videos
    env, n_obj = tr.env, tr.env.bank_valid.sum(1)
    report = {"n_envs": cfg.n_envs, "device": str(env.device), "construct_s": time.time() - t0,
              "device_mem_gb_after_build": device_used_gb(env.device), "obs_dim": env.spec.obs_dim,
              "act_dim": env.spec.act_dim, "priv_dim": env.spec.priv_dim, "n_objects": len(env.lib_ids),
              "bank_size": len(env.bank_pose),
              "bank_objects_per_world": torch.bincount(n_obj, minlength=env.k + 1).tolist()}
    report["timing"] = iteration_timing(tr, args.timing_iters) if args.timing_iters else None
    report["start"] = start_check(env)
    report |= sanity(env, args.sanity_steps)
    print(json.dumps(report, indent=1), flush=True)
    dt = cfg.env.timestep * cfg.env.substeps
    g = torch.Generator(env.device).manual_seed(1)
    report["random"] = record(env, lambda o: torch.rand(env.n, env.n_arm + env.n_hand, generator=g, device=env.device) * 2 - 1,
                              round(args.random_s / dt), args.scenes, out / "preview_random.mp4", "random", 7)
    report["explorer"] = record(env, scripted(env, cfg.seed).act, round(args.explorer_s / dt), args.scenes,
                                out / "preview_explorer.mp4", "explorer", 7)
    (out / "sanity.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("random", "explorer")}, indent=1))
    tr.log.close("done")
    tr.close()


if __name__ == "__main__":
    main()
