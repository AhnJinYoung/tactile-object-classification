"""Watch one simulated bin world at real time: drive it in the browser, or see a trained run act in a desktop window.

    python scripts/view.py                              # GPU server: MuJoCo Warp, 4 worlds, port 8080
    python scripts/view.py sim=cpu --worlds 2           # laptop / no GPU: CPU reference backend
    python scripts/view.py --port 8090 label=binary n_slots=3   # key=value: overrides of configs/env/bin.yaml
    python scripts/view.py --run runs/<run dir>         # desktop window: the run's newest checkpoint acts

Browser (MuJoCo Studio): open the printed URL; from a laptop, first open the printed SSH tunnel (-C compresses the
model download, about 180 MB raw, mostly the meshes; choosing another world loads the page again with that world's
objects). The page offers: world choice, reset, driver (explorer | manual | hold), the viewer's own pause / step /
speed buttons, Controls sliders (editing one switches the world to manual), Ctrl + mouse drag to push bodies,
read-outs and contact overlays. It has no authentication, so it listens on 127.0.0.1 only: users of this machine and
of an SSH tunnel to it can watch and control the simulation, the network cannot.

--run <run dir> opens MuJoCo's own window on this machine's desktop (no server, no port). It builds the env of that
run (its newest resolved config) and drives every world with the mean action of the newest of ckpt/latest.pt and
ckpt/last.pt, looked for again every 30 s, so it also follows a run that is training. It runs on the CPU (env.sim=cpu,
a physics thread per world, at most env.n_threads=4) beside a training that owns the GPU, with normal starts (no
pregrasp ones); episodes restart by themselves. Overrides are those of the whole config:
    python scripts/view.py --run <run dir> --worlds 1 --split heldout env.n_threads=2
"""

import argparse
import getpass
import os
import socket
import sys
import time
from pathlib import Path

if any(a.split("=")[0] == "--run" for a in sys.argv[1:]):  # a window, whatever the shell exports for the trainings
    os.environ["MUJOCO_GL"] = "glfw"  # these must precede the mujoco import
    os.environ.pop("PYOPENGL_PLATFORM", None)
    os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "x11")  # on a Wayland desktop through Xwayland

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tacfind.envs import BinEnv  # noqa: E402
from tacfind.envs.explorer import Explorer  # noqa: E402
from tacfind.viz import LiveViewer  # noqa: E402
from tacfind.viz.run_policy import RunPolicy, run_config  # noqa: E402
from tacfind.viz.window import KEYS, WindowViewer  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FRAME = 1 / 60  # display period, s (the state stream runs at about 60 Hz)


def reset_world(env: BinEnv, obs: dict, w: int) -> None:
    """Start a new episode in world w only; `obs` is updated in place."""
    mask = torch.zeros(env.n, dtype=torch.bool, device=env.device)
    mask[w] = True
    first = obs["first"] | mask  # restarts the explorer's state machine and the policy's history for that world
    obs.update(env.reset_worlds(mask) | {"first": first})


def run(env: BinEnv, viewer: LiveViewer | WindowViewer, drivers: dict, seconds: float = 0.0) -> None:
    """Real-time loop: sync the viewer at ~60 Hz, step the env at 20 Hz x the requested speed, until the viewer
    closes or `seconds` (0 = forever) have passed.

    Args:
        drivers: batched drivers by name, `obs -> (N, 28)` actions; the first drives every world not overridden.
    """
    dt = env.cfg.timestep * env.cfg.substeps
    default = next(iter(drivers))
    obs = env.reset()
    budget, t0 = 0.0, time.monotonic()
    last = report = t0
    n_steps = n_frames = 0
    while viewer.running() and not (seconds and time.monotonic() - t0 > seconds):
        tick = time.monotonic()
        cmd = viewer.sync()
        for w in dict.fromkeys(cmd.resets):
            reset_world(env, obs, w)
        if cmd.paused:
            budget, n = 0.0, cmd.steps
        else:  # sim time owed; capped so a slow step never builds a backlog
            budget = min(budget + (tick - last) * cmd.speed / 100, 2 * dt)
            n = int(budget // dt)
            budget -= n * dt
        last = tick
        for _ in range(n):
            actions = {name: fn(obs) for name, fn in drivers.items() if name in (default, cmd.driver)}
            viewer.drive(actions)
            obs, _, _, _ = env.step(actions[default])
            n_steps += 1
        n_frames += 1
        if tick - report > 5:
            print(f"[view] world {cmd.world} driver {cmd.driver} paused {cmd.paused}: {n_frames / (tick - report):.0f}"
                  f" frames/s, real-time factor {n_steps * dt / (tick - report):.2f}", flush=True)
            report, n_steps, n_frames = tick, 0, 0
        time.sleep(max(0.0, FRAME - (time.monotonic() - tick)))


def watch(*args) -> None:
    """`run` until the viewer closes or Ctrl+C."""
    try:
        run(*args)
    except KeyboardInterrupt:
        print("\n[view] stopped", flush=True)


def explorer_env(args: argparse.Namespace) -> tuple[BinEnv, dict]:
    """Env of configs/env/bin.yaml + overrides, driven by the scripted explorer."""
    cfg = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    cfg.bank_size = args.bank
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist([o.removeprefix("env.") for o in args.overrides]))
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if cfg.sim == "warp" and device == "cpu":
        print("[view] MuJoCo Warp on the CPU is far slower than real time; pass sim=cpu without a GPU", flush=True)
    print(f"[view] building {args.worlds} worlds ({cfg.sim} on {device}, bank {cfg.bank_size}) ...", flush=True)
    env = BinEnv(cfg, args.worlds, args.history, device, args.seed, args.split)
    return env, {"explorer": Explorer(env, args.seed).act}


def run_policy(args: argparse.Namespace) -> RunPolicy:
    """Env and policy of the run directory `args.run`, on the CPU unless --device names a GPU."""
    device = "cpu" if args.device == "auto" else args.device
    cfg = run_config(args.run, [f"device={device}", f"env.sim={'cpu' if device == 'cpu' else 'warp'}",
                                "env.n_threads=4", f"env.bank_size={args.bank}", f"seed={args.seed}", *args.overrides])
    torch.set_num_threads(1)  # a few worlds: more threads only spin (4x the CPU time, no faster)
    print(f"[view] building {args.worlds} worlds of {args.run.resolve().name} ({cfg.env.sim} on {cfg.device}) ...",
          flush=True)
    return RunPolicy(args.run, cfg, args.split, args.worlds)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("overrides", nargs="*", help="key=value overrides of the env config (configs/env/bin.yaml); with "
                    "--run, of the run's whole config (env.<key>=value)")
    ap.add_argument("--run", type=Path, help="run directory: its newest checkpoint acts, shown in a desktop window")
    ap.add_argument("--worlds", type=int, help="number of simulated worlds (default 4; with --run 2)")
    ap.add_argument("--port", type=int, default=8080, help="browser: HTTP port (0: first free port from 8080)")
    ap.add_argument("--device", default="auto", help="simulation device: auto (with --run: cpu) | cuda | cuda:1 | cpu")
    ap.add_argument("--bank", type=int, default=64, help="settled start states built at start-up (env bank_size)")
    ap.add_argument("--history", type=int, default=30, help="H, steps of contact memory behind the coverage label "
                    "(with --run: the run's own)")
    ap.add_argument("--split", default="train", choices=["train", "heldout"], help="object library split")
    ap.add_argument("--seed", type=int, default=0, help="chooses the objects of every world and the episodes")
    ap.add_argument("--seconds", type=float, default=0.0, help="stop after this many seconds (0: run until Ctrl+C)")
    args = ap.parse_args()
    args.worlds = args.worlds or (2 if args.run else 4)

    if args.run:
        policy = run_policy(args)
        with WindowViewer(policy.env, "policy", policy.status) as viewer:
            print(f"[view] keys: {KEYS}", flush=True)
            watch(policy.env, viewer, {"policy": policy.act}, args.seconds)
        return
    env, drivers = explorer_env(args)
    with LiveViewer(env, tuple(drivers), args.port) as viewer:
        port = viewer.port
        print(f"\n[view] open http://localhost:{port}/ in a browser. From another machine, first run there:\n"
              f"         ssh -N -C -L {port}:localhost:{port} {getpass.getuser()}@{socket.getfqdn()}\n"
              f"       It listens on 127.0.0.1 only: the network cannot reach it.\n", flush=True)
        watch(env, viewer, drivers, args.seconds)


if __name__ == "__main__":
    main()
