"""GPU smoke test: world-count sweep, host-core data point, multi-GPU scaling proxy and the wall time of a long run.

    python scripts/smoketest.py --gpus 0          # sweep + core points on GPU 0
    python scripts/smoketest.py --gpus 0,1        # also the scaling proxy on GPUs 0 and 1 (both must be idle)
    python scripts/smoketest.py --scaling-only --n-envs 16384 --gpus 0,1,2,3   # only the scaling proxy, 1..4 GPUs
    python scripts/smoketest.py --profile --n-envs 4096 --gpus 0                  # only a GPU kernel profile
    python scripts/smoketest.py --dry-cpu         # no GPU: parse the config, build a tiny CPU env, one iteration
Settings: `configs/diagnostics/gpu_smoketest.yaml`. Each measurement is `python -m tacfind.train.bench` in its own
capped process (`scripts/capped.py`). A GPU with another process or memory in use is refused (and the reason
printed); while the machine is short of RAM or saturated the test waits. The scaling proxy runs k = 1, 2, ... N
independent trainings at once, one per GPU: the upper bound of data-parallel k-GPU training before gradient
synchronisation, not a real multi-GPU mode. Results: <out>/results.json and <out>/table.md.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from capped import capped_argv, capped_env, set_slice_caps, systemd_ok  # noqa: E402
from launch import refused  # noqa: E402

from tacfind.proc import set_title  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def wait_for_room(c) -> None:
    """Block while the machine has too little available RAM or too much load (checked every minute)."""
    while True:
        avail = int(next(l for l in Path("/proc/meminfo").read_text().splitlines()
                         if l.startswith("MemAvailable")).split()[1]) / 2**20
        load, cores = os.getloadavg()[0], os.cpu_count()
        if avail >= c.min_avail_ram_gb and load <= c.max_load_per_core * cores:
            print(f"  machine: load {load:.0f} / {cores} cores, {avail:.0f} GB RAM available", flush=True)
            return
        print(f"  waiting: load {load:.0f} / {cores} cores, {avail:.0f} GB RAM available", flush=True)
        time.sleep(60)


def start(c, out: Path, tag: str, gpu: int | None, cpus: int, overrides: list[str], extra: list[str], systemd: bool):
    """Start one measurement process; returns (process, json path, log path)."""
    path, log = out / f"{tag}.json", out / f"{tag}.log"
    argv = [sys.executable, "-m", "tacfind.train.bench", str(path), "--preset", c.preset, "--iters", str(c.iters),
            "--split", str(c.split_iters), *extra, *overrides]
    env = capped_env(cpus) | {"WANDB_MODE": "disabled"}
    if gpu is not None:
        env |= {"CUDA_VISIBLE_DEVICES": str(gpu), "MUJOCO_GL": "egl", "MUJOCO_EGL_DEVICE_ID": str(gpu)}
    proc = subprocess.Popen(capped_argv(argv, cpus, c.mem_gb, "tacfind", "gpu-smoketest", systemd), cwd=REPO, env=env,
                            stdout=open(log, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    print(f"  [start] {tag} on {'gpu ' + str(gpu) if gpu is not None else 'cpu'}, {cpus} cores", flush=True)
    return proc, path, log


def finish(c, job) -> dict:
    """Wait for a measurement; its json, or {"error": last log lines} on failure or time-out."""
    proc, path, log = job
    try:
        code = proc.wait(c.timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = "timeout"
    if code == 0 and path.is_file():
        return json.loads(path.read_text())
    return {"error": f"exit {code}: " + " | ".join(log.read_text().splitlines()[-4:])}


def estimate(r: dict, cfg) -> dict:
    """Wall time of `target_steps` env steps at a measured setting, with the video / curves cost of the preset."""
    steps_per_iter = r["n_envs"] * r["rollout_steps"]
    iters = math.ceil(cfg.target_steps / steps_per_iter)
    v = r.get("video") or {}
    period = cfg.viz_every * math.ceil(v.get("iterations_per_video", 1) / cfg.viz_every)  # a clip spans iterations
    viz = iters / period * v.get("extra_s_per_video", 0.0) + iters / cfg.viz_every * v.get("curves_s", 0.0)
    return {"iterations": iters, "ppo_updates": iters, "train_h": iters * r["iter_s"] / 3600, "viz_h": viz / 3600,
            "total_h": (iters * r["iter_s"] + viz) / 3600}


def scaling(c, gpus: list[int], n: int, out: Path, systemd: bool) -> dict:
    """k = 1 .. len(gpus) independent measurements started together on gpus[:k] at n_envs = n.

    Returns:
        {k: {"procs": {gpu: measurement}, "total_steps_per_s", "min_frac_of_solo" (slowest process / k = 1)}}.
    """
    res, solo = {}, None
    for k in range(1, len(gpus) + 1):
        if refused(gpus[:k], c.idle_max_mem_mb):
            print(f"GPUs {gpus[:k]} are no longer all idle: scaling stopped", flush=True)
            break
        wait_for_room(c)
        jobs = [start(c, out, f"scale{k}_gpu{g}", g, c.cpus, [f"n_envs={n}"], ["--split", "0"], systemd)
                for g in gpus[:k]]
        procs = {g: finish(c, j) for g, j in zip(gpus[:k], jobs)}
        rates = [r["iter_steps_per_s"] for r in procs.values() if "error" not in r]
        solo = solo or (rates[0] if rates else None)
        res[k] = {"procs": procs, "total_steps_per_s": sum(rates),
                  "min_frac_of_solo": min(rates) / solo if rates and solo else None}
        print(f"  {k} GPU(s): total {sum(rates):.0f} steps/s, per process "
              + ", ".join(f"{x:.0f}" for x in rates), flush=True)
        if len(rates) < k:
            break
    return res


def pick_best(sweep: dict, within: float) -> int | None:
    """The smallest world count whose steps/s is within `within` (fraction) of the best one, without overflow: more
    PPO updates per env step at nearly the same throughput."""
    ok = {n: r["iter_steps_per_s"] for n, r in sweep.items() if "error" not in r and not r["health"]["overflow"]}
    return min(n for n, v in ok.items() if v >= (1 - within) * max(ok.values())) if ok else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpus", default="", help="comma-separated GPU indices (the first one runs the sweep)")
    ap.add_argument("--dry-cpu", action="store_true", help="CPU only: tiny env, one iteration, no GPU check")
    ap.add_argument("--scaling-only", action="store_true", help="only the scaling proxy at --n-envs")
    ap.add_argument("--n-envs", type=int, default=None,
                    help="worlds per process: skips the sweep (and sets --scaling-only / --profile)")
    ap.add_argument("--profile", action="store_true", help="only a GPU kernel profile at --n-envs on the first GPU")
    args = ap.parse_args()
    set_title("gpu_smoketest")
    c = OmegaConf.load(REPO / "configs" / "diagnostics" / "gpu_smoketest.yaml")
    out = REPO / c.out / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    systemd = systemd_ok()
    if systemd and not set_slice_caps("tacfind", c.total_cpus, c.total_mem_gb):
        print("warning: could not set the slice caps (per-process caps still apply)", flush=True)
    print(f"caps: {c.cpus} cores / {c.mem_gb} GB per process via {'systemd scope' if systemd else 'taskset'}; "
          f"results in {out}", flush=True)
    if args.dry_cpu:
        r = finish(c, start(c, out, "dry_cpu", None, min(c.cpus, 4), ["device=cpu", "env.sim=cpu", "n_envs=4",
                   "env.bank_size=4", "rollout_steps=4", "optim.batch_size.ppo=8"], [], systemd))
        print(json.dumps(r, indent=1))
        sys.exit(0 if "error" not in r else 1)
    gpus = [int(g) for g in args.gpus.split(",") if g != ""]
    bad = refused(gpus, c.idle_max_mem_mb)
    for g, why in bad.items():
        print(f"refusing GPU {g}: {why}", flush=True)
    gpus = [g for g in gpus if g not in bad]
    if not gpus:
        sys.exit("no idle GPU given")
    if c.cpus * len(gpus) > c.total_cpus:
        sys.exit(f"{c.cpus} cores x {len(gpus)} processes exceed total_cpus {c.total_cpus}")
    res = {"config": OmegaConf.to_container(c), "gpus": gpus, "refused": bad, "sweep": {}, "cpu_points": {}}
    if args.profile:
        r = finish(c, start(c, out, f"profile_{args.n_envs}", gpus[0], c.cpus, [f"n_envs={args.n_envs}"],
                            ["--profile", "--iters", "1", "--split", "0"], systemd))
        (out / "results.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: r.get(k) for k in ("error", "health", "profile")}, indent=1), flush=True)
        return
    if args.scaling_only:
        if not args.n_envs:
            sys.exit("--scaling-only needs --n-envs")
        res["best_n_envs"] = args.n_envs
        res["scaling"] = scaling(c, gpus, args.n_envs, out, systemd)
        write_results(res, out)
        return
    prev = None

    def run(tag: str, gpu: int, n: int, cpus: int, extra: tuple = ()) -> dict:
        wait_for_room(c)
        return finish(c, start(c, out, tag, gpu, cpus, [f"n_envs={n}"], list(extra), systemd))

    for n in [] if args.n_envs else c.n_envs:
        if refused([gpus[0]], c.idle_max_mem_mb):
            print(f"GPU {gpus[0]} is no longer idle: sweep stopped", flush=True)
            break
        r = res["sweep"][n] = run(f"sweep_{n}", gpus[0], n, c.cpus)
        print(f"  n_envs {n}: " + (r["error"] if "error" in r else f"{r['iter_steps_per_s']:.0f} steps/s, "
              f"{r['device_used_gb']:.1f} GB, overflow {r['health']['overflow']}"), flush=True)
        if "error" in r:
            break
        if prev is not None and r["iter_steps_per_s"] < (1 + c.min_gain) * prev:
            break
        prev = r["iter_steps_per_s"]
    best = args.n_envs or pick_best(res["sweep"], c.best_within)
    if best is None:
        sys.exit("no successful measurement")
    res["best_n_envs"] = best
    res["cpu_points"] = {p: res["sweep"][best] if p == c.cpus and best in res["sweep"] else
                         run(f"cpus{p}_{best}", gpus[0], best, p, ("--split", "0")) for p in c.cpu_points}
    res["video"] = run(f"video_{best}", gpus[0], best, c.cpus, ["--video", "--split", "0", "--iters", "1"])
    if len(gpus) >= 2:
        res["scaling"] = scaling(c, gpus, best, out, systemd)
    write_results(res, out)


def write_results(res: dict, out: Path) -> None:
    """results.json and table.md (sweep, core points, scaling proxy, estimates for target_steps)."""
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        pre = compose("config", [f"+experiment={res['config']['preset']}"])
    cfg = OmegaConf.create({"target_steps": res["config"]["target_steps"], "viz_every": pre.viz_every})
    video = res.get("video") if "error" not in res.get("video", {"error": 1}) else {}
    rows = ["| setting | n_envs | rollout steps/s | update s | iteration steps/s | GPU GB | overflow | CPU cores used "
            "| est. h |", "|---|---|---|---|---|---|---|---|---|"]
    named = [(f"sweep {n}", r) for n, r in res["sweep"].items()] + [(f"{p} cores", r) for p, r in
             res["cpu_points"].items()]
    for k, sc in res.get("scaling", {}).items():
        named += [(f"{k} GPU(s): gpu {g}", r) for g, r in sc["procs"].items()]
    for name, r in named:
        if "error" in r:
            rows.append(f"| {name} | | error: {r['error'][:80]} | | | | | | |")
            continue
        r["estimate"] = estimate(r | {"video": video.get("video")}, cfg)
        upd = sum(r["update_s"]) / len(r["update_s"])
        rows.append(f"| {name} | {r['n_envs']} | {r['rollout_steps_per_s']:.0f} | {upd:.2f}"
                    f" | {r['iter_steps_per_s']:.0f} | {r['device_used_gb']:.1f} | {r['health']['overflow']} | "
                    f"{r.get('cpu_cores_used', float('nan')):.1f} | {r['estimate']['total_h']:.2f} |")
    rows += ["", "| GPUs (independent processes: an upper bound) | total steps/s | slowest / solo | est. h |",
             "|---|---|---|---|"]
    for k, sc in res.get("scaling", {}).items():
        ok = [r for r in sc["procs"].values() if "error" not in r]
        if ok and sc["total_steps_per_s"]:
            sc["estimate"] = estimate(ok[0] | {"video": video.get("video"),
                                               "iter_s": ok[0]["n_envs"] * ok[0]["rollout_steps"]
                                               / sc["total_steps_per_s"]}, cfg)
            rows.append(f"| {k} | {sc['total_steps_per_s']:.0f} | {sc['min_frac_of_solo']:.2f} | "
                        f"{sc['estimate']['total_h']:.2f} |")
    (out / "results.json").write_text(json.dumps(res, indent=1))
    (out / "table.md").write_text(f"target {cfg.target_steps:.0e} env steps, videos every {cfg.viz_every} "
                                  "iterations included\n\n" + "\n".join(rows) + "\n")
    print("\n".join(rows), flush=True)


if __name__ == "__main__":
    main()
