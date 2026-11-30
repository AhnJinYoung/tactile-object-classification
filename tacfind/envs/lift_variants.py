"""Scripted lift of every YCB catalogue object with a small set of grasp variants (CPU MuJoCo, privileged).

Not part of the training pipeline: a diagnostic of which objects the hand can lift at all, for choosing the object
set. Variants are defined in `configs/diagnostics/lift_variants.yaml`; each trial is `grasp_check.LiftTrial.run`.
    python -m tacfind.envs.lift_variants [--workers 4] [--only apple,mug]   # writes runs/dev/objects/lift.json
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from tacfind.envs import ycb
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.grasp_check import LiftTrial
from tacfind.envs.objects import catalogue_object
from tacfind.proc import set_title

VARIANTS = REPO / "configs" / "diagnostics" / "lift_variants.yaml"
OUT = REPO / "runs" / "dev" / "objects" / "lift.json"


def variant_args(env, lv, variant: dict) -> dict:
    """Keyword arguments of `LiftTrial.run` for one variant (see the variants file for the fields)."""
    ex = env.explorer
    close = np.asarray(ex.close, float)
    pre = np.asarray(ex.open, float) if variant.get("pre", "pinch") == "open" else ex.grasp_pre * close
    close = close.copy()
    close[list(lv.flex_joints)] += variant.get("wrap", 0.0)
    shift = np.asarray(ex.grasp_shift, float) + [0.0, 0.0, variant.get("shift_up", 0.0)]
    return dict(pre=pre, close=close, tilt=ex.grasp_tilt, shift=shift, align=variant.get("align", False))


def lift_object(job: tuple) -> dict:
    """All variants on one object (worker). job: (env config, variants config, catalogue name).

    Returns:
        {name, variants: {variant: {successes, trials, max_height_m (per trial), penetration_m ([pads, rigid links]
        per successful trial), yaw (per trial)}}, best (variant with the most successes, file order on ties), hold:
        {variant, qpos, penetration_m} of the best variant's first success or None}; or {name, error} when the mesh
        does not load.
    """
    env, lv, name = job
    obj = catalogue_object(env.objects, name, REPO / env.assets)
    if obj is None:
        return {"name": name, "error": "mesh missing or broken"}
    trial, out, holds = LiftTrial(env, obj), {}, {}
    index = list(ycb.CATALOGUE).index(name)
    for v, (vname, variant) in enumerate(lv.variants.items()):
        rng, args = np.random.default_rng([lv.seed, index, v]), variant_args(env, lv, variant)
        res = [trial.run(rng, **args) for _ in range(lv.trials)]
        ok = [r for r in res if r["success"]]
        out[vname] = {"successes": len(ok), "trials": lv.trials,
                      "max_height_m": [round(r["max_height"], 4) for r in res],
                      "penetration_m": [[round(x, 5) for x in r["penetration"]] for r in ok],
                      "yaw": [round(r["yaw"], 3) for r in res]}
        if ok:
            holds[vname] = {"variant": vname, "qpos": ok[0]["qpos"], "penetration_m": ok[0]["penetration"]}
    best = max(out, key=lambda k: out[k]["successes"])  # first variant in file order among the best
    return {"name": name, "variants": out, "best": best, "hold": holds.get(best)}


def verdict(entry: dict, lv) -> dict:
    """Grasp status of one lift entry: {status: grabbable | sometimes | not lifted | mesh missing, variant, successes,
    trials, pad_depth_mm / link_depth_mm (deepest contact of the best variant's successful holds into the soft pads /
    the rigid links), nonphysical (rigid links deeper than `max_penetration`)}."""
    if "error" in entry:
        return {"status": "mesh missing", "variant": None, "successes": 0, "trials": 0, "nonphysical": False}
    best = entry["variants"][entry["best"]]
    k = best["successes"]
    status = "grabbable" if 3 * k >= 2 * best["trials"] else "sometimes" if k else "not lifted"
    pad, rigid = np.max(best["penetration_m"], 0) if k else (0.0, 0.0)
    return {"status": status, "variant": entry["best"] if k else None, "successes": k, "trials": best["trials"],
            "pad_depth_mm": 1000 * float(pad), "link_depth_mm": 1000 * float(rigid),
            "nonphysical": bool(rigid > lv.max_penetration)}


def run_catalogue(env, lv, names: list[str], workers: int, out: Path = OUT) -> Path:
    """Lift every named object with every variant in `workers` processes; merges into an existing `out` file."""
    data = json.loads(out.read_text()) if out.is_file() else {"objects": {}}
    data.update(variants=OmegaConf.to_container(lv.variants), trials=lv.trials, seed=lv.seed,
                max_penetration_m=lv.max_penetration, finger_gains=env.finger_gains)
    with Pool(workers) as pool:
        for entry in pool.imap_unordered(lift_object, [(env, lv, n) for n in names]):
            data["objects"][entry["name"]] = entry
            v = verdict(entry, lv)
            print(f"  {entry['name']:24s} {v['status']:11s} {v['successes']}/{v['trials']} {v['variant']}", flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--only", default="", help="comma-separated catalogue names (default: all)")
    args = parser.parse_args()
    set_title("lift_variants")
    env = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    env.randomize.enabled = False
    lv = OmegaConf.load(VARIANTS)
    print(f"wrote {run_catalogue(env, lv, args.only.split(',') if args.only else list(ycb.CATALOGUE), args.workers)}")
