"""Numbers, figure and film of check 4 (`prior_grasps.py`) from its `trials.json`.

    MUJOCO_GL=osmesa python -m tacfind.diagnostics.prior_grasps_report --run <dir> --config <v39 config.yaml> \
        --out runs/reports/human_prior [--sanity <n>]
Writes `grasps.json`, `grasps.webp` and `grasps.mp4` (6 sequences where both the human pose and the prior's hold, 4
where at least one fails, three views each); `--sanity n` only films the first n sequences to `sanity.mp4`.
"""

import argparse
import json
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tacfind.diagnostics.prior_grasps import SETS, scene
from tacfind.diagnostics.prior_grasps_sim import T_CLOSE, T_WAIT, held, lift_height, upright
from tacfind.envs.render import VideoRecorder
from tacfind.proc import set_title

LIMITS = (0.01, 0.03, 0.05)  # m
LABEL = {("human", 0.3): "human pose", ("prior", 0.3): "after the prior", ("one_shape_wide", 0.3): "one fixed shape",
         ("random_prior", 0.3): "random prior pose", ("human", 0.0): "human pose,\nno squeeze",
         ("prior", 0.0): "after the prior,\nno squeeze"}
SIZE, EVERY, FPS, STILL = (320, 300), 12, 25, 20  # view, simulation steps per frame, 1/s, frames held at the end


def share(x: np.ndarray, rng: np.random.Generator) -> dict:
    """Mean of the booleans x (N,), its n and 95 % interval (bootstrap over sequences)."""
    if not len(x):
        return {"n": 0}
    means = rng.choice(x.astype(float), (10_000, len(x))).mean(1)
    return {"n": len(x), "share": round(float(x.mean()), 3),
            "ci95": np.percentile(means, [2.5, 97.5]).round(3).tolist()}


def table(rows: list[dict], rng: np.random.Generator) -> dict:
    """Shares held of trials at the three limits without the skipped ones; at 3 cm also with a skip as a failure."""
    ran = [t for t in rows if not t["skip"]]
    out = {f"held_{round(100 * r)}cm": share(np.array([held(t, r) for t in ran]), rng) for r in LIMITS}
    out |= {"held_3cm_skips_fail": share(np.array([held(t) for t in rows]), rng), "skipped": len(rows) - len(ran)}
    why = {"moved_and_touched": 0, "lost": 0, "still_but_too_few_parts": 0}
    for t in ran:
        if not held(t):
            touched = held(t | {"moved": 0.0})
            why["still_but_too_few_parts" if t["moved"] < 0.03 else "moved_and_touched" if touched else "lost"] += 1
    keys = ("back", "digits_release", "weld_drift", "moved", "turned", "start_depth_pads")
    return out | {"failures": why, "median": {k: float(np.median([t[k] for t in ran])) for k in keys if ran},
                  "unstable": sum(t["unstable"] for t in ran)}


def paired(a: list[dict], b: list[dict], rng: np.random.Generator) -> dict:
    """A against B on the sequences where both ran, 3 cm rule."""
    x = np.array([(held(s), held(t)) for s, t in zip(a, b) if not (s["skip"] or t["skip"])])
    diff = x[:, 1].astype(float) - x[:, 0]
    boot = rng.choice(diff, (10_000, len(diff))).mean(1)
    return {"n": len(x), "both": int(x.all(1).sum()), "only_human": int((x[:, 0] & ~x[:, 1]).sum()),
            "only_prior": int((~x[:, 0] & x[:, 1]).sum()), "neither": int((~x.any(1)).sum()),
            "prior_minus_human": round(float(diff.mean()), 3),
            "ci95": np.percentile(boot, [2.5, 97.5]).round(3).tolist()}


def numbers(run: dict) -> dict:
    """Everything of `grasps.json`."""
    rng, seqs = np.random.default_rng(0), run["sequences"]
    by = {c: [t for t in run["trials"] if (t["condition"], t["squeeze"]) == c] for c in SETS}
    pick = lambda c, keep: [t for t, s in zip(by[c], seqs) if keep(s)]  # noqa: E731
    name = lambda c: f"{c[0]}_{c[1]}"  # noqa: E731
    a, b = SETS[:2]
    groups = {"people_1_8": lambda s: not s["heldout_person"], "people_9_10": lambda s: s["heldout_person"]}
    common = {s["name"] for i, s in enumerate(seqs) if not any(by[c][i]["skip"] for c in LABEL)}
    mm = lambda x: {f"p{p}": round(1e3 * float(np.percentile(x, p)), 1) for p in (5, 50, 95)}  # noqa: E731
    median = lambda own, k: round(1e3 * float(np.median([s[k] for s in own])), 1)  # noqa: E731
    objects = {}
    for o in run["info"]["objects"]:
        own = [s for s in seqs if s["object"] == o]
        objects[o] = {"registration_mm": {k: round(1e3 * v, 2) for k, v in run["info"]["objects"][o].items()},
                      "sequences": len(own)}
        if own:
            objects[o] |= {"fingertip_to_surface_median_mm": median(own, "tip_surface"),
                           "palm_fit_tips_median_mm": median(own, "fit_tips"),
                           **{name(c): table(pick(c, lambda s: s["object"] == o), rng) for c in SETS}}
    return {**run["info"], "conditions": {name(c): table(by[c], rng) for c in SETS},
            "conditions_where_all_ran": {name(c): table(pick(c, lambda s: s["name"] in common), rng) for c in SETS},
            "paired": {f"squeeze_{sq}": paired(by["human", sq], by["prior", sq], rng) for sq in (0.3, 0.0)},
            **{g: {name(c): table(pick(c, k), rng) for c in SETS}
               | {"paired": paired(pick(a, k), pick(b, k), rng)} for g, k in groups.items()},
            "placement_mm": {k: mm([s[k] for s in seqs]) for k in ("fit_rms", "fit_tips")},
            "prior_tip_error_mm": mm([s["prior_tip_error"] for s in seqs]),
            "outside_z3": sum(s["z_max"] > 3 for s in seqs),
            "dropped_by_build_filter": sum(not s["kept_by_build"] for s in seqs),
            "lift_at_moment_mm": mm([s["height"] for s in seqs]), "per_object": objects}


def figure(res: dict, path: Path) -> None:
    """Bars: share held (3 cm) with its interval and n, for the conditions of `LABEL` (`one_shape` hardly ever ran)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(12, 6.5))
    for i, c in enumerate(LABEL):
        x = res["conditions"][f"{c[0]}_{c[1]}"]["held_3cm"]
        y, (lo, hi) = 100 * x["share"], 100 * np.array(x["ci95"])
        ax.bar(i, y, width=0.65, color="#2a6fb0" if i < 2 else "#9aa5b1" if i < 4 else "#8fbbe0")
        ax.errorbar(i, y, [[y - lo], [hi - y]], color="#222222", capsize=6, lw=2)
        ax.text(i, hi + 2, f"{y:.0f} %", ha="center", fontsize=19, fontweight="bold")
    n = [res["conditions"][f"{c}_{squeeze}"]["held_3cm"]["n"] for c, squeeze in LABEL]
    ax.set_xticks(range(len(LABEL)), [f"{v}\nn = {k}" for v, k in zip(LABEL.values(), n)], fontsize=14)
    ax.set_ylim(0, 105), ax.set_ylabel("objects held after a 20 cm lift, %", fontsize=16)
    ax.tick_params(axis="y", labelsize=14), ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def cameras(r_palm: np.ndarray) -> list[tuple]:
    """(looking direction, distance m, follows the hand) of the overview, the side view and the close-up."""
    x, y, z = r_palm.T
    close = -(0.75 * x + 0.65 * y)
    side = np.array([y[0], y[1], 0.0]) if np.hypot(*y[:2]) > 0.3 else np.array([z[0], z[1], 0.0])
    return [(np.array([-0.7, -0.5, -0.45]), 0.8, False), (-side / np.linalg.norm(side) - [0, 0, 0.1], 0.65, True),
            (np.append(close[:2], min(close[2], -0.15)), 0.4, True)]  # never from under the floor


def caption(frame: np.ndarray, line: str) -> np.ndarray:
    """The frame (H, W, 3) with one line of large text above it: (H + 34, W, 3)."""
    img = Image.new("RGB", (frame.shape[1], frame.shape[0] + 34), (25, 30, 40))
    img.paste(Image.fromarray(frame), (0, 34))
    ImageDraw.Draw(img).text((12, 4), line, fill=(255, 255, 255), font=ImageFont.load_default(size=21))
    return np.asarray(img)


def film(task: tuple[Path, dict, list[str]]) -> list[np.ndarray]:
    """Frames of one sequence: the human pose above the prior's (squeeze 0.3), three views each, `EVERY` steps apart."""
    set_title("prior_grasps_film")
    config, s, lines = task
    sim, rows = scene(config, s["object"], True), []
    m, d, r_obj = sim.m, sim.d, upright(np.asarray(s["up"]))
    r_palm, cam = r_obj @ np.asarray(s["r_palm"]), mujoco.MjvCamera()
    centre = 0.5 * r_obj @ (np.asarray(s["t_palm"]) + np.asarray(s["r_palm"]) @ [0.03, 0, 0.1])
    with mujoco.Renderer(m, SIZE[1], SIZE[0]) as rnd:
        for (condition, squeeze), line in zip(SETS[:2], lines):
            frames = []

            def shot(k: int) -> None:
                if k % EVERY:
                    return
                up = lift_height(k * m.opt.timestep - T_CLOSE - T_WAIT)
                d.mocap_pos[0] = [0, 0, -0.17 - up]
                mujoco.mj_kinematics(m, d)
                views = []
                for look, dist, follow in cameras(r_palm):
                    look = look / np.linalg.norm(look)
                    cam.lookat[:], cam.distance = centre - [0, 0, 0 if follow else up - 0.08], dist
                    cam.azimuth = np.degrees(np.arctan2(look[1], look[0]))
                    cam.elevation = np.degrees(np.arcsin(look[2]))
                    rnd.update_scene(d, cam)
                    views.append(rnd.render().copy())
                frames.append(caption(np.concatenate(views, 1), line))

            at = [np.asarray(s[k]) for k in ("r_palm", "t_palm", "up")]
            sim.run(*at, np.asarray(s["q"][condition]), squeeze, shot)
            rows.append(frames + frames[-1:] * STILL)
    return [np.concatenate(x) for x in zip(*rows)]


def clips(run: dict, sanity: int | None) -> list[tuple[dict, list[str]]]:
    """Sequences of the film with a line per condition: 6 where A and B hold, 4 where one or both fail (2 where only the
    human pose holds, 2 where neither does), drawn at random over different objects."""
    a, b = ([t for t in run["trials"] if (t["condition"], t["squeeze"]) == c] for c in SETS[:2])
    rows = [(s, x, y) for s, x, y in zip(run["sequences"], a, b) if not (x["skip"] or y["skip"])]
    moved = lambda t: f" (moved {100 * t['moved']:.1f} cm)" if t["moved"] < 1 else " (fell)"  # noqa: E731
    word = lambda t: ("HELD" if held(t) else "FAILED") + moved(t)  # noqa: E731
    text = lambda s, x, y: [f"{s['object'].replace('_', ' ')}, {n}: {word(t)}"  # noqa: E731
                            for n, t in (("human pose", x), ("after the prior", y))]
    if sanity:
        return [(s, text(s, x, y)) for s, x, y in rows[:sanity]]
    rng, out, used = np.random.default_rng(0), [], set()
    for want, n in (((True, True), 6), ((True, False), 2), ((False, False), 2)):
        found = [rows[i] for i in rng.permutation(len(rows)) if (held(rows[i][1]), held(rows[i][2])) == want]
        for s, x, y in found:
            if n and s["object"] not in used:
                out.append((s, text(s, x, y)))
                used.add(s["object"])
                n -= 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("run", "config", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--sanity", type=int)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run = json.loads((args.run / "trials.json").read_text())
    if not args.sanity:
        res = numbers(run)
        (args.out / "grasps.json").write_text(json.dumps(res, indent=1))
        figure(res, args.out / "grasps.webp")
    todo = [(args.config, s, lines) for s, lines in clips(run, args.sanity)]
    with get_context("spawn").Pool(min(10, len(todo))) as pool:
        parts = pool.map(film, todo, chunksize=1)
    video = VideoRecorder(args.out / ("sanity.mp4" if args.sanity else "grasps.mp4"), FPS)
    for frame in (f for part in parts for f in part):
        video.add(frame)
    print(video.save(), len(video.frames) / FPS, "s", [t[2] for t in todo], flush=True)


if __name__ == "__main__":
    main()
