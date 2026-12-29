"""Do random poses of the human hand prior look like poses people use? Distance to the nearest human pose.

    MUJOCO_GL=osmesa python -m tacfind.diagnostics.prior_distance --poses <poses.npz> --fit <cache.npz> --out <dir>
Checks `data/human/hand_code.pt` (`tacfind/human/build.py`; <poses.npz> and <cache.npz> are its inputs, the cache is
made if missing). Reference: the retargeted poses of the training people. Writes distance.json, distance.webp
(cumulative shares) and distance_poses.webp (example poses beside their nearest human pose).
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tacfind.envs.bin_env import N_ARM, REPO  # noqa: E402
from tacfind.envs.scene import FINGERS, HAND  # noqa: E402
from tacfind.human.build import MAX_OVERLAP, MAX_TIP, VAL, overlap  # noqa: E402
from tacfind.human.hand_code import HandCode  # noqa: E402
from tacfind.human.retarget import TIPS, HandFK, hand_model, retarget  # noqa: E402

REACH, NEAR_MM = 3.0, 10.0  # largest |z| per dimension the policy can ask for; "close to a human pose", mm
GROUPS = {"normal": ("random poses of the prior", "#257de0", "-"),  # label, colour, line style
          "reach": ("random over the policy's full range", "#f47230", "-"),
          "new people": ("real poses of new people", "#00b894", "-"),
          "shuffled": ("human joints, shuffled", "#f2a600", "--"),
          "any": ("any pose in the joint limits", "#555555", ":")}


def human_poses(poses: Path, fit: Path, fk: HandFK) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """The poses `build.py` trains on, retargeted as there (or read from its cache `fit`).

    Returns:
        joint angles (T, 22), rad, after its frame filter; person (T,); counts and fit error to compare with the
        provenance of the hand code.
    """
    z = np.load(poses, allow_pickle=False)
    person = torch.as_tensor(z["person"])
    if not fit.exists():
        seq, frame = torch.as_tensor(z["seq"]), torch.as_tensor(z["frame"])
        follows = (seq.diff() == 0) & (frame.diff() == 1)
        q, err = retarget(torch.as_tensor(z["joints"]), torch.as_tensor(z["right"]), person, follows, fk)
        np.savez(fit, q=q, err=err, deep=overlap(q))
    c = np.load(fit, allow_pickle=False)
    good = torch.as_tensor((c["deep"] <= MAX_OVERLAP) & (c["err"].max(1) <= MAX_TIP))
    data = {"frames": len(good), "frames_kept": int(good.sum()), "fit_tip_mm": round(1e3 * float(c["err"].mean()), 4)}
    return torch.as_tensor(c["q"])[good], person[good], data


def queries(code: HandCode, ref: torch.Tensor, new: torch.Tensor, n: int, gen: torch.Generator) -> dict:
    """{group: (n, 22) joint angles, rad}; ref (R, 22), new (V, 22): poses of the training and of the held-out people.
    `new people` has at most V poses (drawn without repeats)."""
    cube = torch.rand(n, code.dim, generator=gen)
    rows = torch.randint(len(ref), (n, ref.shape[1]), generator=gen)
    return {"normal": code.decode(torch.randn(n, code.dim, generator=gen)),
            "reach": code.decode(REACH * (2 * cube - 1)),
            "new people": new[torch.randperm(len(new), generator=gen)[:n]],
            "shuffled": ref.gather(0, rows),
            "any": code.lo + torch.rand(n, ref.shape[1], generator=gen) * (code.hi - code.lo)}


def nearest(q: torch.Tensor, ref: torch.Tensor, fk: HandFK, chunk: int = 250) -> dict[str, torch.Tensor]:
    """Nearest reference pose of every query by two measures; q (N, 22), ref (R, 22), rad.

    Returns:
        tip (N,): mean distance of the five fingertips in the palm frame, mm; index (N,): that reference pose;
        finger (N, 5): its distance per fingertip, mm; rms (N,): smallest rms joint difference, rad (own neighbour).
    """
    tips, ref_tips = (1e3 * fk.points(x)[0][:, list(TIPS)] for x in (q, ref))
    exact = {"compute_mode": "donot_use_mm_for_euclid_dist"}  # the fast way loses the small distances in float32
    tip, index, rms = [], [], []
    for a, b in zip(tips.split(chunk), q.split(chunk)):
        d = sum(torch.cdist(a[:, f], ref_tips[:, f], **exact) for f in range(5)) / 5
        best = d.min(1)
        tip.append(best.values), index.append(best.indices)
        rms.append(torch.cdist(b, ref, **exact).amin(1) / q.shape[1] ** 0.5)
    index = torch.cat(index)
    return {"tip": torch.cat(tip), "index": index, "finger": (tips - ref_tips[index]).norm(dim=-1),
            "rms": torch.cat(rms)}


def spread(x: torch.Tensor, digits: int) -> dict[str, float]:
    """Median, 90 %, 95 % and maximum of x (N,)."""
    return {k: round(float(x.quantile(p)), digits) for k, p in (("p50", 0.5), ("p90", 0.9), ("p95", 0.95), ("max", 1))}


def summary(r: dict[str, torch.Tensor]) -> dict:
    """The numbers of one group from its `nearest` result."""
    return {"n": len(r["tip"]), "tip_mm": spread(r["tip"], 2),
            "share_within_10mm": round(float((r["tip"] <= NEAR_MM).float().mean()), 4), "rms_rad": spread(r["rms"], 4),
            "finger_mm": {f: spread(r["finger"][:, i], 2) for i, f in enumerate(FINGERS)}}


def draw_shares(path: Path, results: dict[str, dict]) -> None:
    """Cumulative share of the poses against the distance to the nearest human pose, one line per group."""
    plt.rcParams.update({"font.size": 17, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(13, 8.5))
    for k, r in results.items():
        x = r["tip"].sort().values.numpy()
        label, color, style = GROUPS[k]
        ax.plot(x, 100 * np.arange(1, len(x) + 1) / len(x), style, color=color, lw=3,
                label=f"{label} (median {np.median(x):.1f} mm)")
    ax.axvline(NEAR_MM, color="#999999", lw=1)
    ax.set(xlim=(0, None), ylim=(0, 101), xlabel="mean fingertip distance to the nearest human pose, mm",
           ylabel="share of poses, %")
    ax.grid(color="#e7e7e7")
    ax.legend(loc="lower center", bbox_to_anchor=(0.46, 1.0), ncol=2, fontsize=15, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def render(q: torch.Tensor, height: int = 320, width: int = 420) -> np.ndarray:
    """The hand alone in poses q (N, 22), rad, fingers up, seen facing the palm | from the thumb
    side -> (N, height, 2 width, 3)."""
    m, cfg = hand_model()
    d, adr = mujoco.MjData(m), m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[adr[:N_ARM]] = cfg.arm_home
    for g in range(m.ngeom):
        if not m.body(int(m.geom_bodyid[g])).name.startswith(HAND):
            m.geom_rgba[g], m.geom_matid[g] = 0, -1
    root, cam, out = m.body(f"{HAND}right_hand_C_MC").id, mujoco.MjvCamera(), []
    with mujoco.Renderer(m, height, width) as rnd:
        for x in q:
            d.qpos[adr[N_ARM:]] = x.numpy()
            mujoco.mj_forward(m, d)
            r, views = d.xmat[root].reshape(3, 3), []
            for vx, vy in ((-1.0, 0.0), (-0.6, -0.8)):  # looking direction in the palm frame, as in build.contact_sheet
                look = r @ np.array([vx, vy, 0.0])
                cam.lookat[:], cam.distance = d.xpos[root] + r @ np.array([0.03, 0.0, 0.105]), 0.33
                cam.azimuth, cam.elevation = np.degrees(np.arctan2(look[1], look[0])), np.degrees(np.arcsin(look[2]))
                rnd.update_scene(d, cam)
                views.append(rnd.render()[::-1, ::-1])  # the arm's hand points down: turned to fingers up
            out.append(np.concatenate(views, 1))
    return np.stack(out)


def draw_poses(path: Path, shown: list[dict], pose: torch.Tensor, near: torch.Tensor) -> None:
    """One row per pose of `shown` (group, at, tip_mm): the pose (left) and its nearest human pose (right), two views
    each. pose, near: (R, 22) rad."""
    left, right = render(pose), render(near)
    fig, axs = plt.subplots(len(shown), 2, figsize=(14, 3.2 * len(shown)))
    for row, s, a, b in zip(axs, shown, left, right):
        titles = f"{GROUPS[s['group']][0]}, {s['at']}: {s['tip_mm']:.1f} mm", "its nearest human pose"
        for ax, img, title in zip(row, (a, b), titles):
            ax.imshow(img)
            ax.set_title(title, fontsize=17)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def examples(group: str, r: dict[str, torch.Tensor]) -> list[dict]:
    """The poses at the median, the 95 % and the largest distance of a group."""
    order, last = r["tip"].argsort().tolist(), len(r["tip"]) - 1
    rows = [(at, order[round(p * last)]) for at, p in (("median", 0.5), ("95 %", 0.95), ("largest", 1.0))]
    return [{"group": group, "at": at, "row": i, "tip_mm": round(float(r["tip"][i]), 2),
             "finger_mm": dict(zip(FINGERS, [round(x, 1) for x in r["finger"][i].tolist()]))} for at, i in rows]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poses", type=Path, required=True)
    ap.add_argument("--fit", type=Path, required=True, help="cache of the retargeted poses (written if missing)")
    ap.add_argument("--code", type=Path, default=REPO / "data/human/hand_code.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5000, help="poses per group")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fk, code = HandFK(hand_model()[0]), HandCode.load(args.code)
    assert code.names == fk.names
    human, person, data = human_poses(args.poses, args.fit, fk)
    held = torch.isin(person, torch.tensor(VAL))
    ref = human[~held]
    groups = queries(code, ref, human[held], args.n, torch.Generator().manual_seed(0))
    results = {k: nearest(q, ref, fk) for k, q in groups.items()}
    shown = [s for k in ("normal", "reach") for s in examples(k, results[k])]
    pose = torch.stack([groups[s["group"]][s["row"]] for s in shown])
    near = torch.stack([ref[results[s["group"]]["index"][s["row"]]] for s in shown])
    for s, a, b in zip(shown, pose.tolist(), near.tolist()):
        s["q_rad"], s["nearest_q_rad"] = ([round(x, 3) for x in y] for y in (a, b))
    built = json.loads(code.provenance["report"])
    report = {"data": data | {"reference_poses": len(ref), "new_people_poses": int(held.sum())},
              "provenance": {"frames": built["frames"], "frames_kept": built["frames_kept"],
                             "fit_tip_mm": built["retarget_tip_mm"]["all"]["mean"]},
              "groups": {k: summary(r) for k, r in results.items()}, "joints": code.names, "examples": shown}
    (args.out / "distance.json").write_text(json.dumps(report, indent=1))
    draw_shares(args.out / "distance.webp", results)
    draw_poses(args.out / "distance_poses.webp", shown, pose, near)
    print(json.dumps({k: report[k] for k in ("data", "provenance", "groups")}, indent=1))


if __name__ == "__main__":
    main()
