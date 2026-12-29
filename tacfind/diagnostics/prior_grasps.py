"""Check 4 of the hand prior: do human grasps (DexYCB) still hold the object on the Sharpa hand, and after the prior?

    python -m tacfind.diagnostics.prior_grasps --raw data/dexycb --models <models> --calib <calibration> \
        --config runs/reports/v39/config.yaml --code data/human/hand_code.pt --out <dir> [--workers 32] [--only 4]
Per right-hand sequence: the last frame with the object lifted >= 3 cm; the human hand is retargeted as in
`tacfind.human.build`, the palm placed by a rigid fit, and the grasp tried in MuJoCo (`prior_grasps_sim.py`) with the
posture itself, its reconstruction by the prior, one fixed posture and random poses of the prior. Writes `trials.json`
and `inputs.npz` for `prior_grasps_report.py`. DexYCB is CC BY-NC 4.0: nothing derived from it goes into the repository.
"""

import argparse
import io
import json
import re
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from tacfind.diagnostics.prior_grasps_fit import kabsch, nearest, register_object, rms
from tacfind.diagnostics.prior_grasps_sim import HandScene
from tacfind.envs import ycb
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.objects import ycb_object, ycb_table
from tacfind.human.build import MAX_OVERLAP, MAX_TIP, VAL, overlap, robot_postures
from tacfind.human.hand_code import HandCode
from tacfind.human.retarget import TIPS, HandFK, hand_model, retarget
from tacfind.proc import set_title

# DexYCB's object ids -> its model directory; our name is the part after the number
CLASSES = dict(enumerate(("002_master_chef_can 003_cracker_box 004_sugar_box 005_tomato_soup_can 006_mustard_bottle "
                          "007_tuna_fish_can 008_pudding_box 009_gelatin_box 010_potted_meat_can 011_banana "
                          "019_pitcher_base 021_bleach_cleanser 024_bowl 025_mug 035_power_drill 036_wood_block "
                          "037_scissors 040_large_marker 051_large_clamp 052_extra_large_clamp 061_foam_brick").split(),
                         1))
MIN_LIFT, MAX_REG = 0.03, 0.003  # m
WEIGHT = np.zeros(21)
WEIGHT[[0, 5, 9, 13, 17]], WEIGHT[list(TIPS)] = 0.3, 1.0  # wrist and knuckles; fingertips
SETS = (("human", 0.3), ("prior", 0.3), ("one_shape", 0.3), ("random_prior", 0.3), ("human", 0.0), ("prior", 0.0),
        ("one_shape_wide", 0.3))  # wide: closed from its own open start, as 0.35 rad leaves this fist inside the object


def rotation(q: np.ndarray) -> np.ndarray:
    """Quaternions (..., 4) in DexYCB's order x, y, z, w -> (..., 3, 3)."""
    x, y, z, w = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    r = [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
         2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
         2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]
    return np.stack(r, -1).reshape(*q.shape[:-1], 3, 3)


def table_up(calib: Path, name: str) -> np.ndarray:
    """Vertical (3,) in DexYCB's world frame: the z axis of the tag on the table (`extrinsics_<name>`)."""
    text = (calib / f"extrinsics_{name}" / "extrinsics.yml").read_text().split("apriltag:")[1]
    pose = [float(x) for x in re.findall(r"^\s*- (?:- )?(-?[\d.]+(?:e-?\d+)?)\s*$", text, re.M)[:12]]
    return np.array(pose).reshape(3, 4)[:, 2]


def read(raw: Path, calib: Path) -> tuple[dict[str, np.ndarray], list[dict], dict]:
    """All frames with a hand (as the prior's training data: both hands), and the moment of every right-hand sequence.

    Returns the arrays of `build.py`'s <poses.npz>; per moment: name, person, object id, `row` in those arrays, human
    points (21, 3), m, and `up` (3,), both in DexYCB's object frame; and the counts and frame checks.
    """
    out, moments = {k: [] for k in ("joints", "right", "person", "seq", "frame")}, []
    count, turn, shift, rows = {"sequences": 0, "left_hand": 0, "no_moment": 0}, [], [], 0
    for s, path in enumerate(sorted(raw.glob("s*.npz"))):
        z = np.load(path, allow_pickle=False)
        meta = yaml.safe_load(bytes(z["meta/meta.yml"]).decode())
        j, frame, person, right = z["joint_3d"][:, 0], z["frame"], int(path.name[1:3]), meta["mano_sides"] == ["right"]
        ok = (j != -1).all((1, 2))
        row = rows + np.cumsum(ok) - 1
        rows += int(ok.sum())
        for k, v in dict(joints=j[ok], right=np.full(ok.sum(), right), person=np.full(ok.sum(), person),
                         seq=np.full(ok.sum(), s), frame=frame[ok]).items():
            out[k].append(v)
        count["sequences"] += 1
        count["left_hand"] += not right
        if not right:
            continue
        g, up = meta["ycb_grasp_ind"], table_up(calib, meta["extrinsics"])
        world = np.load(io.BytesIO(bytes(z["meta/pose.npz"])), allow_pickle=False)["pose_y"][frame].astype(float)
        height = (world[:, g, 4:] - world[0, g, 4:]) @ up
        good = np.flatnonzero(ok & (height >= MIN_LIFT))
        if not len(good):
            count["no_moment"] += 1
            continue
        k, cam, r = good[-1], z["pose_y"].astype(float), rotation(world[..., :4])
        c = r @ cam[..., :3].swapaxes(-1, -2)  # camera -> world, once per frame and object: one constant transform
        c0 = np.median(c.reshape(-1, 9), 0).reshape(3, 3)
        t = world[..., 4:] - np.einsum("ij,...j->...i", c0, cam[..., 3])
        dev = np.abs(c - c0).max((-1, -2)), np.linalg.norm(t - np.median(t.reshape(-1, 3), 0), axis=-1)
        for to, x in zip((turn, shift), dev):
            to.append((np.median(x), x.max(), x[k, g]))
        moments.append(dict(name=path.stem, person=person, object=meta["ycb_ids"][g], row=int(row[k]),
                            height=float(height[k]), frames_from_end=int(len(ok) - 1 - k), up=r[k, g].T @ up,
                            human=(j[k] - cam[k, g, :, 3]) @ cam[k, g, :, :3]))
    camera = {n: dict(zip(("median_over_sequences", "worst_sequence", "worst_used_frame"),
                          (float(np.median(x[:, 0])), float(x[:, 1].max()), float(x[:, 2].max()))))
              for n, x in (("rotation_entry", np.array(turn)), ("translation_m", np.array(shift)))}
    return {k: np.concatenate(v) for k, v in out.items()}, moments, {"count": count, "camera_to_world": camera}


def fit_poses(data: dict[str, np.ndarray], fk: HandFK, cache_file: Path) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """`retarget` of all frames as `build.py` calls it: angles (T, 22), rad, tip errors (T, 5), m, overlap (T,), m."""
    if not cache_file.exists():
        x = {k: torch.as_tensor(v) for k, v in data.items()}
        q, err = retarget(x["joints"], x["right"], x["person"], (x["seq"].diff() == 0) & (x["frame"].diff() == 1), fk)
        np.savez(cache_file, q=q, err=err, deep=overlap(q, 16))
    c = np.load(cache_file)
    return torch.tensor(c["q"]), c["err"], c["deep"]


@cache
def scene(config: Path, name: str, textured: bool = False) -> HandScene:
    """The trial scene of one object under the training config (cached per process)."""
    cfg = plain(OmegaConf.load(config).env)
    mass, material, _ = ycb_table(cfg.objects)[name]
    obj = ycb_object(REPO / cfg.assets, name, mass, material, cfg.objects.n_points, np.random.default_rng(0))
    return HandScene(cfg, obj, textured)


def trials(task: tuple[Path, dict]) -> list[dict]:
    """All conditions of one sequence."""
    set_title("prior_grasps")
    config, s = task
    sim, wide = scene(config, s["object"]), np.array(robot_postures()["whole_hand_pre"])
    return [{"seq": s["name"], "condition": c, "squeeze": sq,
             **sim.run(s["r_palm"], s["t_palm"], s["up"], s["q"][c], sq,
                       start=wide if c == "one_shape_wide" else None)} for c, sq in SETS]


def register_all(ids: list[int], models: Path, root: Path) -> dict[int, dict]:
    """`register_object` for every DexYCB object id we have a mesh of."""
    out = {}
    for i in ids:
        name = CLASSES[i][4:]
        if (root / ycb.MESH_DIR / name / "textured.obj").exists():
            verts, faces, _ = ycb.load_mesh(root, name)
            out[i] = {"name": name, **register_object(verts, faces, models / CLASSES[i])}
            print(name, {k: round(1e3 * v, 2) for k, v in out[i].items() if k.startswith("rms")}, "mm", flush=True)
    return out


def place(s: dict, reg: dict, points: np.ndarray) -> dict:
    """Palm pose of a moment in our object frame from the robot's points FK(q) (21, 3), m, and its errors, m."""
    human = (s["human"] - reg["t"]) @ reg["r"]
    r, t = kabsch(points, human, WEIGHT)
    off = np.linalg.norm(points @ r.T + t - human, axis=1)
    return {"up": s["up"] @ reg["r"], "r_palm": r, "t_palm": t, "human_ours": human,
            "fit_rms": float(np.sqrt((WEIGHT * off**2).sum() / WEIGHT.sum())), "fit_tips": rms(off[list(TIPS)]),
            "tip_surface": nearest(human[list(TIPS)], reg["surface"])[0].tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("raw", "models", "calib", "config", "code", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--only", type=int, help="one DexYCB object id (sanity run)")
    args = ap.parse_args()
    set_title("prior_grasps")
    args.out.mkdir(parents=True, exist_ok=True)
    data, moments, info = read(args.raw, args.calib)
    fk = HandFK(hand_model()[0])
    q, err, deep = fit_poses(data, fk, args.out / "fit.npz")
    ids = sorted({s["object"] for s in moments} if args.only is None else {args.only})
    regs = register_all(ids, args.models, REPO / "third_party")
    failed = [i for i, r in regs.items() if max(r["rms_points"], r["rms_mesh"], r["rms_back"]) >= MAX_REG]
    use = [s for s in moments if s["object"] in regs and s["object"] not in failed]
    info["count"] |= {"object_not_in_our_library": sum(s["object"] in ids and s["object"] not in regs for s in moments),
                      "registration_failed": sum(s["object"] in failed for s in moments), "used": len(use)}
    code, gen = HandCode.load(args.code), torch.Generator().manual_seed(0)
    rows = [s["row"] for s in use]
    z = code.encode(q[rows])
    postures = {"human": q[rows], "prior": code.decode(z),
                "one_shape": torch.tensor([robot_postures()["whole_hand_close"]]).expand(len(use), -1),
                "random_prior": code.decode(torch.randn(len(use), code.dim, generator=gen))}
    postures["one_shape_wide"] = postures["one_shape"]
    tips = {k: fk.points(v)[0][:, list(TIPS)] for k, v in postures.items()}
    points = fk.points(q[rows])[0].numpy().astype(float)
    seqs = []
    for i, s in enumerate(use):
        fit = place(s, regs[s["object"]], points[i])
        seqs.append(s | fit | {"object": regs[s["object"]]["name"], "z_max": float(z[i].abs().max()),
                               "kept_by_build": bool(deep[s["row"]] <= MAX_OVERLAP and err[s["row"]].max() <= MAX_TIP),
                               "prior_tip_error": float((tips["prior"] - tips["human"])[i].norm(dim=-1).mean()),
                               "heldout_person": s["person"] in VAL,
                               "q": {k: v[i].numpy().astype(float) for k, v in postures.items()}})
    info["objects"] = {r["name"]: {k: v for k, v in r.items() if k.startswith("rms")} for r in regs.values()}
    with get_context("spawn").Pool(args.workers) as pool:
        done = pool.map(trials, [(args.config, s) for s in seqs], chunksize=2)
    plainly = lambda x: x.tolist() if isinstance(x, np.ndarray) else x  # noqa: E731
    (args.out / "trials.json").write_text(json.dumps(
        {"info": info, "sequences": seqs, "trials": [t for x in done for t in x]}, default=plainly))
    print(json.dumps(info, indent=1), len(seqs), "sequences done", flush=True)


if __name__ == "__main__":
    main()
