"""Overlap acceptance test of hand-object contact on the training backend (MuJoCo Warp): adversarial presses of a
pinned object, a fast finger swipe across it, and explorer / random-policy rollouts, for one physics setting.

Not part of the training pipeline. True geometric overlap = the deepest point of one convex collision hull inside
another (hand hull vertices inside the object's hulls and object hull vertices inside the hand's hulls; MuJoCo
collides the convex hulls of meshes); contact depth = the solver's signed distance.
    python -m tacfind.diagnostics.overlap_check --setting after [--worlds 1024 --steps 300]
Settings: `SETTINGS`. Writes runs/dev/v4/overlap_check/<setting>.json and <setting>_press.npz (qpos for renders).
"""

import argparse
import json
import time

import numpy as np
import torch
from omegaconf import OmegaConf

import tacfind.envs.bin_env as bin_env
from tacfind.envs.bin_env import N_ARM, REPO, BinEnv
from tacfind.envs.explorer import Explorer, hand_points
from tacfind.envs.ik import tilt_rotation
from tacfind.envs.objects import build_library, split_indices
from tacfind.proc import set_title

OUT = REPO / "runs" / "dev" / "v4" / "overlap_check"
OBJECTS = ["flat_screwdriver", "fork", "large_marker", "a_marbles", "dice", "sponge", "tennis_ball", "mug"]
SETTINGS = {"before": {}, "after": {"contact": "stiff", "arm_force_limit": 40.0, "pad_force_clip": 30.0},
            "after_table": {"contact": "stiff", "arm_force_limit": 40.0, "pad_force_clip": 30.0, "tactile_table": True}}
CURL, OPEN = [1.57, 0.0, 1.75, 1.4], [0.0, 0.0, 0.1, 0.1]  # one finger: flexed fully / straight
PRESSES = {  # name: (thumb (5,), index, middle, ring (4,) each, pinky (5,), tilted)
    "index_pad": ([0.9, -0.3, 0.2, 0.0, 0.1], OPEN, CURL, CURL, [0.0, *CURL], False),
    "thumb_pad": ([1.2, -0.3, 0.0, 0.0, 0.0], CURL, CURL, CURL, [0.0, *CURL], False),
    "palm": ([0.9, -0.3, 0.2, 0.0, 0.1], OPEN, OPEN, OPEN, [0.0, *OPEN], True),
    "finger_backs": ([1.2, -0.3, 0.8, 0.0, 0.4], CURL, CURL, CURL, [0.1, *CURL], False),
    "swipe": ([0.9, -0.3, 0.2, 0.0, 0.1], OPEN, CURL, CURL, [0.0, *CURL], False),
}
HOVER, SETTLE, T_PRESS = 10, 25, 70  # steps: hover, (swipe: descend beside the object), total


def make_env(opts: dict, n: int, seed: int = 0, sets: np.ndarray | None = None) -> BinEnv:
    """Training env config (Warp) + `opts`; `sets` fixes the object sets ((V, K) split positions)."""
    c = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    c.sim, c.task = "warp", "collect"
    for k, v in opts.items():
        c[k] = v
    draw = bin_env.draw_sets
    if sets is not None:
        c.objects.n_sets = len(sets)
        bin_env.draw_sets = lambda *a: sets
    try:
        return BinEnv(c, n, history=30, device="cuda", seed=seed)
    finally:
        bin_env.draw_sets = draw


def hull_of(m, mesh: int) -> tuple[np.ndarray, np.ndarray]:
    """MuJoCo's own convex hull of a mesh (`mesh_graph`): vertices (V, 3) and outward face planes (F, 4), mesh frame."""
    adr = int(m.mesh_graphadr[mesh])
    if adr < 0:
        raise ValueError("no hull data")
    g, v0 = m.mesh_graph[adr:], m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
    nv, nf = int(g[0]), int(g[1])
    vid = g[2 + nv:2 + 2 * nv]
    faces = g[2 + 3 * nv + 3 * nf:2 + 3 * nv + 6 * nf].reshape(nf, 3)
    v, (a, b, c) = v0[vid].astype(np.float64), v0[faces].astype(np.float64).transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    keep = area > 1e-6 * area.max()  # sliver faces have no reliable normal (their neighbours bound the hull)
    n, a = n[keep] / area[keep, None], a[keep]
    n *= np.sign(((a - v.mean(0)) * n).sum(1, keepdims=True) + 1e-12)  # outward
    return v, np.concatenate([n, -(n * a).sum(1, keepdims=True)], 1)


def hulls(m, geoms) -> tuple[torch.Tensor, torch.Tensor]:
    """Convex hulls of mesh geoms in their geom frames: vertices (G, V, 3) (padded by repeating) and face planes
    (G, F, 4) [outward normal, offset] (padded by a never-binding plane)."""
    vs, es = [], []
    for g in geoms:
        try:
            v, e = hull_of(m, int(m.geom_dataid[g]))
            vs.append(v), es.append(e)
        except (ValueError, IndexError):  # a placeholder mesh without hull (unused hull slot): never overlaps
            vs.append(np.zeros((1, 3))), es.append(np.array([[0.0, 0.0, 0.0, 1.0]]))
    V, F = max(len(v) for v in vs), max(len(e) for e in es)
    vp = np.stack([np.concatenate([v, np.repeat(v[:1], V - len(v), 0)]) for v in vs])
    ep = np.stack([np.concatenate([e, np.tile([0, 0, 0, -1e3], (F - len(e), 1))]) for e in es])
    return torch.tensor(vp, dtype=torch.float32), torch.tensor(ep, dtype=torch.float32)


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 4) wxyz -> (..., 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def inside(p: torch.Tensor, planes: torch.Tensor) -> torch.Tensor:
    """Depth of points p (..., P, 3) inside convex hulls planes (..., F, 4), m (<= 0: outside) -> (..., P)."""
    d = torch.einsum("...pk,...fk->...pf", p, planes[..., :3]) + planes[..., None, :, 3]
    return -d.amax(-1)


class Overlap:
    """Geometric overlap of every hand hull with the slot-0 object's hulls, per world, on the device."""

    def __init__(self, env: BinEnv):
        m, dev = env.mjm, env.device
        self.env, self.hand = env, [g for g in range(m.ngeom) if env.hand_geom[g]]
        self.hbody = torch.tensor(m.geom_bodyid[self.hand], device=dev)
        self.hpos = torch.tensor(m.geom_pos[self.hand], dtype=torch.float32, device=dev)
        self.hmat = quat_mat(torch.tensor(m.geom_quat[self.hand], dtype=torch.float32, device=dev))
        self.hv, self.he = (x.to(dev) for x in hulls(m, self.hand))
        self.is_pad = torch.tensor([m.geom(g).name.endswith("_elastomer") for g in self.hand], device=dev)
        self.names = [m.geom(g).name.removeprefix("hand/right_") for g in self.hand]
        b = int(env.obj_body[0])
        slot = [g for g in range(m.body_geomadr[b], m.body_geomadr[b] + m.body_geomnum[b]) if m.geom_contype[g]]
        f, keep = env.fields, m.geom_dataid[slot].copy()
        ov, oe = [], []
        for w in range(env.n):  # each world's object hulls, body frame
            m.geom_dataid[slot] = f["geom_dataid"][w, slot]
            v, e = hulls(m, slot)
            rot = quat_mat(torch.tensor(f["geom_quat"][w, slot], dtype=torch.float32))
            pos = torch.tensor(f["geom_pos"][w, slot], dtype=torch.float32)
            ov.append(v @ rot.transpose(1, 2) + pos[:, None])
            n = e[..., :3] @ rot.transpose(1, 2)
            oe.append(torch.cat([n, (e[..., 3] - (n * pos[:, None]).sum(-1))[..., None]], -1))
        m.geom_dataid[slot] = keep
        V, F = max(x.shape[1] for x in ov), max(x.shape[1] for x in oe)
        pad = lambda x, k, fill: torch.cat([x, fill(x, k - x.shape[1])], 1)  # noqa: E731
        self.ov = torch.stack([pad(x, V, lambda x, k: x[:, :1].expand(-1, k, -1)) for x in ov]).to(dev)
        self.oe = torch.stack([pad(x, F, lambda x, k: torch.tensor([0, 0, 0, -1e3]).expand(x.shape[0], k, 4))
                               for x in oe]).to(dev)  # (N, H, F, 4)

    def __call__(self) -> torch.Tensor:
        """(N, G) deepest overlap of each hand hull with the object, m (0: none)."""
        s, b = self.env.sim, int(self.env.obj_body[0])
        bx, bm = s.xpos[:, self.hbody], s.xmat[:, self.hbody].view(self.env.n, -1, 3, 3)  # (N, G, 3), (N, G, 3, 3)
        gm, gx = bm @ self.hmat, bx + (bm @ self.hpos[..., None])[..., 0]
        ox, om = s.xpos[:, b], s.xmat[:, b].view(-1, 3, 3)
        hv_world = self.hv @ gm.transpose(2, 3) + gx[:, :, None]  # (N, G, V, 3)
        hv_obj = (hv_world - ox[:, None, None]) @ om[:, None]  # object body frame
        ov_world = self.ov @ om[:, None].transpose(2, 3) + ox[:, None, None]  # (N, H, V, 3)
        ov_geom = torch.einsum("nhvk,ngkj->nghvj", ov_world, gm) - torch.einsum("ngk,ngkj->ngj", gx, gm)[:, :, None,
                                                                                                         None]
        depth = torch.zeros(self.env.n, len(self.hand), device=self.env.device)
        for h in range(self.ov.shape[1]):  # one object hull at a time (memory)
            d1 = inside(hv_obj, self.oe[:, h, None]).amax(-1)  # (N, G): hand vertices in object hull h
            d2 = inside(ov_geom[:, :, h], self.he[None]).amax(-1)  # (N, G): its vertices in the hand hulls
            depth = torch.maximum(depth, torch.maximum(d1, d2))
        return depth.clamp(min=0)


def contact_samples(env: BinEnv) -> dict:
    """Hand-object contacts of this step: depth (C,) m, is_pad (C,), plus per-world max hand-object depth (N,)."""
    c, m = env.sim.contacts(), env.mjm
    g = c["geom"]
    if not hasattr(env, "_pad_geom"):
        env._pad_geom = torch.tensor([m.geom(i).name.endswith("_elastomer") for i in range(m.ngeom)], device=env.device)
        env._obj_geom = env.env_geom.clone()
        env._obj_geom[m.geom("table").id] = False
    h0, h1 = env.hand_geom[g[:, 0]], env.hand_geom[g[:, 1]]
    sel = c["valid"] & (h0 ^ h1) & (env._obj_geom[g[:, 0]] | env._obj_geom[g[:, 1]])
    hand = torch.where(h0, g[:, 0], g[:, 1])
    depth = (-c["dist"]).clamp(min=0)
    worst = torch.zeros(env.n, device=env.device).index_reduce_(0, c["world"], depth * sel, "amax")
    return {"depth": depth[sel], "pad": env._pad_geom[hand][sel], "worst": worst}


def press_run(opts: dict) -> tuple[dict, dict, BinEnv]:
    """Adversarial presses and swipes: world w holds OBJECTS[w % 8] pinned at the zone centre and runs press type
    (w // 8) % len(PRESSES), at 3 offsets (w // 40). Returns per-world results and arrays for renders."""
    n_obj, kinds = len(OBJECTS), list(PRESSES)
    c = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    lib = build_library(c.objects, REPO / c.assets)
    split = [lib[i].family for i in split_indices(c.objects, "train").tolist()]
    idx = [split.index(o) for o in OBJECTS]
    sets = np.array([np.roll(idx, -i) for i in range(n_obj)])
    n = n_obj * len(kinds) * 3
    env = make_env({**opts, "bank_size": 64, "stagger_start": False}, n, sets=sets)
    env.max_steps = 10 ** 9
    dev, rows = env.device, torch.arange(n, device=env.device)
    ex = Explorer(env, seed=0)
    obj, kind, rep = rows % n_obj, (rows // n_obj) % len(kinds), rows // (n_obj * len(kinds))
    cloud = env.clouds[env.lib_ids[torch.tensor(idx, device=dev)[obj]], :, :3]  # (N, P, 3) object frame (identity pose below)
    rest_z = -cloud[..., 2].amin(1) + 0.001
    centre = torch.tensor(env.cfg.zone.center, device=dev) + torch.stack(
        [(rep - 1) * 0.01, (rep - 1) * -0.007], 1)
    # shaft direction: principal axis of the object's footprint; the swipe crosses it
    xy = cloud[..., :2] - cloud[..., :2].mean(1, keepdim=True)
    axis = torch.linalg.eigh(xy.transpose(1, 2) @ xy)[1][..., -1]  # (N, 2)
    perp = torch.stack([-axis[:, 1], axis[:, 0]], 1)
    along = (xy * perp[:, None]).sum(-1)  # (N, P) cloud coordinate across the shaft
    near = (xy * axis[:, None]).sum(-1).abs() < 0.01
    top = torch.where(near, cloud[..., 2], -1.0).amax(1) + rest_z  # height of the crossing line's top, m
    half = torch.where(near, along.abs(), 0.0).amax(1)
    # hand: posture per press type and the tcp -> lowest hand point offset (base frame)
    postures = torch.tensor([sum(p[:5], []) for p in PRESSES.values()], device=dev)  # (types, 22)
    tilted = torch.tensor([p[5] for p in PRESSES.values()], device=dev)[kind]
    low = []
    for k, p in enumerate(PRESSES.values()):
        _, verts, rot = hand_points(env, postures[k].cpu().numpy())
        rot = tilt_rotation(env.cfg.explorer.grasp_tilt, rot) @ rot if p[5] else rot
        v = verts @ rot.T
        low.append(v[v[:, 2].argmin()])
    low = torch.tensor(np.array(low), dtype=torch.float32, device=dev)[kind]  # (N, 3)
    obj_q = env.obj_qadr[0] + torch.arange(7, device=dev)
    pin = torch.cat([centre, rest_z[:, None], torch.tensor([[1.0, 0, 0, 0]], device=dev).expand(n, 4)], 1)
    swipe = kind == kinds.index("swipe")
    start_xy = torch.where(swipe[:, None], centre - 0.05 * perp, centre)
    end_xy = centre + 0.05 * perp
    swipe_z = (0.5 * top).clamp(min=0.01)

    def goal(t: int) -> torch.Tensor:
        """(N, 3) tcp goal at step t."""
        z_hover, z_press = top + 0.06, top - 0.03
        lz = z_hover if t < HOVER else torch.where(swipe, swipe_z, z_press)
        lxy = torch.where(swipe[:, None], end_xy, start_xy) if t >= SETTLE else start_xy
        return torch.cat([lxy, lz[:, None]], 1) - low

    def arm(p: torch.Tensor) -> torch.Tensor:
        """Arm angles for tcp p, extrapolated linearly below the lattice (the press must not stop at its floor)."""
        z0 = ex.axes[2][0] + 1e-3
        pc = torch.cat([p[:, :2], p[:, 2:].clamp(min=z0)], 1)
        q0, q1 = ex.arm_q(pc, tilted), ex.arm_q(pc + torch.tensor([0, 0, 0.01], device=dev), tilted)
        return q0 + (q1 - q0) / 0.01 * (p[:, 2:] - pc[:, 2:])

    env.reset()
    q_start = torch.cat([arm(goal(0)), postures[kind]], 1)
    pose = env.sim.qpos.clone()
    pose[:, env.obj_qadr[:, None] + torch.arange(7, device=dev)] = env.qpos0[env.obj_qadr[:, None]
                                                                             + torch.arange(7, device=dev)]
    pose[:, obj_q], pose[:, env.qadr] = pin, q_start
    env.sim.set_state(torch.ones(n, dtype=torch.bool, device=dev), pose, torch.zeros_like(env.sim.qvel))
    env.q_target = q_start.clone()
    env.sim.forward()
    ov = Overlap(env)
    tip = env.mjm.geom("hand/right_index_elastomer").id
    rec = {k: [] for k in ("overlap", "contact", "pad_force", "flange", "limited", "bad", "tip", "qpos")}
    for t in range(T_PRESS):
        q_des = torch.cat([arm(goal(t)), postures[kind]], 1)
        _, _, done, info = env.step(((q_des - env.q_target) / env.step_size).clamp(-1, 1))
        env.sim._qpos[:, obj_q] = pin  # pinned: the object cannot move or yield
        env.sim._qvel[:, env.obj_vadr[0] + torch.arange(6, device=dev)] = 0.0
        rec["overlap"].append(ov()), rec["contact"].append(contact_samples(env)["worst"])
        rec["pad_force"].append(env.reading["force_raw"].amax(1)), rec["flange"].append(env.flange_force().norm(dim=1))
        rec["limited"].append(env.arm_limited.clone()), rec["bad"].append(info["bad"] | done)
        rec["tip"].append(env.sim.geom_xpos[:, tip].clone()), rec["qpos"].append(env.sim.qpos.clone())
    r = {k: torch.stack(v, 1) for k, v in rec.items()}  # (N, T, ...)
    s = ((r["tip"][..., :2] - centre[:, None]) * perp[:, None]).sum(-1)  # (N, T) tip across the shaft
    crossing = s.abs() <= half[:, None] + 0.005
    z_cross = torch.where(crossing, r["tip"][..., 2], -1.0).amax(1)
    passed = swipe & (s[:, -1] > half + 0.002) & (z_cross < top - 0.002)
    ovl, pad = r["overlap"].amax(1), ov.is_pad
    worst_pad, worst_rigid = (torch.where(pad, ovl, 0).amax(1), torch.where(~pad, ovl, 0).amax(1))
    gi = ovl.argmax(1)
    res = [{"world": w, "object": OBJECTS[int(obj[w])], "press": kinds[int(kind[w])], "offset": int(rep[w]),
            "overlap_pad_mm": round(1e3 * float(worst_pad[w]), 2), "overlap_rigid_mm": round(1e3 * float(
                worst_rigid[w]), 2), "deepest_geom": ov.names[int(gi[w])],
            "contact_depth_max_mm": round(1e3 * float(r["contact"][w].max()), 2),
            "pad_force_max_n": round(float(r["pad_force"][w].max()), 1),
            "flange_force_max_n": round(float(r["flange"][w].max()), 1),
            "arm_limited_share": round(float(r["limited"][w].float().mean()), 3),
            "bad_or_reset": bool(r["bad"][w].any()), "passed_through": bool(passed[w]) if swipe[w] else None}
           for w in range(n)]
    return {"worlds": res}, {"qpos": r["qpos"].cpu().numpy(), "overlap": ovl.cpu().numpy()}, env


def rollout_run(opts: dict, actor: str, n: int, steps: int) -> dict:
    """Explorer or uniform-random actions in n worlds for `steps`: hand-object contact depth, pad force, bad worlds,
    arm-limit share, env steps / s."""
    env = make_env({**opts, "bank_size": 256, "stagger_start": True}, n)
    ex = Explorer(env, seed=0) if actor == "explorer" else None
    gen = torch.Generator(env.device).manual_seed(0)
    obs = env.reset()
    depth, pad, force, bad, limited = [], [], [], 0, 0.0
    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(steps):
        a = ex.act(obs) if ex else torch.rand(n, 28, generator=gen, device=env.device) * 2 - 1
        obs, _, _, info = env.step(a)
        c = contact_samples(env)
        depth.append(c["depth"]), pad.append(c["pad"])
        force.append(env.reading["force_raw"][env.reading["valid"]])
        bad += info["bad"].sum()
        limited += env.arm_limited.float().mean()
    torch.cuda.synchronize()
    rate = n * steps / (time.time() - t0)
    d, p, f = (torch.cat(x).cpu().numpy() for x in (depth, pad, force))
    d *= 1e3
    stats = lambda a: None if not len(a) else {  # noqa: E731
        "n": int(len(a)), "median": round(float(np.median(a)), 2), "p99": round(float(np.percentile(a, 99)), 2),
        "max": round(float(a.max()), 2), "frac>5mm": round(float((a > 5).mean()), 5),
        "frac>10mm": round(float((a > 10).mean()), 5)}
    all_d = stats(d)
    return {"actor": actor, "worlds": n, "steps": steps, "env_steps_per_s": round(rate), "pads": stats(d[p]),
            "rigid": stats(d[~p]), "all": all_d, "pad_readings": int(len(f)),
            "pad_force>30N": round(float((f > 30).mean()), 5) if len(f) else None,
            "pad_force>50N": round(float((f > 50).mean()), 5) if len(f) else None,
            "bad_world_steps": int(bad), "arm_limited_share": round(float(limited) / steps, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setting", choices=list(SETTINGS), required=True)
    ap.add_argument("--worlds", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--skip-press", action="store_true")
    args = ap.parse_args()
    set_title("v4_check")
    OUT.mkdir(parents=True, exist_ok=True)
    opts, res = SETTINGS[args.setting], {"setting": SETTINGS[args.setting]}
    if not args.skip_press:
        press, arrays, env = press_run(opts)
        res["press"] = press
        np.savez_compressed(OUT / f"{args.setting}_press.npz", **arrays)
        del env
        print(json.dumps(summarise(press["worlds"])), flush=True)
        res["press_summary"] = summarise(press["worlds"])
    for actor in ("explorer", "random"):
        res[actor] = rollout_run(opts, actor, args.worlds, args.steps)
        print(json.dumps(res[actor]), flush=True)
    (OUT / f"{args.setting}.json").write_text(json.dumps(res, indent=1))


def summarise(worlds: list[dict]) -> dict:
    """Worst case per press type over objects and offsets."""
    out = {}
    for k in PRESSES:
        ws = [w for w in worlds if w["press"] == k]
        worst = max(ws, key=lambda w: max(w["overlap_pad_mm"], w["overlap_rigid_mm"]))
        out[k] = {"overlap_pad_max_mm": max(w["overlap_pad_mm"] for w in ws),
                  "overlap_rigid_max_mm": max(w["overlap_rigid_mm"] for w in ws),
                  "worst": f'{worst["object"]} ({worst["deepest_geom"]})',
                  "contact_depth_max_mm": max(w["contact_depth_max_mm"] for w in ws),
                  "pad_force_max_n": max(w["pad_force_max_n"] for w in ws),
                  "flange_force_max_n": max(w["flange_force_max_n"] for w in ws),
                  "bad": sum(w["bad_or_reset"] for w in ws),
                  "passed_through": [w["object"] for w in ws if w["passed_through"]]}
    return out


if __name__ == "__main__":
    main()
