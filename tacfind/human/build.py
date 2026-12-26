"""Build the hand code: retarget the human poses, drop bad frames, train the VAE, check it, draw a contact sheet.

    MUJOCO_GL=egl python -m tacfind.human.build --poses <poses.npz> --out <hand_code.pt> [--fit <cache.npz>]
<poses.npz>: joints (T, 21, 3) m, right (T,) bool, person, seq, frame, object (T,) int, in time order per sequence
(DexYCB, CC BY-NC 4.0: never in the repository). Writes <out>, <out>.json (report) and <out>.png (contact sheet).
"""

import argparse
import json
from functools import cache
from multiprocessing import get_context
from pathlib import Path

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import N_ARM, REPO
from tacfind.envs.scene import HAND
from tacfind.human.hand_code import HandCode
from tacfind.human.retarget import TIPS, HandFK, capsule_overlap, hand_model, retarget, to_palm

VAL = (9, 10)  # people kept for validation
MAX_OVERLAP, MAX_TIP = 0.003, 0.03  # frames dropped: fingers deeper in each other, a fingertip further off, m
LOSS = {"q": 10.0, "points": 1.0, "kl": 2e-3, "smooth": 0.02, "overlap": 3.0, "far": 0.1}  # angles rad^2, points cm^2
START_NORM = 3.5  # length of z up to which our own start postures cost nothing (typical length of a human pose: 3.2)
Z_RANGE = 2.5  # random codes of the overlap loss reach this far per dimension


# ------------------------------------------------------------------------------------------------- finger overlap --
def _overlap(q: np.ndarray) -> np.ndarray:
    """MuJoCo's deepest contact between different fingers for poses (N, 22), rad -> (N,), m (0: none)."""
    m, cfg = hand_model()
    d, adr = mujoco.MjData(m), m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[adr[:N_ARM]] = cfg.arm_home
    hand = np.array([m.body(int(b)).name.startswith(HAND) for b in m.geom_bodyid])
    out = np.zeros(len(q))
    for i, x in enumerate(q):
        d.qpos[adr[N_ARM:]] = x
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        own = hand[d.contact.geom].all(-1) if d.ncon else np.zeros(0, bool)
        out[i] = max(0.0, -d.contact.dist[own].min()) if own.any() else 0.0
    return out


def overlap(q: torch.Tensor, workers: int = 6) -> np.ndarray:
    """`_overlap` over several processes."""
    with get_context("spawn").Pool(workers) as pool:
        return np.concatenate(pool.map(_overlap, np.array_split(q.cpu().numpy(), workers)))


# ------------------------------------------------------------------------------------------------------------ data --
@cache
def robot_postures() -> dict[str, list[float]]:
    """The hand postures our episodes start from: {name: 22 joints, rad}."""
    env = OmegaConf.load(REPO / "configs/env/bin.yaml")
    types = OmegaConf.load(REPO / "configs/experiment/blind_free_grip_ycb.yaml").env.start.pregrasp.types
    out = {"open": list(env.explorer.open), "zero": [0.0] * 22,
           "claw_wide": list(env.start.claw.wide), "claw_narrow": list(env.start.claw.narrow)}
    for k, g in types.items():
        out[f"{k}_close"] = list(g.close)
        out[f"{k}_pre"] = [g.pre * x for x in g.close] if isinstance(g.pre, float) else list(g.pre)
    return out


def robot_poses(n: int, fk: HandFK, gen: torch.Generator) -> torch.Tensor:
    """(n, 22) random points of the way pre -> close of a start grasp, half of them blended with the open, the zero or a
    claw posture, + 0.05 rad noise."""
    dev = fk.lo.device
    p = {k: torch.tensor(v, device=dev) for k, v in robot_postures().items()}
    pre, close = (torch.stack([p[f"{k}_{e}"] for k in ("pinch", "whole_hand", "hook")]) for e in ("pre", "close"))
    away = torch.stack([p[k] for k in ("open", "zero", "claw_wide", "claw_narrow")])
    pick = lambda x: x[torch.randint(len(x), (n,), generator=gen, device=dev)]  # noqa: E731
    u, v, b = torch.rand(3, n, 1, generator=gen, device=dev)
    k = torch.randint(3, (n,), generator=gen, device=dev)
    q = torch.lerp(torch.lerp(pre[k], close[k], u), pick(away), v * (b < 0.5))
    return (q + 0.05 * torch.randn(q.shape, generator=gen, device=dev)).clamp(fk.lo, fk.hi)


# -------------------------------------------------------------------------------------------------------- training --
def train(code: HandCode, fk: HandFK, q: torch.Tensor, pairs: torch.Tensor, iters: int, batch: int) -> None:
    """Fit the VAE. q: (T, 22) human poses; pairs: (P,) frames t whose successor t + 1 is also in q. A tenth of each
    batch are `robot_poses`, kept within the human range of z; random codes from the batch's own latent distribution
    must decode without finger overlap."""
    gen = torch.Generator(q.device).manual_seed(0)
    opt = torch.optim.AdamW(code.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=iters, pct_start=0.05)
    for it in range(iters):
        t = pairs[torch.randint(len(pairs), (batch,), generator=gen, device=q.device)]
        x = torch.cat([q[t], q[t + 1], robot_poses(batch // 5, fk, gen)])
        mu, logvar = code.raw_encode(x)
        y = code.raw_decode(mu + (0.5 * logvar).exp() * torch.randn_like(mu))
        human = mu[:2 * batch]
        mean, dev = human.mean(0), human - human.mean(0)
        root = torch.linalg.cholesky(dev.T @ dev / len(dev) + 1e-6 * torch.eye(code.dim, device=q.device))
        z = torch.randn(batch, code.dim, device=q.device)
        z[::2] = Z_RANGE * (2 * torch.rand_like(z[::2]) - 1)
        free = fk.points(code.raw_decode((mean + z @ root.T).detach()))[0]
        py = fk.points(y)[0]
        own = torch.linalg.solve_triangular(root, (mu[2 * batch:] - mean).T, upper=False).norm(dim=0)
        step = (human[batch:] - human[:batch]) / human.std(0)
        loss = (LOSS["q"] * (y - x).square().mean() + LOSS["points"] * (py - fk.points(x)[0]).square().mean() * 3e4
                + LOSS["kl"] * 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
                + LOSS["smooth"] * step.abs().mean()
                + LOSS["far"] * (own - START_NORM).clamp_min(0).square().mean()
                + LOSS["overlap"] * 1e4 * (capsule_overlap(free).square().sum(-1).mean()
                                           + capsule_overlap(py).square().sum(-1).mean()))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(code.parameters(), 1.0)
        opt.step(), sched.step()
        if it % 1000 == 0 or it == iters - 1:
            print(f"it {it} loss {loss.item():.3f}", flush=True)


def normalise(code: HandCode, fk: HandFK, q: torch.Tensor) -> list[float]:
    """Whiten z over the human poses q (T, 22), and turn it so that its dimensions are uncorrelated directions of
    decreasing effect. Returns the rms fingertip motion per unit of each dimension, mm."""
    raw = code.raw_encode(q)[0]
    mean, root = raw.mean(0), torch.linalg.cholesky(raw.T.cov())  # raw = mean + z @ root.T
    z = torch.linalg.solve_triangular(root, (raw - mean).T, upper=False).T[torch.randperm(len(q))[:4000]]
    tips = lambda z: fk.points(code.raw_decode(mean + z @ root.T))[0][:, list(TIPS)].flatten(1)  # noqa: E731
    e = 0.05 * torch.eye(code.dim, device=q.device)
    jac = torch.stack([(tips(z + d) - tips(z - d)) / 0.1 for d in e], 1)  # (N, dim, 15), m per unit
    val, vec = torch.linalg.eigh((jac @ jac.transpose(1, 2)).mean(0))
    code.normalise(mean, vec.flip(1).T @ root.T)
    return (val.flip(0) / 5).clamp_min(0).sqrt().mul(1e3).tolist()


# ---------------------------------------------------------------------------------------------------------- checks --
def stats(x: torch.Tensor, unit: float = 1.0) -> dict[str, float]:
    """Mean, median, 90 % and 95 % quantile of a tensor, x unit."""
    x = x.flatten().cpu().numpy() * unit
    return {"mean": round(float(x.mean()), 4), **{f"p{p}": round(float(np.percentile(x, p)), 4) for p in (50, 90, 95)}}


def reconstruction(code: HandCode, fk: HandFK, q: torch.Tensor) -> dict:
    """Errors of decode(encode(q)): joint angles, rad, and fingertips, mm."""
    y = code.decode(code.encode(q))
    tip = (fk.points(y)[0] - fk.points(q)[0])[:, list(TIPS)].norm(dim=-1)
    return {"joint_rad": stats((y - q).abs()), "tip_mm": stats(tip, 1e3)}


def checks(code: HandCode, fk: HandFK, train_q: torch.Tensor, val_q: torch.Tensor, val_pairs: torch.Tensor) -> dict:
    """The numbers of the report that need only the finished model."""
    dev = val_q.device
    gen = torch.Generator(dev).manual_seed(1)
    post = {k: torch.tensor([v], device=dev) for k, v in robot_postures().items()}
    n = 5000
    normal = torch.randn(n, code.dim, generator=gen, device=dev)
    cube = 2 * torch.rand(n, code.dim, generator=gen, device=dev) - 1
    draws = {"normal": normal, **{f"normal_clipped_{r}": normal.clamp(-r, r) for r in (1.5, 2.0)},
             **{f"uniform_{r}": r * cube for r in (1.0, 1.5, 2.0, 2.5, 3.0)}}
    deep = np.split(overlap(torch.cat([code.decode(z) for z in draws.values()])), len(draws))
    z_open, z_fist = (code.encode(post[k])[0] for k in ("open", "whole_hand_close"))
    zt, zv = code.encode(train_q), code.encode(val_q)
    speed = (zv[val_pairs + 1] - zv[val_pairs]).abs()
    return {"val_reconstruction": reconstruction(code, fk, val_q),
            "train_reconstruction": reconstruction(code, fk, train_q),
            "robot_postures": {k: {"joint_max_rad": round(float((code.decode(code.encode(q)) - q).abs().max()), 3),
                                   "tip_max_mm": reconstruction(code, fk, q)["tip_mm"]["p95"],
                                   "z_absmax": round(float(code.encode(q).abs().max()), 2)} for k, q in post.items()},
            "random_overlap_share": {k: {">1mm": round(float((x > 0.001).mean()), 4),
                                         ">3mm": round(float((x > 0.003).mean()), 4)} for k, x in zip(draws, deep)},
            "open_to_fist_z": {"norm": round(float((z_fist - z_open).norm()), 2),
                               "largest_dim": round(float((z_fist - z_open).abs().max()), 2),
                               "per_dim": [round(x, 2) for x in (z_fist - z_open).tolist()]},
            "human_speed_z_per_frame": stats(speed.amax(-1)),
            "z_std_train": [round(x, 3) for x in zt.std(0).tolist()],
            "z_std_val": [round(x, 3) for x in zv.std(0).tolist()],
            "z_abs_p99_train": [round(x, 2) for x in zt.abs().quantile(0.99, 0).tolist()]}


def contact_sheet(path: Path, fk: HandFK, human: torch.Tensor, q: torch.Tensor, rec: torch.Tensor,
                  rand: torch.Tensor) -> None:
    """PNG: one row per pose, two views (facing the palm; from the thumb side): human skeleton | retargeted hand | its
    reconstruction, and on the right random codes. human (R, 21, 3) palm frame, m; q, rec, rand (R, 22) rad."""
    from PIL import Image, ImageDraw

    m, cfg = hand_model()
    d, adr = mujoco.MjData(m), m.jnt_qposadr[m.actuator_trnid[:, 0]]
    d.qpos[adr[:N_ARM]] = cfg.arm_home
    root, size = m.body(f"{HAND}right_hand_C_MC").id, 230
    for g in range(m.ngeom):  # the hand alone
        if not m.body(int(m.geom_bodyid[g])).name.startswith(HAND):
            m.geom_rgba[g], m.geom_matid[g] = 0, -1
    views, colors = [(-1.0, 0.0), (-0.6, -0.8)], ["red", "orange", "green", "blue", "purple"]  # looking direction x, y
    cam = mujoco.MjvCamera()

    def robot(x: torch.Tensor) -> list[np.ndarray]:
        d.qpos[adr[N_ARM:]] = x.cpu().numpy()
        mujoco.mj_forward(m, d)
        r, out = d.xmat[root].reshape(3, 3), []
        for vx, vy in views:
            look = r @ np.array([vx, vy, 0.0])
            cam.lookat[:], cam.distance = d.xpos[root] + r @ np.array([0.03, 0.0, 0.12]), 0.36
            cam.azimuth, cam.elevation = np.degrees(np.arctan2(look[1], look[0])), np.degrees(np.arcsin(look[2]))
            rnd.update_scene(d, cam)
            out.append(rnd.render()[::-1, ::-1])  # the arm's hand points down: turned to fingers up
        return out

    def skeleton(p: np.ndarray) -> list[np.ndarray]:
        out = []
        for vx, vy in views:
            img = Image.new("RGB", (size, size), "white")
            draw, uv = ImageDraw.Draw(img), np.stack([(p - [0.03, 0, 0]) @ [vy, -vx, 0], p[:, 2] - 0.1], -1)
            uv = size / 2 + uv * [1, -1] * size / 0.3
            for f in range(5):
                draw.line([tuple(uv[i]) for i in (0, *range(4 * f + 1, 4 * f + 5))], fill=colors[f], width=4)
            out.append(np.asarray(img))
        return out

    with mujoco.Renderer(m, size, size) as rnd:
        rows = [np.concatenate([*skeleton(h.cpu().numpy()), *robot(a), *robot(b), *robot(c)], 1)
                for h, a, b, c in zip(human, q, rec, rand)]
    sheet = Image.fromarray(np.concatenate(rows))
    for k, title in enumerate(("human (validation)", "retargeted", "reconstructed", "random z")):
        ImageDraw.Draw(sheet).text((2 * size * k + 6, 4), title, fill="magenta")
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--poses", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fit", type=Path, help="cache of the retargeted poses (written if missing)")
    ap.add_argument("--iters", type=int, default=12000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    z, fk = np.load(args.poses), HandFK(hand_model()[0], args.device)
    data = {k: torch.as_tensor(z[k], device=args.device) for k in ("joints", "right", "person", "seq", "frame")}
    follows = (data["seq"].diff() == 0) & (data["frame"].diff() == 1)
    if args.fit and args.fit.exists():
        c = np.load(args.fit)
        q, err, deep = torch.tensor(c["q"], device=args.device), torch.tensor(c["err"], device=args.device), c["deep"]
    else:
        q, err = retarget(data["joints"], data["right"], data["person"], follows, fk)
        deep = overlap(q)
        if args.fit:
            np.savez(args.fit, q=q.cpu(), err=err.cpu(), deep=deep)
    good = torch.tensor(deep <= MAX_OVERLAP, device=args.device) & (err.amax(1) <= MAX_TIP)
    people = data["person"].unique().tolist()
    held = [p for p in people if p in VAL] or people[-1:]
    val = torch.isin(data["person"], torch.tensor(held, device=args.device))
    pairs = torch.nonzero(follows & good[1:] & good[:-1])[:, 0]
    report = {"frames": len(q), "frames_kept": int(good.sum()), "sequences": int(data["seq"].unique().numel()),
              "people_val": held, "dropped_overlap": round(float((deep > MAX_OVERLAP).mean()), 4),
              "dropped_tip": round(float((err.amax(1) > MAX_TIP).float().mean()), 4),
              "retarget_tip_mm": {"all": stats(err, 1e3), **{f: stats(err[:, i], 1e3) for i, f in enumerate(
                  ("thumb", "index", "middle", "ring", "pinky"))}}}
    print(json.dumps(report), flush=True)
    code = HandCode(fk.lo, fk.hi, fk.names).to(args.device)
    train(code, fk, q, pairs[~val[pairs]], args.iters, 2048)
    code.eval().requires_grad_(False)
    report["tip_mm_per_z"] = [round(x, 1) for x in normalise(code, fk, q[good & ~val])]
    kept = torch.nonzero(good & val)[:, 0]
    index = torch.full((len(q),), -1, device=args.device)
    index[kept] = torch.arange(len(kept), device=args.device)
    report |= checks(code, fk, q[good & ~val], q[kept], index[pairs[val[pairs]]])
    code.provenance = {"data": "DexYCB hand poses (CC BY-NC 4.0), retargeted by tacfind.human.retarget",
                       "report": json.dumps(report)}
    code.save(args.out)
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    show = kept[torch.linspace(0.02, 0.98, 8, device=args.device).mul(len(kept)).long()]
    human = to_palm(data["joints"][show], data["right"][show], fk)
    contact_sheet(args.out.with_suffix(".png"), fk, human, q[show], code.decode(code.encode(q[show])),
                  code.decode(torch.randn(8, code.dim, device=args.device)))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
