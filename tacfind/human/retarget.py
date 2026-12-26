"""Retarget human hand joints (DexYCB / MANO, 21 points) to the 22 joints of the Sharpa Wave right hand.

First stage of the human prior (`build.py`). `HandFK` is the hand's kinematics as batched torch code, built from the
env's MuJoCo model; `retarget` fits the joint angles of all frames at once with Adam. Everything is expressed in the
palm frame: the frame of the robot's palm body (z along the straight fingers, y towards the index finger, x out of
the palm).
Joint order: the env's hand actuators (thumb CMC_FE CMC_AA MCP_FE MCP_AA IP, index / middle / ring MCP_FE MCP_AA PIP
DIP, pinky CMC MCP_FE MCP_AA PIP DIP).
Point order: wrist, then base, middle, distal joint and tip of thumb .. little finger.
"""

from itertools import combinations

import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.diagnostics.overlap_check import hull_of, quat_mat
from tacfind.envs.bin_env import N_ARM, REPO, plain
from tacfind.envs.scene import FINGERS, HAND, build_scene

BASE, MID, DIST = (1, 5, 9, 13, 18), (2, 7, 11, 15, 20), (4, 8, 12, 16, 21)  # joint index of each digit's three points
RADIUS = (0.0096, 0.0088, 0.0072)  # capsule radius of the proximal, middle and distal link, m (half the link's width)
FLAT = 0.4  # between two fingers only this share of an offset across the palm's y axis counts: the links are deeper
# than wide and have square ends, so fingers bent by different amounts still meet side by side
WRIST, TIPS = 0, (4, 8, 12, 16, 20)
WEIGHTS = {"tip": 1.0, "bone": 1.0, "thumb_bone": 0.3, "pinch": 4.0, "far": 0.1, "smooth": 1.0, "rest": 0.02,
           "overlap": 10.0}


def hand_model() -> tuple[mujoco.MjModel, object]:
    """The env's robot model without objects, stiff contacts between different fingers on; and its config."""
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    cfg.contact, cfg.hand.self_contact = "stiff", True
    return build_scene(cfg, REPO / cfg.assets, []), cfg


class HandFK:
    """Batched, differentiable forward kinematics of the 22 hand joints in the palm frame, m."""

    def __init__(self, m: mujoco.MjModel, device: str | torch.device = "cpu"):
        t = lambda x: torch.as_tensor(np.array(x), dtype=torch.float32, device=device)  # noqa: E731
        jnt = m.actuator_trnid[N_ARM:, 0]
        self.bodies = m.jnt_bodyid[jnt].tolist()  # every moving hand body has exactly one hinge
        assert np.allclose(m.jnt_pos[jnt], 0) and len(set(self.bodies)) == 22
        self.names = [m.joint(int(j)).name.removeprefix(f"{HAND}right_") for j in jnt]
        self.lo, self.hi = t(m.jnt_range[jnt, 0]), t(m.jnt_range[jnt, 1])
        self.parent = [self.bodies.index(p) if (p := int(m.body_parentid[b])) in self.bodies else -1
                       for b in self.bodies]
        self.pos, self.rot = t(m.body_pos[self.bodies]), quat_mat(t(m.body_quat[self.bodies]))
        depth = [0] * 22
        for i, p in enumerate(self.parent):  # parents come before their children
            depth[i] = depth[p] + 1 if p >= 0 else 0
        levels = [[i for i in range(22) if depth[i] == k] for k in range(max(depth) + 1)]
        idx = lambda x: torch.as_tensor(x, device=device)  # noqa: E731
        self.levels = [idx(x) for x in levels]
        self.up = [idx([a.index(self.parent[i]) for i in b]) for a, b in zip(levels, levels[1:])]  # row of the parent
        self.order = idx(np.argsort(np.concatenate(levels)))  # joint -> row of the levels in sequence
        x, y, z = t(m.jnt_axis[jnt]).unbind(-1)
        o = torch.zeros_like(x)
        self.skew = torch.stack([o, -z, y, z, o, -x, -y, x, o], -1).view(-1, 3, 3)
        self._tips(m, t)

    def _tips(self, m: mujoco.MjModel, t) -> None:
        """Distal axis and tip point of each digit in its distal body's frame. The tip is the point of the pad's hull
        furthest in the direction between distal and palmar: where a fingertip touches in a pinch."""
        x, r = self(torch.zeros(1, 22, device=self.pos.device))
        mid, dist = x[0, list(MID)], x[0, list(DIST)]
        r = r[0, list(DIST)]
        flex = r @ torch.tensor([0.0, 0.0, 1.0], device=x.device)  # flexion turns the distal axis to flex x distal
        axis = torch.nn.functional.normalize(dist - mid, dim=-1)
        self.axis = torch.einsum("fji,fj->fi", r, axis)
        toward = torch.einsum("fji,fj->fi", r, 0.8 * axis + 0.6 * torch.cross(flex, axis, dim=-1))
        tips = []
        for f, name in enumerate(FINGERS):
            g = m.geom(f"{HAND}right_{name}_elastomer").id
            v = t(hull_of(m, int(m.geom_dataid[g]))[0]) @ quat_mat(t(m.geom_quat[g])).T + t(m.geom_pos[g])
            tips.append(v[(v @ toward[f]).argmax()])
        self.tip = torch.stack(tips)  # (5, 3)

    def __call__(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Joint angles (N, 22), rad -> body positions (N, 22, 3), m, and rotations (N, 22, 3, 3), palm frame."""
        s, c = q.sin()[..., None, None], q.cos()[..., None, None]
        turn = self.rot @ (torch.eye(3, device=q.device) + s * self.skew + (1 - c) * self.skew @ self.skew)
        xs, rs = [self.pos[self.levels[0]].expand(len(q), -1, 3)], [turn[:, self.levels[0]]]
        for up, level in zip(self.up, self.levels[1:]):
            xs.append(xs[-1][:, up] + (rs[-1][:, up] @ self.pos[level][..., None])[..., 0])
            rs.append(rs[-1][:, up] @ turn[:, level])
        return torch.cat(xs, 1)[:, self.order], torch.cat(rs, 1)[:, self.order]

    def points(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(N, 22) rad -> the 21 points (N, 21, 3), m (wrist = palm origin), and distal axes (N, 5, 3)."""
        x, r = self(q)
        rd = r[:, list(DIST)]
        tip = x[:, list(DIST)] + (rd @ self.tip[..., None])[..., 0]
        digits = torch.stack([x[:, list(BASE)], x[:, list(MID)], x[:, list(DIST)], tip], 2)  # (N, 5, 4, 3)
        return torch.cat([torch.zeros_like(tip[:, :1]), digits.flatten(1, 2)], 1), (rd @ self.axis[..., None])[..., 0]


def palm_rotation(p: torch.Tensor) -> torch.Tensor:
    """Palm frame of 21 points (N, 21, 3): (N, 3, 3), rows = x (out of the palm), y (to the index finger), z (wrist to
    the middle of the index and little MCP), in the points' frame."""
    unit = torch.nn.functional.normalize
    z = unit((p[:, 5] + p[:, 17]) / 2 - p[:, WRIST], dim=-1)
    y = p[:, 5] - p[:, 17]
    y = unit(y - (y * z).sum(-1, keepdim=True) * z, dim=-1)
    return torch.stack([torch.cross(y, z, dim=-1), y, z], -2)


def to_palm(joints: torch.Tensor, right: torch.Tensor, fk: HandFK) -> torch.Tensor:
    """Human joints (T, 21, 3), m, any frame, `right` (T,) bool -> wrist-centred points in the robot's palm frame, left
    hands mirrored to right ones."""
    p = joints - joints[:, :1]
    p = torch.where(right[:, None, None], p, p * torch.tensor([-1.0, 1.0, 1.0], device=p.device))
    rest = palm_rotation(fk.points(torch.zeros(1, 22, device=p.device))[0])  # palm axes -> robot frame
    return p @ palm_rotation(p).transpose(1, 2) @ rest


def capsule_overlap(p: torch.Tensor) -> torch.Tensor:
    """Approximate overlap depth, m (N, 90), >= 0, of the links of different digits, as capsules, from the points
    (N, 21, 3) in the palm frame."""
    d = p[:, 1:].view(-1, 5, 4, 3)
    a, u = d[:, :, :3], d[:, :, 1:] - d[:, :, :3]  # link start and extent (N, 5, 3, 3)
    pairs = torch.tensor(list(combinations(range(5), 2)), device=p.device).T
    metric = torch.ones(10, 1, 1, 3, device=p.device)
    metric[pairs[0] > 0] = torch.tensor([FLAT, 1.0, FLAT], device=p.device)
    a1, u1 = (x[:, pairs[0]][:, :, :, None] * metric for x in (a, u))
    a2, u2 = (x[:, pairs[1]][:, :, None] * metric for x in (a, u))
    r, dot = a1 - a2, lambda x, y: (x * y).sum(-1)
    aa, bb, ab, c, f = dot(u1, u1), dot(u2, u2), dot(u1, u2), dot(u1, r), dot(u2, r)
    s = ((ab * f - c * bb) / (aa * bb - ab * ab).clamp_min(1e-12)).clamp(0, 1)
    t = ((ab * s + f) / bb.clamp_min(1e-9)).clamp(0, 1)
    s = ((ab * t - c) / aa.clamp_min(1e-9)).clamp(0, 1)
    gap = (r + s[..., None] * u1 - t[..., None] * u2).square().sum(-1).add(1e-10).sqrt()
    rad = torch.tensor(RADIUS, device=p.device)
    return (rad[:, None] + rad - gap).clamp_min(0).flatten(1)


def targets(h: torch.Tensor, person: torch.Tensor, fk: HandFK) -> dict[str, torch.Tensor]:
    """Targets of the fit from human points h (T, 21, 3) in the palm frame (`to_palm`).

    Every finger is scaled about its knuckle by robot / human finger length (median per person); the thumb tip about the
    middle of the index and middle knuckles by those fingers' mean scale, so thumb-finger distances stay consistent.
    Returns tips (T, 5, 3), m; bones (T, 5, 3, 3) unit vectors; pinch (T, 4, 3) thumb tip -> fingertip, m, where scaled
    distances from 5 cm down to 1.5 cm are stretched to 5 .. 0 cm; near (T, 4) in 0..1: how much of a pinch it is.
    """
    rest = fk.points(torch.zeros(1, 22, device=h.device))[0][0]
    length = lambda p: (p[..., 1:, :].unflatten(-2, (5, 4)).diff(dim=-2).norm(dim=-1).sum(-1))[..., 1:]  # noqa: E731
    robot, human, scale = length(rest), length(h), torch.zeros(len(h), 4, device=h.device)
    for k in person.unique():
        scale[person == k] = robot / human[person == k].median(0).values
    s_thumb = scale[:, :2].mean(1)[:, None]  # (T, 1)
    knuckle = [5, 9, 13, 17]
    fingers = rest[knuckle] + scale[..., None] * (h[:, list(TIPS[1:])] - h[:, knuckle])
    thumb = rest[[5, 9]].mean(0) + s_thumb * (h[:, 4] - h[:, [5, 9]].mean(1))
    v = s_thumb[..., None] * (h[:, list(TIPS[1:])] - h[:, 4:5])
    d = v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    v = torch.where(d < 0.05, v / d * 0.05 * ((d - 0.015) / 0.035).clamp_min(0), v)
    bones = torch.nn.functional.normalize(h[:, 1:].view(-1, 5, 4, 3).diff(dim=2), dim=-1)
    return dict(tips=torch.cat([thumb[:, None], fingers], 1), bones=bones, pinch=v,
                near=torch.sigmoid((0.045 - d[..., 0]) / 0.005))


def fit_loss(q: torch.Tensor, goal: dict[str, torch.Tensor], follows: torch.Tensor, fk: HandFK) -> torch.Tensor:
    """Sum over frames of the fit's squared errors (lengths in cm, angles in rad), weighted by `WEIGHTS`.
    follows (T - 1,): frame t + 1 is the next frame of the same sequence."""
    w = WEIGHTS
    p, axis = fk.points(q)
    tips, digits = p[:, list(TIPS)], p[:, 1:].view(-1, 5, 4, 3)
    bones = torch.cat([torch.nn.functional.normalize(digits[:, :, :3].diff(dim=2), dim=-1), axis[:, :, None]], 2)
    bone = (bones - goal["bones"]).square().sum((-1, -2))  # (T, 5)
    pinch = (tips[:, 1:] - tips[:, :1] - goal["pinch"]).square().sum(-1) * 1e4
    return (w["tip"] * (tips - goal["tips"]).square().sum() * 1e4 + w["thumb_bone"] * bone[:, 0].sum()
            + w["bone"] * bone[:, 1:].sum() + ((w["far"] + w["pinch"] * goal["near"]) * pinch).sum()
            + w["smooth"] * (q.diff(dim=0).square().sum(-1) * follows).sum() + w["rest"] * q.square().sum()
            + w["overlap"] * capsule_overlap(p).square().sum() * 1e4)


def retarget(joints: torch.Tensor, right: torch.Tensor, person: torch.Tensor, follows: torch.Tensor, fk: HandFK,
             iters: int = 400, lr: float = 0.03) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit all frames at once (Adam, angles clipped to the joint limits after every step).

    Args:
        joints: (T, 21, 3) human joints, m, any frame. right: (T,) bool. person: (T,) id (sets the scale).
        follows: (T - 1,) bool, see `fit_loss`.
    Returns:
        joint angles (T, 22), rad; fingertip errors (T, 5) to the scaled human fingertips, m.
    """
    goal = targets(to_palm(joints, right, fk), person, fk)
    q = torch.full((len(joints), 22), 0.3, device=joints.device).clamp(fk.lo, fk.hi).requires_grad_()
    opt = torch.optim.Adam([q], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, eta_min=lr / 30)
    for _ in range(iters):
        opt.zero_grad()
        fit_loss(q, goal, follows, fk).backward()
        opt.step(), sched.step()
        with torch.no_grad():
            q.clamp_(fk.lo, fk.hi)
    q = q.detach()
    return q, (fk.points(q)[0][:, list(TIPS)] - goal["tips"]).norm(dim=-1)
