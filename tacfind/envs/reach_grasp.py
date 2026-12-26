"""Scripted grasps for a 7-joint arm: what `explorer.py` does for the UR10e's start bank (`pregrasp.py`), planned per object.

A cycle: MOVE beside or above an object -> DESCEND (close in along the palm normal) -> CLOSE -> HOLD -> PULL (lift) -> OPEN ->
RISE. Every cycle draws a grasp type (`start.pregrasp.types`) and CANDIDATES plans for it: a hand rotation from the type's
ranges and a random surface point of the aimed object. The object part around that point is put between thumb and fingers,
as far from the palm as the object needs; the plan with the best mix of reach, width and height above the table is executed.
Reads simulator state (object poses); used only to collect start states and for looking at.
"""

import math

import mujoco
import numpy as np
import torch

from tacfind.envs.explorer import CLOSE, DESCEND, HOLD, MOVE, OPEN, PULL, RISE
from tacfind.robots.poses import hand_hull, hand_rotation

CANDIDATES = 32
SECONDS = {MOVE: 1.6, DESCEND: 0.8, CLOSE: 0.7, HOLD: 0.3, PULL: 1.8, OPEN: 0.4, RISE: 0.5}  # phase limits
APERTURES = 9  # opening levels of the hand from `close` to `open`
BACK, LIFT = 0.09, 0.16  # m: the pre pose lies this far back along the palm normal; height of the lift
SLAB = (0.02, 0.025)  # m: half sizes, across the fingers and in depth, of the object part that has to fit
PALM_GAP, TABLE_GAP = 0.005, 0.004  # m kept free between palm and object, hand and table
FOOTPRINT = ((-0.05, 0.05), (-0.09, 0.07))  # m: the palm and fingers over the object, tcp frame y and z


def support_points(v: torch.Tensor, n: int = 400) -> torch.Tensor:
    """The points of v (V, 3) that are extreme in some of n even directions: enough for the lowest point of any pose."""
    i = torch.arange(n, device=v.device) + 0.5
    z, a = 1 - 2 * i / n, math.pi * (1 + 5 ** 0.5) * i
    r = (1 - z * z).sqrt()
    return v[(v @ torch.stack([r * a.cos(), r * a.sin(), z])).argmax(0).unique()]


class ReachGrasp:
    """Args: env: the `BinEnv` (with `arm_starts`). seed: of all draws. grasps: {name: node}: share, open / close hand
    postures (rad), heading / pitch / roll ranges (deg, `hand_rotation`), centre (grasp centre, palm frame, m), width (widest
    object part, m), tall (only for objects at least this high, m), squeeze (per motor: how far
    the target leads the joint while holding, rad; the fingers less than the thumb, which has to hold against all of them),
    need (used by the bank).

    Attributes read by the bank: phase, timer, aim, kind (N,) long; pull (N,) bool.
    """

    def __init__(self, env, seed: int = 0, grasps: dict | None = None):
        self.env, self.n, dev = env, env.n, env.device
        self.poses, self.gen = env.arm_starts.poses, torch.Generator(dev).manual_seed(seed)
        t = lambda v: torch.tensor(np.asarray(v, float), dtype=torch.float32, device=dev)  # noqa: E731
        g = list(grasps.values())
        self.share, self.close, self.width, self.squeeze, self.tall = (t([getattr(x, k) for x in g]) for k in (
            "share", "close", "width", "squeeze", "tall"))
        self.angles = t([[x.heading, x.pitch, x.roll] for x in g]) * math.pi / 180  # (G, 3, 2)
        level = torch.linspace(0.0, 1.0, APERTURES, device=dev)[:, None]
        self.pre = torch.stack([t(x.close) + level * (t(x.open) - t(x.close)) for x in g])  # (G, A, n_hand)
        hulls = [[support_points(hand_hull(env, [p.tolist()])) for p in row] for row in self.pre]
        size = max(len(h) for row in hulls for h in row)
        self.hull = torch.stack([torch.stack([h[torch.arange(size, device=dev) % len(h)] for h in row]) for row in hulls])
        self._frame(t([x.centre for x in g]))
        self.gap = torch.stack([self._gap(row) for row in self.pre])  # (G, A) pad distance of every opening, m
        self.dt = env.cfg.timestep * env.cfg.substeps
        self.limit = torch.tensor([round(SECONDS[p] / self.dt) for p in range(7)], device=dev)
        z = lambda *s, dt=torch.float32: torch.zeros(self.n, *s, dtype=dt, device=dev)  # noqa: E731
        self.phase, self.timer, self.aim, self.kind = (z(dt=torch.long) for _ in range(4))
        self.pull = z(dt=torch.bool)  # the current plan is reachable
        self.q = z(4, env.n_arm)  # arm angles: pre pose, over the object, grasp, lifted
        self.open_hand, self.from_q = z(env.n_hand), z(env.n_arm)

    def _frame(self, centre: torch.Tensor) -> None:
        """Grasp centres (G, 3) and the closing axes in the tcp frame (its axes are the palm frame's)."""
        m, env = self.env.mjm, self.env
        d = mujoco.MjData(m)
        d.qpos[:] = env.qpos0.cpu().numpy()
        mujoco.mj_kinematics(m, d)
        root = d.xmat[env.hand_root].reshape(3, 3)
        t = lambda v: torch.tensor(v, dtype=torch.float32, device=env.device)  # noqa: E731
        self.tcp = t((d.site_xpos[env.tcp_site] - d.xpos[env.hand_root]) @ root)  # tcp in the palm frame, m
        self.centre = centre - self.tcp
        self.along = t([-0.47, 0.0, 0.88])  # thumb pad -> finger pads (the same at every opening within 5 degrees)
        self.depth = t([0.88, 0.0, 0.47])
        self.palm_x = 0.018 + PALM_GAP - self.tcp[0]  # surface of the palm (Revo 2), m

    def _gap(self, postures: torch.Tensor) -> torch.Tensor:
        """(A,) distance from the thumb pad to the middle of the index and middle pads at postures (A, n_hand), m."""
        m, env, out = self.env.mjm, self.env, []
        d = mujoco.MjData(m)
        for q in postures:
            d.qpos[:] = env.qpos0.cpu().numpy()
            d.qpos[env.qadr[env.n_arm:].cpu().numpy()] = q.cpu().numpy()
            env.follow_np(d.qpos)
            mujoco.mj_kinematics(m, d)
            pads = d.geom_xpos[env.tactile.pad_geom.cpu().numpy()]
            out.append(np.linalg.norm(pads[1:3].mean(0) - pads[0]))
        return torch.tensor(np.array(out), dtype=torch.float32, device=env.device)

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(*shape, generator=self.gen, device=self.env.device)

    def _plan(self, rows: torch.Tensor) -> None:
        """New object, grasp type and plan for the worlds `rows` (R,)."""
        env, r, c = self.env, len(rows), CANDIDATES
        score = self._rand(r, env.k) + 2.0 * env.slot_valid[rows]
        aim = env.active[rows].gather(1, score.argmax(1, True))[:, 0]
        at = env.sim.xpos[torch.arange(env.n, device=rows.device)[:, None], env.obj_body]  # (N, J, 3)
        turned = env.turn_to_base(env.sim.xmat[:, env.obj_body].mT).mT  # their columns are directions
        foot = env.to_base(torch.cat([at[..., :2], torch.full_like(at[..., :1], env.table_z)], -1))  # table top below
        pos, mat, table = env.to_base(at)[rows, aim], turned[rows, aim], foot[rows, aim, 2]  # robot's base frame
        lib = env.lib_ids[env.world_objs[rows, aim]]
        cloud = torch.einsum("rij,rpj->rpi", mat, env.clouds[lib, :, :3])  # (R, P, 3) about the object's origin
        high = pos[:, 2] + cloud[..., 2].amax(1) - table  # (R,) top of the object above the table
        fits = self.share * (high[:, None] > self.tall)
        kind = torch.multinomial(torch.where(fits.any(1, True), fits, self.share), 1, generator=self.gen)[:, 0]
        lo, hi = self.angles[kind].unbind(-1)  # (R, 3)
        a = (lo[:, None] + (hi - lo)[:, None] * self._rand(r, c, 3)).flatten(0, 1)
        rot = hand_rotation(*a.unbind(1)).view(r, c, 3, 3)
        local = torch.einsum("rpi,rcij->rcpj", cloud, rot)  # (R, C, P, 3) in tcp axes
        shift, width, off = self._place(local, self.centre[kind])
        level = torch.stack([(self.gap[kind][:, None] < (width + extra)[..., None]).sum(-1) for extra in (0.03, 0.0)])
        level = level.clamp(max=APERTURES - 1)  # (2, R, C) opening for the approach and with the object between the pads
        goal = pos[:, None] - torch.einsum("rcij,rcj->rci", rot, shift)  # (R, C, 3) tcp, base frame
        top = (table + TABLE_GAP)[:, None]
        # the straight fingers of the open hand reach deeper than the closed ones: the arm sinks while the hand closes
        low = torch.stack([torch.einsum("rcj,rcvj->rcv", rot[:, :, 2], self.hull[kind[:, None], lv]).amin(2) for lv in level])
        above, raised = (top - low - goal[..., 2]).clamp(min=0)  # (R, C) each, m
        up = torch.tensor([0.0, 0.0, 1.0], device=rows.device)
        # back off along `depth`, where the object stays between the pads; hands that face sideways go straight up
        away = -rot @ self.depth
        away = torch.where(away[..., 2:] > 0.5, away / away[..., 2:].clamp(min=0.5), up)  # (R, C, 3) per m of height
        goal = goal + raised[..., None] * away
        q, ok, clear = self.poses.solve(goal.flatten(0, 1), rot.flatten(0, 1))
        ok = (ok & (clear > top.expand(r, c).flatten())).view(r, c)
        cost = (10.0 * ~ok + 4 * (width - self.width[kind][:, None]).clamp(min=0) / 0.02 + off / 0.02
                + raised / 0.01 + 0.5 * self._rand(r, c))
        i, best = torch.arange(r, device=rows.device), cost.argmin(1)
        q, goal, rot, ok = q.view(r, c, -1)[i, best], goal[i, best], rot[i, best], ok[i, best]
        first = goal + ((above - raised).clamp(min=0)[..., None] * away)[i, best]
        over, ok_o, _ = self.poses.solve(first, rot, q)
        back, ok_b, _ = self.poses.solve(first - BACK * rot[:, :, 0] + 0.02 * up, rot, over)
        lift, ok_l, _ = self.poses.solve(goal + LIFT * up, rot, q)
        self.aim[rows], self.kind[rows], self.pull[rows] = aim, kind, ok & ok_o & ok_b & ok_l
        self.q[rows] = torch.stack([back, over, q, lift], 1)
        self.open_hand[rows] = self.pre[kind, level[0][i, best]]

    def _place(self, local: torch.Tensor, centre: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where the object goes in the hand. local: (R, C, P, 3) its surface in tcp axes; centre: (R, 3).

        Returns:
            (R, C, 3) object origin in the tcp frame, m; (R, C) width of the part between thumb and fingers, m; (R, C)
            distance of the object's middle from the grasp centre, along the palm, m.
        """
        r, c, n_pts = local.shape[:3]
        pick = (self._rand(r, c) * n_pts).long()[..., None, None].expand(-1, -1, 1, 3)
        point = local.gather(2, pick)  # (R, C, 1, 3)
        rel = local - point
        near = (rel[..., 1].abs() < SLAB[0]) & ((rel @ self.depth).abs() < SLAB[1])
        u = rel @ self.along
        lo, hi = u.masked_fill(~near, torch.inf).amin(2), u.masked_fill(~near, -torch.inf).amax(2)
        shift = centre[:, None] - point[:, :, 0] - (lo + hi)[..., None] / 2 * self.along
        at = local + shift[:, :, None]
        (y0, y1), (z0, z1) = FOOTPRINT
        under = (at[..., 1] > y0) & (at[..., 1] < y1) & (at[..., 2] > z0) & (at[..., 2] < z1)
        far = self.palm_x - at[..., 0].masked_fill(~under, torch.inf).amin(2)
        far = far.masked_fill(far.isinf(), 0.0)
        shift = shift + (far / self.depth[0])[..., None] * self.depth  # the palm at the object, still between the pads
        off = (local.mean(2) + shift - centre[:, None])[..., 1:].norm(dim=-1)
        return shift, hi - lo, off

    def act(self, obs: dict) -> torch.Tensor:
        """Actions (N, n_arm + n_hand) in [-1, 1] for the current state (uses obs["first"])."""
        env, first = self.env, obs["first"].to(self.env.device)
        q_arm = env.sim.qpos[:, env.qadr[:env.n_arm]]
        there = ((q_arm - self.q[:, 0]).abs().amax(1) < 0.08) & (self.phase == MOVE)
        nxt = torch.where(there | (self.timer >= self.limit[self.phase]), (self.phase + 1) % 7, self.phase)
        nxt = torch.where(first | ~self.pull, MOVE, nxt)
        new = first | ~self.pull | ((nxt == MOVE) & (self.phase == RISE))
        rows = new.nonzero()[:, 0]
        if len(rows):
            self._plan(rows)
        changed = new | (nxt != self.phase)
        self.phase, self.timer = nxt, torch.where(changed, 0, self.timer + 1)
        self.from_q = torch.where(changed[:, None], env.q_target[:, :env.n_arm], self.from_q)
        ph = self.phase
        leg = torch.tensor([0, 1, 2, 2, 3, 3, 0], device=ph.device)[ph]
        goal = self.q[torch.arange(self.n, device=ph.device), leg]
        slow = (ph == DESCEND) | (ph == CLOSE) | (ph == PULL)  # straight-line joint motion over the first 70 % of the phase
        s = ((self.timer + 1) / (0.7 * self.limit[ph])).clamp(max=1.0)[:, None]
        goal = torch.where(slow[:, None], self.from_q + s * (goal - self.from_q), goal)
        grip = (ph == CLOSE) | (ph == HOLD) | (ph == PULL)
        q_hand = env.sim.qpos[:, env.qadr[env.n_arm:]]
        close = self.close[self.kind]  # squeeze with a bounded lead, never opening again
        close = torch.where(close > q_hand, torch.minimum(close, q_hand + self.squeeze[self.kind]), close)
        hand = torch.where(grip[:, None], close, self.open_hand)
        return ((torch.cat([goal, hand], 1) - env.q_target) / env.step_size).clamp(-1, 1)
