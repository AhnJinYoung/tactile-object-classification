"""Search starts a few centimetres from an object (`start.beside`): the hand begins low beside a random object of the
scene instead of anywhere above the zone, so that "first touch, slow down, grasp" is practised often.

Used by `TableHeight.start_q` (table_height.py), so it needs `randomize.table_height`; the 7-joint arm of the G1 has its
own hand poses (`beside_arm.py`), everything else is the same. Seen from above, the nearest
points of hand and object are a drawn gap of NEAR to `gap` m apart: the start hand's outline (collision geometry, for
each wrist tilt) is moved away from the object's outline (surface cloud and corners of the collision meshes, in its
resting pose) in a random direction until every pair of outline points keeps that distance (`outline.py`). Of SPOTS
directions the first usable one is taken. The hand clears by `start.clearance` the tallest other object it is above
(objects as circles around their body origin), or the bare table. Spots outside the zone, too high or out of the arm's
reach are skipped; when none is left the usual start is kept.
The share `p` is 0 until a training run sets it (`schedule`), as `CollectTask.skill`: evaluation, viewers and
diagnostics never use these starts. Its own random generator leaves every other draw as it is without the option.
"""

import math

import mujoco
import numpy as np
import torch

from tacfind.envs.ik import lattice_clear
from tacfind.envs.outline import cloud_outline, geom_outline, spread
from tacfind.envs.table_height import MARGIN, SPOTS

NEAR = 0.01  # m: smallest gap drawn
HAND_POINTS, AREA_POINTS, OBJECT_POINTS = 48, 96, 32  # of the hand's outline, the hand's area, an object's outline
CHUNK = 16  # bank states handled at once at start-up: x K objects x P x P pairs of cloud points


class Beside:
    """Draws the starts beside an object.

    Args:
        env: the `BinEnv` with its table heights (`env.tables`) and its bank of settled scenes built.
    """

    hand_points = HAND_POINTS

    def __init__(self, env):
        assert env.tables, "start.beside needs randomize.table_height"
        self.env, self.cfg, dev = env, env.cfg.start.beside, env.device
        self.gen = torch.Generator(dev).manual_seed(env.gen.initial_seed() + 130363)
        self.p, self.gap = 0.0, self.cfg.gap[0]  # share of the search starts; largest gap now, m
        self.use = torch.zeros(env.n, dtype=torch.bool, device=dev)  # (N,) the last draw starts beside an object ...
        self.aim = torch.zeros(env.n, dtype=torch.long, device=dev)  # ... in this slot
        self.centre, self.size = (torch.tensor(v, device=dev) for v in (env.cfg.zone.center, env.cfg.zone.size))  # m
        self.axes, self.q, self.clear = self._lattices()  # as env.start_axes, env.start_q, tables.clear
        # per start lattice (wrist straight, tilted), m: outline and area points relative to the tcp (L, H, 2) and
        # (L, A, 2), largest distance of the hand from an area point (L,), height of the tcp above its lowest point (L,)
        self.outline, self.area, self.cover, self.below = self._hand()
        # per bank state and slot, m: outline relative to the body origin (S, K, O, 2), its largest radius, top (S, K)
        self.shape, self.foot, self.top = self._objects()

    def schedule(self, progress: float) -> None:
        """Share and largest gap at `progress` in [0, 1] of the training stage: linear until `anneal`."""
        c, x = self.cfg, min(1.0, progress / self.cfg.anneal)
        self.p = c.p_start + (c.p_end - c.p_start) * x
        self.gap = c.gap[0] + (c.gap[1] - c.gap[0]) * x

    def __call__(self, pick: torch.Tensor, tilted: torch.Tensor, p: torch.Tensor,
                 which: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Replace a share of the usual starts.

        Args:
            pick: (N,) long bank states. tilted: (N,) bool drawn wrist. p: (N, 3) tcp of the usual start, base frame, m.
            which: (N,) long its wrist lattice.
        Returns:
            p and which with the starts beside an object in place of the usual ones (`use`).
        """
        spot, wrist = self.draw(pick, tilted.long()[:, None].expand(-1, SPOTS))
        return torch.where(self.use[:, None], spot, p), torch.where(self.use, wrist, which)

    def draw(self, pick: torch.Tensor, wrist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Tcp (N, 3), base frame, m, beside an object of the bank states `pick` (N,), and the lattice (N,) long of its
        hand; valid, and to be used, where `use` is set. wrist: (N, SPOTS) long lattice for each direction tried."""
        env, tables, n = self.env, self.env.tables, self.env.n
        rand = lambda *s: torch.rand(n, *s, generator=self.gen, device=env.device)  # noqa: E731
        rows = torch.arange(n, device=env.device)
        xy_obj, valid = env.bank_pose[pick][..., :2], env.bank_valid[pick]  # (N, K, 2), (N, K)
        count = valid.sum(1)  # filled slots come first
        self.aim = torch.minimum((rand() * count).long(), count - 1)
        angle, gap = 2 * math.pi * rand(SPOTS), NEAR + (self.gap - NEAR) * rand(SPOTS)
        u = torch.stack([angle.cos(), angle.sin()], -1)  # (N, SPOTS, 2)
        others = valid & (torch.arange(env.k, device=env.device) != self.aim[:, None])
        foot = torch.where(others, self.foot[pick], -torch.inf)  # -inf: never under the hand
        shape, xy, under = self.shape[pick, self.aim], [], []
        for i in range(SPOTS):  # one direction at a time: the pairs of outline points are the largest tensors
            hand, area = self.outline[wrist[:, i]], self.area[wrist[:, i]]
            if tables.leans:  # the hand turns with the robot (its lean moves the outline by a few mm only: left out)
                hand, area = (torch.einsum("nij,nhj->nhi", tables.rot[:, :2, :2], v) for v in (hand, area))
            xy.append(xy_obj[rows, self.aim] + self._clear_of(hand, shape, u[:, i], gap[:, i])[:, None] * u[:, i])
            under.append(torch.cdist(xy[-1][:, None] + area, xy_obj).amin(1) < foot + self.cover[wrist[:, i]][:, None])
        xy, under = torch.stack(xy, 1), torch.stack(under, 1)  # (N, SPOTS, 2), (N, SPOTS, K)
        z = (env.table_z + (self.top[pick][:, None] * under).amax(-1) + env.cfg.start.clearance
             + self.below[wrist])
        spot = tables.to_base(torch.cat([xy, z[..., None]], -1))  # (N, SPOTS, 3)
        clear = lattice_clear(self.axes, self.clear, spot.flatten(0, 1), wrist.flatten())
        ok = clear.view(n, SPOTS) > (tables.table_top() + MARGIN)[:, None]
        ok &= (z <= tables.top) & ((xy - self.centre).abs() <= self.size / 2).all(-1)
        self.use = ok.any(1) & (rand() < self.p)
        first = ok.float().argmax(1)
        return spot[rows, first], wrist[rows, first]

    @staticmethod
    def _clear_of(hand: torch.Tensor, shape: torch.Tensor, u: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
        """Distance (N,), m, of the tcp from the object origin along the unit vectors u (N, 2) at which the nearest pair
        of hand (N, H, 2) and object (N, O, 2) outline points is `gap` (N,) m apart; farther out all are farther."""
        side = torch.stack([-u[:, 1], u[:, 0]], -1)
        diff = lambda v: (shape @ v[..., None]).mT - hand @ v[..., None]  # noqa: E731  (N, H, O) object - hand
        root = gap.square()[:, None, None] - diff(side).square()  # < 0: the pair passes at more than the gap
        return torch.where(root >= 0, diff(u) + root.clamp(min=0).sqrt(), 0.0).amax((1, 2))

    def _lattices(self) -> tuple[list, torch.Tensor, torch.Tensor]:
        """Coordinates of the start lattices, m, their arm angles, rad, and the table each cell clears, m (ik.py)."""
        return self.env.start_axes, self.env.start_q, self.env.tables.clear

    def _hand(self) -> tuple[torch.Tensor, ...]:
        """Outline, area points, cover radius and height below the tcp of the start hand (see `__init__`). The whole
        hand counts, not only what is below the tcp: objects can be taller."""
        env, posture = self.env, self.env._start_hand_one()
        middle = tuple(len(a) // 2 for a in self.axes)
        return self._outlines([(lattice[middle], posture) for lattice in self.q])

    def _outlines(self, starts: list) -> tuple[torch.Tensor, ...]:
        """What `_hand` returns, for every (arm angles (n_arm,), hand posture (n_hand,) or None: open) in `starts`."""
        env, m, d, out = self.env, self.env.mjm, mujoco.MjData(self.env.mjm), []
        geoms = env.hand_geom.nonzero()[:, 0].cpu().numpy()
        qadr = env.qadr.cpu().numpy()
        for arm, posture in starts:
            d.qpos[:] = env.qpos0.cpu().numpy()
            d.qpos[qadr[:env.n_arm]] = arm.cpu().numpy()
            if posture is not None:
                d.qpos[qadr[env.n_arm:]] = posture
                env.follow_np(d.qpos)
            mujoco.mj_kinematics(m, d)
            tcp = d.site_xpos[env.tcp_site]
            edge, area = (torch.as_tensor(p - tcp[:2], dtype=torch.float32)[None] for p in geom_outline(m, d, geoms))
            every = lambda p: torch.ones(p.shape[:2], dtype=torch.bool)  # noqa: E731
            fill, cover = spread(area, every(area), AREA_POINTS)
            out.append((spread(edge, every(edge), self.hand_points)[0][0], fill[0], cover[0],
                        torch.tensor(tcp[2] - self._lowest(m, d, geoms))))
        return tuple(torch.stack(v).float().to(env.device) for v in zip(*out))

    @staticmethod
    def _lowest(m: mujoco.MjModel, d: mujoco.MjData, geoms: np.ndarray) -> float:
        """Height of the lowest point of the geoms' bounding spheres, m, as the usual starts count it."""
        return (d.geom_xpos[geoms, 2] - m.geom_rbound[geoms]).min()

    def _points(self) -> torch.Tensor:
        """(L, P, 3) points of every split object, object frame, m: well spread over its surface cloud and the corners
        of its collision meshes. The cloud alone misses thin tips (the shaft of a screwdriver: by 6 cm)."""
        env, m, fields, out = self.env, self.env.mjm, self.env.fields, []
        body, solid = m.geom_bodyid, env.obj_geom.cpu().numpy()
        for s, lib in enumerate(env.lib_ids.tolist()):
            p = [env.clouds[lib, :, :3]]
            for i, slot in (env.world_objs == s).nonzero()[:1].tolist():  # a world that has it, none if there are few
                for g in (solid & (body == int(env.obj_body[slot]))).nonzero()[0]:
                    k, rot = fields["geom_dataid"][i, g], np.zeros(9)
                    if k >= 0:
                        mujoco.mju_quat2Mat(rot, fields["geom_quat"][i, g].astype(np.float64))
                        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ rot.reshape(3, 3).T
                        p.append(torch.as_tensor(v + fields["geom_pos"][i, g], dtype=torch.float32, device=env.device))
            p = torch.cat(p)[None]
            out.append(spread(p, torch.ones(p.shape[:2], dtype=torch.bool, device=env.device), env.clouds.shape[1])[0])
        return torch.cat(out)

    def _objects(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Outline, footprint radius and height of the top of the slot objects of every bank state in its resting pose
        (see `__init__`)."""
        env, points, shape, foot, top = self.env, self._points(), [], [], []
        sets = torch.repeat_interleave(torch.arange(len(env.bank_count), device=env.device), env.bank_count)
        objs = torch.as_tensor(env.object_sets, device=env.device)[sets].gather(1, env.bank_active)  # (S, K)
        for obj, pose in zip(objs.split(CHUNK), env.bank_pose.split(CHUNK)):
            v = points[obj]  # (s, K, P, 3) object frame
            w, q = pose[..., None, 3:4], pose[..., None, 4:7].expand_as(v)
            t = 2 * torch.cross(q, v, dim=-1)
            v = v + w * t + torch.cross(q, t, dim=-1)  # rotated by the unit quaternion (w, q)
            shape.append(cloud_outline(v[..., :2].flatten(0, 1), OBJECT_POINTS).unflatten(0, obj.shape))
            foot.append(v[..., :2].norm(dim=-1).amax(-1))
            top.append(v[..., 2].amax(-1) + pose[..., 2] - env.table_z)
        return torch.cat(shape), torch.cat(foot), torch.cat(top)
