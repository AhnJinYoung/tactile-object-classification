"""Random table height per episode (`randomize.table_height` [lo, hi], m, relative to the nominal table; [0, 0]: off).

Sits under `BinEnv._reset`. The ROBOT moves, not the table: in a world whose table is h higher, the robot's fixed base
body gets z = -h (per-world `body_pos`). So "world" stays the table's frame (objects, zone, start banks, rewards and
renderings are unchanged) and only what the robot itself measures is converted to its base frame: p_base = p_world +
(0, 0, h) (`to_base`). The policy is never told h; it has to feel for the table.
Start poses come from the base-frame inverse-kinematics lattices (`ik.py`), which then cover every height. Above about
+0.1 m the upper arm meets the near table edge for many spots, and the tilted wrist runs out of reach: there another
spot is drawn, then the fingers-down wrist is used, at last the spot with the most clearance.

With `randomize.real` the robot also stands a little askew: per episode it leans (roll and pitch), turns (yaw) and is
shifted in x and y, about the origin of its base body. A world-frame spot p is then where the robot, thinking it stands
straight in its nominal place, sees p_base = origin + R^T (p - origin') (origin' = origin + shift - height, R = the
lean); directions turn with R^T (`turn`). The hand's start orientation is the usual one in the base frame, so it leans
with the robot. Gravity stays along the table's normal.
"""

import mujoco
import numpy as np
import torch

from tacfind.envs.ik import arm_links, height_range, lattice_clear, lattice_q, lean_drift, lean_range, solve_lattice

BANDS = ("low", "mid", "high")  # success is logged apart for the lowest, middle and highest third of the range
BAND = 0.17  # x the width of the range: half the middle band
SPOTS = 8  # start spots drawn per world; the first usable one is used
MARGIN = 0.01  # m between the arm links and the table at a start


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of (w, x, y, z) quaternions (..., 4)."""
    w, v = a[..., :1] * b[..., :1] - (a[..., 1:] * b[..., 1:]).sum(-1, keepdim=True), torch.cross(
        *torch.broadcast_tensors(a[..., 1:], b[..., 1:]), dim=-1)
    return torch.cat([w, a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] + v], -1)


def lean_quat(rpy: torch.Tensor) -> torch.Tensor:
    """(..., 4) quaternions (w, x, y, z) of roll, pitch, yaw angles (..., 3), rad (fixed axes x, y, z in that order)."""
    axis = torch.eye(3, device=rpy.device, dtype=rpy.dtype)
    x, y, z = (torch.cat([(a / 2).cos(), (a / 2).sin() * axis[k]], -1) for k, a in enumerate(rpy.split(1, -1)))
    return quat_mul(z, quat_mul(y, x))


def quat_mat(q: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) rotation matrices of unit quaternions (w, x, y, z) (..., 4)."""
    basis = torch.eye(3, device=q.device, dtype=q.dtype)
    pure = torch.nn.functional.pad(basis, (1, 0)).expand(*q.shape[:-1], 3, 4)  # R e_k = q (0, e_k) q*
    q = q[..., None, :]
    return quat_mul(quat_mul(q, pure), q * q.new_tensor([1, -1, -1, -1]))[..., 1:].transpose(-1, -2)


class TableHeight:
    """Table height (N,) of every world's episode, m, the robot's lean against the table, and what depends on them.

    Args:
        env: the `BinEnv` after its constants and start lattices are set (`start.random` is required: the home pose
            alone would put the hand into a high table).
    """

    def __init__(self, env):
        assert env.cfg.start.random, "randomize.table_height needs start.random"
        mem = getattr(env.cfg, "memory", None)
        assert not (mem and mem.enabled), "the touch memory (memory.py) works in the table frame: not converted"
        self.env, dev = env, env.device
        self.lo, self.hi = height_range(env.cfg)
        self.gen = torch.Generator(dev).manual_seed(env.gen.initial_seed() + 104729)  # the other draws stay the same
        self.value = torch.zeros(env.n, device=dev)
        self.band = BAND * (self.hi - self.lo)
        self.leans = any(lean_range(env.cfg))  # the robot stands askew: all below; else only the height counts
        lean, turn, shift = lean_range(env.cfg)
        self.largest = torch.tensor([lean, lean, turn, shift, shift], device=dev)
        self.lean = torch.zeros(env.n, 5, device=dev)  # roll, pitch, yaw, rad; shift x, y, m
        self.rot = torch.eye(3, device=dev).expand(env.n, 3, 3)  # base axes in the world frame
        assert not (self.leans and getattr(env.cfg, "task_space", False)), "tcp twist actions: not converted"
        self.base = env.mjm.body("base").id
        self.body_pos = torch.as_tensor(env.mjm.body_pos, dtype=torch.float32, device=dev)  # (nbody, 3)
        self.body_quat = torch.as_tensor(env.mjm.body_quat, dtype=torch.float32, device=dev)  # (nbody, 4)
        self.origin = self.body_pos[self.base]
        self.table_geom = env.mjm.geom("table").id
        self.arm_geom = torch.zeros(env.mjm.ngeom, dtype=torch.bool, device=dev)
        self.arm_geom[arm_links(env.mjm, env.robot)] = True
        self.leads = None
        far, side = (np.abs(env.cfg.zone.center) + np.asarray(env.cfg.zone.size) / 2 + lean_drift(env)[:2]).tolist()
        edge = env.cfg.table.edge_x
        self.corners = torch.tensor([[x, y, env.table_z] for x in (edge, float(np.copysign(far, edge)))
                                     for y in (-side, side)], device=dev)  # (4, 3) where the arm can be over the table
        if env.arm_starts:  # its own start poses (arm_starts.py)
            self.top = env.arm_starts.top
            return
        self.top = env.table_z + env.cfg.explorer.z_range[1]  # highest start of the tcp, table frame, m
        tilts = [0.0] + [env.cfg.explorer.grasp_tilt] * (len(env.start_q) - 1)
        self.clear = torch.stack([torch.as_tensor(env.ik_clear[t], dtype=torch.float32, device=dev) for t in tilts])
        self.centre = torch.tensor(env.cfg.zone.center, device=dev)
        self.size = torch.tensor(env.cfg.zone.size, device=dev)
        self.best = self._best_spots()
        if getattr(env.cfg, "arm_force_limit", None):
            self.leads = self._comply_leads()

    def draw(self, mask: torch.Tensor) -> None:
        """New uniform heights (and leans) for the worlds in `mask` (N,)."""
        rand = lambda *s: torch.rand(self.env.n, *s, generator=self.gen, device=self.env.device)  # noqa: E731
        self.set(mask, self.lo + (self.hi - self.lo) * rand(), (2 * rand(5) - 1) * self.largest if self.leans else None)

    def set(self, mask: torch.Tensor, value: torch.Tensor, lean: torch.Tensor | None = None) -> None:
        """Heights `value` (N,), m, and leans (N, 5) (as `self.lean`; None: unchanged) for the worlds in `mask` (N,)
        (e.g. those a stored start state was built at)."""
        self.value = torch.where(mask, value, self.value)
        if lean is not None:
            self.lean = torch.where(mask[:, None], lean, self.lean)
            self.rot = quat_mat(lean_quat(self.lean[:, :3]))

    def apply(self, mask: torch.Tensor) -> None:
        """Move the robot bases of the worlds in `mask` (N,); the next `sim.forward` shows it."""
        env = self.env
        pos = self.body_pos.expand(env.n, -1, -1).clone()
        pos[:, self.base, 2] -= self.value
        if self.leans:
            pos[:, self.base, :2] += self.lean[:, 3:]
            quat = self.body_quat.expand(env.n, -1, -1).clone()
            quat[:, self.base] = quat_mul(lean_quat(self.lean[:, :3]), quat[:, self.base])
            env.sim.set_model(mask, "body_quat", quat)
        env.sim.set_model(mask, "body_pos", pos)
        if self.leads is not None:  # linear interpolation over the height
            x = (self.value - self.lo) / max(self.hi - self.lo, 1e-9) * (len(self.leads) - 1)
            k = x.floor().long().clamp(0, len(self.leads) - 2)
            env.comply_lead = torch.lerp(self.leads[k], self.leads[k + 1], (x - k)[:, None])  # (N, n_arm)

    def to_base(self, p: torch.Tensor) -> torch.Tensor:
        """Points (N, ..., 3) from the world (= table) frame to the robot base frame, m."""
        if self.leans:
            here = torch.cat([self.origin[:2] + self.lean[:, 3:], (self.origin[2] - self.value)[:, None]], 1)
            return self.origin + self.turn(p - here.view(-1, *[1] * (p.dim() - 2), 3))
        h = self.value.view(-1, *[1] * (p.dim() - 2))
        return torch.cat([p[..., :2], (p[..., 2] + h)[..., None]], -1)

    def turn(self, v: torch.Tensor) -> torch.Tensor:
        """Directions (N, ..., 3) from the world to the robot base frame."""
        return torch.einsum("nji,n...j->n...i", self.rot, v) if self.leans else v

    @property
    def tilt(self) -> torch.Tensor:
        """(N,) angle between the robot's and the table's vertical, rad."""
        return torch.atan2(self.rot[:, :2, 2].norm(dim=1), self.rot[:, 2, 2])

    @property
    def state(self) -> torch.Tensor:
        """(N,) heights, m, or with leans (N, 6) height and lean: what `place` needs to draw the robot later."""
        return torch.cat([self.value[:, None], self.lean], 1) if self.leans else self.value

    def place(self, model: mujoco.MjModel, state) -> None:
        """Put the robot base of a CPU model where one world's `state` (a height or (6,)) has it (rendering)."""
        state = torch.as_tensor(state, dtype=torch.float32).cpu().reshape(-1)
        body, height = model.body("base"), float(state[0])
        body.pos[2] = self.env.mjm.body("base").pos[2] - height
        if len(state) > 1:
            body.pos[:2] = self.env.mjm.body("base").pos[:2] + state[4:].numpy()
            body.quat[:] = quat_mul(lean_quat(state[1:4]), self.body_quat[self.base].cpu()).numpy()

    def table_top(self) -> torch.Tensor:
        """(N,) highest point of the table top where the arm can be over it, along the robot's own vertical, m."""
        if not self.leans:
            return self.env.table_z + self.value
        return self.to_base(self.corners.expand(self.env.n, 4, 3))[..., 2].amax(1)

    def start_q(self, pick: torch.Tensor) -> torch.Tensor:
        """Search start: arm angles (N, n_arm) for bank states `pick` (N,). The tcp is uniform over the zone, its height
        uniform from `start.clearance` above the tallest object up to `top`, so it does not give the height away.
        `start.beside`: a share of them low beside an object instead (beside.py)."""
        env, n, dev = self.env, self.env.n, self.env.device
        rand = lambda *s: torch.rand(n, *s, generator=self.gen, device=dev)  # noqa: E731
        tilted = rand() < env.tilt_prob
        below = torch.where(tilted, max(getattr(env, "below_tilt", 0.0), env.hand_below_tcp), env.hand_below_tcp)
        low = (env.table_z + env.bank_top[pick] + env.cfg.start.clearance + below).clamp(max=self.top)
        z = low + rand() * (self.top - low)
        layer = ((z + self.value - env.start_axes[2][0]) / (env.start_axes[2][1] - env.start_axes[2][0])).long()
        xy = self.centre + (rand(SPOTS, 2) - 0.5) * self.size
        xy = torch.cat([xy, self.best[layer.clamp(0, len(self.best) - 1)][:, None]], 1)  # last: the clearest spot
        p = self.to_base(torch.cat([xy, z[:, None, None].expand(-1, SPOTS + 1, 1)], -1))
        p = p.repeat(1, 2, 1)  # (N, 2 (SPOTS + 1), 3): every spot with the drawn wrist, then fingers down
        which = (tilted[:, None] * (torch.arange(p.shape[1], device=dev) <= SPOTS)).long()
        clear = lattice_clear(env.start_axes, self.clear, p.flatten(0, 1), which.flatten()).view(n, -1)
        ok = clear > (self.table_top() + MARGIN)[:, None]
        first = torch.where(ok.any(1), ok.float().argmax(1), p.shape[1] - 1)
        rows = torch.arange(n, device=dev)
        p, which = p[rows, first], which[rows, first]
        if env.beside:
            p, which = env.beside(pick, tilted, p, which)
        return lattice_q(env.start_axes, env.start_q, p, which)

    def _best_spots(self) -> torch.Tensor:
        """(nz-1, 2) xy of the cell inside the zone where the straight-down arm clears the highest table, per layer."""
        x, y = ((a[1:] + a[:-1]) / 2 for a in self.env.start_axes[:2])
        xy = torch.stack(torch.meshgrid(x, y, indexing="ij"), -1).flatten(0, 1)  # (cells, 2)
        inside = ((xy - self.centre).abs() <= self.size / 2).all(1)
        score = self.clear[0].flatten(0, 1).masked_fill(~inside[:, None], -torch.inf)
        return xy[score.argmax(0)]

    def arm_on_table(self, depth: float) -> torch.Tensor:
        """(N,) bool: an arm link (not the hand) is deeper than `depth`, m, in the table."""
        c = self.env.sim.contacts()
        g = c["geom"]
        hit = c["valid"] & (g == self.table_geom).any(1) & self.arm_geom[g].any(1) & (c["dist"] < -depth)
        return torch.zeros(self.env.n, device=self.env.device).index_add_(0, c["world"], hit.float()) > 0

    def counts(self, done: torch.Tensor, success: torch.Tensor) -> dict:
        """Search-start episodes that ended (N,) and succeeded (N,), split by height band (logger: success_search_*)."""
        off = self.value - (self.lo + self.hi) / 2
        band = (off > -self.band).long() + (off > self.band).long()
        out = {}
        for k, name in enumerate(BANDS):
            out |= {f"c/ep_search_{name}": (done & (band == k)).float(),
                    f"c/succ_search_{name}": (success & (band == k)).float()}
        return out

    def _comply_leads(self, n: int = 11) -> torch.Tensor:
        """(n, n_arm) `BinEnv.comply_lead` at n heights: its lever arms with the tcp at the home spot above that table."""
        env, m = self.env, self.env.mjm
        axes, q = solve_lattice(env, 0.0)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        p = env.tcp_home.cpu() + torch.tensor([[0.0, 0.0, 1.0]]) * torch.linspace(self.lo, self.hi, n)[:, None]
        arm = lattice_q([t(a) for a in axes], t(q)[None], p).numpy()
        d, jacp, out = mujoco.MjData(m), np.zeros((3, m.nv)), []
        d.qpos[:] = env.qpos0.cpu().numpy()
        for row in arm:
            d.qpos[env.qadr[:env.n_arm].cpu().numpy()] = row
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, None, env.tcp_site)
            out.append(np.linalg.norm(jacp[:, env.vadr[:env.n_arm].cpu().numpy()], axis=0))
        return t(env.cfg.arm_force_limit * np.stack(out) / m.actuator_gainprm[:env.n_arm, 0]).to(env.device)


class LowPoint:
    """Observation `low_point`: height of the lowest fingertip pad above the lowest any pad has reached this episode,
    m / 0.25, clamped to [0, 4]. A real robot computes it from its joint angles."""

    def __init__(self, env):
        self.env, self.low = env, torch.zeros(env.n, device=env.device)

    def __call__(self, first: torch.Tensor, pads: torch.Tensor | None = None) -> torch.Tensor:
        """(N, 1) value after this step; `first` (N,) bool: the episode starts here; `pads` (N, 5, 3): pad centres,
        world frame, m, as the robot's joint readings give them (None: the true ones)."""
        pads = self.env.sim.geom_xpos[:, self.env.tactile.pad_geom] if pads is None else pads
        z = (self.env.to_base(pads) if self.env.tables and self.env.tables.leans else pads)[..., 2].amin(1)
        self.low = torch.where(first, z, torch.minimum(self.low, z))
        return ((z - self.low) / 0.25).clamp(0.0, 4.0)[:, None]
