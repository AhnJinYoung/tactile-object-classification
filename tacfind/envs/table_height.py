"""Random table height per episode (`randomize.table_height` [lo, hi], m, relative to the nominal table; [0, 0]: off).

Sits under `BinEnv._reset`. The ROBOT moves, not the table: in a world whose table is h higher, the robot's fixed base
body gets z = -h (per-world `body_pos`). So "world" stays the table's frame (objects, zone, start banks, rewards and
renderings are unchanged) and only what the robot itself measures is converted to its base frame: p_base = p_world +
(0, 0, h) (`to_base`). The policy is never told h; it has to feel for the table.
Start poses come from the base-frame inverse-kinematics lattices (`ik.py`), which then cover every height. Where the
tilted wrist cannot reach a spot (high tables), another spot is drawn, then the fingers-down wrist is used.
"""

import mujoco
import numpy as np
import torch

from tacfind.envs.ik import N_ARM, height_range, lattice_ok, lattice_q, solve_lattice

BANDS = ("low", "mid", "high")  # success is logged for h < -BAND, in between and h > BAND
BAND = 0.17  # m
SPOTS = 4  # start spots drawn per world; the first reachable one is used


class TableHeight:
    """Table height (N,) of every world's episode, m, and what depends on it.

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
        self.base = env.mjm.body("base").id
        self.body_pos = torch.as_tensor(env.mjm.body_pos, dtype=torch.float32, device=dev)  # (nbody, 3)
        self.top = env.table_z + env.cfg.explorer.z_range[1]  # highest start of the tcp, table frame, m
        tilts = [0.0] + [env.cfg.explorer.grasp_tilt] * (len(env.start_q) - 1)
        self.cells = torch.stack([torch.as_tensor(env.ik_cells[t], device=dev) for t in tilts])  # reachable cells
        self.centre = torch.tensor(env.cfg.zone.center, device=dev)
        self.size = torch.tensor(env.cfg.zone.size, device=dev)
        self.leads = self._comply_leads() if getattr(env.cfg, "arm_force_limit", None) else None

    def draw(self, mask: torch.Tensor) -> None:
        """New uniform heights for the worlds in `mask` (N,)."""
        u = torch.rand(self.env.n, generator=self.gen, device=self.env.device)
        self.set(mask, self.lo + (self.hi - self.lo) * u)

    def set(self, mask: torch.Tensor, value: torch.Tensor) -> None:
        """Heights `value` (N,), m, for the worlds in `mask` (N,) (e.g. those a stored start state was built at)."""
        self.value = torch.where(mask, value, self.value)

    def apply(self, mask: torch.Tensor) -> None:
        """Move the robot bases of the worlds in `mask` (N,); the next `sim.forward` shows it."""
        env = self.env
        pos = self.body_pos.expand(env.n, -1, -1).clone()
        pos[:, self.base, 2] -= self.value
        env.sim.set_model(mask, "body_pos", pos)
        if self.leads is not None:  # linear interpolation over the height
            x = (self.value - self.lo) / max(self.hi - self.lo, 1e-9) * (len(self.leads) - 1)
            k = x.floor().long().clamp(0, len(self.leads) - 2)
            env.comply_lead = torch.lerp(self.leads[k], self.leads[k + 1], (x - k)[:, None])  # (N, 6)

    def to_base(self, p: torch.Tensor) -> torch.Tensor:
        """Points (N, ..., 3) from the world (= table) frame to the robot base frame, m."""
        h = self.value.view(-1, *[1] * (p.dim() - 2))
        return torch.cat([p[..., :2], (p[..., 2] + h)[..., None]], -1)

    def start_q(self, pick: torch.Tensor) -> torch.Tensor:
        """Search start: arm angles (N, 6) for bank states `pick` (N,). The tcp is uniform over the zone, its height
        uniform from `start.clearance` above the tallest object up to `top`, so it does not give the height away."""
        env, n, dev = self.env, self.env.n, self.env.device
        rand = lambda *s: torch.rand(n, *s, generator=self.gen, device=dev)  # noqa: E731
        tilted = rand() < env.tilt_prob
        below = torch.where(tilted, max(getattr(env, "below_tilt", 0.0), env.hand_below_tcp), env.hand_below_tcp)
        low = (env.table_z + env.bank_top[pick] + env.cfg.start.clearance + below).clamp(max=self.top)
        z = low + rand() * (self.top - low)
        xy = torch.cat([self.centre + (rand(SPOTS, 2) - 0.5) * self.size, self.centre.expand(n, 1, 2)], 1)
        p = self.to_base(torch.cat([xy, z[:, None, None].expand(-1, SPOTS + 1, 1)], -1))  # last spot: zone centre
        p = p.repeat(1, 2, 1)  # (N, 2 (SPOTS + 1), 3): every spot with the drawn wrist, then fingers down
        which = (tilted[:, None] * (torch.arange(p.shape[1], device=dev) <= SPOTS)).long()
        ok = lattice_ok(env.start_axes, self.cells, p.flatten(0, 1), which.flatten()).view(n, -1)
        first = torch.where(ok.any(1), ok.float().argmax(1), p.shape[1] - 1)
        rows = torch.arange(n, device=dev)
        return lattice_q(env.start_axes, env.start_q, p[rows, first], which[rows, first])

    def counts(self, done: torch.Tensor, success: torch.Tensor) -> dict:
        """Search-start episodes that ended (N,) and succeeded (N,), split by height band (logger: success_search_*)."""
        band = (self.value > -BAND).long() + (self.value > BAND).long()
        out = {}
        for k, name in enumerate(BANDS):
            out |= {f"c/ep_search_{name}": (done & (band == k)).float(),
                    f"c/succ_search_{name}": (success & (band == k)).float()}
        return out

    def _comply_leads(self, n: int = 11) -> torch.Tensor:
        """(n, 6) `BinEnv.comply_lead` at n heights: its lever arms with the tcp at the home spot above that table."""
        env, m = self.env, self.env.mjm
        axes, q = solve_lattice(env, 0.0)
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        p = env.tcp_home.cpu() + torch.tensor([[0.0, 0.0, 1.0]]) * torch.linspace(self.lo, self.hi, n)[:, None]
        arm = lattice_q([t(a) for a in axes], t(q)[None], p).numpy()
        d, jacp, out = mujoco.MjData(m), np.zeros((3, m.nv)), []
        d.qpos[:] = env.qpos0.cpu().numpy()
        for row in arm:
            d.qpos[env.qadr[:N_ARM].cpu().numpy()] = row
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_jacSite(m, d, jacp, None, env.tcp_site)
            out.append(np.linalg.norm(jacp[:, env.vadr[:N_ARM].cpu().numpy()], axis=0))
        return t(env.cfg.arm_force_limit * np.stack(out) / m.actuator_gainprm[:N_ARM, 0]).to(env.device)


class LowPoint:
    """Observation `low_point`: height of the lowest fingertip pad above the lowest any pad has reached this episode,
    m / 0.25, clamped to [0, 4]. A real robot computes it from its joint angles."""

    def __init__(self, env):
        self.env, self.low = env, torch.zeros(env.n, device=env.device)

    def __call__(self, first: torch.Tensor) -> torch.Tensor:
        """(N, 1) value after this step; `first` (N,) bool: the episode starts here."""
        z = self.env.sim.geom_xpos[:, self.env.tactile.pad_geom, 2].amin(1)
        self.low = torch.where(first, z, torch.minimum(self.low, z))
        return ((z - self.low) / 0.25).clamp(0.0, 4.0)[:, None]
