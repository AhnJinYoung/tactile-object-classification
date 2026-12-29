"""What the hand does with an object it has touched (`collect.after`, off by default): reward terms of `collect.py`.

v39 touched an object and moved on. These terms are about the object a pad pushed on last (`slot`):
    follow   potential 1 - tanh(d / `follow_scale`), d = its grasp distance (`privileged.py`: thumb-finger pad midpoint
             to its box), m: stay with it and bring it between thumb and fingers
    wrap     potential in [0, 1]: thumb and fingers close to opposite sides of it (`wrap_potential`); an object wider
             than the hand's opening can only be wrapped with a wider hand
    quick    in the first step of the episode an object is clamped: 1 - (time since its first touch) / `quick_time`, at
             least 0; not in episodes that start around an object. Only the episode's first clamp: paid per object,
             clamping and dropping one after the other would pay more than lifting one
follow and wrap pay w x (`GAMMA` Phi(s') - Phi(s)) like `grip.py`: losing or pushing the object away costs what coming
near it paid, a cycle earns nothing. Phi = 0 before the first touch, for an object off the table and at a true terminal.
Simulator-only quantities (poses, clouds): rewards and metrics, never the observation. Nothing here names a robot: pads
and their thickness come from the env's `tactile.pad_geom` and its model.
"""

import math

import mujoco
import torch

GAMMA = 0.99  # equals ppo.gamma, as `collect.grip.gamma`
N_POINTS = 256  # surface points per object (a random subset of its cloud)


def last_slot(slot: torch.Tensor, touch: torch.Tensor) -> torch.Tensor:
    """The object touched last: `slot` (N,) long (-1 none yet) while it is still touched or nothing is, else the object
    under the most pads. touch: (N, 5, K) bool, the pad pushes on the object. Returns (N,) long."""
    pads = touch.sum(1)  # (N, K)
    still = (slot >= 0) & (pads.gather(1, slot.clamp(min=0)[:, None])[:, 0] > 0)
    return torch.where(still | (pads.amax(1) == 0), slot, pads.argmax(1))


def pad_depth(model: mujoco.MjModel, geoms: list[int]) -> torch.Tensor:
    """(len(geoms),) distance from each pad's centre (mesh geom) to the nearest face of its convex hull, m, about how
    far the centre stays from what the pad touches (Sharpa 3.8 to 4.2 mm, Revo 2 1.6 to 5.7 mm). The smallest reach over
    2000 directions, so up to a few tenths of a mm too large."""
    i = torch.arange(2000, dtype=torch.float64) + 0.5
    z, a = 1 - i / 1000, i * math.pi * (1 + math.sqrt(5))
    along = torch.stack([(1 - z * z).sqrt() * a.cos(), (1 - z * z).sqrt() * a.sin(), z])  # (3, 2000)
    mesh = [model.geom_dataid[g] for g in geoms]
    verts = [torch.tensor(model.mesh_vert[model.mesh_vertadr[k]:][:model.mesh_vertnum[k]]).double() for k in mesh]
    return torch.stack([(v @ along).amax(0).amin() for v in verts]).float()


def wrap_potential(pads: torch.Tensor, points: torch.Tensor, normals: torch.Tensor, depth: torch.Tensor,
                   scale: float) -> torch.Tensor:
    """How well thumb and fingers enclose an object: mean over the two best fingers j of s_thumb s_j (1 - n_thumb . n_j)
    / 2, with s = exp(-gap / scale) of a pad's gap to its nearest surface point and n the outward normal there.

    Args:
        pads: (N, 5, 3) pad centres, thumb first, m. points, normals: (N, P, 3) surface points, m, and outward unit
            normals. All in one frame, e.g. the object's. depth: (5,) pad centre to pad surface, m. scale: m.
    Returns:
        (N,) in [0, 1].
    """
    d, near = torch.cdist(pads, points).min(2)  # (N, 5)
    s = torch.exp(-(d - depth).clamp(min=0) / scale)
    n = normals.gather(1, near[..., None].expand(-1, -1, 3))  # (N, 5, 3)
    pair = s[:, :1] * s[:, 1:] * (1 - (n[:, :1] * n[:, 1:]).sum(-1)) / 2  # (N, 4)
    return pair.clamp(0, 1).topk(2, dim=1).values.mean(1)


class AfterTouch:
    """The three terms and their per-episode state. Args: env: the `BinEnv`. cfg: `collect.after`."""

    def __init__(self, env, cfg):
        n, k, dev = env.n, env.k, env.device
        self.env, self.cfg, self.dt = env, cfg, env.cfg.timestep * env.cfg.substeps
        self.slot = torch.full((n,), -1, dtype=torch.long, device=dev)  # object touched last, -1 none yet
        self.since = torch.full((n, k), -1, dtype=torch.long, device=dev)  # step of each object's first touch, -1 none
        self.paid = torch.zeros(n, dtype=torch.bool, device=dev)  # any object clamped before in this episode
        self.phi = {name: torch.zeros(n, device=dev) for name in ("follow", "wrap")}  # potentials, previous step
        self.depth = pad_depth(env.mjm, env.tactile.pad_geom.tolist()).to(dev)  # (5,) m

    def reset(self, mask: torch.Tensor) -> None:
        """Episode start of the worlds in `mask` (N,): nothing touched, potentials 0."""
        self.slot = torch.where(mask, -1, self.slot)
        self.since = torch.where(mask[:, None], -1, self.since)
        self.paid = self.paid & ~mask
        self.phi = {k: torch.where(mask, 0.0, v) for k, v in self.phi.items()}  # where, not *: NaN must not survive

    def __call__(self, touch: torch.Tensor, clamp: torch.Tensor, terminal: torch.Tensor) -> tuple[dict, dict]:
        """Terms and logs of the step just taken.

        Args:
            touch: (N, 5, K) bool, the pad pushes on the object. clamp: (N, K) bool, clamped objects.
            terminal: (N,) bool, the episode ends as a failure (Phi(s') = 0).
        Returns:
            reward terms "r/<term>" (N,); "m/follow", "m/wrap" potentials and "c/quick_grip" the bonus was paid (N,).
        """
        self.slot = last_slot(self.slot, touch & self.env.slot_valid[:, None])
        quick = self._quick(touch.any(1), clamp)
        phi, terms = self._potentials(), {"r/quick": self.cfg.w_quick * quick}
        for k, w in (("follow", self.cfg.w_follow), ("wrap", self.cfg.w_wrap)):
            after = torch.where(terminal, 0.0, phi[k])
            terms[f"r/{k}"], self.phi[k] = w * (GAMMA * after - self.phi[k]), after
        return terms, {f"m/{k}": v for k, v in phi.items()} | {"c/quick_grip": (quick > 0).float()}

    def _potentials(self) -> dict[str, torch.Tensor]:
        """Phi of both terms (N,) at the current state."""
        env, cfg, slot = self.env, self.cfg, self.slot.clamp(min=0)
        rows = torch.arange(env.n, device=env.device)
        d, on = env.geometry.grasp_distance()[rows, slot], self.slot >= 0
        on = on & env.geometry.available()[rows, slot]
        active = env.active[rows, slot]
        body, cloud = env.obj_body[active], env.clouds[env.lib_of(active[:, None])[:, 0], :N_POINTS]  # (N,), (N, P, 6)
        pads = torch.einsum("nji,nkj->nki", env.sim.xmat[rows, body],
                            env.geometry.pads() - env.sim.xpos[rows, body][:, None])  # (N, 5, 3) object frame
        wrap = wrap_potential(pads, cloud[..., :3], cloud[..., 3:], self.depth, cfg.wrap_scale)
        follow = 1 - torch.tanh(d / cfg.follow_scale)
        return {"follow": torch.where(on, follow, 0.0), "wrap": torch.where(on, wrap, 0.0)}

    def _quick(self, touched: torch.Tensor, clamp: torch.Tensor) -> torch.Tensor:
        """(N,) share of the quick-grip bonus due now; touched, clamp: (N, K) bool. An object clamped before any pad
        felt it (by other links) counts as touched in that step."""
        t = self.env.t[:, None]
        self.since = torch.where((touched | clamp) & (self.since < 0), t, self.since)
        due = clamp & ~(self.paid | self.env.from_pregrasp)[:, None]
        self.paid = self.paid | clamp.any(1)
        return ((1 - (t - self.since) * self.dt / self.cfg.quick_time).clamp(min=0) * due).amax(1)
