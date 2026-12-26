"""Simulated pressure sensor of the BrainCo Revo 2 Touch hand: 91 points, one pressure each (9 per finger, 46 palm).

Sits between the contact list of the physics backend (`sim.contacts()`) and the observation. The simulator's own contact
data stay the truth for rewards and labels (`tactile.py`); this is what the real hand could report: no direction, no
shear, no object, late and with errors.

`press`: every contact on a pad or on the palm shares its normal force among the points of that link, with weights
exp(-d^2 / 2 s^2) x cos(angle between the push and the point's inward normal), d = distance across the push direction.
The points together carry the whole force where these weights sum to at least FULL (a lone point: up to 1.2 s beside
it); farther out the reading fades to nothing. A push from behind has no positive cosine and reads nothing.
`read`: gain, offset, noise, saturation, dead band, resolution, dead points, reading rate and delay (config node
`taxels`, drawn per world and episode where a range is given).
"""

import mujoco
import numpy as np
import torch

from tacfind.envs.delay import DelayLine, draw_steps
from tacfind.envs.scene import HAND

FULL = 0.5  # summed weight from which on a contact is sensed completely
POOL = 24  # sensed contacts per world, pooled over all worlds (more are ignored); scripted grasps of four objects: 8-19


def first_set(sel: torch.Tensor, size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Indices (size,) of the first `size` set entries of `sel` (C,) bool, and which of them are real (size,) bool; no
    host sync (the number of set entries stays on the device)."""
    rank = torch.where(sel, sel.cumsum(0) - 1, size).clamp(max=size)
    index = torch.zeros(size + 1, dtype=torch.long, device=sel.device)
    index.scatter_(0, rank, torch.arange(len(sel), device=sel.device))
    return index[:size], torch.arange(size, device=sel.device) < sel.sum()


class Taxels:
    """The pressure points of all worlds.

    Args:
        model: the scene model with the hand's bodies.
        points: `revo2_touch.touch_points`: link names, positions (m) and outward normals in the link frames.
        cfg: the `taxels` config node. n: number of worlds. gen: random generator (give it its own, so that the other
            draws of a run stay the same). device: simulation device.
    """

    def __init__(self, model: mujoco.MjModel, points: dict, cfg, n: int, gen: torch.Generator, device: torch.device):
        self.cfg, self.n, self.gen, self.device = cfg, n, gen, device
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=device)  # noqa: E731
        links = list(dict.fromkeys(points["link"]))  # thumb .. pinky pad, palm
        self.link = t([links.index(name) for name in points["link"]], torch.long)  # (P,) link of each point
        self.pos, self.normal = t(points["pos"]), t(points["normal"])  # (P, 3) in the link's frame
        bodies = [model.body(name).id for name in links]
        self.body = t(bodies, torch.long)  # (L,)
        self.link_of_geom = t([bodies.index(b) if b in bodies else -1 for b in model.geom_bodyid], torch.long)
        self.hand_geom = t([model.body(int(b)).name.startswith(HAND) for b in model.geom_bodyid], torch.bool)
        p = len(self.link)
        self.gain, self.offset = torch.ones(n, p, device=device), torch.zeros(n, p, device=device)
        self.alive = torch.ones(n, p, dtype=torch.bool, device=device)
        self.spread, self.threshold = torch.ones(n, device=device), torch.zeros(n, device=device)  # m; N
        self.hold, self.delay, self.clock = (torch.zeros(n, dtype=torch.long, device=device) for _ in range(3))
        self.held, self.line = torch.zeros(n, p, device=device), DelayLine(n, p, cfg.delay[1], device)
        self.fresh = torch.ones(n, dtype=torch.bool, device=device)  # no reading yet in this episode
        self.reset(self.fresh)

    def reset(self, mask: torch.Tensor) -> None:
        """New sensor errors, rate and delay for the worlds in `mask` (N,); their next `read` starts a new history."""
        c, n, gen, dev = self.cfg, self.n, self.gen, self.device
        rand = lambda *s: torch.rand(n, *s, generator=gen, device=dev)  # noqa: E731
        span = lambda lim, u: lim[0] + (lim[1] - lim[0]) * u  # noqa: E731
        p, m = len(self.link), mask[:, None]
        self.gain = torch.where(m, c.gain ** (2 * rand(p) - 1), self.gain)
        self.offset = torch.where(m, c.offset * (2 * rand(p) - 1), self.offset)
        self.alive = torch.where(m, rand(p) >= c.dead, self.alive)
        self.spread = torch.where(mask, span(c.spread, rand()), self.spread)
        self.threshold = torch.where(mask, span(c.threshold, rand()), self.threshold)
        self.hold = torch.where(mask, draw_steps(c.hold, n, gen, dev), self.hold)
        self.delay = torch.where(mask, draw_steps(c.delay, n, gen, dev), self.delay)
        self.clock = torch.where(mask, draw_steps((0, c.hold[1] - 1), n, gen, dev), self.clock)  # phase of the rate
        self.fresh = self.fresh | mask

    def press(self, sim, contacts: dict) -> torch.Tensor:
        """(N, P) N: the force each point carries now, without sensor errors (see the module docstring).

        Args:
            sim: the backend (link poses). contacts: its `contacts()`.
        """
        g, push = contacts["geom"], contacts["force"][:, 0]
        if not len(push):  # the CPU backend lists real contacts only
            return torch.zeros(self.n, len(self.link), device=self.device)
        sel = (contacts["valid"] & (push > 0))[:, None] & (self.link_of_geom[g] >= 0)  # (C, 2): geom0, geom1 is sensed
        if not self.cfg.self_touch:
            sel &= ~self.hand_geom[g].all(1, keepdim=True)
        row, real = first_set(sel.flatten(), POOL * self.n)  # (K,): two fingers pressed together count for both
        c, side = row // 2, row % 2
        world, link = contacts["world"][c], self.link_of_geom[g[c, side]].clamp(min=0)
        rot, body = sim.xmat[world, self.body[link]], self.body[link]
        into = (2 * side - 1)[:, None] * contacts["frame"][c, 0]  # the normal points from geom0 to geom1
        into = torch.einsum("kji,kj->ki", rot, into)  # (K, 3) direction of the push, link frame
        at = torch.einsum("kji,kj->ki", rot, contacts["pos"][c] - sim.xpos[world, body])  # (K, 3) contact point
        along = into @ self.pos.T - (into * at).sum(1, keepdim=True)  # (K, P)
        dist2 = at.square().sum(1, keepdim=True) - 2 * at @ self.pos.T + self.pos.square().sum(1) - along.square()
        weight = torch.exp(-dist2.clamp(min=0) / (2 * self.spread[world, None].square()))
        weight = weight * (-into @ self.normal.T).clamp(min=0) * (link[:, None] == self.link)
        share = weight / weight.sum(1, keepdim=True).clamp(min=FULL)
        out = torch.zeros(self.n, len(self.link), device=self.device)
        return out.index_add_(0, world, (push[c] * real)[:, None] * share)

    def read(self, sim, contacts: dict) -> torch.Tensor:
        """(N, P) N: what the hand reports in this control step. Call it once per step (it advances the sensor's clock);
        the first call after `reset` starts the worlds' new history."""
        c = self.cfg
        x = self.gain * self.press(sim, contacts) + self.offset
        x = x + (c.noise[0] + c.noise[1] * x.abs()) * torch.randn(x.shape, generator=self.gen, device=self.device)
        x = torch.where(x >= self.threshold[:, None], x, 0.0).clamp(max=c.saturation) * self.alive
        x = (x / c.resolution).round() * c.resolution
        sample = self.fresh | (self.clock % self.hold == 0)
        self.held = torch.where(sample[:, None], x, self.held)
        self.line.fill(self.fresh, self.held)
        self.clock, self.fresh = self.clock + 1, torch.zeros_like(self.fresh)
        return self.line.push(self.held, self.delay)
