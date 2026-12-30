"""Firm-grip terms of the collect task (`collect.py`, `collect.grip`; off by default): how firmly the hand holds each
object, and the reward for making that firmer.

Quality g in [0, 1] per object = margin x contact x steady, smoothed over `smooth` (exponential mean per step), 0 as
soon as the hand no longer touches the object. Built from the features that predict losing a carried object in v29's
rollouts (`diagnostics/grip_check.py`):
    margin   min(1, pull / (`load` x need)): pull = 2 `mu` S, the friction of the opposed squeeze S (thumb against the
             other digits and the palm; `sides: any`: the best of thumb, four fingers, palm, each against
             the rest of the hand, so a palm grasp or a hook counts too; no part counts for more than `force_cap` N, so pressing harder than the pad
             limit never pays); need = weight x (1 + lever / width), lever = distance of the centre of mass from the
             squeeze axis, width = spread of the contact points across that axis: an object held off its centre
             twists, and a wide contact resists it. `load` 2.5 = gravity + the largest shake pulse (1.5 x weight)
    contact  share of the pads that fit on the object that push with `pad_full` N or more (partial below): the thumb
             and one finger per `finger_pitch` m of its longest extent, 1 to 4 (a die: thumb + one finger);
             `sides: any`: the palm is one more pad that can fill them
    steady   1 / (1 + (slip / `slip_scale`)^2), slip = speed of the object at the contact centre seen from the palm
Uses: the lift reward of a clamped object x (`floor` + (1 - `floor`) g), or with `tight` set x (g - `tight`) / (`firm` -
`tight`) within [0, 1]: nothing for a loose grip (`lift_share`); and the potential-based improvement term
`w_improve` x (`gamma` Phi(s') - Phi(s)), Phi = g of the best-gripped object (on the table or carried), 0 at an episode
start and at a true terminal: firming up pays, loosening or dropping costs the same, a cycle earns nothing. With `best`
it pays `w_improve` x (rise of the episode's best g so far, of any object) and never charges: opening the hand to grip
again is free, and an episode pays at most `w_improve`.
Simulator-only quantities (mass, contact list, poses): rewards, start states and metrics, never the observation.
"""

import torch

N_PARTS = 6  # thumb, index, middle, ring, pinky (any link), palm
SIDES = (slice(0, 1), slice(1, 5), slice(5, 6))  # thumb, four fingers, palm
MIN_WIDTH = 0.005  # m: contact width of a single point pair (finite pads)


def part_of_geom(env) -> torch.Tensor:
    """(G,) hand part of each geom: 0-4 the digits (`BinEnv.digit_of_geom`), 5 the palm, -1 not the hand."""
    return torch.where(env.hand_geom & (env.digit_of_geom < 0), 5, env.digit_of_geom)


def hand_contacts(c: dict, part: torch.Tensor, obj_of_geom: torch.Tensor, obj_slot: torch.Tensor,
                  k: int) -> dict[str, torch.Tensor]:
    """Contacts of the hand parts with the slot objects, summed from a contact list (no per-world loop).

    Args:
        c: `sim.contacts()`. part: (G,) `part_of_geom`. obj_of_geom: (G,) object body index or -1.
        obj_slot: (N, n_bodies) slot of each body, -1 parked. k: K.
    Returns:
        "force" (N, K, P) normal force of each part, N; "push" (N, K, P, 3) force-weighted sum of the outward object
        normals, N; "centre" (N, K, 3) force-weighted contact point, base frame, m; "cov" (N, K, 3, 3) force-weighted
        covariance of the contact points, m^2 (zero without contact).
    """
    n, g, w = obj_slot.shape[0], c["geom"], c["world"]
    hand0 = part[g[:, 0]] >= 0
    p = torch.where(hand0, part[g[:, 0]], part[g[:, 1]])
    obj = torch.where(hand0, obj_of_geom[g[:, 1]], obj_of_geom[g[:, 0]])
    slot = torch.where(obj >= 0, obj_slot[w, obj.clamp(min=0)], -1)
    fn = c["force"][:, 0].clamp(min=0) * (c["valid"] & (p >= 0) & (slot >= 0))
    row = w * k + slot.clamp(min=0)
    add = lambda idx, v, m: torch.zeros(m, *v.shape[1:], device=v.device).index_add_(0, idx, v)  # noqa: E731
    cell = row * N_PARTS + p.clamp(min=0)
    normal = c["frame"][:, 0] * torch.where(hand0, -1.0, 1.0)[:, None]  # geom0 -> geom1, turned object -> hand
    force, push = add(cell, fn, n * k * N_PARTS), add(cell, fn[:, None] * normal, n * k * N_PARTS)
    total = add(row, fn, n * k).clamp(min=1e-6)
    centre = add(row, fn[:, None] * c["pos"], n * k) / total[:, None]
    d = c["pos"] - centre[row]
    cov = add(row, fn[:, None, None] * d[:, :, None] * d[:, None], n * k) / total[:, None, None]
    return {"force": force.view(n, k, N_PARTS), "push": push.view(n, k, N_PARTS, 3), "centre": centre.view(n, k, 3),
            "cov": cov.view(n, k, 3, 3)}


def squeeze(push: torch.Tensor, side: slice = slice(0, 1)) -> tuple[torch.Tensor, torch.Tensor]:
    """Opposed squeeze of the hand parts `side` (default: the thumb) against all the others.

    Args:
        push: (N, K, P, 3) `hand_contacts`.
    Returns:
        (N, K) the smaller of the two sides' forces along their common axis, N; (N, K, 3) that unit axis (towards `side`).
    """
    unit = lambda v: torch.nn.functional.normalize(v, dim=-1)  # noqa: E731
    one = push[:, :, side].sum(2)
    rest = push[:, :, :side.start].sum(2) + push[:, :, side.stop:].sum(2)
    axis = unit(unit(one) - unit(rest))
    return torch.minimum((one * axis).sum(-1), -(rest * axis).sum(-1)).clamp(min=0), axis


def best_squeeze(push: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`squeeze` of the best of three sides (thumb, four fingers, palm; `SIDES`), each against the rest of the hand.
    A wedge between neighbouring fingers cancels inside the four fingers' side: about 0."""
    force, axis = (torch.stack(v, 2) for v in zip(*(squeeze(push, s) for s in SIDES)))  # (N, K, 3), (N, K, 3, 3)
    best = force.argmax(2, keepdim=True)
    return force.gather(2, best)[..., 0], axis.gather(2, best[..., None].expand(-1, -1, -1, 3))[:, :, 0]


def hand_slip(p: torch.Tensor, now: tuple, last: tuple, dt: float) -> torch.Tensor:
    """(N, K) speed of each object's material point at p (N, K, 3), seen from the palm, m/s. now, last: poses of this
    and the previous control step: object (N, K, 3), (N, K, 3, 3), palm (N, 3), (N, 3, 3). dt: control period, s."""
    (pos, mat, palm, palm_mat), (pos0, mat0, palm0, palm_mat0) = now, last
    before = pos0 + torch.einsum("nkij,nkj->nki", mat0, torch.einsum("nkji,nkj->nki", mat, p - pos))
    moved = torch.einsum("nji,nkj->nki", palm_mat, p - palm[:, None]) - torch.einsum(
        "nji,nkj->nki", palm_mat0, before - palm0[:, None])
    return moved.norm(dim=-1) / dt


def lift_share(g: torch.Tensor, cfg) -> torch.Tensor:
    """Share of the lift reward an object gripped with quality `g` (any shape, [0, 1]) earns, in [0, 1]. cfg:
    `collect.grip`: from `floor` at g = 0 to 1 at g = 1; with `tight` set from 0 at `tight` to 1 at `firm`."""
    if getattr(cfg, "tight", None) is None:
        return cfg.floor + (1 - cfg.floor) * g
    return ((g - cfg.tight) / (cfg.firm - cfg.tight)).clamp(0, 1)


class Grip:
    """Grip quality of every slot object, its smoothing state and the improvement term.

    Args:
        env: the `BinEnv` (contacts, poses, masses, tactile geoms, object boxes). cfg: `collect.grip`.
    """

    def __init__(self, env, cfg):
        self.env, self.cfg, self.part = env, cfg, part_of_geom(env)
        self.any_side = getattr(cfg, "sides", "thumb") == "any"
        self.g = torch.zeros(env.n, env.k, device=env.device)  # smoothed quality
        self.phi = torch.zeros(env.n, device=env.device)  # potential of the previous step (`best`: best g so far)
        self.fresh = torch.ones(env.n, dtype=torch.bool, device=env.device)  # no previous pose: slip unknown
        self.prev = None  # previous poses: object (N, K, 3), (N, K, 3, 3), palm (N, 3), (N, 3, 3)

    def reset(self, mask: torch.Tensor) -> None:
        """Episode start of the worlds in `mask` (N,): nothing gripped, potential 0."""
        self.g = torch.where(mask[:, None], 0.0, self.g)  # where, not *: a broken world's NaN must not survive
        self.phi = torch.where(mask, 0.0, self.phi)
        self.fresh = self.fresh | mask

    def measure(self, pad_force: torch.Tensor) -> dict[str, torch.Tensor]:
        """Features of the current contacts, and the raw quality (call once per step: keeps the poses for the slip).

        Args:
            pad_force: (N, 5, K) tactile pad force per object, N (`Tactile.read` "slot_force").
        Returns:
            (N, K) each: "squeeze" N, "weight" N, "lever" m, "width" m, "slip" m/s, "digits" (count of digits, any
            link), "margin" / "contact" / "steady" / "raw" in [0, 1], "touched" bool; "force" (N, K, P) N.
        """
        env, c, sim = self.env, self.cfg, self.env.sim
        x = hand_contacts(sim.contacts(), self.part, env.tactile.obj_of_geom, env.obj_slot, env.k)
        push = x["push"]
        capped = push * (c.force_cap / push.norm(dim=-1, keepdim=True).clamp(min=1e-6)).clamp(max=1)
        squeeze_n, axis = best_squeeze(capped) if self.any_side else squeeze(capped)
        rows, body = torch.arange(env.n, device=env.device)[:, None], env.obj_body[env.active]
        pos, mat = sim.xpos[rows, body], sim.xmat[rows, body]
        arm = pos + torch.einsum("nkij,nkj->nki", mat, env.randomizer.ipos0[rows, body]) - x["centre"]
        lever = (arm - (arm * axis).sum(-1, keepdim=True) * axis).norm(dim=-1)
        across = x["cov"].diagonal(dim1=-2, dim2=-1).sum(-1) - torch.einsum("nki,nkij,nkj->nk", axis, x["cov"], axis)
        width = across.clamp(min=0).sqrt()
        weight = env.randomizer.mass[rows, body] * float(env.gravity.norm())
        need = weight * (1 + lever / width.clamp(min=MIN_WIDTH))
        fits = 1 + self._extent().div(c.finger_pitch).round().clamp(1, 4)  # pads the object has room for
        slip = self._slip(x["centre"], pos, mat, sim.xpos[:, env.hand_root], sim.xmat[:, env.hand_root])
        pads = (pad_force / c.pad_full).clamp(max=1).sum(1)  # (N, K) pads that push
        if self.any_side:
            pads = pads + (x["force"][..., 5] / c.pad_full).clamp(max=1)
        out = {"margin": (2 * c.mu * squeeze_n / (c.load * need).clamp(min=1e-6)).clamp(max=1),
               "contact": (pads / fits).clamp(max=1),
               "steady": 1 / (1 + (slip / c.slip_scale).square())}
        out["raw"] = out["margin"] * out["contact"] * out["steady"] * env.slot_valid
        return out | {"squeeze": squeeze_n, "weight": weight, "lever": lever, "width": width, "slip": slip,
                      "force": x["force"], "digits": (x["force"][..., :5] > 0).sum(-1),
                      "touched": x["force"].sum(-1) > 0}

    def _extent(self) -> torch.Tensor:
        """(N, K) longest extent of each slot object, m."""
        return 2 * self.env.geometry.box_h[self.env.lib_of(self.env.active)].amax(-1)

    def _slip(self, p: torch.Tensor, pos: torch.Tensor, mat: torch.Tensor, palm: torch.Tensor,
              palm_mat: torch.Tensor) -> torch.Tensor:
        """(N, K) speed of the object's material point at the contact centre p (N, K, 3), seen from the palm, m/s; 0
        in an episode's first step."""
        env, last, self.prev = self.env, self.prev, tuple(v.clone() for v in (pos, mat, palm, palm_mat))
        if last is None:
            return torch.zeros_like(p[..., 0])
        speed = hand_slip(p, self.prev, last, env.cfg.timestep * env.cfg.substeps)
        return torch.where(self.fresh[:, None], 0.0, speed)

    def update(self, pad_force: torch.Tensor) -> dict[str, torch.Tensor]:
        """`measure` and the smoothed quality `self.g` (N, K) after this step."""
        x = self.measure(pad_force)
        self.g = torch.where(x["touched"], self.g + self.cfg.smooth * (x["raw"] - self.g), 0.0)
        self.fresh = torch.zeros_like(self.fresh)
        return x

    def improve(self, terminal: torch.Tensor) -> torch.Tensor:
        """(N,) improvement term of this step; `terminal` (N,) bool: the episode ends as a failure (Phi(s') = 0;
        with `best` that step pays nothing)."""
        phi = torch.where(terminal, 0.0, self.g.amax(1))
        if getattr(self.cfg, "best", False):
            gain = (phi - self.phi).clamp(min=0)
            self.phi = torch.maximum(self.phi, phi)
            return self.cfg.w_improve * gain
        gain, self.phi = self.cfg.gamma * phi - self.phi, phi
        return self.cfg.w_improve * gain

    def counts(self, up: torch.Tensor, x: dict) -> dict[str, torch.Tensor]:
        """Sums over carried steps, best-gripped carried object (N,) ("c/...", per `c/lift_steps` in `logger.rates`):
        quality, firm (quality >= `firm`), tight (>= `tight`, if set), digits in contact, slip m/s. up: (N, K) bool
        carried. x: `update`."""
        best, on = torch.where(up, self.g, -1.0).argmax(1, keepdim=True), up.any(1)
        at = lambda v: v.gather(1, best)[:, 0].float() * on  # noqa: E731
        out = {"c/grip_quality": at(self.g), "c/grip_firm": at(self.g >= self.cfg.firm),
               "c/grip_digits": at(x["digits"]), "c/grip_slip": at(x["slip"])}
        tight = getattr(self.cfg, "tight", None)
        return out if tight is None else out | {"c/lift_tight": at(self.g >= tight)}
