"""When an object counts as grabbed ("held") in the collect task (`collect.py`): three swappable definitions.

`collect.grab_mode` picks the one that the grab / lift rewards and the success use; all three are computed every step
from the contact list (on device, no per-world Python) and logged as `rollout/held_<mode>_frac`, so one run compares
them. Every mode needs its condition to hold without a break for `grab_time` s and the object's lowest point
`held_clearance` above the table at that step; `held_force_max` (N, optional) also requires every pad force to stay
at or below it while held.
    pinch    the thumb pad and another pad touch the object (tactile readings, pad-only contacts)
    carried  touched by the hand and by nothing else: no contact with the table, the floor or the arm, and contact
             with another object only if that object is itself a candidate (touched by the hand, nothing but objects
             and the hand); e.g. two objects squeezed together in the hand are both carried, an object in the hand
             that leans on or holds up an object the hand does not touch is not (one pass, no fixed point)
    opposed  carried, plus two hand parts (bodies) push on the object along opposing directions: the angle between
             their force-weighted mean contact normals is at least `oppose_angle` deg; `oppose_pads` (0, 1 or 2) of
             the two must be fingertips (distal phalanges: pad and phalanx hull, as the tactile sensor collects them)
"""

import math

import torch

MODES = ("pinch", "carried", "opposed")


def contact_state(c: dict, obj_of_geom: torch.Tensor, obj_slot: torch.Tensor, part_of_geom: torch.Tensor,
                  n_parts: int, k: int) -> tuple[torch.Tensor, ...]:
    """Per-object hand contacts and whether the object is carried (module docstring) from a contact list.

    Args:
        c: contact list (`sim.contacts()`): "world" (C,), "geom" (C, 2), "frame" (C, 3, 3) (row 0 = normal geom0 ->
            geom1), "force" (C, 3) N in the contact frame, "valid" (C,). obj_of_geom: (G,) object body index or -1.
            obj_slot: (N, n_bodies) slot of each object body, -1 parked. part_of_geom: (G,) hand part (body) index
            or -1. n_parts: P. k: K slots.
    Returns:
        carried (N, K) bool; touched (N, K, P) bool: hand part p pushes on object k; normal (N, K, P, 3) sum of
        the normal forces of part p on object k, base frame, N (direction: from the hand into the object).
    """
    n, g, w = obj_slot.shape[0], c["geom"], c["world"]
    obj = obj_of_geom[g]  # (C, 2)
    slot = torch.where(obj >= 0, obj_slot[w[:, None], obj.clamp(min=0)], -1)  # (C, 2), -1: not a slot object
    part, valid = part_of_geom[g], c["valid"]
    flat = lambda s: w * k + s.clamp(min=0)  # noqa: E731
    other = torch.zeros(n * k, device=w.device)  # contacts with anything but the hand and slot objects
    for a, b in ((0, 1), (1, 0)):  # object on side a, the other geom on side b
        hit = valid & (slot[:, a] >= 0) & (slot[:, b] < 0) & (part[:, b] < 0)
        other.index_add_(0, flat(slot[:, a]), hit.float())
    other = other.view(n, k) > 0
    pair = valid & (slot[:, 0] >= 0) & (slot[:, 1] >= 0)
    adj = torch.zeros(n * k * k, device=w.device)
    adj.index_add_(0, (w * k + slot[:, 0].clamp(min=0)) * k + slot[:, 1].clamp(min=0), pair.float())
    adj = adj.view(n, k, k)
    adj = (adj + adj.transpose(1, 2)) > 0
    fn = c["force"][:, 0].clamp(min=0)
    normal = torch.zeros(n * k * n_parts, 3, device=w.device)
    touched = torch.zeros(n * k * n_parts, device=w.device)
    for a, b, sign in ((0, 1, 1.0), (1, 0, -1.0)):  # hand on side a, object on side b; normal points a -> b if a = 0
        hit = valid & (part[:, a] >= 0) & (slot[:, b] >= 0) & (fn > 0)
        idx = flat(slot[:, b]) * n_parts + part[:, a].clamp(min=0)
        normal.index_add_(0, idx, (sign * fn * hit)[:, None] * c["frame"][:, 0])
        touched.index_add_(0, idx, hit.float())
    touched = touched.view(n, k, n_parts) > 0
    candidate = touched.any(2) & ~other
    carried = candidate & ~(adj & ~candidate[:, None, :]).any(2)
    return carried, touched, normal.view(n, k, n_parts, 3)


def opposed(touched: torch.Tensor, normal: torch.Tensor, is_pad: torch.Tensor, angle_deg: float,
            n_pads: int) -> torch.Tensor:
    """(N, K) bool: two touching hand parts push on the object at least `angle_deg` apart, `n_pads` of them pads.

    Args:
        touched: (N, K, P) bool. normal: (N, K, P, 3) N. is_pad: (P,) bool. angle_deg: deg. n_pads: 0, 1 or 2.
    """
    u = torch.nn.functional.normalize(normal, dim=-1)
    apart = torch.einsum("nkpi,nkqi->nkpq", u, u) <= math.cos(math.radians(angle_deg))
    pads = is_pad.long()[:, None] + is_pad.long()[None, :] >= n_pads  # (P, P)
    return (apart & touched[..., :, None] & touched[..., None, :] & pads).flatten(2).any(2)


class Grab:
    """Consecutive-step counters of the three held conditions and the held objects of every mode.

    Args:
        env: the `BinEnv` (or a stand-in without a simulator: then only `pinch` is available).
        grab_steps: control steps of `grab_time`.
    """

    def __init__(self, env, grab_steps: int):
        c = env.cfg.collect
        self.env, self.steps, self.mode = env, grab_steps, getattr(c, "grab_mode", "pinch")
        self.angle, self.n_pads = getattr(c, "oppose_angle", 120.0), getattr(c, "oppose_pads", 0)
        self.force_max = getattr(c, "held_force_max", None)
        self.modes = MODES if hasattr(env, "mjm") else ("pinch",)
        assert self.mode in self.modes, f"grab_mode {self.mode} needs a simulator"
        self.count = {m: torch.zeros(env.n, env.k, dtype=torch.long, device=env.device) for m in self.modes}
        if hasattr(env, "mjm"):
            m, dev = env.mjm, env.device
            hand = [b for b in range(m.nbody) if m.body(b).name.startswith("hand/")]
            hit = (m.geom_contype | m.geom_conaffinity) > 0
            parts = sorted({int(m.geom_bodyid[g]) for g in range(m.ngeom) if hit[g] and m.geom_bodyid[g] in hand})
            part_of = torch.full((m.ngeom,), -1, dtype=torch.long)
            for g in range(m.ngeom):
                if hit[g] and int(m.geom_bodyid[g]) in parts:
                    part_of[g] = parts.index(int(m.geom_bodyid[g]))
            self.part_of_geom, self.n_parts = part_of.to(dev), len(parts)
            self.is_pad = torch.tensor([b in env.tactile.tip_body.tolist() for b in parts], device=dev)

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the counters of the worlds in `mask` (N,)."""
        for v in self.count.values():
            v.masked_fill_(mask[:, None], 0)

    def __call__(self, touch: torch.Tensor, height: torch.Tensor, force: torch.Tensor) -> dict[str, torch.Tensor]:
        """Held objects of every mode after this step.

        Args:
            touch: (N, 5, K) bool pad-object touches (tactile). height: (N, K) lowest point above the table, m.
            force: (N, 5) unclipped pad force, N.
        Returns:
            {mode: (N, K) bool held}; `count` then holds the consecutive steps of each mode's condition.
        """
        env, cond = self.env, {"pinch": touch[:, 0] & touch[:, 1:].any(1)}
        if len(self.modes) > 1:
            carried, touched, normal = contact_state(env.sim.contacts(), env.tactile.obj_of_geom, env.obj_slot,
                                                     self.part_of_geom, self.n_parts, env.k)
            cond["carried"] = carried
            cond["opposed"] = cond["carried"] & opposed(touched, normal, self.is_pad, self.angle, self.n_pads)
        ok = env.slot_valid & (height > env.cfg.collect.held_clearance)
        if self.force_max is not None:
            ok = ok & (force <= self.force_max).all(1)[:, None]
        held = {}
        for m in self.modes:
            self.count[m] = torch.where(cond[m], self.count[m] + 1, 0)
            held[m] = (self.count[m] >= self.steps) & ok
        return held
