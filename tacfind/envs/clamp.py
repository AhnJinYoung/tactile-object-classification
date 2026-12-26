"""Tight-grasp terms of the collect task (`collect.py`, `collect.clamp` / `collect.shake`): the fingertip-pad clamp and
the shake test of a carried object.

Clamp (`clamp.level: strict`): an object is clamped when two fingertip PADS push on it from opposing sides: their outward object normals
(tactile readings, `Tactile.read` "normal_base": pad-only contacts, the sensing elastomer, not the phalanx sides)
are at least `angle` deg apart, and (with `thumb`) one of the two is the thumb pad. Pads of adjacent fingers face
the same way, so a wedge between the sides of index and middle is never a clamp; the claw needs the thumb. Why not
`grab.py`'s opposed mode: it counts every contact of a distal phalanx (nail and side hull included), so the
finger-side wedge would pass as opposed.
Relaxed clamp (`clamp.level: relaxed`): the thumb's distal segment and another finger's distal segment (pad or
fingertip hull) on the same object, at least one of them on its pad, object normals at least `relaxed_angle` deg
apart: thin objects are held by the fingertip edges, so the pad-only rule excludes them by construction.
Held tight (`clamp.level: grab`, the whole-hand grab): two of the groups {thumb links, the four fingers' links, palm
(hand root and pinky metacarpal)} push on the object with force-weighted mean normals at least `grab_angle` deg apart.
Stable (`clamp.level: stable`, `palmar.py`): a carried object counts when palmar surfaces of the hand hold it without
slip; an object on the table when it is held tight as above, with `relaxed_angle`.
Shake: while an object is carried at least `min_height` above the table, a force pulse of random direction and
magnitude uniform in `scale` x the object's weight (moving to `hard_scale` with the training's skill, tempo.py) acts on its body for one control step every `period` s
(`xfrc_applied`, per world, on the env device); nothing acts on objects that are not carried that high.
"""

import math

import torch


def pad_clamp(touch: torch.Tensor, normal: torch.Tensor, angle_deg: float, thumb: bool) -> torch.Tensor:
    """(N, K) bool: object k is clamped between fingertip pads.

    Args:
        touch: (N, 5, K) bool, pad i pushes on object k (thumb first). normal: (N, 5, 3) outward object normal at each
            pad, base frame. angle_deg: least angle between the two pads' normals, deg. thumb: one pad must be the
            thumb's.
    """
    u = torch.nn.functional.normalize(normal, dim=-1)
    apart = torch.einsum("nai,nbi->nab", u, u) <= math.cos(math.radians(angle_deg))  # (N, 5, 5)
    if thumb:
        apart = apart & (torch.arange(5, device=u.device) == 0)[:, None]  # pairs (thumb, other pad) only
    both = touch[:, :, None, :] & touch[:, None, :, :]  # (N, 5, 5, K): both pads on object k
    return (both & apart[..., None]).flatten(1, 2).any(1)


def tip_contacts(c: dict, tip_of_geom: torch.Tensor, pad_geom: torch.Tensor, obj_of_geom: torch.Tensor,
                 obj_slot: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fingertip (distal segment: pad or phalanx hull) contacts with slot objects from a contact list.

    Args:
        c: `sim.contacts()`. tip_of_geom: (G,) finger index of distal-segment geoms, else -1. pad_geom: (5,) elastomer
            geom ids. obj_of_geom: (G,) object body index or -1. obj_slot: (N, n_bodies) slot of each body. k: K.
    Returns:
        touch (N, 5, K) bool, on_pad (N, 5, K) bool (some of that contact is on the elastomer), normal (N, 5, K, 3)
        force-weighted outward object normal (from the object towards the finger), unnormalised.
    """
    n, g, w, valid = obj_slot.shape[0], c["geom"], c["world"], c["valid"]
    fn = c["force"][:, 0].clamp(min=0)
    touch = torch.zeros(n * 5 * k, device=w.device)
    pad = torch.zeros_like(touch)
    normal = torch.zeros(n * 5 * k, 3, device=w.device)
    is_pad = torch.zeros(tip_of_geom.shape[0], dtype=torch.bool, device=w.device)
    is_pad[pad_geom] = True
    for a, b, sign in ((0, 1, -1.0), (1, 0, 1.0)):  # finger on side a, object on side b; frame normal: geom0 -> geom1
        tip, obj = tip_of_geom[g[:, a]], obj_of_geom[g[:, b]]
        slot = torch.where(obj >= 0, obj_slot[w, obj.clamp(min=0)], -1)
        hit = valid & (tip >= 0) & (slot >= 0) & (fn > 0)
        idx = (w * 5 + tip.clamp(min=0)) * k + slot.clamp(min=0)
        touch.index_add_(0, idx, hit.float())
        pad.index_add_(0, idx, (hit & is_pad[g[:, a]]).float())
        normal.index_add_(0, idx, (sign * fn * hit)[:, None] * c["frame"][:, 0])
    return touch.view(n, 5, k) > 0, pad.view(n, 5, k) > 0, normal.view(n, 5, k, 3)


def relaxed_clamp(touch: torch.Tensor, on_pad: torch.Tensor, normal: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """(N, K) bool: the thumb's distal segment and another finger's distal segment on object k, at least one of the
    two on its pad, their object normals at least `angle_deg` apart (`tip_contacts` outputs)."""
    u = torch.nn.functional.normalize(normal, dim=-1)  # (N, 5, K, 3)
    apart = torch.einsum("nki,nfki->nfk", u[:, 0], u[:, 1:]) <= math.cos(math.radians(angle_deg))  # (N, 4, K)
    pads = on_pad[:, :1] | on_pad[:, 1:]
    return (touch[:, :1] & touch[:, 1:] & pads & apart).any(1)


def part_contacts(c: dict, part_of_geom: torch.Tensor, n_parts: int, obj_of_geom: torch.Tensor,
                  obj_slot: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Contacts of hand parts (any grouping of hand geoms, `part_of_geom` -1 elsewhere) with slot objects.

    Returns:
        touch (N, P, K) bool; normal (N, P, K, 3) force-weighted outward object normal (object -> part), unnormalised.
    """
    n, g, w, valid = obj_slot.shape[0], c["geom"], c["world"], c["valid"]
    fn = c["force"][:, 0].clamp(min=0)
    touch = torch.zeros(n * n_parts * k, device=w.device)
    normal = torch.zeros(n * n_parts * k, 3, device=w.device)
    for a, b, sign in ((0, 1, -1.0), (1, 0, 1.0)):  # part on side a, object on side b; frame normal: geom0 -> geom1
        part, obj = part_of_geom[g[:, a]], obj_of_geom[g[:, b]]
        slot = torch.where(obj >= 0, obj_slot[w, obj.clamp(min=0)], -1)
        hit = valid & (part >= 0) & (slot >= 0) & (fn > 0)
        idx = (w * n_parts + part.clamp(min=0)) * k + slot.clamp(min=0)
        touch.index_add_(0, idx, hit.float())
        normal.index_add_(0, idx, (sign * fn * hit)[:, None] * c["frame"][:, 0])
    return touch.view(n, n_parts, k) > 0, normal.view(n, n_parts, k, 3)


def held_tight(touch: torch.Tensor, normal: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """(N, K) bool: two of the hand part groups (thumb, four fingers, palm: `part_contacts` with P = 3) push on object
    k from sides at least `angle_deg` apart (their force-weighted mean normals)."""
    u = torch.nn.functional.normalize(normal, dim=-1)
    apart = torch.einsum("npki,nqki->npqk", u, u) <= math.cos(math.radians(angle_deg))  # (N, P, P, K)
    both = touch[:, :, None] & touch[:, None]
    return (apart & both).flatten(1, 2).any(1)


class Shake:
    """Force pulses on carried objects.

    Args:
        env: the `BinEnv` (sim, object bodies, randomised masses, gravity, control period). cfg: `collect.shake`.
    """

    def __init__(self, env, cfg):
        self.env, self.lo, self.hi, self.min_h = env, cfg.scale[0], cfg.scale[1], cfg.min_height
        self.hard = getattr(cfg, "hard_scale", None)  # the range at skill 1; None: always `scale`
        self.period = max(1, round(cfg.period / (env.cfg.timestep * env.cfg.substeps)))
        self.force = torch.zeros(env.n, env.k, 3, device=env.device)  # (N, K, 3) this step's pulse, N

    def __call__(self, carried: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        """Set the next step's pulses into `env.xfrc_shake` and return their magnitude per world (N,), N.

        Args:
            carried: (N, K) bool objects carried (the lift condition). height: (N, K) lowest point above the table, m.
        """
        env = self.env
        on = carried & (height >= self.min_h) & (env.t % self.period == 0)[:, None]
        rows, body = torch.arange(env.n, device=env.device)[:, None], env.obj_body[env.active]
        weight = env.randomizer.mass[rows, body] * float(env.gravity.norm())  # (N, K), N
        u = torch.rand(env.n, env.k, generator=env.gen, device=env.device)
        lo, hi = self.lo, self.hi
        if self.hard:
            lo, hi = (a + (b - a) * env.task.skill for a, b in zip((lo, hi), self.hard))
        mag = (lo + (hi - lo) * u) * weight
        direction = torch.nn.functional.normalize(torch.randn(env.n, env.k, 3, generator=env.gen, device=env.device),
                                                  dim=-1)
        self.force = direction * (mag * on)[..., None]
        env.xfrc_shake.zero_()
        env.xfrc_shake[rows.expand_as(body), body, :3] = self.force
        return self.force.norm(dim=-1).amax(1)
