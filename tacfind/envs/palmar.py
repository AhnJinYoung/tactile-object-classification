"""Which side of the hand holds an object, and the stable-carry rule (`collect.clamp.level: stable`, `clamp.py`).

A contact is palmar when its normal (link -> object) is within `PALMAR_DEG` of the link's palmar direction = flexion axis x
distal direction in the link's own frame: the side the link moves to when it flexes, where the fingertip pads sit.
The palm (hand root, pinky metacarpal) faces +x of the hand root. The sides and the backs of the fingers are not palmar,
so an object wedged between two straight fingers is held by non-palmar force, while a thumb pinch, a palm grasp and a
handle hanging on the fingers are held by palmar force.
Stable: an object is held well when at least `clamp.palmar_share` of the hand's normal force on it is palmar and its slip
relative to the palm stays below `clamp.slip_max`; both are exponential means over ~1 / `clamp.smooth` control steps, as
single steps flicker. The rule is about the result, not about which fingers do it. Simulator-only: rewards and metrics.
"""

import math

import mujoco
import torch

from tacfind.envs.grip import hand_slip

PALMAR_DEG = 60.0
FLEXION = ("_FE", "_PIP", "_DIP", "_IP")  # joint name endings; the others (abduction, pinky palm joint) do not flex


def palmar_directions(env) -> torch.Tensor:
    """(nbody, 3) unit palmar direction of every hand link in its own frame (zero for the other bodies), from the model
    at the zero pose: the robot description's (`palmar`), else distal = +x of each finger link, flexion axis = the
    nearest flexion joint on or above the link."""
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.qpos0.cpu().numpy() if env.robot.palmar is None else m.qpos0
    mujoco.mj_kinematics(m, d)
    out = torch.zeros(m.nbody, 3)
    root = torch.tensor(d.xmat[env.hand_root].reshape(3, 3), dtype=torch.float32)
    for b in range(m.nbody):
        name, rot = m.body(b).name, torch.tensor(d.xmat[b].reshape(3, 3), dtype=torch.float32)
        if not name.startswith("hand/"):
            continue
        if b == env.hand_root or name.endswith("pinky_MC"):  # the palm: +x of the hand root
            out[b] = rot.T @ root[:, 0]
            continue
        if env.robot.palmar is not None:
            face = next((v for f, v in env.robot.palmar.items() if f"_{f}_" in name), (1.0, 0.0, 0.0))  # else the palm
            out[b] = rot.T @ root @ torch.tensor(face)
            continue
        link = b
        while not m.joint(int(m.body_jntadr[link])).name.endswith(FLEXION):
            link = int(m.body_parentid[link])
        axis = rot.T @ torch.tensor(d.xaxis[m.body_jntadr[link]], dtype=torch.float32)
        out[b] = torch.nn.functional.normalize(torch.linalg.cross(axis, torch.tensor([1.0, 0, 0])), dim=0)
    return out.to(env.device)


def palmar_forces(c: dict, xmat: torch.Tensor, palmar: torch.Tensor, body_of_geom: torch.Tensor, hand: torch.Tensor,
                  obj_of_geom: torch.Tensor, obj_slot: torch.Tensor, k: int) -> dict[str, torch.Tensor]:
    """Normal force of the hand on every slot object, all of it and its palmar part, from a contact list.

    Args:
        c: `sim.contacts()`. xmat: (N, nbody, 3, 3) body rotations. palmar: (nbody, 3) `palmar_directions`.
        body_of_geom: (G,) long. hand: (G,) bool hand geoms. obj_of_geom: (G,) object body index or -1.
        obj_slot: (N, n_bodies) slot of each body, -1 parked. k: K.
    Returns:
        "total", "palmar" (N, K) N; "centre" (N, K, 3) force-weighted contact point, base frame, m.
    """
    n, g, w = obj_slot.shape[0], c["geom"], c["world"]
    hand0 = hand[g[:, 0]]
    link, other = torch.where(hand0, g[:, 0], g[:, 1]), torch.where(hand0, g[:, 1], g[:, 0])
    obj = obj_of_geom[other]
    slot = torch.where(obj >= 0, obj_slot[w, obj.clamp(min=0)], -1)
    fn = c["force"][:, 0].clamp(min=0) * (c["valid"] & hand[link] & (slot >= 0))
    fn = torch.nan_to_num(fn)  # a broken world must not poison the batch's metrics
    normal = c["frame"][:, 0] * torch.where(hand0, 1.0, -1.0)[:, None]  # link -> object
    body = body_of_geom[link]
    facing = torch.einsum("ci,cij,cj->c", normal, xmat[w, body], palmar[body])
    inner = facing >= math.cos(math.radians(PALMAR_DEG))
    row = w * k + slot.clamp(min=0)
    add = lambda v: torch.zeros(n * k, *v.shape[1:], device=v.device).index_add_(0, row, v)  # noqa: E731
    total = add(fn)
    centre = add(fn[:, None] * c["pos"]) / total.clamp(min=1e-6)[:, None]
    return {"total": total.view(n, k), "palmar": add(fn * inner).view(n, k), "centre": centre.view(n, k, 3)}


class Palmar:
    """`palmar_forces` of the env's current contacts."""

    def __init__(self, env):
        self.env, self.direction = env, palmar_directions(env)
        self.body_of_geom = torch.as_tensor(env.mjm.geom_bodyid, dtype=torch.long, device=env.device)

    def __call__(self) -> dict[str, torch.Tensor]:
        env = self.env
        return palmar_forces(env.sim.contacts(), env.sim.xmat, self.direction, self.body_of_geom, env.hand_geom,
                             env.tactile.obj_of_geom, env.obj_slot, env.k)


class Stable:
    """The stable-carry rule and its smoothing state.

    Args:
        env: the `BinEnv`. cfg: `collect.clamp` (palmar_share, slip_max m/s, smooth).
    """

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        z = lambda: torch.zeros(env.n, env.k, device=env.device)  # noqa: E731
        self.total, self.palmar, self.slip = z(), z(), z()  # smoothed: hand force N, its palmar part N, slip m/s
        self.fresh = torch.ones(env.n, dtype=torch.bool, device=env.device)  # no previous pose: slip unknown
        self.prev = None  # poses of the previous step (`hand_slip`)

    def reset(self, mask: torch.Tensor) -> None:
        """Episode start of the worlds in `mask` (N,)."""
        self.total, self.palmar, self.slip = (torch.where(mask[:, None], 0.0, v) for v in (
            self.total, self.palmar, self.slip))
        self.fresh = self.fresh | mask

    def update(self, x: dict[str, torch.Tensor]) -> None:
        """Smooth this step's forces x (`Palmar`) and slip (once per control step); an object the hand does not touch
        starts again from zero."""
        env, sim, a = self.env, self.env.sim, self.cfg.smooth
        rows, body = torch.arange(env.n, device=env.device)[:, None], env.obj_body[env.active]
        now = tuple(v.clone() for v in (sim.xpos[rows, body], sim.xmat[rows, body], sim.xpos[:, env.hand_root],
                                        sim.xmat[:, env.hand_root]))
        slip = torch.zeros_like(self.slip) if self.prev is None else torch.where(
            self.fresh[:, None], 0.0, hand_slip(x["centre"], now, self.prev, env.cfg.timestep * env.cfg.substeps))
        mean = lambda old, new: torch.where(x["total"] > 0, old + a * (new - old), 0.0)  # noqa: E731
        self.total, self.palmar = mean(self.total, x["total"]), mean(self.palmar, x["palmar"])
        self.slip, self.prev, self.fresh = mean(self.slip, slip), now, torch.zeros_like(self.fresh)

    def share(self) -> torch.Tensor:
        """(N, K) palmar share of the hand's smoothed force on each object (0 without contact)."""
        return self.palmar / self.total.clamp(min=1e-6)

    def ok(self) -> torch.Tensor:
        """(N, K) bool: held by palmar surfaces and not slipping (for carried objects)."""
        return (self.total > 0) & (self.share() >= self.cfg.palmar_share) & (self.slip < self.cfg.slip_max)
