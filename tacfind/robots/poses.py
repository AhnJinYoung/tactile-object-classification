"""Arm poses of a 7-joint robot over the table: hand rotations by three angles, poses solved in batches with the elbow near
a preferred posture, and how high a table each pose clears. Behind the start poses (`envs/ik.py`) and the scripted grasps
(`envs/reach_grasp.py`) of the G1.

Frames: the env's "base" frame (table top of the nominal height at z = 0, robot looking along -x).
"""

import mujoco
import numpy as np
import torch

from tacfind.envs.ik import arm_links
from tacfind.robots.arm_ik import ArmIK

EDGE_MARGIN = 0.02  # m: links this close to the table's edge count as above the table


def hand_rotation(heading: torch.Tensor, pitch: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """(N, 3, 3) rotation of the tcp frame (x out of the palm, z to the fingers) from three angles (N,), rad.

    heading: the fingers' horizontal direction, 0 = away from the robot, positive towards its midline (left).
    pitch: fingers below the horizontal. roll: palm turned about the finger axis, 0 = down, pi / 2 = to the left.
    """
    zero, one = torch.zeros_like(heading), torch.ones_like(heading)
    ahead = torch.stack([-heading.cos(), -heading.sin(), zero], 1)
    left, up = torch.stack([heading.sin(), -heading.cos(), zero], 1), torch.stack([zero, zero, one], 1)
    c, s = pitch.cos()[:, None], pitch.sin()[:, None]
    fingers, palm = c * ahead - s * up, -s * ahead - c * up
    palm = roll.cos()[:, None] * palm + roll.sin()[:, None] * left
    return torch.stack([palm, torch.cross(fingers, palm, dim=1), fingers], 2)


def hull_points(m: mujoco.MjModel, g: int) -> np.ndarray:
    """(V, 3) points that span collision geom g (convex-hull vertices of a mesh, rims of a cylinder), body frame, m."""
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, m.geom_quat[g])
    k = m.geom_dataid[g]
    if k >= 0:
        graph = m.mesh_graph[m.mesh_graphadr[k]:]
        v = m.mesh_vert[m.mesh_vertadr[k] + graph[2 + graph[0]:2 + 2 * graph[0]]]
    else:
        assert m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER, m.geom_type[g]
        a, (r, half) = np.linspace(0, 2 * np.pi, 16, endpoint=False), m.geom_size[g][:2]
        v = np.array([(r * np.cos(x), r * np.sin(x), z) for x in a for z in (-half, half)])
    return v @ rot.reshape(3, 3).T + m.geom_pos[g]


class ArmPoses:
    """Args: m: the scene model. robot: its description. rest: preferred arm posture (J,), rad. edge_x: x of the table's
    near edge, m. device: torch device."""

    def __init__(self, m: mujoco.MjModel, robot, rest, edge_x: float, device="cpu"):
        t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)  # noqa: E731
        self.ik, self.rest, self.edge_x = ArmIK(m, waist=False, device=device), t(rest), edge_x
        geoms = {b: [g for g in arm_links(m, robot) if m.geom_bodyid[g] == m.body(b).id] for b in robot.arm_bodies}
        self.hulls = [t(np.vstack([hull_points(m, g) for g in gs])) if gs else None for gs in geoms.values()]

    def solve(self, p: torch.Tensor, rot: torch.Tensor,
              q0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tcp at p (N, 3), m, with rotation rot (N, 3, 3), from q0 (N, J) (None: the rest posture).

        Returns:
            q (N, J) rad, ok (N,) bool reached, clear (N,) highest table top below every arm link, m.
        """
        q, ok = self.ik.solve_pose(p, rot, self.rest.expand(len(p), -1) if q0 is None else q0, self.rest)
        return q, ok, self.clearance(q)

    def clearance(self, q: torch.Tensor) -> torch.Tensor:
        """(N,) highest table top (base frame, m) that stays below the arm links where they are over the table."""
        self.ik.forward(q)
        top = torch.full((len(q),), torch.inf, device=q.device)
        for (p, r), v in zip(self.ik.links, self.hulls):
            if v is not None:
                x = p[:, None] + torch.einsum("nij,vj->nvi", r, v)
                z = torch.where(x[..., 0] < self.edge_x + EDGE_MARGIN, x[..., 2], torch.inf)
                top = torch.minimum(top, z.amin(1))
        return top


def hand_hull(env, postures: list) -> torch.Tensor:
    """(V, 3) points spanning the hand's collision shapes in the tcp frame, m, for every hand posture (n_hand,), rad."""
    m, d, out = env.mjm, mujoco.MjData(env.mjm), []
    geoms = env.hand_geom.nonzero()[:, 0].tolist()
    for posture in postures:
        d.qpos[:] = env.qpos0.cpu().numpy()
        d.qpos[env.qadr[env.n_arm:].cpu().numpy()] = posture
        env.follow_np(d.qpos)
        mujoco.mj_kinematics(m, d)
        for g in geoms:
            b = m.geom_bodyid[g]
            out.append(hull_points(m, g) @ d.xmat[b].reshape(3, 3).T + d.xpos[b] - d.site_xpos[env.tcp_site])
    v = np.vstack(out) @ d.site_xmat[env.tcp_site].reshape(3, 3)  # the arm is at home every time: one tcp pose
    return torch.as_tensor(v, dtype=torch.float32, device=env.device)
