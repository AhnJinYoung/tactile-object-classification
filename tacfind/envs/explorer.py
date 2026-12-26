"""Scripted touch explorer: a batched state machine that makes the hand touch, grasp and sometimes pull objects.

A data-collection actor with the policy's action interface (`act(obs) -> (N, 28)` in [-1, 1]); it reads simulator
state (object poses). Arm motion uses two inverse-kinematics lattices over the zone (fingers straight down for
touching, tilted palm-down for pulls), solved once on the CPU at construction, interpolated trilinearly on the device.
Touch cycle: MOVE over an object -> DESCEND until a pad touches -> CLOSE by a random fraction -> HOLD and wiggle ->
OPEN -> RISE a little and re-grasp the same object (sometimes) or rise and MOVE to the next.
Pull cycle (probability `p_pull`): MOVE with the hand tilted -> DESCEND to the planned pinch height -> CLOSE -> HOLD
-> PULL (lift and hold: success or wrong pick ends the episode) -> OPEN -> RISE.
"""

from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.ik import lattice_q, palm_frame, solve_lattice, tilt_rotation

MOVE, DESCEND, CLOSE, HOLD, PULL, OPEN, RISE = range(7)
PHASES = ("move", "descend", "close", "hold", "pull", "open", "rise")


def hand_points(env: BinEnv, posture) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pinch point (3,), hand collision-mesh vertices (V, 3), both in the tcp frame, and the home tcp rotation (3, 3).

    The pinch point is the mean of the thumb pad and the index / middle pads' midpoint for a hand posture (22,).
    """
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.qpos0.cpu().numpy()
    d.qpos[env.qadr[env.n_arm:].cpu().numpy()] = posture
    mujoco.mj_kinematics(m, d)
    tcp, rot = d.site_xpos[env.tcp_site], d.site_xmat[env.tcp_site].reshape(3, 3).copy()
    pads = [m.geom(name).id for name in env.robot.pads[:3]]
    pinch = 0.5 * d.geom_xpos[pads[0]] + 0.25 * (d.geom_xpos[pads[1]] + d.geom_xpos[pads[2]])
    hand = np.flatnonzero((m.geom_type == mujoco.mjtGeom.mjGEOM_MESH) & (m.geom_contype == 1))  # hand collision meshes
    verts = [m.mesh_vert[m.mesh_vertadr[m.geom_dataid[g]]:][:m.mesh_vertnum[m.geom_dataid[g]]]
             @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g in hand]
    return (pinch - tcp) @ rot, (np.vstack(verts) - tcp) @ rot, rot


def scripted(env: BinEnv, seed: int = 0, grasps: dict | None = None):
    """The scripted actor of the env's robot (`act(obs)` -> joint actions): `ReachGrasp` for a robot with free arm start
    poses (the G1), else `Explorer`. grasps: {name: node} of the pull grasps (None: the actor's own default)."""
    if not env.arm_starts:
        return Explorer(env, seed, grasps)
    from tacfind.envs.reach_grasp import ReachGrasp
    return ReachGrasp(env, seed, grasps or {k: g for k, g in vars(env.cfg.start.pregrasp.types).items() if g})


class Explorer:
    """Batched scripted explorer.

    Args:
        env: the environment (its config node `explorer` holds all parameters).
        seed: seeds goals, grasp postures, pull and re-grasp decisions.
        grasps: pull grasps {name: node with share, close, pre, shift, tilt} (`start.pregrasp.types`), one drawn per
            cycle (`kind` (N,), index in their order); None: the config's tilted pinch.
    """

    def __init__(self, env: BinEnv, seed: int = 0, grasps: dict | None = None):
        self.env, cfg, dev = env, env.cfg.explorer, env.device
        self.cfg, self.n = cfg, env.n
        grasps = grasps or {"pinch": SimpleNamespace(share=1.0, close=cfg.close, pre=cfg.grasp_pre,
                                                     shift=cfg.grasp_shift, tilt=cfg.grasp_tilt)}
        lattices = [solve_lattice(env, tilt) for tilt in (0.0, *(g.tilt for g in grasps.values()))]
        self.axes = [torch.as_tensor(a, dtype=torch.float32, device=dev) for a in lattices[0][0]]
        self.q_lattice = torch.as_tensor(np.stack([q for _, q in lattices]), dtype=torch.float32, device=dev)
        self.ik_error = self._ik_check(lattices[0][0])
        t = lambda v: torch.as_tensor(np.asarray(v, float), dtype=torch.float32, device=dev)  # noqa: E731
        plans = [self._plan(g) for g in grasps.values()]
        self.share = t([g.share for g in grasps.values()])  # (G,) of the G pull grasps, as the next five
        self.pull_close, self.pull_pre, self.pinch_base, self.grasp_shift, self.grasp_z_min = (
            t(np.stack(v)) for v in zip(*plans))  # (G, 22), (G, 22), (G, 3) tcp -> pinch, (G, 3), (G,); base frame
        # postures in float64, as before the grasp types: older presets then build bit-identical start banks
        self.pull_close, self.pull_pre = (torch.tensor(np.stack(v), device=dev) for v in list(zip(*plans))[:2])
        self.aim_offset = t(palm_frame(hand_points(env, cfg.close)[2]) @ [*cfg.aim_offset, 0.0])  # (3,), base
        self.gen = torch.Generator(dev).manual_seed(seed)
        self.dt = env.cfg.timestep * env.cfg.substeps
        self.limit = torch.tensor([round(getattr(cfg.durations, p) / self.dt) for p in PHASES], device=dev)
        self.open, self.close = t(cfg.open), torch.tensor(np.asarray(cfg.close), device=dev)
        z = lambda *s, dt=torch.float32: torch.zeros(self.n, *s, dtype=dt, device=dev)
        self.phase, self.timer, self.aim = z(dt=torch.long), z(dt=torch.long), z(dt=torch.long)
        self.pull, self.regrasp = z(dt=torch.bool), z(dt=torch.bool)
        self.kind = z(dt=torch.long)  # pull grasp of this cycle
        self.goal, self.grip, self.yaw, self.q_des = z(3), z(env.n_hand), z(), z(env.n_arm)

    def _plan(self, g) -> tuple:
        """One pull grasp: close and pre postures (22,), tilted tcp -> pinch point (3,), shift (3,) (base frame, m), and
        the lowest tcp height at which the pre posture clears the table, m."""
        close, env = np.asarray(g.close, float), self.env
        pre = g.pre * close if np.isscalar(g.pre) else np.asarray(g.pre, float)
        pinch, _, rot_home = hand_points(env, close)
        _, verts, _ = hand_points(env, pre)
        rot = tilt_rotation(g.tilt, rot_home) @ rot_home
        return (close, pre, rot @ pinch, palm_frame(rot_home) @ np.asarray(g.shift, float),
                env.table_z + 0.008 - float((verts @ rot.T)[:, 2].min()))

    def _ik_check(self, axes) -> float:
        """Largest tcp position error of the straight-down lattice solutions, m (forward kinematics on the CPU)."""
        m, env = self.env.mjm, self.env
        d = mujoco.MjData(m)
        d.qpos[:] = env.qpos0.cpu().numpy()
        err, q_arm = 0.0, env.qadr[:env.n_arm].cpu().numpy()
        for idx in np.ndindex(*self.q_lattice.shape[1:4]):
            d.qpos[q_arm] = self.q_lattice[(0, *idx)].cpu().numpy()
            mujoco.mj_kinematics(m, d)
            err = max(err, np.linalg.norm(d.site_xpos[env.tcp_site] - [axes[k][idx[k]] for k in range(3)]))
        return float(err)

    def arm_q(self, p: torch.Tensor, tilted: torch.Tensor | None = None) -> torch.Tensor:
        """Trilinear lattice interpolation: tcp positions p (N, 3) world frame, m -> (N, 6) arm angles, rad. tilted (N,): lattice, 0
        or False = fingers down, 1 + i = pull grasp i (True: the first)."""
        return lattice_q(self.axes, self.q_lattice, self.env.to_base(p), None if tilted is None else tilted.long())

    def _rand(self, *shape) -> torch.Tensor:
        return torch.rand(self.n, *shape, generator=self.gen, device=self.env.device)

    def _new_goal(self, mask: torch.Tensor, keep_aim: torch.Tensor | None = None) -> None:
        """Masked worlds: a spot over an object (or a random spot), wrist yaw, grasp posture, pull decision.
        Worlds in `keep_aim` re-grasp the same object from a slightly different place, at their current height."""
        cfg, env, dev = self.cfg, self.env, self.env.device
        keep = torch.zeros_like(mask) if keep_aim is None else keep_aim
        rows, center = torch.arange(self.n, device=dev), torch.tensor(env.cfg.zone.center, device=dev)
        half = torch.tensor(env.cfg.zone.size, device=dev) / 2
        pull = (self._rand() < cfg.p_pull) & ~keep
        score = self._rand(env.k) + 2.0 * env.slot_valid  # aim at an object on the table
        aim = env.active.gather(1, score.argmax(1, keepdim=True))[:, 0]
        aim = torch.where(pull & (self._rand() < cfg.pull_target), env.active_target(), aim)  # some pulls: the target
        self.aim = torch.where(mask & ~keep, aim, self.aim)
        aim_xy = env.sim.xpos[rows, env.obj_body[self.aim], :2]
        noise = (self._rand(2) * 2 - 1) * cfg.aim_noise
        xy = torch.where(self._rand(1) < cfg.p_aim, aim_xy + self.aim_offset[:2] + noise,
                         center + (self._rand(2) * 2 - 1) * half)
        reach = half + cfg.lattice_margin
        self.pull = torch.where(mask, pull, self.pull)
        if len(self.share) > 1:
            kind = torch.searchsorted(self.share.cumsum(0) / self.share.sum(), self._rand()).clamp(
                max=len(self.share) - 1)
            self.kind = torch.where(mask, kind, self.kind)
        xy = torch.where(pull[:, None], aim_xy + self.grasp_shift[self.kind, :2]
                         - self.pinch_base[self.kind, :2],
                         xy).clamp(center - reach, center + reach)
        z = torch.where(keep, env.sim.site_xpos[:, env.tcp_site, 2], torch.full((self.n,), cfg.hover_z, device=dev))
        self.goal = torch.where(mask[:, None], torch.cat([xy, z[:, None]], 1), self.goal)
        self.yaw = torch.where(mask, (self._rand() * 2 - 1) * cfg.max_yaw * ~pull, self.yaw)
        lo, hi = cfg.close_frac
        frac = (lo + (hi - lo) * self._rand(5)).repeat_interleave(torch.tensor([5, 4, 4, 4, 5], device=dev), 1)
        grip = torch.where(pull[:, None], self.pull_close[self.kind], self.open + frac * (self.close - self.open))
        self.grip = torch.where(mask[:, None], grip, self.grip)

    def act(self, obs: dict) -> torch.Tensor:
        """Actions (N, 28) in [-1, 1] for the current observation (uses obs["first"], obs["pts_valid"])."""
        cfg, env, dev = self.cfg, self.env, self.env.device
        first = obs["first"].to(dev)
        self.phase, self.timer = torch.where(first, MOVE, self.phase), torch.where(first, 0, self.timer)
        self._new_goal(first)
        tcp = env.sim.site_xpos[:, env.tcp_site]
        contact = obs["pts_valid"].to(dev).any(1)
        ph, t, pull = self.phase, self.timer, self.pull
        done = t >= self.limit[ph]
        # reached: tcp at its goal and the arm at its joint targets (covers the wrist turning to / from the tilt)
        reached = ((tcp - self.goal).norm(dim=1) < 0.01) & ((env.sim.qpos[:, env.qadr[:env.n_arm]] - self.q_des).abs()
                                                            .amax(1) < 0.05)
        at_floor = self.goal[:, 2] <= torch.where(pull, self.grasp_low_z(), torch.full_like(t, cfg.descend_min_z,
                                                                                             dtype=torch.float)) + 1e-4
        nxt = torch.where((ph == MOVE) & (reached | done), DESCEND, ph)
        nxt = torch.where((ph == DESCEND) & ((contact & ~pull) | (at_floor & (reached | ~pull)) | done), CLOSE, nxt)
        nxt = torch.where((ph == CLOSE) & done, HOLD, nxt)
        nxt = torch.where((ph == HOLD) & done, torch.where(pull, PULL, OPEN), nxt)
        nxt = torch.where((ph == PULL) & done, OPEN, nxt)
        nxt = torch.where((ph == OPEN) & done, RISE, nxt)
        nxt = torch.where((ph == RISE) & (reached | done), torch.where(self.regrasp, DESCEND, MOVE), nxt)
        changed = nxt != ph
        self.regrasp = torch.where(changed & (nxt == RISE), (self._rand() < cfg.p_regrasp) & ~pull, self.regrasp)
        self._new_goal(changed & (nxt == MOVE))
        self._new_goal(changed & (ph == RISE) & (nxt == DESCEND), keep_aim=torch.ones_like(changed))
        self.phase, self.timer = nxt, torch.where(changed, 0, t + 1)
        self._update_goal_height(changed, tcp)
        ph = self.phase
        hold = (ph == HOLD) & ~self.pull
        wiggle = cfg.wiggle * torch.sin(self.timer[:, None] * 0.8 + torch.arange(3, device=dev)) * hold[:, None]
        q_arm = self.arm_q(self.goal + wiggle, self.pull * (1 + self.kind))
        q_arm[:, 5] += self.yaw
        self.q_des = q_arm
        closed = (ph == CLOSE) | (ph == HOLD) | (ph == PULL)
        pre = torch.where(self.pull[:, None], self.pull_pre[self.kind], self.open)
        q_hand = torch.where(closed[:, None], self.grip, pre)
        return ((torch.cat([q_arm, q_hand], 1) - env.q_target) / env.step_size).clamp(-1, 1)

    def grasp_low_z(self) -> torch.Tensor:
        """(N,) tcp height that puts the pinch point at the aimed object's centre + shift, hand clear of the floor."""
        env = self.env
        z_obj = env.sim.xpos[torch.arange(self.n, device=env.device), env.obj_body[self.aim], 2]
        return torch.maximum(z_obj + self.grasp_shift[self.kind, 2] - self.pinch_base[self.kind, 2],
                             self.grasp_z_min[self.kind])

    def _update_goal_height(self, changed: torch.Tensor, tcp: torch.Tensor) -> None:
        """Per-phase tcp goal height: descend gradually (to contact, or to the planned grasp height), pull, rise."""
        cfg, ph, gz = self.cfg, self.phase, self.goal[:, 2]
        floor = torch.where(self.pull, self.grasp_low_z(), torch.full_like(gz, cfg.descend_min_z))
        gz = torch.where(changed & (ph == DESCEND), tcp[:, 2], gz)  # descend from where the hand actually is
        gz = torch.where(ph == DESCEND, torch.maximum(gz - cfg.descend_speed * self.dt, floor), gz)
        gz = torch.where(ph == PULL, torch.full_like(gz, cfg.pull_z), gz)
        rise_to = torch.where(self.regrasp, (tcp[:, 2] + cfg.regrasp_rise).clamp(max=cfg.hover_z),
                              torch.full_like(gz, cfg.hover_z))
        gz = torch.where(changed & (ph == RISE), rise_to, gz)
        self.goal = torch.cat([self.goal[:, :2], gz[:, None]], 1)
