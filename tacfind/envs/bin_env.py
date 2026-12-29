"""Batched table environment: blind touch search for a target object among 3-8 on a table, then lift and hold it.

(Module and class keep the historical name `bin_env.BinEnv`; there is no bin.)

Sits between the physics backend (`sim.py`, `scene.py`, `tactile.py`) and the trainer: `BinEnv.step` turns (N, A)
actions (joint-target increments of the arm and hand motors, 6 + 22 for the UR10e with the Sharpa hand; `hand.mode: code`: see `step`) into observations for the networks, privileged labels for the losses (`info`) and a shaped
reward. Every quantity is a torch tensor on the simulation device; there are no per-world Python loops in the step path.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from tacfind.control.arm import ArmJacobian, dls_inverse
from tacfind.control.coupling import couple, deviation, project
from tacfind.control.grab import GrabHand, digit_forces
from tacfind.control.latent_hand import LatentHand
from tacfind.envs.arm_starts import ArmStarts
from tacfind.envs.beside import Beside
from tacfind.envs.beside_arm import BesideArm
from tacfind.envs.collect import CollectTask
from tacfind.envs.focus import Focus, weighted_pick
from tacfind.envs.ik import height_range, lattice_q, solve_lattice
from tacfind.envs.last_touch import LastTouch
from tacfind.envs.memory import MEM_DIM, TouchMemory
from tacfind.envs.object_sets import draw_sets, object_rows, paint, world_fields
from tacfind.envs.objects import build_library, split_indices
from tacfind.envs.packing import ShelfPacker, throw
from tacfind.envs.privileged import ObjectGeometry, actor_priv_dim, rot6d
from tacfind.envs.proprio import HandTorque
from tacfind.envs.randomize import Randomizer
from tacfind.envs.pressure_touch import PressureTouch
from tacfind.envs.realism import Realism, real_cfg
from tacfind.envs.scene import HAND, build_scene, park_position
from tacfind.envs.sim import BAD_OVERFLOW, make_sim
from tacfind.envs.softness import Softness
from tacfind.envs.table_height import LowPoint, TableHeight
from tacfind.envs.table_touch import TableTouch
from tacfind.envs.tactile import N_TIPS, Tactile
from tacfind.robots.description import robot_of
from tacfind.spec import EnvSpec

REPO = Path(__file__).resolve().parents[2]


def group_sizes(a: int, h: int) -> dict[str, int]:
    """Width of every observation group for a arm joints and h hand motors."""
    return {"arm_q": a, "arm_qd": a, "hand_q": h, "hand_qd": h, "q_target": a + h, "tcp_pose": 9, "tcp_wrench": 6,
            "tip_wrench": 30, "tip_force": 5, "tip_contact": 5, "tip_point": 15, "tip_normal": 15, "prev_action": a + h,
            "hand_tau": h, "hand_err": h, "low_point": 1, "tip_table": 10,
            "last_touch": 5}


N_ARM, N_HAND = 6, 22  # UR10e + Sharpa Wave; the env itself reads `env.n_arm`, `env.n_hand`
GROUP_SIZES = group_sizes(N_ARM, N_HAND)
# options: hand_tau joint torque / vendor effort (proprio.py), hand_err target - angle, low_point height of the lowest
# pad above its lowest so far (table_height.py), tip_table pad contacts that are probably the table (table_touch.py),
# last_touch where a pad last felt an object (last_touch.py)
GRID = (3, 4)  # cells of the object zone (x, y): one object per cell, so up to 12 objects never overlap
PRIV_PER_SLOT = 10  # object position relative to the tcp (3), 6-D rotation (6), is-target flag (1)
# priv is padded to cfg.n_slots slots: empty slots are all zeros (their is-target flag included)
PRIV_MAX = 20.0  # largest object position given to the critic, x 0.25 m: 5 m from the tcp, well outside the scene


def plain(node):
    """Config node (OmegaConf or dict) -> nested SimpleNamespace / list: OmegaConf attribute access is slow."""
    if isinstance(node, Mapping):
        return SimpleNamespace(**{k: plain(v) for k, v in node.items()})
    if isinstance(node, Sequence) and not isinstance(node, str):
        return [plain(v) for v in node]
    return node


class BinEnv:
    """N parallel table worlds in one batched simulation.

    The model has K = min(n_slots, split size) object bodies (`scene.py` slot model). World i holds a fixed set of
    K split objects (`object_sets.py`: set i mod `objects.n_sets`, drawn with `seed`) through per-world model fields;
    each episode puts n_active (3-8) of them in slots 0..n_active-1, the other slots are empty (`slot_valid` False)
    and their bodies are parked.

    Args:
        cfg: the `env` config node (configs/env/bin.yaml).
        n_envs: number N of worlds.
        history: H, steps of contact memory behind the coverage label.
        device: simulation device ("cuda", "cuda:1", "cpu"); the cpu backend always runs on "cpu".
        seed: seeds the object sets, the settled-state bank, every reset and the domain randomisation.
        split: "train" or "heldout" library objects.
        focus: training worlds: apply `objects.focus` if enabled (focus.py); everything else draws starts uniformly.
    """

    def __init__(self, cfg, n_envs: int, history: int, device: str = "cuda", seed: int = 0, split: str = "train",
                 focus: bool = False):
        self.cfg = cfg = plain(cfg)
        self.n, self.history = n_envs, history
        self.root = (REPO / cfg.assets).resolve()
        lib = build_library(cfg.objects, self.root)
        self.lib_ids = torch.as_tensor(split_indices(cfg.objects, split))  # library index of split object s
        self.split_objects = [lib[i] for i in self.lib_ids.tolist()]
        self.robot = robot_of(cfg)
        self.n_arm, self.n_hand = self.robot.n_arm, self.robot.n_hand
        self.k = min(cfg.n_slots, len(self.lib_ids))  # slots in use (a small zero-shot split may have fewer objects)
        self.mjm = build_scene(cfg, self.root, self.split_objects, slots=self.k)
        sets = getattr(cfg.objects, "sets", None)
        if sets:  # explicit sets of split object names, each repeated over the K slots (one name: that object alone)
            pos = {o.family: s for s, o in enumerate(self.split_objects)}
            self.object_sets = np.array([([pos[name] for name in s] * self.k)[:self.k] for s in sets])
            assert len(sets) <= n_envs, "every object set needs a world"
        else:  # every split object in some set (when there are enough worlds: each set needs one for its bank states)
            n_sets = min(max(cfg.objects.n_sets, -(-len(self.split_objects) // self.k)), n_envs)
            self.object_sets = draw_sets(len(self.split_objects), self.k, n_sets, seed)  # (V, K) split positions
        if getattr(cfg.objects, "twin", False):  # softness evaluation: slot body 1 holds body 0's object (softness.py)
            self.object_sets[:, 1] = self.object_sets[:, 0]
        n_sets = len(self.object_sets)
        world_objs = self.object_sets[np.arange(n_envs) % n_sets]  # (N, K) split object of each slot body
        self.fields = world_fields(self.mjm, object_rows(
            self.root, self.split_objects, self.mjm, getattr(cfg.objects, "inertia", "legacy")), world_objs)
        self.sim = make_sim(cfg.sim, self.mjm, n_envs, device, nconmax=cfg.nconmax, njmax=cfg.njmax,
                            solver_iterations=cfg.solver_iterations, nativeccd=cfg.warp_nativeccd,
                            n_threads=cfg.n_threads, real=real_cfg(cfg) is not None)
        dev = self.device = self.sim.device
        for m in getattr(self.sim, "models", []):  # CPU MuJoCo: its per-body bounding-volume trees are compiled
            m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # from the first objects; test all geom pairs
        everywhere = torch.ones(n_envs, dtype=torch.bool, device=dev)
        for f, v in self.fields.items():  # each world's objects in the slot bodies (fixed for the run)
            self.sim.set_model(everywhere, f, torch.as_tensor(v, device=dev))
        self.world_set = torch.arange(n_envs, device=dev) % n_sets
        self.world_objs = torch.as_tensor(world_objs, device=dev)
        self.clouds = torch.as_tensor(np.stack([o.cloud for o in lib]), device=dev)  # (n_lib, N_pts, 6)
        self.lib_ids = self.lib_ids.to(dev)
        self.tactile = Tactile(self.mjm, cfg.force_threshold, dev, cfg.pad_only, cfg.pad_margin,
                               getattr(cfg, "tactile_table", False), getattr(cfg, "pad_force_clip", None),
                               self.robot)
        self.gen = torch.Generator(dev).manual_seed(seed)
        self._init_constants()
        hand_cfg = getattr(cfg, "hand", None)
        self.latent = LatentHand(hand_cfg.code, n_envs, self.q_lo[self.n_arm:], self.q_hi[self.n_arm:], cfg.hand_step, dev) if (
            getattr(hand_cfg, "mode", "joints") == "code") else None  # fingers steered through the hand code
        self.felt = LastTouch(self) if "last_touch" in cfg.obs_groups or (
            self.latent and self.latent.wide is not None) else None  # last contact with an object, from the sensors
        assert self.latent is None or hand_cfg.coupling == "none", "hand.mode code moves every finger: coupling none"
        act_dim = self.n_arm + (self.latent.n_act if self.latent else self.n_hand)
        self.group_sizes = group_sizes(self.n_arm, self.n_hand) | {"arm_tau": self.n_arm}
        if self.latent:
            self.group_sizes |= {"prev_action": act_dim, "hand_code": self.latent.dim}
        self.pressure = PressureTouch(self, seed) if self.robot.points else None  # the hand's own touch sensor
        if self.pressure:
            self.group_sizes |= self.pressure.sizes
        self.spec = EnvSpec(obs_dim=sum(self.group_sizes[g] for g in cfg.obs_groups), act_dim=act_dim,
                            priv_dim=PRIV_PER_SLOT * cfg.n_slots, n_tips=N_TIPS, pt_dim=7,
                            actor_priv_dim=actor_priv_dim(cfg.n_slots) if getattr(cfg, "actor_priv", False) else 0)
        z = lambda *s, dt=torch.float32: torch.zeros(n_envs, *s, dtype=dt, device=dev)
        self.q_target, self.prev_action, self.t = z(self.n_arm + self.n_hand), z(act_dim), z(dt=torch.long)
        self.hand_move = z()  # mean |hand target change| of the last step, rad
        self.active, self.target = z(self.k, dt=torch.long), z(dt=torch.long)  # object bodies j per slot; target slot
        # `target_absent`: the target is a split object NOT on the table (its library index; -1 = the target is on it)
        self.target_absent, self.absent = bool(getattr(cfg, "target_absent", False)), z(dt=torch.long) - 1
        self.slot_valid, self.off_table = z(self.k, dt=torch.bool), z(self.k, dt=torch.bool)
        self.held = z(self.k, dt=torch.long)  # consecutive steps each object has been lifted
        self.target_z, self.last_touch = z(), z(self.clouds.shape[1], dt=torch.long)
        self.override_mask, self.override_action = z(dt=torch.bool), z(act_dim)
        self.override_joints = z(dt=torch.bool)  # code mode: this override is in joint increments
        self.xfrc_park, self.xfrc_extra = z(self.mjm.nbody, 6), z(self.mjm.nbody, 6)  # parking + `perturb` wrenches
        self.xfrc_shake = z(self.mjm.nbody, 6)  # collect task: shake pulses on carried objects (clamp.py)
        self.randomizer = Randomizer(self)
        self.softness = Softness(self, cfg.objects) if getattr(cfg.objects, "softness", False) else None
        self.hand_tau = HandTorque(self.mjm, np.arange(self.n_arm, self.n_arm + self.n_hand), tuple(getattr(
            cfg, "hand_tau_noise", (0.0, 0.0))), dev, self.robot.effort)  # joint torque observation (`hand_tau`)
        self.geometry = ObjectGeometry(self)  # object boxes: teacher input (`actor_priv`) and the reach reward
        mem = getattr(cfg, "memory", None)
        self.memory = TouchMemory(self) if mem and mem.enabled else None  # structured policy: touch memory in space
        self.arm_jac = ArmJacobian(self.mjm, self.mjm.actuator_trnid[:self.n_arm, 0].tolist(), self.tcp_site, dev) if (
            getattr(cfg, "task_space", False)) else None  # structured policy: tcp twist actions
        if self.memory:
            self.spec = replace(self.spec, mem_k=mem.k, mem_dim=MEM_DIM, grid_shape=self.memory.shape)
        self.task = CollectTask(self) if cfg.task == "collect" else None  # None: target search (`reward`)
        fc = getattr(cfg.objects, "focus", None)  # weighted start draws and few-object scenes, training only
        self.focus = Focus(self, fc) if focus and fc is not None and fc.enabled else None
        self.pregrasp = None  # pregrasp start bank (pregrasp.py), built by the trainer when `start.pregrasp` is on
        self.grab = GrabHand(hand_cfg.grab, n_envs, dev) if hand_cfg is not None and getattr(
            hand_cfg, "mode", "joints") == "grab" else None
        self.grab_force = torch.zeros(n_envs, 5, device=dev)
        self.ep_limit = torch.full((n_envs,), self.max_steps, dtype=torch.long, device=dev)  # per-world timeout
        self.from_pregrasp = torch.zeros(n_envs, dtype=torch.bool, device=dev)  # this episode started from it
        self.from_loose = torch.zeros_like(self.from_pregrasp)  # ... in a loose grasp (pregrasp.loose)
        self.from_beside = torch.zeros_like(self.from_pregrasp)  # a search start beside an object (beside.py)
        self.packer = ShelfPacker(self) if getattr(cfg.objects, "packing", "random") == "shelf" else None
        self.soft_hand = hand_cfg is not None and hand_cfg.coupling == "soft"  # fingers near one jaw (coupling.py)
        self.free_share = 1.0  # share of `hand.free` that is open; the trainer anneals it
        self.free_floor = (z(3, 1), z(5))  # least ranges of this episode: its start pose's deviations, rad
        self.real = None  # `randomize.real`: off while the banks are built (settling objects, scripted grasps)
        self._build_bank(cfg.bank_size)
        self.real = Realism(self) if real_cfg(cfg) else None
        bs = getattr(cfg.start, "beside", None)
        self.beside = None
        if bs is not None and bs.enabled:  # needs the bank's scenes
            self.beside = BesideArm(self) if self.arm_starts else Beside(self)
        if self.focus:
            self.focus.attach()
        self.last, self._mjm_textured = {}, None

    def _init_constants(self) -> None:
        """Joint addresses, limits, step sizes, home pose, object bookkeeping (identical in every world)."""
        cfg, m, dev = self.cfg, self.mjm, self.device
        assert m.nu == self.n_arm + self.n_hand and all(m.joint(int(j)).name.startswith(name) for j, name in zip(
            m.actuator_trnid[:, 0], self.robot.arm_joints))
        t = lambda x, dt=torch.float32: torch.as_tensor(np.asarray(x), dtype=dt, device=dev)
        jnt = m.actuator_trnid[:, 0]
        self.qadr, self.vadr = t(m.jnt_qposadr[jnt], torch.long), t(m.jnt_dofadr[jnt], torch.long)
        lo, hi = m.jnt_range[jnt].T.copy()
        home = np.concatenate([cfg.arm_home, getattr(cfg, "hand_home", np.zeros(self.n_hand))])
        eq = np.flatnonzero(m.eq_type == mujoco.mjtEq.mjEQ_JOINT)  # joints that follow a motor: ratio x its angle
        self.follow_qadr, self.follow_motor, self.follow_ratio = (
            t(m.jnt_qposadr[m.eq_obj1id[eq]], torch.long), t(m.jnt_qposadr[m.eq_obj2id[eq]], torch.long),
            t(m.eq_data[eq, 1]))
        lo[:self.n_arm] = np.maximum(lo[:self.n_arm], home[:self.n_arm] - np.asarray(cfg.arm_range))
        hi[:self.n_arm] = np.minimum(hi[:self.n_arm], home[:self.n_arm] + np.asarray(cfg.arm_range))
        self.q_lo, self.q_hi, self.q_home = t(lo), t(hi), t(np.clip(home, lo, hi))
        self.q_scale = t(np.concatenate([cfg.arm_range, (hi[self.n_arm:] - lo[self.n_arm:]) / 2]))
        self.q_mid = t(np.concatenate([home[:self.n_arm], (hi[self.n_arm:] + lo[self.n_arm:]) / 2]))
        self.step_size = t(np.repeat([cfg.arm_step, cfg.hand_step], [self.n_arm, self.n_hand]))
        self.lead = t(np.repeat(cfg.max_lead, [self.n_arm, self.n_hand]))
        n_obj = self.k  # slot bodies
        self.obj_body = t([m.body(f"obj{j}").id for j in range(n_obj)], torch.long)
        self.obj_qadr = t([m.jnt_qposadr[m.joint(f"obj{j}").id] for j in range(n_obj)], torch.long)
        self.obj_vadr = t([m.jnt_dofadr[m.joint(f"obj{j}").id] for j in range(n_obj)], torch.long)
        self.qpos0 = t(m.qpos0).clone()
        self.qpos0[self.qadr] = self.q_home
        self.follow(self.qpos0)
        for j in range(n_obj):
            self.qpos0[self.obj_qadr[j]:self.obj_qadr[j] + 7] = t([*park_position(j), 1, 0, 0, 0])
        self.hand_root, self.tcp_site = m.body(self.robot.hand_root).id, m.site(self.robot.tcp).id
        self.arm_limit = t(self.robot.arm_limit)  # N m
        self.hand_limit = t([self.robot.limit(m.joint(int(j)).name) for j in jnt[self.n_arm:]])  # real limits, N m
        if self.robot.wrist_sensor:
            self.flange_site = m.site(f"{HAND}flange").id
            self.sens_force = m.sensor_adr[m.sensor("flange_force").id]
            self.sens_torque = m.sensor_adr[m.sensor("flange_torque").id]
        self.hand_mass = float(m.body_subtreemass[self.hand_root])
        self.gravity = t(m.opt.gravity)
        self.table_z = cfg.table.top_z
        self.max_steps = round(cfg.timeout / (cfg.timestep * cfg.substeps))
        self.hold_steps = max(1, round(cfg.hold_time / (cfg.timestep * cfg.substeps)))
        d = mujoco.MjData(m)
        d.qpos[:] = self.qpos0.cpu().numpy()
        mujoco.mj_kinematics(m, d)
        self.tcp_home = t(d.site_xpos[self.tcp_site])
        hand = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(HAND)]
        # tcp height above the hand's lowest point at home (collision bounding spheres: conservative), m
        self.hand_below_tcp = float(d.site_xpos[self.tcp_site, 2] - min(d.geom_xpos[g, 2] - m.geom_rbound[g]
                                                                         for g in hand))
        names = [m.body(int(b)).name for b in m.geom_bodyid]
        hit = (m.geom_contype | m.geom_conaffinity) > 0
        self.hand_geom = t([n.startswith(HAND) for n in names], torch.bool) & t(hit, torch.bool)
        self.env_geom = t([n.startswith("obj") for n in names], torch.bool) & t(hit, torch.bool)
        self.env_geom[m.geom("table").id] = True  # what the hand can press on: objects and the table
        fingers = ("thumb", "index", "middle", "ring", "pinky")
        digit = [next((k for k, f in enumerate(fingers) if f"_{f}_" in nm and not nm.endswith("pinky_MC")), -1)
                 for nm in names]  # pinky metacarpal: palm
        self.digit_of_geom = t(np.where(self.hand_geom.cpu().numpy(), digit, -1), torch.long)  # 0-4, -1 not a digit
        group = [0 if dg == 0 else 1 if dg > 0 else 2 for dg in digit]  # thumb, four fingers, palm
        self.group_of_geom = t(np.where(self.hand_geom.cpu().numpy(), group, -1), torch.long)
        self.obj_geom = t([nm.startswith("obj") for nm in names], torch.bool) & t(hit, torch.bool)
        # arm compliance (`arm_force_limit`): the largest target lead per arm joint whose servo torque kp x lead equals
        # the joint torque of the limit force at the tcp (lever = |linear Jacobian column| at home)
        jacp = np.zeros((3, m.nv))
        mujoco.mj_comPos(m, d)
        mujoco.mj_jacSite(m, d, jacp, None, self.tcp_site)
        lever = np.linalg.norm(jacp[:, self.vadr[:self.n_arm].cpu().numpy()], axis=0)
        limit = getattr(cfg, "arm_force_limit", None) or 0.0
        self.comply_lead = t(limit * lever / m.actuator_gainprm[:self.n_arm, 0]).clamp(
            min=getattr(cfg, "min_arm_lead", 0.0))
        self.arm_limited = t(np.zeros(self.n), torch.bool)  # (N,) the compliance acted this step
        self.low_point, self.table_touch = LowPoint(self), TableTouch(self)
        self.pad_body = t(m.geom_bodyid[self.tactile.pad_geom.cpu().numpy()], torch.long)  # (5,) links of the pads
        self.arm_starts = ArmStarts(self) if cfg.start.random and self.n_arm > 6 else None  # a 7-joint arm
        if self.arm_starts:
            self.start_top = self.arm_starts.top
        elif cfg.start.random:  # tcp lattice over the zone with the home orientation (shared with the explorer)
            axes, q = solve_lattice(self, 0.0)
            self.start_axes, self.start_q = [t(a) for a in axes], t(q)[None]
            self.tilt_prob = getattr(cfg.start, "tilt_prob", 0.0)
            if self.tilt_prob:  # some starts with the wrist tilted as the pinch needs (explorer's tilted lattice)
                _, q_tilt = solve_lattice(self, cfg.explorer.grasp_tilt)
                self.start_q = torch.stack([self.start_q[0], t(q_tilt)])
                mid = [len(a) // 2 for a in axes]
                self.below_tilt = self._below_tcp(q_tilt[tuple(mid)], self._start_hand_one())
            self.start_top = float(self.start_axes[2][-1])  # highest random start of the tcp, m
        self.tables = TableHeight(self) if any(height_range(cfg)) else None  # random table height per episode
        if self.tables:
            self.start_top = self.tables.top

    # ---------------------------------------------------------------------------------------------- public API --
    def reset(self) -> dict:
        """Reset all worlds. Returns the batched first observation (see `step`)."""
        self._reset(torch.ones(self.n, dtype=torch.bool, device=self.device))
        if getattr(self.cfg, "stagger_start", False):  # random episode phases: resets spread over the rollouts
            self.t = torch.randint(0, self.max_steps, (self.n,), generator=self.gen, device=self.device)
        return self._obs(self._read(), first=torch.ones_like(self.t, dtype=torch.bool))

    def step(self, action: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor, dict]:
        """Advance all worlds by one control step (substeps x timestep s).

        Args:
            action: (N, A) in [-1, 1], joint-target increments (arm then hand motors) in units of the per-joint step.
                Worlds with an override (`override`) use the override action instead.
                With `hand.mode: code` the policy's action is (N, 6 + D + 22): arm as above, then the hand code and
                the joint corrections (`control/latent_hand.py`). The width decides: a (N, 28) action still means joint
                increments (scripted explorer, viewer sliders), after which the code is re-read from the targets.

        Returns:
            obs: "o" (N, D_o), "pts" (N, 5, 7) [pos_base m, normal_base, force N], "pts_valid" (N, 5) bool,
                "first" (N,) bool, "target" (N,) long library index of the target; with `actor_priv` also
                "priv_actor" (N, actor_priv_dim) (`privileged.py`).
            reward: (N,) float32.
            done: (N,) bool; finished worlds are reset and their obs is the first of the next episode.
            info: privileged truth of the step just taken (before any auto-reset): "touched", "tip_obj",
                "touch_target", "conf_gt", "success", "wrong_pick", "dropped", "target_dropped", "timeout",
                "n_objects", "height", "priv" (see `_labels`); "trunc" (N,) bool: the episode ended without a terminal
                state (bootstrap the value). Task collect: success = any object lifted and held, plus the fields of
                `CollectTask.__call__`.
        """
        joints, by_joints = action.to(self.device), None
        if self.latent:  # (N, 28) joint increments and which worlds use them; action (N, act_dim)
            action, joints, by_joints = self._split_action(joints)
        else:
            action = joints = torch.where(self.override_mask[:, None], self.override_action, joints).clamp(-1, 1)
        q, before = self.real.q if self.real else self.sim.qpos[:, self.qadr], self.q_target  # q: as the robot reads it
        claw = self._coupled()
        step = (couple(joints) if claw else joints) * self.step_size
        target = self.q_target + step
        if self.latent:
            free = None if self.latent.wide is None else self.felt.recent(self.latent.cfg.corr_window)
            hand = self.latent(action[:, self.n_arm:], self.q_target[:, self.n_arm:], free)
            target = torch.cat([target[:, :self.n_arm], torch.where(by_joints[:, None], target[:, self.n_arm:], hand)], 1)
        target = torch.clamp(target, self.q_lo, self.q_hi)
        self.q_target = torch.clamp(target, q - self.lead, q + self.lead)
        if claw:  # the four fingers stay one jaw: re-synchronised targets, abduction pinned (control/coupling.py)
            self.q_target = couple(self.q_target, self._pinned())
        elif self.soft_hand:  # every finger its own command, within a range around the jaw
            self.q_target = project(self.q_target, *self._free_range(), self._pinned())
        if self.grab is not None:  # whole-hand grab primitive drives the hand (control/grab.py)
            force = digit_forces(self.sim.contacts(), self.digit_of_geom, self.obj_geom, self.n)
            hand = self.grab(action[:, self.n_arm:], q[:, self.n_arm:], force)
            self.q_target[:, self.n_arm:] = torch.clamp(hand, self.q_lo[self.n_arm:], self.q_hi[self.n_arm:])
            self.grab_force = force
        if getattr(self.cfg, "arm_force_limit", None):  # compliance: under a large contact force the arm cannot push
            if self.robot.wrist_sensor:  # harder (`comply_lead`)
                over = (self.hand_contact_force().norm(dim=1) > self.cfg.arm_force_limit)[:, None]
            else:  # a robot that cannot measure the force never gets a larger lead
                over = torch.ones(self.n, 1, dtype=torch.bool, device=self.device)
            lead = torch.where(over, self.comply_lead, self.lead[:self.n_arm])
            self.q_target[:, :self.n_arm] = torch.clamp(self.q_target[:, :self.n_arm], q[:, :self.n_arm] - lead, q[:, :self.n_arm] + lead)
            self.arm_limited = over[:, 0]
        if self.latent:
            self.latent.sync(by_joints, self.q_target[:, self.n_arm:])
        self.hand_move = (self.q_target - before)[:, self.n_arm:].abs().mean(1)
        self.sim.set_ctrl(self.real.send(self.q_target) if self.real else self.q_target)
        self.sim.set_xfrc(self.xfrc_park + self.xfrc_extra + self.xfrc_shake)
        self.sim.step(self.cfg.substeps)
        self.sim.forward()  # contacts at the post-step state, as the reset path's forward: labels match the obs
        self.t += 1
        r = self._read()
        if self.memory:  # before the auto-reset: an episode's last touches still belong to it
            self.memory.update(r, self.t)
        info, n_dropped = self._labels(r)
        if getattr(self.cfg, "hand_force_cap", None):  # hand actuator torque / real limit (the cap bounds it)
            info |= self._hand_torque()
        if self.latent:
            info |= self.latent.metrics()
        if self.task:  # collect: any object, no target; every episode end is bootstrapped (see collect.py)
            reward, done, extra = self.task(r, info, action, self.prev_action)
            info |= extra | {"trunc": done & ~extra["terminal"]}  # wrong_pick: only with the target gate
        else:
            w = self.cfg.reward
            tz = self.sim.xpos[torch.arange(self.n, device=self.device), self.obj_body[self.active_target()], 2]
            reward = (w.success * info["success"] + w.wrong_pick * info["wrong_pick"] + w.dropped * n_dropped
                      + w.touch_target * info["touch_target"] + w.lift * (tz - self.target_z) + w.time
                      + w.action_rate * (action - self.prev_action).square().mean(1))
            self.target_z = tz
            done = info["success"] | info["wrong_pick"] | info["target_dropped"] | info["timeout"]
            info["trunc"] = info["timeout"] & ~info["success"] & ~info["wrong_pick"]
        # a world whose physics broke (non-finite state, or a buffer overflow that dropped contacts / constraints)
        # restarts, and its step is marked so the learner drops it: one bad world never poisons a worker
        bad = ~torch.isfinite(self.sim.qpos).all(1) | ~torch.isfinite(self.sim.qvel).all(1) | ~torch.isfinite(
            reward) | ~torch.isfinite(info["priv"]).all(1) | ~torch.isfinite(r["wrench_base"]).flatten(1).all(1) | (
            (self.sim.overflow_flags() & BAD_OVERFLOW) != 0)
        info["priv"] = torch.nan_to_num(info["priv"])  # the critic's input of a bad step must not be NaN either
        reward, done = torch.where(bad, 0.0, reward), done | bad
        info |= {"bad": bad, "trunc": info["trunc"] & ~bad}
        self.prev_action = action
        ok, search = info["success"] & ~bad, self.from_search
        count = lambda kind, on: {f"c/ep_{kind}": (done & on).float(),  # noqa: E731
                                  f"c/succ_{kind}": (ok & on).float()}
        if self.pregrasp is not None or self.beside:  # success of the episodes by their start (logger: success_*)
            info |= count("search", search)
        if self.pregrasp is not None:
            info |= count("pregrasp", self.from_pregrasp) | {"m/p_pregrasp": torch.full_like(reward, self.pregrasp.p)}
            if self.pregrasp.loose:
                info |= count("loose", self.from_loose)
        if self.beside:
            info |= count("beside", self.from_beside) | {"m/p_beside": torch.full_like(reward, self.beside.p)}
        if self.tables:
            info |= self.tables.counts(done & search, ok & search)
            if self.real:
                info |= self.real.counts(done & search, ok & search)
        if self.pressure:
            info |= self.pressure.counts(done & search, ok & search)
        self._reset(done)  # masked: no host sync; the extra forward also refreshes the reset worlds' readings
        fresh = self.tactile.read(self.sim, self.obj_slot, self.k, self.randomizer.threshold, self._noise(), self.gen)
        # finished worlds take the new episode's reading; the others keep the one their labels came from
        self.reading = r = {k: torch.where(done.view(-1, *[1] * (v.dim() - 1)), fresh[k], v) for k, v in r.items()}
        self.last = {**info, "reward": reward, "done": done}
        obs = self._obs(r, first=done)
        for k in ("o", "pts", "priv_actor", "mem", "grid", "jinv"):  # never pass a NaN on
            if k in obs:
                obs[k] = torch.nan_to_num(obs[k])
        return obs, reward.float(), done, info

    def _split_action(self, given: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Code mode: an action (N, 28) or (N, act_dim), and the overrides, as

        Returns:
            action (N, act_dim) in [-1, 1], hand part 0 where joint increments drive the hand; joints (N, 28) the joint
            increments (hand part meaningful only there); by_joints (N,) bool.
        """
        wide = torch.nn.functional.pad(given, (0, self.spec.act_dim - given.shape[1]))
        by_joints = torch.full_like(self.override_mask, given.shape[1] == self.n_arm + self.n_hand)
        by_joints = torch.where(self.override_mask, self.override_joints, by_joints)
        wide = torch.where(self.override_mask[:, None], self.override_action, wide).clamp(-1, 1)
        arm, hand = wide[:, :self.n_arm], wide[:, self.n_arm:]
        return torch.cat([arm, hand * ~by_joints[:, None]], 1), wide[:, :self.n_arm + self.n_hand], by_joints

    def _hand_torque(self) -> dict:
        """Hand actuator torque relative to the real limit, per step (logged as rollout/hand_torque_*): the largest of
        all worlds ("peak"), the 99th percentile over worlds of each world's largest ("p99"), the share of actuators
        within 1 % of the cap ("capped"). Each (N,), the value repeated."""
        ratio = self.sim.actuator_force[:, self.n_arm:].abs() / self.hand_limit  # (N, n_hand)
        top = ratio.amax(1)
        full = lambda v: v.expand(self.n)  # noqa: E731
        return {"m/hand_torque_peak": full(top.max()), "m/hand_torque_p99": full(torch.quantile(top, 0.99)),
                "m/hand_torque_capped": (ratio >= 0.99 * self.cfg.hand_force_cap).float().mean(1)}

    def hand_contact_force(self) -> torch.Tensor:
        """(N, 3) net external contact force on the hand from objects and the table, base frame, N. A grasp's
        squeezing forces cancel; what remains is what the hand pushes against (or carries)."""
        c = self.sim.contacts()
        g = c["geom"]
        hand0, hand1 = self.hand_geom[g[:, 0]], self.hand_geom[g[:, 1]]
        sel = c["valid"] & (hand0 ^ hand1) & (self.env_geom[g[:, 0]] | self.env_geom[g[:, 1]])
        sign = torch.where(hand0, -1.0, 1.0) * sel  # contact force acts from geom0 on geom1
        f = sign[:, None] * torch.einsum("cji,cj->ci", c["frame"], c["force"])
        return torch.zeros(self.n, 3, device=self.device).index_add_(0, c["world"], f)

    def flange_force(self) -> torch.Tensor:
        """(N, 3) contact force on the hand at the flange F/T sensor, flange frame, N (hand weight compensated)."""
        mg = self.hand_mass * self.gravity
        rot = self.sim.site_xmat[:, self.flange_site]  # (N, 3, 3)
        return self.sim.sensordata[:, self.sens_force:self.sens_force + 3] + mg @ rot

    def tcp_wrench(self) -> torch.Tensor:
        """(N, 6) force, N, and torque, N m, at the flange sensor, hand weight compensated as on the UR controller."""
        sim, mg = self.sim, self.hand_mass * self.gravity
        rot = sim.site_xmat[:, self.flange_site]  # (N, 3, 3)
        arm = sim.subtree_com[:, self.hand_root] - sim.site_xpos[:, self.flange_site]
        torque = sim.sensordata[:, self.sens_torque:self.sens_torque + 3] + torch.einsum(
            "nji,nj->ni", rot, torch.cross(arm, mg.expand_as(arm), dim=1))
        return torch.cat([self.flange_force(), torque], 1)

    def follow(self, qpos: torch.Tensor) -> None:
        """Set the joints that follow a motor to that motor's angle x their ratio, in place. qpos: (..., nq), rad."""
        qpos[..., self.follow_qadr] = self.follow_ratio * qpos[..., self.follow_motor]

    def follow_np(self, qpos: np.ndarray) -> None:
        """`follow` for the (nq,) positions of a CPU `MjData`."""
        follower, motor, ratio = (x.cpu().numpy() for x in (self.follow_qadr, self.follow_motor, self.follow_ratio))
        qpos[follower] = ratio * qpos[motor]

    @property
    def height(self) -> torch.Tensor:
        """(N,) table height of this episode above the nominal one, m (`randomize.table_height`; 0 when off)."""
        return self.tables.value if self.tables else torch.zeros(self.n, device=self.device)

    @property
    def robot_state(self) -> torch.Tensor:
        """What `place_robot` needs to draw the robots later: (N,) heights as above, or (N, 6) with their lean."""
        return self.tables.state if self.tables else self.height

    def to_base(self, p: torch.Tensor) -> torch.Tensor:
        """Points (N, ..., 3) from the world (= table) frame to the robot base frame, m (the same without heights)."""
        return self.tables.to_base(p) if self.tables else p

    def turn_to_base(self, v: torch.Tensor) -> torch.Tensor:
        """Directions (N, ..., 3) from the world to the robot base frame (the same unless the robot leans)."""
        return self.tables.turn(v) if self.tables else v

    def active_target(self) -> torch.Tensor:
        """(N,) long object body index j of each world's target."""
        return self.active.gather(1, self.target[:, None])[:, 0]

    @property
    def from_search(self) -> torch.Tensor:
        """(N,) bool: this episode began with the usual search start, not around (pregrasp) or beside an object."""
        return ~self.from_pregrasp & ~self.from_beside

    @property
    def target_present(self) -> torch.Tensor:
        """(N,) bool: the target is one of the scene's objects (False in `target_absent` episodes)."""
        return self.absent < 0

    def target_lib(self) -> torch.Tensor:
        """(N,) long library index of the target the networks are given (on the table or not)."""
        return torch.where(self.target_present, self.lib_of(self.active_target()), self.absent)

    def lib_of(self, bodies: torch.Tensor) -> torch.Tensor:
        """Library index of the object each world holds in slot bodies `bodies` (N,) or (N, m)."""
        flat = bodies.reshape(self.n, -1)
        return self.lib_ids[self.world_objs.gather(1, flat)].reshape(bodies.shape)

    def world_state(self, i: int) -> dict:
        """One world's state for display, as CPU numpy: qpos, qvel, q_target, tcp position, contact points, labels,
        objects ("active_*" over the K slots, "active_valid" marks the filled ones)."""
        r = self.reading
        out = {"qpos": self.sim.qpos[i], "qvel": self.sim.qvel[i], "q_target": self.q_target[i],
               "tcp": self.sim.site_xpos[i, self.tcp_site], "pts": r["point_base"][i],
               "normals": r["normal_base"][i], "force": r["force"][i], "pts_valid": r["valid"][i],
               "active_lib": self.lib_of(self.active)[i], "active_body": self.obj_body[self.active[i]],
               "active_valid": self.slot_valid[i], "target_slot": self.target[i],
               "target_lib": self.target_lib()[i], "target_present": self.target_present[i], "t": self.t[i],
               "table_dz": self.robot_state[i]}
        if self.pressure:
            out["taxels"] = self.pressure.p[i]
        out |= {k: v[i] for k, v in self.last.items()}
        return {k: v.detach().cpu().numpy() for k, v in out.items()}

    def override(self, i: int, action: torch.Tensor | None) -> None:
        """Drive world i with `action` (28,) or (act_dim,) from outside (e.g. a browser viewer); None hands it back to
        the caller."""
        self.override_mask[i] = action is not None
        if action is not None:
            action = torch.as_tensor(action, dtype=torch.float32, device=self.device)
            self.override_action[i] = torch.nn.functional.pad(action, (0, self.spec.act_dim - len(action)))
            self.override_joints[i] = len(action) == self.n_arm + self.n_hand

    def reset_worlds(self, mask: torch.Tensor) -> dict:
        """Start a new episode in the worlds where `mask` (N,) is set and refresh the readings (`world_state`).
        Returns the observation of all worlds, "first" set for the masked ones: it replaces the caller's last obs."""
        self._reset(mask.to(self.device))
        return self._obs(self._read(), first=mask.to(self.device))

    def perturb(self, i: int, wrench: torch.Tensor | None) -> None:
        """Add an external wrench (nbody, 6) [force N, torque N m; base frame, applied at each body's centre of mass
        as `mjData.xfrc_applied`] to world i on top of the parking wrench, from the next step until cleared with None
        (e.g. pushes from a browser viewer)."""
        self.xfrc_extra[i] = 0.0 if wrench is None else torch.as_tensor(wrench, dtype=torch.float32, device=self.device)

    def textured_model(self) -> mujoco.MjModel:
        """Render-only copy of the model with the YCB textures (same bodies and joints: a physics qpos fits it); show a
        world's own objects in it with `paint`."""
        if self._mjm_textured is None:
            self._mjm_textured = build_scene(self.cfg, self.root, self.split_objects, textured=True, slots=self.k)
        return self._mjm_textured

    def paint(self, model: mujoco.MjModel, i: int, height=None) -> None:
        """Put world i's objects (meshes, materials, geom frames) into a CPU model of the slot layout (rendering), and
        the robot at its table height and lean (or at `height`: the "table_dz" of a stored state)."""
        paint(model, self.fields, i)
        self.place_robot(model, i, height)

    def place_robot(self, model: mujoco.MjModel, i: int, height=None) -> None:
        """The robot base of a CPU model at world i's table height and lean (or at `height`, from `robot_state`), and the
        floor under a robot that stands on it (`table.height`; the physics keeps one floor below the lowest case)."""
        state = self.robot_state[i] if height is None else height
        if self.tables:
            self.tables.place(model, state)
        if getattr(self.cfg.table, "height", None):
            above = float(torch.as_tensor(state).reshape(-1)[0]) if self.tables else 0.0
            model.geom("floor").pos[2] = self.table_z - self.cfg.table.height - above

    # ---------------------------------------------------------------------------------------------- internals --
    def _drop(self, mask: torch.Tensor) -> None:
        """Masked worlds: draw n_active distinct objects and place them just above the table. `objects.packing`:
        random (one per cell of a grid over the zone, cells shuffled, random 3-D orientation; an object whose bounding
        circle meets that of an earlier slot is left out, so a world with large objects holds fewer than n_active, at
        least one; `objects.inside_table` first moves each centre so that its bounding circle lies on the table top) |
        darts (`packing.throw`: random spots, footprints apart) |
        shelf (`packing.py`: resting faces, real footprints packed on shelves with a finger clearance)."""
        cfg, n, k, dev = self.cfg, self.n, self.k, self.device
        keys = torch.rand(n, k, generator=self.gen, device=dev)  # a random order of the world's slot bodies
        self.active = torch.where(mask[:, None], keys.argsort(1)[:, :k], self.active)
        n_act = self._n_objects()
        self.slot_valid = torch.where(mask[:, None], torch.arange(k, device=dev) < n_act[:, None], self.slot_valid)
        if self.packer is not None:
            xy, z, quat = self.packer.place(mask)
        elif cfg.objects.packing == "darts":
            xy, z, quat, valid = throw(self)
            self.slot_valid = torch.where(mask[:, None], valid, self.slot_valid)
        else:
            xy, radius = self._scatter(mask)
            z, quat = self.table_z + radius + 0.005, None
        order = (~self.slot_valid).float().argsort(dim=1, stable=True)  # filled slots first, as everything else expects
        self.slot_valid, self.active = self.slot_valid.gather(1, order), self.active.gather(1, order)
        xy, z = xy.gather(1, order[..., None].expand(-1, -1, 2)), z.gather(1, order)
        if quat is None:
            quat = torch.nn.functional.normalize(torch.randn(n, k, 4, generator=self.gen, device=dev), dim=-1)
        else:
            quat = quat.gather(1, order[..., None].expand(-1, -1, 4))
        self._set(mask, torch.cat([xy, z[..., None], quat], -1))

    def _n_objects(self) -> torch.Tensor:
        """(N,) number of objects to drop: uniform in `n_active`, in a share `objects.focus.few` in `few_n`."""
        draw = lambda lim: torch.randint(min(lim[0], self.k), min(lim[1], self.k) + 1, (self.n,),  # noqa: E731
                                         generator=self.gen, device=self.device)
        n_act = draw(self.cfg.n_active)
        if self.focus:
            fc = self.focus.cfg
            n_act = torch.where(torch.rand(self.n, generator=self.gen, device=self.device) < fc.few, draw(fc.few_n),
                                n_act)
        return n_act

    def _scatter(self, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """`packing: random`: centres xy (N, K, 2) on a shuffled grid over the zone and bounding radii (N, K), m; slots
        whose bounding circle meets an earlier one's become invalid."""
        cfg, n, k, dev = self.cfg, self.n, self.k, self.device
        size, ncell = torch.tensor(cfg.zone.size, device=dev), torch.tensor(GRID, device=dev)
        cell = torch.rand(n, int(ncell.prod()), generator=self.gen, device=dev).argsort(1)[:, :k]  # (N, K)
        cxy = torch.stack([cell % ncell[0], cell // ncell[0]], -1) + 0.5  # cell centres in cell units
        radius = self.clouds[self.lib_of(self.active), :, :3].norm(dim=-1).amax(-1)  # (N, K)
        room = (size / ncell / 2 - radius[..., None]).clamp(min=0)
        xy = (torch.tensor(cfg.zone.center, device=dev) - size / 2 + cxy * size / ncell
              + (torch.rand(n, k, 2, generator=self.gen, device=dev) * 2 - 1) * room)
        if getattr(cfg.objects, "inside_table", False):
            t = cfg.table
            lo = torch.tensor([t.edge_x - t.size[0], -t.size[1] / 2], device=dev) + radius[..., None]
            xy = torch.maximum(torch.minimum(xy, torch.tensor([t.edge_x, t.size[1] / 2], device=dev)
                                             - radius[..., None]), lo)
        both = self.slot_valid[:, :, None] & self.slot_valid[:, None, :] & mask[:, None, None]
        meet = (torch.cdist(xy, xy) < radius[:, :, None] + radius[:, None, :]) & both  # (N, K, K)
        self.slot_valid &= ~(meet & torch.ones(k, k, dtype=torch.bool, device=dev).tril(-1)).any(2)
        return xy, radius

    def _set(self, mask: torch.Tensor, obj_pose: torch.Tensor, arm_q: torch.Tensor | None = None,
             hand_q: torch.Tensor | None = None, hand_lead: torch.Tensor | None = None) -> None:
        """Masked worlds: robot at home (arm at `arm_q` (N, n_arm) when given; hand at `hand_q` (N, n_hand) when given, else
        open; its targets ahead of the joints by `hand_lead` (N, n_hand), rad: a squeeze), valid slots' objects at
        `obj_pose` (N, K, 7), all others parked."""
        park = self.qpos0[self.obj_qadr[self.active][..., None] + torch.arange(7, device=self.device)]
        obj_pose = torch.where(self.slot_valid[..., None], obj_pose, park)
        qpos = self.qpos0.expand(self.n, -1).clone()
        idx = self.obj_qadr[self.active][..., None] + torch.arange(7, device=self.device)  # (N, K, 7)
        qpos.scatter_(1, idx.flatten(1), obj_pose.flatten(1))
        start = self.q_home.expand(self.n, -1).clone()
        if arm_q is not None:
            start[:, :self.n_arm] = arm_q
            qpos[:, self.qadr[:self.n_arm]] = arm_q
        if hand_q is not None:
            start[:, self.n_arm:] = hand_q
            qpos[:, self.qadr[self.n_arm:]] = hand_q  # the joints as given (a pregrasp's fingers may rest unequally on
        self.follow(qpos)
        if hand_lead is not None:               # an object); only the targets are coupled
            start[:, self.n_arm:] += hand_lead
        if self._coupled():
            start = couple(start, self._pinned())
        elif self.soft_hand:
            self.free_floor = tuple(torch.where(mask.view(-1, *[1] * (old.dim() - 1)), new, old) for new, old in zip(
                deviation(start, self._pinned()), self.free_floor))
        self.sim.set_state(mask, qpos, torch.zeros(self.n, self.mjm.nv, device=self.device))
        if self.real:  # targets are in the joint encoders' coordinates
            start = start + self.real.offset
        self.q_target = torch.where(mask[:, None], start, self.q_target)
        if self.latent:
            self.latent.sync(mask, self.q_target[:, self.n_arm:])
        self.sim.set_ctrl(self.real.start(mask, self.q_target) if self.real else self.q_target)
        self.randomizer.apply(mask)
        # parked objects float: an applied force cancels their (randomised) weight; objects on the table get none
        on_table = torch.zeros(self.n, self.k, dtype=torch.bool, device=self.device)
        on_table.scatter_(1, self.active, self.slot_valid)
        weight = -self.randomizer.mass[:, self.obj_body] * self.gravity[2]
        self.xfrc_park = torch.zeros(self.n, self.mjm.nbody, 6, device=self.device)
        self.xfrc_park[:, self.obj_body, 2] = ~on_table * weight
        self.sim.set_xfrc(self.xfrc_park + self.xfrc_extra)
        slot = torch.where(self.slot_valid, torch.arange(self.k, device=self.device), -1)
        self.obj_slot = torch.full((self.n, self.k), -1, dtype=torch.long, device=self.device)
        self.obj_slot.scatter_(1, self.active, slot)

    def _start_q(self, pick: torch.Tensor) -> torch.Tensor | None:
        """Random start arm angles (N, n_arm) for bank states `pick` (N,), or None (`start.random` off: home). The tcp
        is drawn uniformly over the zone, its height uniformly between home and `start.clearance` above the tallest
        object of the state (the hand's lowest point clears it), with the home orientation. A scene whose tallest
        object reaches above that bound at home (a standing bottle) starts at the clearance height instead, at most
        the lattice top."""
        if not self.cfg.start.random:
            return None
        if self.arm_starts:
            top = self.tables.table_top() - self.table_z if self.tables else self.height
            q = self.arm_starts.draw(self.bank_top[pick], top, self.gen)
            return self.beside.arm(pick, q) if self.beside else q
        if self.tables:
            return self.tables.start_q(pick)
        u = torch.rand(self.n, 3, generator=self.gen, device=self.device)
        size, center = torch.tensor(self.cfg.zone.size, device=self.device), torch.tensor(self.cfg.zone.center,
                                                                                          device=self.device)
        tilted = torch.rand(self.n, generator=self.gen, device=self.device) < self.tilt_prob if self.tilt_prob \
            else None
        below = self.hand_below_tcp if tilted is None else torch.where(tilted, max(self.below_tilt,
                                                                                  self.hand_below_tcp),
                                                                       self.hand_below_tcp)
        low = (self.table_z + self.bank_top[pick] + self.cfg.start.clearance + below)
        low = low.clamp(max=float(self.start_axes[2][-1]))
        high = torch.maximum(low, self.tcp_home[2])
        p = torch.cat([center + (u[:, :2] - 0.5) * size, (low + u[:, 2] * (high - low))[:, None]], 1)
        return lattice_q(self.start_axes, self.start_q, p, None if tilted is None else tilted.long())

    def _start_room(self) -> float:
        """Height a random start needs between the tallest object's top and the tcp: `start.clearance` plus the tcp's
        height above the hand's lowest point (the larger of the straight and the tilted wrist), m."""
        return self.cfg.start.clearance + max(self.hand_below_tcp, getattr(self, "below_tilt", 0.0))

    def _below_tcp(self, arm_q, hand_q) -> float:
        """Height of the tcp above the hand's lowest point (collision bounding spheres) at these joints, m."""
        m, d = self.mjm, mujoco.MjData(self.mjm)
        d.qpos[:] = self.qpos0.cpu().numpy()
        d.qpos[self.qadr[:self.n_arm].cpu().numpy()] = arm_q
        if hand_q is not None:
            d.qpos[self.qadr[self.n_arm:].cpu().numpy()] = hand_q
            self.follow_np(d.qpos)
        mujoco.mj_kinematics(m, d)
        hand = [g for g in range(m.ngeom) if m.geom_contype[g] and m.body(m.geom_bodyid[g]).name.startswith(HAND)]
        return float(d.site_xpos[self.tcp_site, 2] - min(d.geom_xpos[g, 2] - m.geom_rbound[g] for g in hand))

    def _start_hand_one(self):
        """The start hand posture (n_hand,) numpy when it is fixed (pinch), else None (open / claw: the open hand bounds
        the start height)."""
        if getattr(self.cfg.start, "hand_posture", "open") != "pinch":
            return None
        ex = self.cfg.explorer
        return ex.grasp_pre * np.asarray(ex.close)

    def _coupled(self) -> bool:
        """The four fingers move as one claw jaw (`hand.coupling: claw`)."""
        hand = getattr(self.cfg, "hand", None)
        return hand is not None and hand.coupling == "claw"

    def _free_range(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Soft coupling: this step's ranges (N, 3, 1) flexion and (N, 5) spread, rad: the open share of `hand.free`,
        at least the deviations of the episode's start pose."""
        free, (flex, spread) = self.cfg.hand.free, self.free_floor
        return flex.clamp(min=free.flex * self.free_share), spread.clamp(min=free.spread * self.free_share)

    def _pinned(self) -> torch.Tensor:
        """(5,) fixed targets of the coupling's pinned joints: finger abduction 0, pinky CMC `hand.pinky_cmc`."""
        return torch.tensor([0.0, 0.0, 0.0, getattr(self.cfg.hand, "pinky_cmc", 0.0), 0.0], device=self.device)

    def _start_hand(self) -> torch.Tensor | None:
        if getattr(self, "grab", None) is not None:  # grab primitive: every episode starts with the hand open
            return self.grab.open.expand(self.n, -1).clone()
        return self._start_hand_posture()

    def _start_hand_posture(self) -> torch.Tensor | None:
        """Hand joint angles (N, n_hand) at reset (`start.hand_posture`): the claw with a random aperture per world, the
        explorer's pre-pinch, or None (open hand)."""
        start, posture = self.cfg.start, getattr(self.cfg.start, "hand_posture", "open")
        if posture == "pinch":  # the explorer's pre-pinch (grasp_pre x close): the posture of its tilted pinch
            ex = self.cfg.explorer
            return (ex.grasp_pre * torch.tensor(ex.close, device=self.device)).expand(self.n, -1).clone()
        if posture != "claw":
            return None
        wide, narrow = (torch.tensor(q, device=self.device) for q in (start.claw.wide, start.claw.narrow))
        lo, hi = start.claw.aperture
        a = lo + (hi - lo) * torch.rand(self.n, 1, generator=self.gen, device=self.device)
        return torch.clamp(wide + a * (narrow - wide), self.q_lo[self.n_arm:], self.q_hi[self.n_arm:])

    def _extent_z(self, largest: bool = False) -> torch.Tensor:
        """(N, K) lowest (or highest) surface point of each slot object above the table, from the current poses, m."""
        rows, body = torch.arange(self.n, device=self.device)[:, None], self.obj_body[self.active]
        pos, mat = self.sim.xpos[rows, body], self.sim.xmat[rows, body]
        z = torch.einsum("nkj,nkpj->nkp", mat[..., 2, :], self.clouds[self.lib_of(self.active), :, :3])
        return (z.amax(-1) if largest else z.amin(-1)) + pos[..., 2] - self.table_z

    def _obj_rows(self, field: torch.Tensor, adr: torch.Tensor, width: int) -> torch.Tensor:
        """Free-joint entries (N, K, width) of each world's slot objects from qpos (width 7) or qvel (width 6)."""
        rows = torch.arange(self.n, device=self.device)[:, None, None]
        return field[rows, adr[self.active][..., None] + torch.arange(width, device=self.device)]

    def _build_bank(self, size: int) -> None:
        """Drop and settle all worlds at once, repeatedly, keeping states whose objects all rest on the table. A state
        belongs to its world's object set; the bank is sorted by set, `bank_start` / `bank_count` index it."""
        cfg, all_ = self.cfg, torch.ones(self.n, dtype=torch.bool, device=self.device)
        poses, actives, valids, tops, sets = [], [], [], [], []
        n_sets = len(self.object_sets)
        for _ in range(4 * -(-size // self.n) + 16):  # 4x the rounds needed if every state were kept, + rare sets
            self._drop(all_)
            self.sim.step(round(cfg.settle_time / cfg.timestep))
            pose, vel = self._obj_rows(self.sim.qpos, self.obj_qadr, 7), self._obj_rows(self.sim.qvel, self.obj_vadr, 6)
            rest = (pose[..., 2] > self.table_z) & (vel.abs().amax(-1) < 0.2)
            # a settle that overflowed a buffer dropped contacts / constraint rows: objects may sink, so it is not kept
            ok = (rest | ~self.slot_valid).all(1) & ((self.sim.overflow_flags().to(self.device) & BAD_OVERFLOW) == 0)
            ok &= self.slot_valid.sum(1) >= getattr(cfg.objects, "min_objects", 1)  # e.g. 2: something to tell apart
            self.sim.forward()
            top = (self._extent_z(largest=True) * self.slot_valid).amax(1)  # tallest object top above the table
            if cfg.start.random and getattr(cfg.start, "skip_tall", False):  # a random start fits above every object
                ok &= top + self._start_room() <= self.start_top
            poses.append(pose[ok]), actives.append(self.active[ok]), valids.append(self.slot_valid[ok])
            tops.append(top[ok]), sets.append(self.world_set[ok])
            if torch.bincount(torch.cat(sets), minlength=n_sets).min() * n_sets >= size:
                break
        order = torch.cat(sets).argsort(stable=True)
        self.bank_pose, self.bank_active = torch.cat(poses)[order], torch.cat(actives)[order]
        self.bank_valid, self.bank_top = torch.cat(valids)[order], torch.cat(tops)[order]
        self.bank_count = torch.bincount(torch.cat(sets), minlength=n_sets)
        self.bank_start = self.bank_count.cumsum(0) - self.bank_count
        assert bool((self.bank_count > 0).all()), f"an object set has no settled state: {self.bank_count.tolist()}"

    def _reset(self, mask: torch.Tensor) -> None:
        """Masked worlds start a new episode from a random bank state, with a random target among the filled slots,
        and new randomised parameters (no host sync)."""
        u = torch.rand(self.n, generator=self.gen, device=self.device)  # a state of the world's own object set
        start, count = self.bank_start[self.world_set], self.bank_count[self.world_set]
        if self.focus:  # hard objects more often
            pick = weighted_pick(u, self.focus.scene_cum, start, count)
        else:
            pick = start + (u * count).long().clamp(max=count - 1)
        current = self._obj_rows(self.sim.qpos, self.obj_qadr, 7)
        self.active = torch.where(mask[:, None], self.bank_active[pick], self.active)
        self.slot_valid = torch.where(mask[:, None], self.bank_valid[pick], self.slot_valid)
        if self.tables:
            self.tables.draw(mask)
        pose, arm, hand = torch.where(mask[:, None, None], self.bank_pose[pick], current), self._start_q(pick), \
            self._start_hand()
        if self.beside and self.arm_starts:  # its outline is that of its own aperture
            hand = self.beside.hand(hand)
        lead = None
        if self.pregrasp is not None:  # reverse curriculum: some episodes start around an object (pregrasp.py)
            use, st = self.pregrasp.pick(mask)
            if st:
                u3 = use[:, None]
                if self.tables:
                    self.tables.set(use, st["table"], st.get("lean"))
                self.active = torch.where(u3, st["active"], self.active)
                self.slot_valid = torch.where(u3, st["valid"], self.slot_valid)
                pose = torch.where(u3[..., None], st["pose"], pose)
                arm = torch.where(u3, st["arm"], self.q_home[:self.n_arm] if arm is None else arm)
                if self.grab is None:  # the grab primitive starts open, from a pregrasp too
                    hand = torch.where(u3, st["hand"], self.q_home[self.n_arm:] if hand is None else hand)
            self.from_pregrasp = torch.where(mask, use, self.from_pregrasp)
            if "lead" in st:  # a loose grasp keeps part of its squeeze
                lead = st["lead"] * use[:, None]
                self.from_loose = torch.where(mask, use & (st["loose"] > 0), self.from_loose)
        if self.beside:
            self.from_beside = torch.where(mask, self.beside.use & ~self.from_pregrasp, self.from_beside)
        if self.tables:
            self.tables.apply(mask)
        if self.real:
            self.real.draw(mask)
        if self.pressure:
            self.pressure.taxels.reset(mask)
        self._set(mask, pose, arm, hand, lead)
        n_act = self.slot_valid.sum(1)
        tgt = (torch.rand(self.n, generator=self.gen, device=self.device) * n_act).long().clamp(max=self.k - 1)
        self.target = torch.where(mask, tgt, self.target)
        if self.softness:  # per-part contact stiffness of this episode (twin mode: the target is body 0 or 1)
            self.softness.reset(mask)
        if self.target_absent:  # the target encoder gets a split object that is none of the scene's objects
            on = (self.lib_of(self.active)[..., None] == self.lib_ids) & self.slot_valid[..., None]  # (N, K, L)
            u = torch.rand(self.n, len(self.lib_ids), generator=self.gen, device=self.device)
            self.absent = torch.where(mask, self.lib_ids[u.masked_fill(on.any(1), -1.0).argmax(1)], self.absent)
        else:
            self.absent = torch.where(mask, -1, self.absent)
        self.t = torch.where(mask, 0, self.t)
        pg_steps = round(getattr(self.cfg.start, "pregrasp_timeout", self.cfg.timeout) / (self.cfg.timestep *
                                                                                         self.cfg.substeps))
        self.ep_limit = torch.where(mask, torch.where(self.from_pregrasp, min(pg_steps, self.max_steps),
                                                      self.max_steps), self.ep_limit)
        if self.grab is not None:
            self.grab.reset(mask)
        self.held = torch.where(mask[:, None], 0, self.held)
        if self.task:
            self.task.reset(mask)
        if self.memory:
            self.memory.reset(mask)
        self.off_table = torch.where(mask[:, None], False, self.off_table)
        self.prev_action = torch.where(mask[:, None], 0.0, self.prev_action)
        self.last_touch = torch.where(mask[:, None], -(10**9), self.last_touch)
        self.sim.forward()
        tz = self.sim.xpos[torch.arange(self.n, device=self.device), self.obj_body[self.active_target()], 2]
        self.target_z = torch.where(mask, tz, self.target_z)

    def _read(self) -> dict:
        """Tactile readings of all worlds (kept for `world_state`), with the randomised threshold and noise."""
        self.reading = self.tactile.read(self.sim, self.obj_slot, self.k, self.randomizer.threshold, self._noise(),
                                         self.gen)
        return self.reading

    def _noise(self) -> float:
        """Std of the tactile force noise, N (0 without domain randomisation)."""
        return self.cfg.randomize.force_noise if self.cfg.randomize.enabled else 0.0

    def _labels(self, r: dict) -> tuple[dict, torch.Tensor]:
        """Privileged simulator truth after a step (updates the coverage, hold and off-table memories).

        Returns:
            info dict (see `step`) and the number of objects that left the table this step (N,).
        """
        cfg, sim, n, dev = self.cfg, self.sim, self.n, self.device
        rows, valid, tgt, present = torch.arange(n, device=dev), self.slot_valid, self.target, self.target_present
        body = self.obj_body[self.active]  # (N, K)
        pos, mat = sim.xpos[rows[:, None], body], sim.xmat[rows[:, None], body]  # object frames = cloud frames
        # coverage memory: target surface points near a pad's contact point on the target, in the object frame
        on_tgt = r["valid"] & (r["slot_force"][rows, :, tgt] >= self.randomizer.threshold[:, None])  # (N, 5)
        on_tgt &= present[:, None]  # target absent: nothing on the table is the target
        p_obj = torch.einsum("nij,nki->nkj", mat[rows, tgt], r["slot_point"][rows, :, tgt] - pos[rows, tgt, None])
        cloud = self.clouds[self.lib_of(self.active_target()), :, :3]  # (N, P, 3)
        near = ((torch.cdist(p_obj, cloud) < cfg.coverage.radius) & on_tgt[..., None]).any(1)  # (N, P)
        self.last_touch = torch.where(near, self.t[:, None], self.last_touch)
        coverage = ((self.t[:, None] - self.last_touch) < self.history).float().mean(1) / cfg.coverage.full_at
        touch_now = on_tgt.any(1)
        per_slot = r["slot_force"].sum(1)  # (N, K)
        lib_active = self.lib_of(self.active)
        height = self._extent_z()  # (N, K) lowest point above the table, m
        lifted = valid & (height > cfg.lift_height)
        self.held = torch.where(lifted, self.held + 1, 0)
        held = self.held >= self.hold_steps
        off = valid & (pos[..., 2] < self.table_z - cfg.drop_margin)
        new_off = off & ~self.off_table
        self.off_table |= off
        is_tgt = torch.nn.functional.one_hot(tgt, self.k).bool() & present[:, None]  # target absent: no slot
        tcp = sim.site_xpos[:, self.tcp_site]
        # an object flung away can be far outside the scene: unbounded, it gives the critic an absurd value, and that one
        # sample's error dominates the whole update (v37 at 425 M steps)
        rel = ((pos - tcp[:, None]) / 0.25).clamp(-PRIV_MAX, PRIV_MAX)
        priv = torch.cat([rel, rot6d(mat), is_tgt[..., None].float()], -1) * valid[..., None]
        priv = torch.nn.functional.pad(priv, (0, 0, 0, cfg.n_slots - self.k))  # (N, n_slots, 10)
        info = {
            "touched": torch.where(per_slot.amax(1) > 0, lib_active.gather(1, per_slot.argmax(1, True))[:, 0], -1),
            "tip_obj": torch.where(r["slot"] >= 0, lib_active.gather(1, r["slot"].clamp(min=0)), -1),
            "touch_target": touch_now,
            "conf_gt": coverage.clamp(max=1.0) if cfg.label == "coverage" else touch_now.float(),
            "success": held[rows, tgt] & present,
            "wrong_pick": (held & ~is_tgt).any(1),
            "dropped": new_off.any(1),
            "target_dropped": off[rows, tgt] & present,
            "timeout": self.t >= self.ep_limit,
            "n_objects": valid.sum(1),
            "height": height * valid,  # (N, K) lowest point of each object above the table, m
            "priv": priv.flatten(1),
        }
        if self.softness:
            info["tip_rig"] = self.softness.tip_rig(r)  # (N, 5) rigidity of the part under each pad, -1 none
        return info, new_off.sum(1).float()

    def _proprio(self, first: torch.Tensor) -> dict:
        """What the robot's joint sensors tell, with their errors and delay if `randomize.real` is on: "q" rad, "qd"
        rad/s, "tau" motor torque N m, (N, nu) each; "tcp" (N, 3) m, "rot" (N, 3, 3) and pad centres "pads" (N, 5, 3) m
        with the rotations of their links "pad_rot" (N, 5, 3, 3) by forward kinematics, world frame."""
        sim = self.sim
        out = {"q": sim.qpos[:, self.qadr], "qd": sim.qvel[:, self.vadr], "tau": sim.actuator_force,
               "tcp": sim.site_xpos[:, self.tcp_site], "rot": sim.site_xmat[:, self.tcp_site],
               "pads": sim.geom_xpos[:, self.tactile.pad_geom], "pad_rot": sim.xmat[:, self.pad_body]}
        return self.real.measure(out, first) if self.real else out

    def _feel(self, groups: dict, points: torch.Tensor, on: torch.Tensor, first: torch.Tensor) -> None:
        """Give `felt` this step's contacts: points (N, 5, 3), base frame, m, of the pads `on` (N, 5) bool, without
        those that are probably the table. The marks are made once per step (they keep the lowest height), so `groups`
        gets them too."""
        if self.tactile.table >= 0:  # pads that cannot feel the table need no marks
            marks = groups["tip_table"]()
            groups["tip_table"], on = lambda: marks, on & (marks[:, :N_TIPS] == 0)
        self.felt.update(points, on, first)

    def _obs(self, r: dict, first: torch.Tensor) -> dict:
        """Observation: the configured groups of o_t plus the contact points (and, with `actor_priv`, the teacher's
        privileged object input "priv_actor" (N, actor_priv_dim), `privileged.py`)."""
        sim, own, n_a = self.sim, self._proprio(first), self.n_arm
        q, qd = own["q"], own["qd"]
        tcp_rot = self.turn_to_base(own["rot"].mT).mT  # its columns are directions
        groups = {
            "arm_q": lambda: (q[:, :n_a] - self.q_mid[:n_a]) / self.q_scale[:n_a],
            "arm_qd": lambda: qd[:, :n_a] / 1.0,
            "hand_q": lambda: (q[:, n_a:] - self.q_mid[n_a:]) / self.q_scale[n_a:],
            "hand_qd": lambda: qd[:, n_a:] / 5.0,
            "q_target": lambda: (self.q_target - self.q_mid) / self.q_scale,
            "tcp_pose": lambda: torch.cat([(self.to_base(own["tcp"]) - self.tcp_home) / 0.25,
                                           rot6d(tcp_rot)], 1),
            "tcp_wrench": lambda: self.tcp_wrench() / torch.tensor([20.0] * 3 + [2.0] * 3, device=q.device),
            "tip_wrench": lambda: (r["wrench_tip"] / torch.tensor([5.0] * 3 + [0.05] * 3, device=q.device)).flatten(1),
            "tip_force": lambda: r["force"] / 5.0,
            "tip_contact": lambda: r["valid"].float(),
            "tip_point": lambda: r["point_tip"].flatten(1) / 0.02,
            "tip_normal": lambda: r["normal_tip"].flatten(1),
            "prev_action": lambda: self.prev_action,
            "hand_code": lambda: self.latent.obs(),
            "hand_tau": lambda: (self.hand_tau.read(own["tau"][:, n_a:], self.gen) if self.real else self.hand_tau(
                self.q_target[:, n_a:], q[:, n_a:], qd[:, n_a:], self.gen)) / self.hand_tau.scale,
            "hand_err": lambda: (self.q_target[:, n_a:] - q[:, n_a:]) / self.q_scale[n_a:],
            "low_point": lambda: self.low_point(first, own["pads"]),
            "arm_tau": lambda: own["tau"][:, :n_a] / self.arm_limit,
            "tip_table": lambda: self.table_touch(r, first),
            "last_touch": lambda: self.felt.obs(self.to_base(own["tcp"]), tcp_rot),
        }
        if self.pressure:  # what a hand with pressure points reports replaces the true contacts
            groups |= self.pressure.read(own)
            groups["tip_table"] = lambda: self.table_touch.sensed(*self.pressure.points(), own["pads"], first)
        point = torch.where(r["valid"][..., None], self.to_base(r["point_base"]), 0.0) if self.tables else \
            r["point_base"]  # the reading is in the world frame; the policy sees the robot's base frame
        pts = torch.cat([point, self.turn_to_base(r["normal_base"]), (r["force"] * r["valid"])[..., None]], -1)
        felt = r["valid"]
        if self.pressure:
            pts, felt = self.pressure.points()
        if self.felt:  # pressure points: at least the usual contact force, or sensor noise would count as a touch
            on = felt & (pts[..., 6] >= self.cfg.force_threshold) if self.pressure else felt
            self._feel(groups, pts[..., :3], on, first)
        out = {"priv_actor": self.geometry.actor_obs(r, self.cfg.n_slots)} if self.spec.actor_priv_dim else {}
        if self.softness:
            out["target_rig"] = self.softness.target_rig()  # (N, P) rigidity of each target cloud point
        if self.memory:
            out["mem"], out["mem_valid"], out["grid"] = self.memory.view(self.t)
        if self.arm_jac:
            out["jinv"] = dls_inverse(self.arm_jac(sim), self.cfg.jacobian_damping)
        return out | {
            "o": torch.cat([groups[g]() for g in self.cfg.obs_groups], 1).float(),
            "pts": pts.float(),
            "pts_valid": felt.clone(),
            "first": first.clone(),
            "target": self.target_lib(),
        }
