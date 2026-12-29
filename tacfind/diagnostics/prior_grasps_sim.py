"""Grasp trials of check 4 (`prior_grasps.py`): the hand alone holds one object, CPU MuJoCo, contact settings of the
training config.

World frame: z up, origin at the object's body frame at the start. The palm never moves in this frame: lifting it by
a(t) is the same mechanics as adding -a(t) to gravity (a uniformly accelerated frame), and it avoids a moving mocap
palm, whose velocity MuJoCo's friction does not see. `lift_height` gives the real height for the film.
"""

import mujoco
import numpy as np

from tacfind.envs.bin_env import REPO
from tacfind.envs.objects import LibObject
from tacfind.envs.scene import (FINGERS, HAND, OBJECT, ROBOT, STATIC, add_finger_pairs, add_object, contact_preset,
                                hand_spec)

PALM = f"{HAND}right_hand_C_MC"
OPEN, T_CLOSE, T_WAIT, T_LIFT, T_HOLD = 0.35, 0.5, 0.3, 1.0, 1.0  # rad, s
LIFT, G = 0.2, 9.81  # m, m/s^2
MAX_DEPTH, MAX_BACK = 0.001, 0.02  # rigid links in the object at the start; how far the palm may back off, m
HAND_FRICTION = 0.8  # middle of the training's range 0.6-1.0 (hand geoms decide finger contacts, not the object's)
DURATION = T_CLOSE + T_WAIT + T_LIFT + T_HOLD


def lift_height(t: float) -> float:
    """Height of the palm above its start, m, t s after the release: a smooth (minimum-jerk) lift, then still."""
    u = np.clip(t / T_LIFT, 0, 1)
    return float(LIFT * (10 * u**3 - 15 * u**4 + 6 * u**5))


def lift_acceleration(t: float) -> float:
    """Second derivative of `lift_height`, m/s^2."""
    u = np.clip(t / T_LIFT, 0, 1)
    return float(LIFT / T_LIFT**2 * (60 * u - 180 * u**2 + 120 * u**3))


def upright(up: np.ndarray) -> np.ndarray:
    """Smallest rotation (3, 3) that turns the unit vector `up` (3,) onto z."""
    v, c = np.cross(up, [0, 0, 1.0]), up[2]
    if c < -1 + 1e-9:
        return np.diag([1.0, -1.0, -1.0])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def quat(r: np.ndarray) -> np.ndarray:
    """Rotation matrix (3, 3) -> quaternion (w, x, y, z)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, r.ravel())
    return q


class HandScene:
    """The Sharpa hand with one library object."""

    def __init__(self, cfg, obj: LibObject, textured: bool = False):
        spec = mujoco.MjSpec()
        spec.option.timestep, spec.option.integrator = cfg.timestep, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10.0  # as scene.build_scene
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 640, 480
        root = REPO / cfg.assets
        spec.attach(hand_spec(cfg, root), frame=spec.worldbody.add_frame(), prefix=HAND)
        for body in spec.bodies:
            body.gravcomp = 1.0
        for geom in spec.geoms:
            if geom.contype or geom.conaffinity:
                geom.contype, geom.conaffinity, geom.priority = ROBOT, STATIC | OBJECT, 2
                geom.friction[0] = HAND_FRICTION
        add_finger_pairs(spec, cfg)
        add_object(spec, 0, obj, root, textured)
        weld = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1="world",
                                 name2="obj0", solref=[2 * cfg.timestep, 1.0])
        weld.solimp[:2] = 0.99, 0.999
        floor = spec.worldbody.add_body(name="floor", mocap=True)  # film only: it sinks while the hand lifts
        spec.add_texture(name="checker", type=mujoco.mjtTexture.mjTEXTURE_2D, width=256, height=256,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.55, 0.57, 0.6], rgb2=[0.42, 0.44, 0.47])
        spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, width=64, height=384,
                         builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT, rgb1=[0.93, 0.95, 0.97], rgb2=[0.8, 0.84, 0.88])
        spec.add_material(name="checker", texrepeat=[10, 10], texuniform=True).textures[
            mujoco.mjtTextureRole.mjTEXROLE_RGB] = "checker"
        floor.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.4, 0.002], contype=0, conaffinity=0,
                       material="checker")
        spec.worldbody.add_light(pos=[0.5, 0.5, 2], dir=[-0.2, -0.2, -1], diffuse=[0.6, 0.6, 0.6], castshadow=False)
        self.m = m = contact_preset(spec.compile(), cfg)
        self.d = mujoco.MjData(m)
        self.hand_q = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        names = [m.joint(int(j)).name for j in m.actuator_trnid[:, 0]]
        self.flex = np.array([n.endswith(("_FE", "_PIP", "_DIP", "_IP")) for n in names])
        self.lo, self.hi = m.jnt_range[m.actuator_trnid[:, 0]].T
        self.obj, self.obj_q, self.palm = m.body("obj0").id, m.jnt_qposadr[m.joint("obj0").id], m.body(PALM).id
        body = [m.body(int(b)).name for b in m.geom_bodyid]
        digit = lambda n: next((i for i, f in enumerate(FINGERS) if f"right_{f}_" in n), 5)  # noqa: E731
        # part of every geom: 0-4 digits, 5 palm (with the little finger's metacarpal), -1 not the hand
        self.part = np.array([(5 if n.endswith("pinky_MC") else digit(n)) if n.startswith(HAND) else -1 for n in body])
        self.pad = np.array([m.geom(g).name.endswith("_elastomer") for g in range(m.ngeom)])

    def contacts(self) -> tuple[set[int], np.ndarray]:
        """Hand parts pressing on the object (contact force > 0), and the deepest contact (2,), m: pads, rigid links."""
        m, d, parts, deep, f = self.m, self.d, set(), np.zeros(2), np.zeros(6)
        for c in range(d.ncon):
            g = d.contact.geom[c]
            if self.obj not in m.geom_bodyid[g] or (part := self.part[g].max()) < 0:
                continue
            i = 0 if self.pad[g].any() else 1
            deep[i] = max(deep[i], -d.contact.dist[c])
            mujoco.mj_contactForce(m, d, c, f)
            if f[0] > 0:
                parts.add(int(part))
        return parts, deep

    def place(self, r_palm: np.ndarray, t_palm: np.ndarray, r_obj: np.ndarray, q: np.ndarray) -> float | None:
        """Reset with the object at the origin (rotation r_obj), welded, the palm at (r_palm, t_palm), hand posture q
        (22,), rad; the palm backs off along its normal until the rigid links are at most `MAX_DEPTH` in the object.
        Returns the distance backed off, m, or None when `MAX_BACK` is not enough."""
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[self.hand_q] = d.ctrl[:] = q
        d.qpos[self.obj_q:self.obj_q + 7] = [0, 0, 0, *quat(r_obj)]
        m.eq_data[0] = [0, 0, 0, 0, 0, 0, *quat(r_obj), 1.0, 0.0]  # last 0: use this relative pose
        m.opt.gravity[:] = 0
        m.body_quat[self.palm] = quat(r_palm)
        for back in np.arange(0, MAX_BACK + 1e-6, 0.001):
            m.body_pos[self.palm] = t_palm - back * r_palm[:, 0]
            mujoco.mj_forward(m, d)
            if self.contacts()[1][1] <= MAX_DEPTH:
                return float(back)
        return None

    def run(self, r_palm: np.ndarray, t_palm: np.ndarray, up: np.ndarray, q: np.ndarray, squeeze: float,
            on_step=None, start: np.ndarray | None = None) -> dict:
        """One trial. Palm pose in the object's frame, `up` (3,) the vertical in that frame, posture q (22,), rad;
        `on_step(k)` is called after every simulation step. start (22,): opened posture; None: q - `OPEN` on the flexion
        joints.

        Returns `skip` (True: no start without overlap), else the displacement of the object's centre of mass in the
        palm frame from the release to the end `moved` (m), its rotation `turned` (rad), the parts touching at the end
        `digits` (count) and `palm` (bool), and diagnostics.
        """
        m, d, dt = self.m, self.d, self.m.opt.timestep
        r_obj, sign = upright(up), self.flex.astype(float)
        start = np.clip(q - OPEN * sign if start is None else start, self.lo, self.hi)
        close = np.clip(q + squeeze * sign, self.lo, self.hi)
        back = self.place(r_obj @ r_palm, r_obj @ t_palm, r_obj, start)
        if back is None:
            return {"skip": True}
        n_close, n_release = round(T_CLOSE / dt), round((T_CLOSE + T_WAIT) / dt)
        out = {"skip": False, "back": back, "start_depth_pads": float(self.contacts()[1][0])}
        for k in range(round(DURATION / dt)):
            if k == n_release:
                d.eq_active[0] = 0
                x0, r0 = d.xipos[self.obj].copy(), d.xmat[self.obj].reshape(3, 3).copy()
                parts, deep = self.contacts()
                out |= {"weld_drift": float(np.linalg.norm(d.xpos[self.obj])), "digits_release": len(parts - {5}),
                        "depth_release": deep.tolist()}
            if k >= n_release:
                m.opt.gravity[2] = -G - lift_acceleration((k - n_release) * dt)
            d.ctrl[:] = start + min(1.0, (k + 1) / n_close) * (close - start)
            mujoco.mj_step(m, d)
            if on_step is not None:
                on_step(k)
        mujoco.mj_forward(m, d)
        parts, deep = self.contacts()
        turn = np.arccos(np.clip((np.trace(r0.T @ d.xmat[self.obj].reshape(3, 3)) - 1) / 2, -1, 1))
        return out | {"moved": float(np.linalg.norm(d.xipos[self.obj] - x0)), "turned": float(turn),
                      "digits": len(parts - {5}), "palm": 5 in parts, "depth_end": deep.tolist(),
                      "unstable": bool(sum(w.number for w in d.warning))}


def held(trial: dict, limit: float = 0.03) -> bool:
    """The success rule: moved less than `limit`, m, and still touched by two digits, or one digit and the palm."""
    return (not trial["skip"] and trial["moved"] < limit and trial["digits"] >= 1
            and trial["digits"] + trial["palm"] >= 2)
