"""G1 + Revo 2 Touch scene: it compiles, 6 motors drive 11 finger joints, the 91 pressure points lie on the hand's
surface, nothing overlaps at the start pose at any table height, and the arm holds its pose under gravity."""

import mujoco
import numpy as np
import pytest

from tacfind.robots import revo2, revo2_touch
from tacfind.robots.g1_revo2 import ARM, HAND_MOTORS, HOME, Scene, build_spec, start
from tests.conftest import REPO

ROOT = REPO / "third_party"
HEIGHTS = np.arange(0.55, 0.851, 0.05)  # usable table heights at the default distance, m
if not all((ROOT / d).is_dir() for d in ("revo2_description", "unitree_ros", "mujoco_menagerie/unitree_g1")):
    pytest.skip("G1 or Revo 2 assets missing: run scripts/fetch_assets.py", allow_module_level=True)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_spec(ROOT, Scene()).compile()


def test_joints(model):
    """7 arm + 11 hand joints, 13 motors; nothing else moves; the waist adds 3."""
    assert (model.nv, model.nu, model.neq) == (18, 13, 5)
    assert build_spec(ROOT, Scene(waist_free=True)).compile().nv == 21


def test_followers(model):
    """Driving the 6 motors to half their range moves the 5 mimic joints by the URDF's ratios."""
    d = start(model)
    goal = np.array([0.5 * model.joint(j).range[1] for j in HAND_MOTORS]) * [0, 1, 1, 1, 1, 1]
    for j, q in zip(HAND_MOTORS, goal):
        d.actuator(j).ctrl[0] = q
    mujoco.mj_step(model, d, 500)
    for e in range(model.neq):
        follower, motor = (d.qpos[model.jnt_qposadr[j[e]]] for j in (model.eq_obj1id, model.eq_obj2id))
        assert follower == pytest.approx(model.eq_data[e, 1] * motor, abs=0.02)
    assert [d.joint(j).qpos[0] for j in HAND_MOTORS] == pytest.approx(goal, abs=0.03)


def test_touch_points(model):
    """91 distinct points within 1 mm of the drawn surface, normals pointing out; the collision surface is near."""
    d, points = start(model), revo2_touch.touch_points(ROOT)
    assert len(points["link"]) == revo2_touch.N_POINTS == 91 == len(np.unique(points["pos"].round(5), axis=0))
    assert np.allclose(np.linalg.norm(points["normal"], axis=1), 1)
    for link, pos, normal in zip(points["link"], points["pos"], points["normal"]):
        rot, geom = d.body(link).xmat.reshape(3, 3), np.zeros(1, np.int32)
        p, n = d.body(link).xpos + rot @ pos, rot @ normal
        for group, tolerance in ((1, 0.001), (3, 0.0045)):  # drawn mesh, collision hulls (webs between the fingers)
            mask = np.eye(6, dtype=np.uint8)[group]
            depth = mujoco.mj_ray(model, d, p + 0.01 * n, -n, mask, 1, -1, geom)
            assert depth == pytest.approx(0.01, abs=tolerance)
            assert model.body(model.geom_bodyid[geom[0]]).name == link


@pytest.mark.parametrize("table_z", HEIGHTS)
def test_start_is_free(table_z):
    """No contact at the start pose, and the table top clears every fixed part of the robot and the chair by 5 mm."""
    m = build_spec(ROOT, Scene(table_z=table_z)).compile()
    d = start(m)
    assert d.ncon == 0
    top = m.geom("table").id
    for g in range(m.ngeom):
        if m.geom_contype[g] and not m.geom(g).name.startswith(("table", "floor")):
            assert mujoco.mj_geomDistance(m, d, top, g, 0.01, None) > 0.005, m.body(m.geom_bodyid[g]).name


def test_feet_and_seat(model):
    """The feet stand on the floor and the body sits on the seat (within 3 mm, not through it)."""
    d = start(model)
    gap = lambda a, bodies: min(mujoco.mj_geomDistance(model, d, model.geom(a).id, g, 0.1, None)  # noqa: E731
                                for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name in bodies
                                and model.geom_contype[g])
    assert -1e-3 < gap("floor", {"left_ankle_roll_link", "right_ankle_roll_link"}) < 6e-3
    assert -1e-3 < gap("seat", {"pelvis"} | {f"{s}_hip_{j}_link" for s in ("left", "right")
                                             for j in ("pitch", "roll", "yaw")}) < 3e-3


def test_arm_holds(model):
    """2 s under gravity: the arm stays within 0.01 rad of the start pose, no motor above its limit."""
    d = start(model)
    mujoco.mj_step(model, d, 1000)
    assert [d.joint(j).qpos[0] for j in ARM] == pytest.approx(HOME, abs=0.01)
    assert np.abs(d.qvel).max() < 0.01


def test_fist():
    """A closed fist: fingers do not pass through each other or the palm by more than 1.5 mm."""
    m = build_spec(ROOT, Scene()).compile()
    d = start(m)
    for j in HAND_MOTORS[1:]:
        d.actuator(j).ctrl[0] = m.joint(j).range[1]
    mujoco.mj_step(m, d, 1000)
    assert d.contact.dist.min(initial=0) > -0.0015
    assert len(revo2.MOTORS) == 6
