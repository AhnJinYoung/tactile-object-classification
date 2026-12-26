"""Simulated Revo 2 pressure points (envs/taxels.py): force balance, direction, sensor errors, rate and delay; and the
same against MuJoCo's own contact forces on the G1 scene model."""

from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tacfind.envs.sim import CpuSim
from tacfind.envs.taxels import Taxels, first_set
from tacfind.robots import revo2_touch
from tacfind.robots.g1_revo2 import Scene, build_spec, start
from tests.conftest import REPO

ROOT = REPO / "third_party"
if not all((ROOT / d).is_dir() for d in ("revo2_description", "unitree_ros", "mujoco_menagerie/unitree_g1")):
    pytest.skip("G1 or Revo 2 assets missing: run scripts/fetch_assets.py", allow_module_level=True)
POINTS = revo2_touch.touch_points(ROOT)
PATCH = [slice(9 * i, 9 * i + 9) for i in range(5)] + [slice(45, 91)]  # thumb .. pinky, palm
CENTRE = [9 * i + 4 for i in range(5)] + [45 + 25]  # a point in the middle of each patch


def ideal(**kw) -> SimpleNamespace:
    """The configured sensor without its errors, with changes `kw`."""
    c = OmegaConf.to_container(OmegaConf.load(REPO / "configs/env/bin.yaml").taxels)
    return SimpleNamespace(**c | dict(gain=1.0, offset=0.0, noise=[0.0, 0.0], dead=0.0, threshold=[0.0, 0.0],
                                      saturation=1e3, resolution=1e-4, hold=[1, 1], delay=[0, 0]) | kw)


@pytest.fixture(scope="module")
def model() -> mujoco.MjModel:
    return build_spec(ROOT, Scene()).compile()


def make(model, n: int, **kw) -> tuple[Taxels, SimpleNamespace]:
    """The sensor of n worlds, and a stand-in for the backend: every world at the start pose."""
    d = start(model)
    sim = SimpleNamespace(xpos=torch.tensor(d.xpos, dtype=torch.float32).expand(n, -1, -1),
                          xmat=torch.tensor(d.xmat, dtype=torch.float32).view(-1, 3, 3).expand(n, -1, -1, -1))
    return Taxels(model, POINTS, ideal(**kw), n, torch.Generator().manual_seed(0), torch.device("cpu")), sim


def pushes(model, sim, rows: list[tuple]) -> dict:
    """Contacts of the floor with the hand. rows: (world, taxel, force N, offset along its normal and across it, m, sign
    1 from outside / -1 from behind, hand is geom 0 or 1); a last padding row holds stale numbers."""
    out = {k: [] for k in ("world", "geom", "pos", "frame", "force")}
    for w, k, f, up, side, sign, first in rows:
        body = model.body(POINTS["link"][k]).id
        rot, normal = sim.xmat[w, body], torch.tensor(POINTS["normal"][k], dtype=torch.float32)
        across = torch.linalg.cross(normal, torch.tensor([0.0, 0.0, 1.0]))
        across = across / across.norm()
        at = torch.tensor(POINTS["pos"][k], dtype=torch.float32) + up * normal + side * across
        geom = int(model.body_geomadr[body] + np.flatnonzero(model.geom_contype[model.geom_bodyid == body])[0])
        into = -sign * rot @ normal  # direction of the push on the hand
        out["world"].append(w), out["pos"].append(sim.xpos[w, body] + rot @ at)
        out["geom"].append([geom, 0] if first else [0, geom])
        out["frame"].append(torch.stack([-into if first else into, across, across]))
        out["force"].append([f, 0.3 * f, 0.0])
    out = {k: torch.stack(v) if torch.is_tensor(v[0]) else torch.tensor(v) for k, v in out.items()}
    out = {k: torch.cat([v, v[:1] + 0]) for k, v in out.items()}
    return out | {"valid": torch.arange(len(rows) + 1) < len(rows)}


def test_first_set():
    sel = torch.tensor([False, True, False, True, True])
    index, real = first_set(sel, 4)
    assert index[:3].tolist() == [1, 3, 4] and real.tolist() == [True, True, True, False]
    index, real = first_set(sel, 2)
    assert index.tolist() == [1, 3] and real.all()


@pytest.mark.parametrize("spread", [0.003, 0.006])
def test_total_is_the_contact_force(model, spread):
    """A press in the middle of a pad or of the palm: the points sum to the normal force, whichever geom comes first."""
    sensor, sim = make(model, 6, spread=[spread] * 2)
    for first in (0, 1):
        p = sensor.press(sim, pushes(model, sim, [(i, k, 2.0 + i, 0.0, 0.001, 1, first) for i, k in enumerate(CENTRE)]))
        assert torch.allclose(p.sum(1), 2.0 + torch.arange(6.0), rtol=1e-4)
        for i, patch in enumerate(PATCH):  # all of it on that link, most on the nearest point
            assert p[i, patch].sum() == pytest.approx(2.0 + i, rel=1e-4) and p[i].argmax() == CENTRE[i]


def test_direction_and_distance(model):
    """From behind, or 2 cm beside the patch: nothing. Two presses add up; height above the surface plays no part."""
    sensor, sim = make(model, 4, spread=[0.004, 0.004])
    index, thumb, palm = CENTRE[1], CENTRE[0], CENTRE[5]
    p = sensor.press(sim, pushes(model, sim, [(0, index, 5.0, 0.0, 0.0, -1, 0), (1, index, 5.0, 0.0, 0.02, 1, 0),
                                              (2, palm, 5.0, 0.004, 0.0, 1, 1), (2, thumb, 1.0, 0.0, 0.0, 1, 1),
                                              (3, palm, 5.0, 0.0, 0.0, 1, 1), (3, thumb, 1.0, 0.0, 0.0, 1, 1)]))
    assert (p[0] == 0).all() and p[1].sum() < 0.05
    assert p[2].sum() == pytest.approx(6.0, rel=1e-4) and torch.allclose(p[2], p[3], atol=1e-3)


def test_self_touch(model):
    """Two finger pads pressed together: both read it, or none when self_touch is off."""
    _, sim = make(model, 1)
    c = pushes(model, sim, [(0, CENTRE[1], 3.0, 0.0, 0.0, 1, 1), (0, CENTRE[2], 3.0, 0.0, 0.0, 1, 0)])
    pads = [int(c["geom"][0, 0]), int(c["geom"][1, 1])]
    c["geom"][:2] = torch.tensor(pads)
    assert make(model, 1, self_touch=False)[0].press(sim, c).sum() == 0
    p = make(model, 1)[0].press(sim, c)
    assert p[0, PATCH[1]].sum() == pytest.approx(3.0, rel=1e-4) == p[0, PATCH[2]].sum()


def test_errors(model):
    """Dead points read 0, the rest saturates, small values are cut, the result is in whole steps, gains spread."""
    n = 200
    sensor, sim = make(model, n, dead=0.03, saturation=4.0, threshold=[0.05, 0.1], resolution=0.01, gain=1.4)
    c = pushes(model, sim, [(w, CENTRE[0], 100.0, 0.0, 0.0, 1, 1) for w in range(n)])
    p = sensor.read(sim, c)
    assert 0.02 < 1 - sensor.alive.float().mean() < 0.04 and (p[~sensor.alive] == 0).all()
    assert p.max() == 4.0 and torch.allclose((p / 0.01).round() * 0.01, p)
    assert (p[p > 0] >= 0.05 - 1e-6).all() and ((p > 0) & (p < 0.1)).any()
    assert sensor.gain.min() > 1 / 1.4 - 1e-4 and sensor.gain.max() < 1.4 + 1e-4
    assert sensor.gain.log().mean().abs() < 0.01 and sensor.gain.min() < 0.73 and sensor.gain.max() > 1.37
    quiet = make(model, n, noise=[0.02, 0.05], offset=0.01, threshold=[0.05, 0.1], resolution=0.01)[0]
    none = {k: v[:0] for k, v in c.items()}
    false = torch.stack([(quiet.read(sim, none) > 0).float().mean() for _ in range(20)]).mean()
    assert false < 0.005  # an untouched point hardly ever reads something


def test_rate_and_delay(model):
    """Forces 1, 2, 3, ... N in successive steps: each world sees them held and late; a reset forgets the old ones."""
    sensor, sim = make(model, 4, hold=[1, 2], delay=[0, 1])
    hold, delay = torch.tensor([1, 1, 2, 2]), torch.tensor([0, 1, 0, 1])

    def fix() -> None:
        sensor.hold, sensor.delay, sensor.clock = hold.clone(), delay.clone(), sensor.clock * 0

    def run(forces: range) -> list[list[int]]:
        press = lambda f: pushes(model, sim, [(w, CENTRE[5], float(f), 0, 0, 1, 1) for w in range(4)])  # noqa: E731
        return torch.stack([sensor.read(sim, press(f)).sum(1).round() for f in forces], 1).long().tolist()

    fix()
    assert run(range(1, 7)) == [[1, 2, 3, 4, 5, 6], [1, 1, 2, 3, 4, 5], [1, 1, 3, 3, 5, 5], [1, 1, 1, 3, 3, 5]]
    sensor.reset(torch.tensor([False, True, False, True]))
    sensor.hold, sensor.delay, sensor.clock[[1, 3]] = hold.clone(), delay.clone(), 0
    assert run(range(20, 23)) == [[20, 21, 22], [20, 20, 21], [20, 20, 22], [20, 20, 20]]


def test_reset_draws_ranges(model):
    sensor, _ = make(model, 400, **{k: OmegaConf.load(REPO / "configs/env/bin.yaml").taxels[k] for k in (
        "hold", "delay", "threshold", "spread")})
    before = sensor.spread.clone()
    sensor.reset(torch.arange(400) < 200)
    assert (sensor.spread[200:] == before[200:]).all() and (sensor.spread[:200] != before[:200]).any()
    assert set(sensor.hold.tolist()) == {1, 2} and set(sensor.delay.tolist()) == {0, 1}
    assert 0.003 <= sensor.spread.min() < 0.0032 and 0.0058 < sensor.spread.max() <= 0.006


@pytest.fixture(scope="module")
def can_scene() -> mujoco.MjModel:
    m = build_spec(ROOT, Scene(objects=("tomato_soup_can",))).compile()
    m.opt.gravity[:] = 0
    return m


@pytest.mark.parametrize("side", (1, -1), ids=("front", "back"))
@pytest.mark.parametrize("patch", range(6), ids=("thumb", "index", "middle", "ring", "pinky", "palm"))
def test_against_mujoco(can_scene, patch, side):
    """A can pushed with 4 N onto the front or the back of a finger or the palm in the simulated scene: on every link
    the points sum to MuJoCo's own normal force there, in every step; from the back they read nothing."""
    m, d, k = can_scene, start(can_scene), CENTRE[patch]
    body, obj = m.body(POINTS["link"][k]).id, m.body("obj0").id
    adr, rot = m.jnt_qposadr[m.joint("obj0").id], d.xmat[body].reshape(3, 3)
    out, at = side * rot @ POINTS["normal"][k], d.xpos[body] + rot @ POINTS["pos"][k]
    gap = mujoco.mj_ray(m, d, at + 0.2 * out, -out, np.eye(6, dtype=np.uint8)[3], 1, -1, np.zeros(1, np.int32))
    quat, sensor = np.zeros(4), Taxels(m, POINTS, ideal(), 1, torch.Generator().manual_seed(0), torch.device("cpu"))
    mujoco.mju_quatZ2Vec(quat, out)
    sim, qpos, push = CpuSim(m, 1), torch.tensor(d.qpos)[None].float(), torch.zeros(1, m.nbody, 6)
    qpos[0, adr:adr + 7] = torch.tensor(np.r_[at + (0.2 - gap + 0.052) * out, quat])  # the can is 0.102 m high
    push[0, obj, :3] = torch.tensor(-4.0 * out)
    sim.set_state(torch.ones(1, dtype=torch.bool), qpos, torch.zeros(1, m.nv))
    sim.set_ctrl(torch.tensor(d.ctrl)[None].float())
    sim.set_xfrc(push)
    true, read = [], []
    for _ in range(30):
        sim.step(4)
        sim.forward()
        c, p = sim.contacts(), sensor.press(sim, sim.contacts())[0]
        link, f = sensor.link_of_geom[c["geom"]].amax(1), c["force"][:, 0]
        true.append(torch.zeros(6).index_add_(0, link.clamp(min=0), f * (link >= 0)))
        read.append(torch.stack([p[s].sum() for s in PATCH]))
    sim.pool.shutdown()
    true, read = torch.stack(true), torch.stack(read)  # (30, 6) N
    print(f"link {true.sum(0).tolist()} points {read.sum(0).tolist()}")
    if side > 0:
        assert true.sum() > 20.0 and (read <= true + 1e-3).all() and read.sum() > 0.97 * true.sum()
    else:
        assert read.sum() < 0.02 and (patch < 5 or true.sum() > 20.0)
