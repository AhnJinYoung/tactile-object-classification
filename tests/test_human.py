"""Human hand prior (tacfind/human): kinematics against MuJoCo, mirrored retargeting, latent model."""

import mujoco
import numpy as np
import pytest
import torch

from tacfind.envs.bin_env import N_ARM
from tacfind.envs.scene import HAND
from tacfind.human.hand_code import HandCode
from tacfind.human.retarget import HandFK, hand_model, retarget


@pytest.fixture(scope="module")
def hand():
    m, _ = hand_model()
    return m, HandFK(m)


def random_q(fk: HandFK, n: int, share: float = 1.0) -> torch.Tensor:
    """(n, 22) angles, uniform in the lowest `share` of each joint's range, rad."""
    torch.manual_seed(0)
    return fk.lo + share * torch.rand(n, 22) * (fk.hi - fk.lo)


def test_fk_matches_mujoco(hand):
    m, fk = hand
    d, root = mujoco.MjData(m), m.body(f"{HAND}right_hand_C_MC").id
    adr = m.jnt_qposadr[m.actuator_trnid[N_ARM:, 0]]
    q = random_q(fk, 20)
    x, r = fk(q)
    for i in range(len(q)):
        d.qpos[adr] = q[i].numpy()
        mujoco.mj_kinematics(m, d)
        rot = d.xmat[root].reshape(3, 3)
        assert np.abs((d.xpos[fk.bodies] - d.xpos[root]) @ rot - x[i].numpy()).max() < 1e-4
        assert np.abs(rot.T @ d.xmat[fk.bodies].reshape(-1, 3, 3) - r[i].numpy()).max() < 1e-4


def test_left_hand_gives_the_same_angles_and_recovers_the_pose(hand):
    _, fk = hand
    q0 = random_q(fk, 4, 0.5)
    q0[:, [3, 6, 10, 14, 17, 19]] = 0.0  # parallel fingers: no overlap to resolve
    p = fk.points(q0)[0]  # a "human" with the robot's proportions
    p = torch.cat([p, p * torch.tensor([-1.0, 1.0, 1.0])]) + 0.5
    right = torch.arange(8) < 4
    q, err = retarget(p, right, torch.zeros(8), torch.zeros(7, dtype=torch.bool), fk, iters=150)
    assert (q[:4] - q[4:]).abs().max() < 0.02
    assert err[:, 1:].median() < 0.01
    assert ((q >= fk.lo) & (q <= fk.hi)).all()


def test_code_shapes_limits_and_round_trip(hand, tmp_path):
    _, fk = hand
    code = HandCode(fk.lo, fk.hi, fk.names)
    code.normalise(torch.randn(10), torch.eye(10) * 2 + 0.1)
    code.provenance = {"data": "synthetic"}
    q = code.decode(100 * torch.randn(500, code.dim))
    assert q.shape == (500, 22) and ((q >= fk.lo) & (q <= fk.hi)).all()
    assert code.encode(q).shape == (500, 10)
    code.save(tmp_path / "code.pt")
    again = HandCode.load(tmp_path / "code.pt", "cpu")
    z = torch.randn(5, 10)
    assert torch.equal(again.decode(z), code.decode(z)) and torch.equal(again.encode(q), code.encode(q))
    assert again.names == fk.names and again.provenance == code.provenance and again.dim == 10
    assert not again.training and not any(p.requires_grad for p in again.parameters())
    raw = code.raw_encode(q)[0]
    assert torch.allclose(code.mean + code.encode(q) @ code.to_raw, raw, atol=1e-4)
