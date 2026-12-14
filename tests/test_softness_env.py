"""Softness and joint torque in the batched env (heavy: CPU env on the GSO set, run on the server): the label is
what the simulation renders, swaps and twins, the torque observation is MuJoCo's actuator force, and the torque cap
bounds it."""

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import N_ARM, N_HAND, REPO
from tacfind.envs.proprio import effort
from tacfind.envs.softness import contact_params
from tests.test_gso_scene import env_cfg


def make_env(n: int = 6, **objects):
    from tacfind.envs.bin_env import BinEnv
    c = OmegaConf.create(OmegaConf.to_container(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")))
    c.merge_with(OmegaConf.load(REPO / "configs" / "object_set" / "gso67.yaml"))
    c.objects.gso_dir = env_cfg("gso67").objects.gso_dir
    c.sim, c.bank_size, c.contact, c.finger_torque_cap = "cpu", 8, "stiff", 0.7
    c.objects.softness = True
    c.objects.merge_with(objects)
    return BinEnv(c, n, history=30, device="cpu", seed=0)


@pytest.fixture(scope="module")
def env():
    e = make_env()
    e.reset()
    yield e
    e.sim.pool.shutdown()


def test_label_is_the_simulated_contact(env):
    s = env.softness
    for w, m in enumerate(env.sim.models):
        kg = s.k5[w].gather(1, s.geom_part[env.world_objs[w]])  # (K, G)
        ref, imp, rigid = contact_params(kg.double(), s.iw[w, :, None].double().expand_as(kg), s.tc)
        g = s.geoms.numpy()
        assert np.allclose(m.geom_solref[g], ref.numpy(), rtol=1e-5)
        assert np.allclose(m.geom_solimp[g], imp.numpy(), rtol=1e-5)
    r = env.softness.target_rig()
    assert r.shape == (env.n, env.clouds.shape[1]) and ((r >= 0) & (r <= 1)).all()


def test_swap_all_gives_one_rigidity_per_object():
    e = make_env(4, softness_swap=1.0)
    e.reset()
    k5 = e.softness.k5
    assert torch.allclose(k5, k5[..., :1].expand_as(k5))  # every part of an object: the same drawn K5
    e.sim.pool.shutdown()


def test_twin_is_the_same_object_at_another_softness():
    e = make_env(4, twin=True, softness_swap=0.0)
    e.reset()
    assert (e.world_objs[:, 1] == e.world_objs[:, 0]).all()
    r0, r1 = e.softness._r(e.softness.k5[:, 0, 0]), e.softness._r(e.softness.k5[:, 1, 0])
    gap = (r1 - r0).abs()
    assert (torch.minimum(gap, 1 - gap) >= 0.3 - 1e-4).all() and (e.target <= 1).all()
    e.sim.pool.shutdown()


def test_hand_torque_is_the_actuator_force_within_the_cap(env):
    for _ in range(6):
        obs, _, _, _ = env.step(torch.rand(env.n, 28) * 2 - 1)
    ht = env.hand_tau
    m, d = env.mjm, env.sim.datas[0]
    act = np.arange(N_ARM, N_ARM + N_HAND)  # the hand actuators, in observation order (as BinEnv)
    jnt = m.actuator_trnid[act, 0]
    q = torch.as_tensor(d.qpos[m.jnt_qposadr[jnt]], dtype=torch.float32)
    qd = torch.as_tensor(d.qvel[m.jnt_dofadr[jnt]], dtype=torch.float32)
    tau = ht(torch.as_tensor(d.ctrl[act], dtype=torch.float32)[None], q[None], qd[None])[0]
    assert torch.allclose(tau, torch.as_tensor(d.actuator_force[act], dtype=torch.float32), atol=1e-4)
    cap = torch.tensor([0.7 * effort(n) for n in ht.names])
    assert (tau.abs() <= cap + 1e-5).all()
