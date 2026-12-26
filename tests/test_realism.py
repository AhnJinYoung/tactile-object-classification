"""`randomize.real` (envs/realism.py, table_height.py): late, offset and noisy joint signals, other servos, a robot that
stands askew; and nothing at all when it is off."""

from copy import deepcopy

import mujoco
import pytest
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import GROUP_SIZES, BinEnv
from tacfind.envs.delay import DelayLine
from tacfind.envs.pregrasp import PregraspBank
from tacfind.envs.table_height import lean_quat, quat_mat, quat_mul
from tacfind.train.logger import rates
from tests.test_table_height import group, hand_contacts, make, place

EXACT = dict(enabled=True, command_delay=[0, 0], read_delay=[0, 0], q_offset=[0.0, 0.0], q_noise=[0.0, 0.0],
             qd_noise=[0.0, 0.0], tau_gain=[1.0, 1.0], tau_noise=0.0, stiffness=[1.0, 1.0], damping=[1.0, 1.0], strength=[1.0, 1.0],
             joint_friction=[1.0, 1.0], armature=[1.0, 1.0], table_friction=[0.4, 0.4], lean=0.0, turn=0.0, shift=0.0)
ACTIONS = 28


def real(cfg, heights=None, n=4, **kw) -> BinEnv:
    """A small env with `randomize.real` on and everything in it neutral except `kw`."""
    cfg = deepcopy(cfg)
    cfg.randomize.real = OmegaConf.create(EXACT | kw)
    if heights:
        cfg.table.edge_x, cfg.table.size = -0.3, [0.6, 1.8]  # as v37: every spot can be reached at every height
    return make(cfg, heights, n)


def rollout(env, steps: int = 12) -> list[dict]:
    gen, out = torch.Generator().manual_seed(3), [env.reset()]
    for _ in range(steps):
        obs, reward, done, info = env.step(torch.rand(env.n, ACTIONS, generator=gen) * 2 - 1)
        out.append(obs | {"reward": reward, "done": done, "qpos": env.sim.qpos.clone()})
    env.sim.pool.shutdown()
    return out


def test_delay_line():
    line, x = DelayLine(3, 1, 2, torch.device("cpu")), torch.ones(3, 1)
    delay = torch.tensor([0, 1, 2])
    line.fill(torch.ones(3, dtype=torch.bool), 7 * x)
    assert [line.push(k * x, delay)[:, 0].tolist() for k in (1, 2, 3)] == [[1, 7, 7], [2, 1, 7], [3, 2, 1]]
    line.fill(torch.tensor([False, False, True]), 9 * x)
    assert line.push(4 * x, delay)[:, 0].tolist() == [4, 3, 9]


def test_quaternions():
    rpy = torch.tensor([[0.3, -0.2, 0.9], [0.0, 0.0, 0.0]])
    want = torch.zeros(4, dtype=torch.float64).numpy()
    mujoco.mju_euler2Quat(want, rpy[0].double().numpy(), "XYZ")
    q = lean_quat(rpy)
    assert torch.allclose(q[0], torch.tensor(want).float(), atol=1e-6) and q[1].tolist() == [1, 0, 0, 0]
    assert torch.allclose(quat_mat(q[:1]) @ quat_mat(q[:1]), quat_mat(quat_mul(q[:1], q[:1])), atol=1e-6)


def test_off_changes_nothing(cfg):
    """No node (the config of an older run), a disabled node, and randomisation off altogether."""
    old, new = deepcopy(cfg), deepcopy(cfg)
    del old.randomize["real"]
    assert not new.randomize.real.enabled
    a, b = (rollout(make(c, (-0.3, 0.3), 4)) for c in (old, new))
    assert all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)
    new.randomize.real.enabled, new.randomize.enabled = True, False
    env = make(new, None, 2)
    assert env.real is None
    env.sim.pool.shutdown()


def test_neutral_differences_change_almost_nothing(cfg):
    """Switched on with neutral values: the same rollout up to rounding (the draws come from their own generator)."""
    a, b = rollout(make(deepcopy(cfg), None, 4), 6), rollout(real(cfg), 6)
    assert all(torch.allclose(x["o"], y["o"], atol=2e-3) for x, y in zip(a, b))


def test_late_command(cfg):
    env = real(cfg, command_delay=[1, 1])
    env.reset()
    sent = [env.q_target.clone()]
    assert torch.allclose(env.sim.ctrl, sent[0])
    for k in range(4):
        env.step(torch.full((env.n, ACTIONS), 0.5))
        assert torch.allclose(env.sim.ctrl, sent[-1])
        sent.append(env.q_target.clone())
    env._reset(torch.tensor([True, False, False, False]))
    assert torch.allclose(env.sim.ctrl[0], env.q_target[0])  # a new episode: no command of the old one
    assert torch.allclose(env.sim.ctrl[1:], sent[-2][1:])
    env.sim.pool.shutdown()


def test_late_reading_does_not_cross_episodes(cfg):
    env = real(cfg, read_delay=[1, 1])
    env.reset()
    env.ep_limit[:] = torch.tensor([3, 99, 99, 99])  # world 0 ends its episode at step 3
    q = [env.sim.qpos[:, env.qadr].clone()]
    for k in range(5):
        _, _, done, _ = env.step(torch.full((env.n, ACTIONS), 0.5))
        now = env.sim.qpos[:, env.qadr].clone()
        assert done.tolist() == [k == 2, False, False, False]
        assert torch.allclose(env.real.q, torch.where(done[:, None], now, q[-1]))
        q.append(now)
    env.sim.pool.shutdown()


def test_offset_stays_hidden_and_moves_the_kinematics(cfg):
    """Reading = angle + offset, motors get target - offset: the robot stands still at the start, reading and target
    agree, and the tcp and pads are where forward kinematics of the wrong angles puts them."""
    env = real(cfg, q_offset=[0.01, 0.03])
    env.reset()
    q0 = env.sim.qpos[:, env.qadr].clone()
    off = env.real.offset
    assert (off[:, 6:].abs() <= 0.03).all() and off[:, 6:].abs().max() > 0.025 and 0 < off[:, :6].abs().max() <= 0.01
    assert torch.allclose(env.q_target, env.sim.ctrl + off, atol=1e-6)
    assert torch.allclose(env.sim.ctrl[:, :6], q0[:, :6], atol=1e-6)  # (the claw couples the fingers' first targets)
    env.sim.step(100)
    assert torch.allclose(env.sim.qpos[:, env.qadr][:, :6], q0[:, :6], atol=3e-3)
    env.sim.forward()
    own, d = env._proprio(torch.ones(env.n, dtype=torch.bool)), mujoco.MjData(env.mjm)
    assert torch.allclose(own["q"], env.sim.qpos[:, env.qadr] + off, atol=1e-6)
    for w in range(env.n):
        d.qpos[:] = env.sim.qpos[w].numpy()
        d.qpos[env.qadr.numpy()] = own["q"][w].numpy()
        mujoco.mj_kinematics(env.mjm, d)
        true = env.sim.site_xpos[w, env.tcp_site]
        assert (own["tcp"][w] - true).norm() > 5e-4
        assert torch.allclose(own["tcp"][w], torch.tensor(d.site_xpos[env.tcp_site]).float(), atol=3e-4)
        assert torch.allclose(own["rot"][w].flatten(), torch.tensor(d.site_xmat[env.tcp_site]).float(), atol=1e-3)
        pads = torch.tensor(d.geom_xpos[env.tactile.pad_geom.numpy()]).float()
        assert torch.allclose(own["pads"][w], pads, atol=6e-4)
    env.sim.pool.shutdown()


def test_noise(cfg):
    env = real(cfg, q_noise=[0.002, 0.005], qd_noise=[0.02, 0.1])
    env.reset()
    first = torch.zeros(env.n, dtype=torch.bool)
    draws = [env._proprio(first) for _ in range(200)]
    q = torch.stack([x["q"] for x in draws]).std(0)
    qd, tcp = torch.stack([x["qd"] for x in draws]).std(0), torch.stack([x["tcp"] for x in draws]).std(0)
    assert q[:, :6].mean() == pytest.approx(0.002, rel=0.1) and q[:, 6:].mean() == pytest.approx(0.005, rel=0.1)
    assert qd[:, :6].mean() == pytest.approx(0.02, rel=0.1) and qd[:, 6:].mean() == pytest.approx(0.1, rel=0.1)
    assert (tcp > 1e-4).all() and (tcp < 5e-3).all()  # m: the arm's angle noise at its lever
    env.sim.pool.shutdown()


def test_servos_and_table(cfg):
    """The motors' torque follows the drawn stiffness, damping and strength; unmasked worlds keep theirs."""
    cfg.hand_force_cap = 0.5
    env = real(cfg, stiffness=[0.8, 1.2], damping=[0.7, 1.3], strength=[0.8, 1.0], joint_friction=[0.5, 1.5],
               armature=[0.8, 1.2], table_friction=[0.25, 0.6])
    env.reset()
    for _ in range(4):
        env.step(torch.rand(env.n, ACTIONS) * 2 - 1)
    field = lambda f: torch.stack([torch.tensor(getattr(m, f)) for m in env.sim.models]).float()  # noqa: E731
    kp, kd = field("actuator_gainprm")[..., 0], -field("actuator_biasprm")[..., 2]
    limit, m = field("actuator_forcerange"), env.mjm
    assert torch.equal(kp, -field("actuator_biasprm")[..., 1])
    for name, value, (lo, hi) in (("actuator_gainprm", kp, (0.8, 1.2)), ("actuator_biasprm", kd, (0.7, 1.3))):
        nominal = torch.tensor(getattr(m, name)).float()[:, 0 if name == "actuator_gainprm" else 2].abs()
        ratio = value / nominal
        assert ratio.min() >= lo - 1e-5 and ratio.max() <= hi + 1e-5 and ratio.std() > 0.1 * (hi - lo)
    strength = limit[..., 1] / torch.tensor(m.actuator_forcerange[:, 1]).float()
    assert torch.allclose(strength[:, :6], torch.ones(1)) and strength[:, 6:].min() < 0.85 and strength.max() <= 1
    q, qd = env.sim.qpos[:, env.qadr], env.sim.qvel[:, env.vadr]
    want = torch.clamp(kp * (env.sim.ctrl - q) - kd * qd, limit[..., 0], limit[..., 1])
    assert torch.allclose(env.sim.actuator_force, want, rtol=1e-3, atol=2e-2)
    grip = env.real.table_grip * 0.4
    assert ((grip >= 0.25) & (grip <= 0.6)).all() and grip.std() > 0.02
    own = env.randomizer.friction0[:, env.randomizer.obj_geom, 0]
    ratio = field("geom_friction")[:, env.randomizer.obj_geom, 0] / own * 0.4 / grip[:, None]
    assert ratio.min() >= 0.8 - 1e-4 and ratio.max() <= 1.2 + 1e-4  # the objects' own factor on top
    free = torch.ones(m.nv, dtype=torch.bool).index_fill(0, env.vadr, False)
    assert torch.equal(field("dof_armature")[:, free], torch.tensor(m.dof_armature).float()[free].expand(env.n, -1))
    before = {f: field(f) for f in ("actuator_gainprm", "dof_damping", "dof_armature", "dof_frictionloss")}
    env._reset(torch.tensor([True, False, True, False]))
    for f, old in before.items():
        assert torch.equal(field(f)[[1, 3]], old[[1, 3]]) and not torch.equal(field(f)[[0, 2]], old[[0, 2]])
    env.sim.pool.shutdown()


LEAN = dict(lean=2.0, turn=3.0, shift=0.02)


def test_askew_robot(cfg):
    """The robot's own readings do not tell its lean; its start clears the table; states and pictures keep the lean."""
    env = real(cfg, (-0.5, 0.5), 8, **LEAN)
    for _ in range(4):
        env.reset()
        rpy, shift = env.tables.lean[:, :3].rad2deg().abs(), env.tables.lean[:, 3:].abs()
        assert (rpy <= torch.tensor([2.0, 2.0, 3.0]) + 1e-4).all() and rpy.max() > 1.0 and 0.005 < shift.max() <= 0.02
        table, obj = hand_contacts(env)
        assert not (table | obj).any() and not env.tables.arm_on_table(0.0).any()
        assert (env._extent_z()[env.slot_valid].abs() < 0.01).all()  # objects rest: only the robot leans
        assert (env.geometry.pads()[..., 2] > env.table_z).all()
    tcp = env.to_base(env.sim.site_xpos[:, env.tcp_site])  # against the kinematics of the robot standing straight
    d, painted = mujoco.MjData(env.mjm), deepcopy(env.mjm)
    for w in range(env.n):
        d.qpos[:] = env.sim.qpos[w].numpy()
        mujoco.mj_kinematics(env.mjm, d)
        assert torch.allclose(tcp[w], torch.tensor(d.site_xpos[env.tcp_site]).float(), atol=1e-4)
        rot = env.turn_to_base(env.sim.site_xmat[:, env.tcp_site].mT).mT[w]
        assert torch.allclose(rot.flatten(), torch.tensor(d.site_xmat[env.tcp_site]).float(), atol=1e-4)
        env.place_robot(painted, w)
        mujoco.mj_kinematics(painted, d)
        drawn = torch.tensor(d.site_xpos[env.tcp_site]).float()
        assert torch.allclose(drawn, env.sim.site_xpos[w, env.tcp_site], atol=1e-4)
    place(env, torch.full((env.n,), 0.85))  # the same joint angles in every world, above every table
    obs = env._obs(env._read(), first=torch.ones(env.n, dtype=torch.bool))
    for name in set(env.cfg.obs_groups) - {"tcp_wrench", "tip_wrench"}:  # the wrist sensor does feel gravity turn
        o = group(env, obs["o"], name)
        assert torch.allclose(o, o[:1].expand_as(o), atol=2e-4), name
    env.sim.pool.shutdown()


def test_table_top_is_the_highest_point(cfg):
    env = real(cfg, (-0.1, 0.1), 8, **LEAN)
    env.reset()
    xy = torch.rand(500, 2) * torch.tensor([env.cfg.zone.size]) + torch.tensor([env.cfg.zone.center]) - torch.tensor(
        [env.cfg.zone.size]) / 2
    spots = torch.cat([xy, torch.full((500, 1), env.table_z)], 1).expand(env.n, -1, -1)
    top, z = env.tables.table_top(), env.to_base(spots)[..., 2].amax(1)
    assert (top >= z).all() and (top - z < 0.04).all()
    env.sim.pool.shutdown()


def test_pregrasp_keeps_its_lean(cfg):
    env = real(cfg, (-0.2, 0.2), 8, q_offset=[0.01, 0.03], **LEAN)
    stats = PregraspBank(env, env.cfg.start.pregrasp).build()
    st = env.pregrasp.state
    assert env.real is not None and stats["kept"] > 1 and st["lean"].shape[1] == 5 and st["lean"].std() > 0.005
    env.reset()
    used, arm = env.from_pregrasp, env.sim.qpos[:, env.qadr[:6]]
    k = (arm[:, None] - st["arm"][None]).abs().amax(-1).argmin(1)
    assert used.any() and torch.allclose(env.tables.lean[used], st["lean"][k][used])
    assert hand_contacts(env)[1][used].all()  # the hand still touches the object
    env.sim.pool.shutdown()


def test_counts_reach_the_log(cfg):
    env = real(cfg, (-0.1, 0.1), 4, command_delay=[0, 1], read_delay=[0, 1], **LEAN)
    env.reset()
    env.real.command_delay = torch.tensor([0, 1, 1, 1])
    env.real.read_delay = torch.tensor([0, 0, 0, 1])
    env.tables.set(torch.ones(4, dtype=torch.bool), env.height, torch.deg2rad(torch.tensor(
        [[0.5, 0, 3, 0, 0], [2, 2, 0, 0, 0], [0, 0, 0, 0, 0], [0, -2, 0, 0, 0.0]])))
    every, ok = torch.ones(4, dtype=torch.bool), torch.tensor([True, True, False, False])
    s = {k: v.sum() for k, v in env.real.counts(every, ok).items()}
    s |= dict.fromkeys(("episodes", "steps", "ret", "success", "wrong", "len", "contact", "touch_target"),
                       torch.tensor(1.0))
    out = {k.removeprefix("rollout/success_search_"): float(v) for k, v in rates(s).items() if "success_search_" in k}
    assert out == pytest.approx({"command_delay0": 1.0, "command_delay1": 1 / 3, "read_delay0": 2 / 3,
                                 "read_delay1": 0.0, "lean0": 0.5, "lean1": 0.5})
    env.sim.pool.shutdown()


def test_configured_values_run(cfg):
    """The values of the config, all at once: finite and within the observation's usual size."""
    cfg.randomize.real.enabled = True
    cfg.obs_groups = [*GROUP_SIZES]
    out = rollout(make(cfg, (-0.3, 0.3), 4), 40)
    assert all(torch.isfinite(x["o"]).all() for x in out) and max(x["o"].abs().max() for x in out) < 50


@pytest.mark.slow
def test_warp_uses_each_worlds_motors():
    """MuJoCo Warp (CPU device) against CPU MuJoCo with different motors, joints and lean per world: the same motion."""
    from tacfind.envs.sim import REAL_FIELDS, CpuSim, WarpSim
    xml = """<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic"/><worldbody>
      <body name="base"><geom size="0.05" contype="0" conaffinity="0"/>
        <body pos="0 0 0.1"><joint name="a" axis="0 1 0" armature="0.02" damping="0.1" frictionloss="0.4"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" contype="0" conaffinity="0"/>
          <body pos="0.3 0 0"><joint name="b" axis="0 1 0" armature="0.02" damping="0.1" frictionloss="0.4"/>
            <geom type="capsule" fromto="0 0 0 0.2 0 0" size="0.02" contype="0" conaffinity="0"/></body></body></body>
      </worldbody><actuator><position name="a" joint="a" kp="60" kv="3" forcerange="-9 9"/>
      <position name="b" joint="b" kp="20" kv="1" forcerange="-3 3"/></actuator></mujoco>"""
    m, n = mujoco.MjModel.from_xml_string(xml), 1 + len(REAL_FIELDS)
    sims, every = [CpuSim(m, n), WarpSim(m, n, "cpu", 8, 32, real=True)], torch.ones(n, dtype=torch.bool)
    for sim in sims:
        for k, name in enumerate(REAL_FIELDS):  # world 0: nominal; world k + 1: this field alone differs
            value = torch.as_tensor(getattr(m, name)).float().expand(n, *getattr(m, name).shape).clone()
            value[k + 1] = lean_quat(torch.tensor([0.0, 0.5, 0.0])) if name == "body_quat" else 0.3 * value[k + 1]
            sim.set_model(every, name, value)
        sim.set_ctrl(torch.tensor([[0.8, -0.5]]).expand(n, 2))
        sim.step(40)
    cpu, warp = (s.qpos for s in sims)
    print((warp - cpu).abs().amax(1), (warp[1:] - warp[:1]).abs().amax(1))
    assert torch.allclose(cpu, warp, atol=1e-3)
    assert ((warp[1:] - warp[:1]).abs().amax(1) > 3e-3).all()  # every field matters
    sims[0].pool.shutdown()
