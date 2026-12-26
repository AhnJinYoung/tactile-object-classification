"""The seated G1 in `BinEnv` (configs/robot/g1_revo2.yaml): sizes, hand parts, start poses, push limit, observation."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.packing import throw
from tacfind.envs.reach_grasp import ReachGrasp

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "third_party/revo2_description").exists(), reason="G1 assets not fetched")
N = 24


@pytest.fixture(scope="module")
def env():
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        cfg = compose("config", overrides=["+experiment=blind_g1_revo2_ycb", "env.sim=cpu", "env.n_threads=4",
                                           f"env.bank_size={N}", "env.start.pose.count=1024"])
    env = BinEnv(cfg.env, N, history=4, device="cpu", seed=0)
    yield env
    env.sim.pool.shutdown()


def groups(env, o):
    return dict(zip(env.cfg.obs_groups, o.split([env.group_sizes[g] for g in env.cfg.obs_groups], 1)))


def test_sizes_and_hand_parts(env):
    assert (env.n_arm, env.n_hand, env.spec.act_dim) == (7, 6, 13)
    links = {env.mjm.body(int(b)).name for b in env.mjm.geom_bodyid[env.hand_geom.numpy()]}
    assert all(n.startswith("hand/right_") for n in links)  # not the idle left hand
    assert sorted(set(env.digit_of_geom[env.hand_geom].tolist())) == [-1, 0, 1, 2, 3, 4]


def test_followers_keep_their_ratio(env):
    env.reset()
    env.step(torch.rand(N, 13) * 2 - 1)
    q = env.sim.qpos
    assert torch.allclose(q[:, env.follow_qadr], env.follow_ratio * q[:, env.follow_motor], atol=0.03)


def test_starts_are_free_at_every_height(env):
    """No contact of arm or hand with the table or an object, and the hand inside the search space or just above it."""
    for h in (env.tables.lo, 0.0, env.tables.hi):
        draw, env.tables.draw = env.tables.draw, lambda mask: env.tables.set(mask, torch.full((N,), h))
        env.reset()
        env.tables.draw = draw
        c = env.sim.contacts()
        g = c["geom"]
        robot = env.hand_geom | env.tables.arm_geom
        assert not (c["valid"] & (robot[g[:, 0]] ^ robot[g[:, 1]]) & (env.env_geom[g].any(1))).any()
        assert env.task.novelty.away(env.cfg.collect.away_height).max() < env.cfg.collect.away_end - 0.1


def test_push_stays_near_the_limit(env):
    """Largest force at the tcp, over directions, that the arm's leads and motor limits can hold up at the start poses."""
    env.reset()
    sim, site = env.sim, env.tcp_site
    joints = env.mjm.actuator_trnid[:7, 0]
    axis = torch.einsum("njab,jb->nja", sim.xmat[:, env.mjm.jnt_bodyid[joints]],
                        torch.tensor(env.mjm.jnt_axis[joints], dtype=torch.float32))
    jac = torch.cross(axis, sim.site_xpos[:, site, None] - sim.xpos[:, env.mjm.jnt_bodyid[joints]], dim=-1)  # (N, 7, 3)
    torque = torch.minimum(torch.tensor(env.mjm.actuator_gainprm[:7, 0]).float() * env.comply_lead, env.arm_limit)
    d = torch.nn.functional.normalize(torch.randn(500, 3, generator=torch.Generator().manual_seed(0)), dim=1)
    push = (torque[None, :, None] / (jac @ d.T).abs().clamp(min=1e-6)).amin(1)  # (N, D) N
    print("push, N: median", push.median().item(), "99 %", push.quantile(0.99).item(), "largest", push.max().item())
    assert push.median() < 1.2 * env.cfg.arm_force_limit


def test_observation_is_what_the_robot_can_measure(env):
    env.reset()
    for _ in range(5):
        obs, *_ = env.step(torch.zeros(N, 13))
    seen = groups(env, obs["o"])
    assert not {"tcp_wrench", "tip_wrench", "tip_point", "tip_normal", "tip_force"} & set(seen)
    q = env.sim.qpos[:, env.qadr]
    read = seen["arm_q"] * env.q_scale[:7] + env.q_mid[:7]
    off = (read - q[:, :7]).abs()
    assert 1e-4 < off.mean() < 0.05  # the measured angle, not the simulator's
    p = torch.expm1(2 * seen["touch"]) * 0.1  # N
    total = torch.expm1(2 * seen["touch_sum"]) * 0.1
    assert torch.allclose(p.sum(1), total.sum(1), atol=1e-2)
    assert torch.equal(seen["tip_contact"].bool(), obs["pts_valid"])
    assert (obs["pts"][~obs["pts_valid"]] == 0).all()


def test_touch_points_lie_on_the_pads(env):
    """A pressed point is reported where that pad is, with its outward normal, in the robot's base frame."""
    env.reset()
    env.pressure.taxels.read = lambda sim, contacts: torch.nn.functional.one_hot(torch.tensor([4, 13]), 91).sum(0).expand(
        N, 91).float()
    try:
        env.pressure.read(env._proprio(torch.zeros(N, dtype=torch.bool)))
    finally:
        del env.pressure.taxels.read
    pts, felt = env.pressure.points()
    assert felt[:, :2].all() and not felt[:, 2:].any()
    pads = env.to_base(env.sim.geom_xpos[:, env.tactile.pad_geom])
    assert (pts[:, :2, :3] - pads[:, :2]).norm(dim=-1).max() < 0.03
    assert torch.allclose(pts[:, :2, 3:6].norm(dim=-1), torch.ones(N, 2), atol=5e-3)  # first-order reading errors


def test_thrown_objects_keep_apart(env):
    env.slot_valid[:] = torch.arange(env.k) < 3
    xy, z, quat, valid = throw(env)
    cloud = env.clouds[env.lib_of(env.active), :, :3]
    w, v = quat[..., None, :1], quat[..., None, 1:].expand_as(cloud)
    cloud = cloud + 2 * torch.cross(v, torch.cross(v, cloud, dim=-1) + w * cloud, dim=-1)
    gap = torch.cdist(xy, xy) - 1e3 * torch.eye(env.k).neg()
    radius = cloud[..., :2].norm(dim=-1).amax(-1)
    both = valid[:, None] & valid[:, :, None]
    assert (gap - radius[:, None] - radius[:, :, None])[both].min() >= env.cfg.objects.packing_gap - 1e-5
    assert ((cloud[..., 2].amin(-1) + z)[valid] > env.table_z).all()  # nothing starts inside the table
    assert (valid.sum(1) <= 3).all() and valid.any(1).all()


def test_scripted_grasps_reach_and_are_never_cut_off(env):
    """Most plans are reachable, the hand gets to objects, and no cycle (lift included) ends for leaving the zone."""
    types = {k: g for k, g in vars(env.cfg.start.pregrasp.types).items() if g}
    ex, obs = ReachGrasp(env, 0, types), env.reset()
    touched, planned = torch.zeros(N, dtype=torch.bool), []
    for _ in range(120):
        obs, _, _, info = env.step(ex.act(obs))
        assert not info["c/left_end"].any()
        touched |= info["sense"]
        planned.append(ex.pull.float().mean())
    assert torch.stack(planned).mean() > 0.4 and touched.float().mean() > 0.3
