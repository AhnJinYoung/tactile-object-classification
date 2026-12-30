"""The seated G1 in `BinEnv` (configs/robot/g1_revo2.yaml): sizes, hand parts, start poses, push limit, observation."""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.explorer import scripted
from tacfind.envs.packing import throw
from tacfind.envs.table_touch import FLAT, RISE
from test_beside import deepest, seen_from_above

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
    ex, obs = scripted(env), env.reset()
    touched, planned = torch.zeros(N, dtype=torch.bool), []
    for _ in range(120):
        obs, _, _, info = env.step(ex.act(obs))
        assert not info["c/left_end"].any()
        touched |= info["sense"]
        planned.append(ex.pull.float().mean())
    assert torch.stack(planned).mean() > 0.4 and touched.float().mean() > 0.3


def test_starts_beside_an_object(env):
    """The hand stands where its hand pose says, with that pose's aperture, the drawn gap away, and touches nothing."""
    b, rows, used = env.beside, torch.arange(N), []
    try:
        for gap in (0.02, 0.02, 0.15):
            b.p, b.gap = 1.0, gap
            env.reset()
            on, body = env.from_beside, env.obj_body[env.active[rows, b.aim]]
            space = torch.tensor([seen_from_above(env, i, int(body[i])) for i in range(N)])[on]
            assert (space > 0).all() and (space < gap + 0.01).all()
            rot = env.turn_to_base(env.sim.site_xmat[:, env.tcp_site].mT).mT
            assert (rot - b.rot[b.wrist])[on].abs().max() < 0.02
            assert torch.allclose(env.sim.qpos[:, env.qadr[7:]][on], b.posture[b.wrist][on], atol=1e-5)
            assert (deepest(env)[on] < 0.002).all()
            used.append(on)
    finally:
        b.p = 0.0
    assert torch.cat(used).float().mean() > 0.4
    env.reset()
    assert not env.from_beside.any()


def test_tip_table_is_what_the_robot_can_know(env):
    """Heights of the measured contact points above the lowest measured point, robot's base frame, of felt pads only."""
    env.reset()
    ref = env.table_touch.ref.clone()
    obs, *_ = env.step(torch.zeros(N, 13))
    seen, (pts, felt) = groups(env, obs["o"])["tip_table"], env.pressure.points()
    going = ~obs["first"]
    assert (env.table_touch.ref <= ref)[going].all() and (seen[:, 5:] * ~felt == 0).all()
    want = ((pts[..., 2] - env.table_touch.ref[:, None]) / RISE).clamp(0, 3) * felt
    assert torch.allclose(seen[:, 5:], want, atol=1e-4)
    pads = env.sim.geom_xpos[:, env.tactile.pad_geom] + 0.004  # measured, not the simulator's
    low = env.to_base(pads)[..., 2].amin(1)
    pts, felt = torch.zeros(N, 5, 7), torch.zeros(N, 5, dtype=torch.bool)
    felt[:, :3] = True
    pts[..., 2] = low[:, None] + torch.tensor([0.0, FLAT + 0.002, 3 * RISE, 0.0, 0.0])
    out = env.table_touch.sensed(pts, felt, pads, torch.ones(N, dtype=torch.bool))
    assert (out[:, :5] == torch.tensor([1.0, 0, 0, 0, 0])).all()
    assert torch.allclose(out[:, 5:], torch.tensor([0.0, 0.6, 3.0, 0, 0]).expand(N, 5), atol=1e-3)


def test_v38_has_v39s_changes_but_its_own_update_size():
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        new, v39 = (compose("config", overrides=[f"+experiment={e}"]) for e in (
            "blind_g1_revo2_ycb", "blind_touch_stop_ycb"))
    assert new.version == "v38" and new.env.start.beside == v39.env.start.beside
    assert all(new.env.collect[k] == v39.env.collect[k] for k in ("cell_speed", "w_new_cell"))
    assert new.env.obs_groups[-1] == "tip_table" and new.ppo.target_kl == 0.02
    assert (new.ppo.max_kl, new.ppo.lr_adapt) == (0.2, 1.5)


def test_v43_is_v38_with_v42s_reward():
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        new, v38, v42 = (compose("config", overrides=[f"+experiment={e}"]) for e in (
            "blind_g1_feel_then_grip_ycb", "blind_g1_revo2_ycb", "blind_feel_then_grip_ycb"))
    a, b, c = new.env.collect, v38.env.collect, v42.env.collect
    changed = ("after", "w_first_touch", "w_new_point", "novel_cap", "thumb_point_scale", "point_speed", "w_off", "clamp")
    assert all(a[k] == c[k] for k in changed) and a.w_off == -30 and a.posture is None
    assert all(a[k] == b[k] for k in b if k not in (*changed, "grip"))  # the rest is the G1's own
    assert (a.grip.tight, a.grip.best, a.grip.force_cap) == (0.15, True, 13.5)
    assert new.history == v38.history == 30 and new.touch_encoder == v42.touch_encoder and new.init_from is None
    assert new.train.stages.collector == v42.train.stages.collector and new.ppo == v38.ppo
    assert new.env.start.beside == v42.env.start.beside and new.env.start.pregrasp.anneal == 0.6
    assert new.env.randomize.real.enabled and new.env.randomize.table_height == v38.env.randomize.table_height


def test_v43_steps():
    with initialize_config_dir(str(ROOT / "configs"), version_base=None):
        cfg = compose("config", overrides=["+experiment=blind_g1_feel_then_grip_ycb", "env.sim=cpu", "env.n_threads=4",
                                           "env.bank_size=8", "env.start.pose.count=256", "env.start.pregrasp.enabled=false"])
    env, gen = BinEnv(cfg.env, 8, history=4, device="cpu", seed=0), torch.Generator().manual_seed(1)
    env.reset()
    for _ in range(30):
        o, reward, _, info = env.step(torch.rand(8, 13, generator=gen) * 2 - 1)
        assert reward.isfinite().all() and o["o"].isfinite().all() and (info["r/grip"] >= 0).all()
    assert {"r/off", "r/follow", "r/wrap", "r/fast", "c/off_table", "c/lift_tight"} <= set(info)
    env.sim.pool.shutdown()
