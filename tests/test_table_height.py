"""v37: random table height per episode (envs/table_height.py): the robot base moves, the policy sees its base frame."""

import pytest
import torch

from tacfind.envs.bin_env import GROUP_SIZES, BinEnv
from tacfind.envs.ik import lattice_q
from tacfind.envs.pregrasp import PregraspBank
from tacfind.train.logger import rates

HEIGHTS = torch.tensor([-0.5, 0.0, 0.5, -0.5, 0.0, 0.5])


def make(cfg, heights=(-0.5, 0.5), n=6, **kw) -> BinEnv:
    """A collect env on the CPU with tilted and straight search starts."""
    from omegaconf import OmegaConf
    cfg.task, cfg.start.random, cfg.start.hand_posture, cfg.start.tilt_prob = "collect", True, "pinch", 0.5
    cfg.hand.coupling = "claw"
    cfg.start.pregrasp = OmegaConf.create(dict(enabled=True, steps=300, capture="touch", p_start=1.0, p_end=0.15,
                                               anneal=0.6, noise=0.0, max_table_depth=0.002, max_object_depth=0.005))
    if heights is not None:
        cfg.randomize.table_height = list(heights)
    if heights and any(heights):
        cfg.arm_range, cfg.tactile_table = [1.2, 2.1, 2.4, 2.6, 1.5, 2.0], True
        cfg.obs_groups = [*cfg.obs_groups, "low_point"]
        cfg.randomize.force_noise = 0.0  # the noise differs between worlds: compared below
    return BinEnv(cfg, n, history=10, device="cpu", seed=kw.get("seed", 0))


@pytest.fixture
def env(cfg):
    e = make(cfg)
    e.tables.draw = lambda mask: e.tables.set(mask, HEIGHTS)  # fixed heights: worlds 0-2 and 3-5 low, nominal, high
    yield e
    e.sim.pool.shutdown()


def group(env, o: torch.Tensor, name: str) -> torch.Tensor:
    at = list(env.cfg.obs_groups).index(name)
    start = sum(GROUP_SIZES[g] for g in env.cfg.obs_groups[:at])
    return o[:, start:start + GROUP_SIZES[name]]


def place(env, z: torch.Tensor) -> None:
    """Every world: no objects, the straight hand over the zone centre with its tcp at z (N,), m, in the base frame."""
    everywhere = torch.ones(env.n, dtype=torch.bool)
    env.slot_valid[:] = False
    p = torch.cat([torch.tensor(env.cfg.zone.center).expand(env.n, 2), z[:, None]], 1)
    env._set(everywhere, torch.zeros(env.n, env.k, 7), lattice_q(env.start_axes, env.start_q, p))
    env.sim.forward()


def hand_contacts(env) -> tuple[torch.Tensor, torch.Tensor]:
    """(N,) bool: the hand touches the table; the hand touches an object."""
    c = env.sim.contacts()
    g, table = c["geom"], env.mjm.geom("table").id
    hand = c["valid"] & (env.hand_geom[g[:, 0]] ^ env.hand_geom[g[:, 1]])
    on = lambda sel: torch.zeros(env.n).index_add_(0, c["world"], sel.float()) > 0  # noqa: E731
    return on(hand & (g == table).any(1)), on(hand & env.obj_geom[g].any(1))


def test_zero_range_changes_nothing(cfg):
    from copy import deepcopy
    old, new = deepcopy(cfg), deepcopy(cfg)
    del old.randomize["table_height"]  # the config of an older run
    out = []
    for c, h in ((old, None), (new, (0.0, 0.0))):
        e = make(c, h)
        gen, obs = torch.Generator().manual_seed(3), [e.reset()]
        for _ in range(12):
            obs.append(e.step(torch.rand(e.n, 28, generator=gen) * 2 - 1)[0])
        assert e.tables is None and (e.height == 0).all()
        out.append((obs, e.sim.qpos.clone()))
        e.sim.pool.shutdown()
    assert torch.equal(out[0][1], out[1][1])
    assert all(torch.equal(a[k], b[k]) for a, b in zip(out[0][0], out[1][0]) for k in a)


def test_observation_does_not_tell_the_height(env):
    env.reset()
    place(env, torch.full((env.n,), 0.8))  # above every table: no contact
    obs = env._obs(env._read(), first=torch.ones(env.n, dtype=torch.bool))
    assert torch.allclose(env.sim.xpos[:, env.tables.base, 2], -HEIGHTS)
    action = torch.zeros(env.n, 28)
    action[:, [0, 3, 8]] = 0.5
    for _ in range(5):
        assert not hand_contacts(env)[0].any()
        assert torch.allclose(obs["o"], obs["o"][:1].expand_as(obs["o"]), atol=2e-5)
        assert torch.equal(obs["pts"], torch.zeros_like(obs["pts"]))
        obs = env.step(action)[0]


def test_start_states_fit_the_table(env):
    for _ in range(5):
        env.reset()
        assert torch.equal(env.height, HEIGHTS)
        lowest = env._extent_z()[env.slot_valid]
        assert (lowest.abs() < 0.01).all()  # objects rest on the table
        table, obj = hand_contacts(env)
        assert not (table | obj).any() and not env.tables.arm_on_table(0.0).any()
        pads = env.geometry.pads()[..., 2] - env.table_z
        assert (pads > 0).all() and (env.sim.site_xpos[:, env.tcp_site, 2] <= env.tables.top + 0.01).all()


def test_priv_and_tcp_in_base_frame(env):
    env.reset()
    obs = env._obs(env._read(), first=torch.zeros(env.n, dtype=torch.bool))
    info, _ = env._labels(env.reading)
    tcp = group(env, obs["o"], "tcp_pose")[:, :3] * 0.25 + env.tcp_home  # base frame, m
    at = tcp[:, None] + info["priv"].view(env.n, -1, 10)[:, :env.k, :3] * 0.25
    world = env.sim.xpos[torch.arange(env.n)[:, None], env.obj_body[env.active]]
    want = world + torch.stack([HEIGHTS * 0, HEIGHTS * 0, HEIGHTS], 1)[:, None]
    assert torch.allclose(at[env.slot_valid], want[env.slot_valid], atol=1e-5)


def test_pregrasp_keeps_its_height(cfg):
    env = make(cfg, n=8)
    stats = PregraspBank(env, env.cfg.start.pregrasp).build()
    st = env.pregrasp.state
    assert stats["kept"] > 3 and st["table"].std() > 0.1
    env.reset()
    used = env.from_pregrasp
    arm = env.sim.qpos[:, env.qadr[:6]]
    k = (arm[:, None] - st["arm"][None]).abs().amax(-1).argmin(1)  # the stored state of each world
    assert used.any() and torch.allclose(env.height[used], st["table"][k][used])
    assert torch.allclose(env.sim.xpos[used, env.tables.base, 2], -env.height[used])
    assert hand_contacts(env)[1][used].all()  # the hand still touches the object
    env.sim.pool.shutdown()


def test_low_point(env):
    env.reset()
    place(env, HEIGHTS + 0.3)
    low = lambda first=False: env.low_point(torch.full((env.n,), first))[:, 0]  # noqa: E731
    assert (low(True) == 0).all()
    place(env, HEIGHTS + 0.25)
    assert (low() == 0).all()  # a new lowest point
    place(env, HEIGHTS + 0.30)
    assert torch.allclose(low(), torch.full((env.n,), 0.05 / 0.25), atol=0.02)  # 5 cm up again
    assert (low(True) == 0).all()  # a new episode forgets it


def test_pads_feel_the_table_and_rewards_do_not(env):
    env.reset()
    place(env, HEIGHTS + env.cfg.explorer.descend_min_z - 0.004)  # fingertips pressed on each world's table
    r = env._read()
    assert hand_contacts(env)[0].all() and r["valid"].any(1).all()
    assert (r["slot_force"] == 0).all() and (r["slot"] == -1).all()
    pts = env._obs(r, first=torch.zeros(env.n, dtype=torch.bool))["pts"]
    z = (pts[..., 2] - HEIGHTS[:, None]) * r["valid"]  # contact points relative to each table's top, base frame
    assert (z.abs() < 0.03).all() and torch.allclose(z, z[1:2].expand_as(z), atol=5e-3)
    info = env.step(torch.zeros(env.n, 28))[3]
    assert not info["sense"].any() and (info["touched"] == -1).all() and not info["grab"].any()
    assert all((info[k] == 0).all() for k in ("r/sense", "r/grab", "r/lift"))


def test_heights_cover_the_range_and_bands_are_counted(cfg):
    env, seen = make(cfg), []
    for _ in range(40):
        env.reset()
        seen.append(env.height.clone())
    h = torch.cat(seen)
    assert h.min() < -0.45 and h.max() > 0.45 and h.abs().max() <= 0.5 and abs(float(h.mean())) < 0.08
    env.tables.value = HEIGHTS
    every = torch.ones(env.n, dtype=torch.bool)
    counts = {k: v.sum() for k, v in env.tables.counts(every, HEIGHTS > 0).items()}
    s = {k: torch.tensor(1.0) for k in ("episodes", "steps", "ret", "success", "wrong", "len", "contact",
                                         "touch_target")} | counts
    out = rates(s)
    assert [float(out[f"rollout/success_search_{b}"]) for b in ("low", "mid", "high")] == [0.0, 0.0, 1.0]
    env.sim.pool.shutdown()


def test_moving_the_robot_equals_moving_the_table(env):
    """Same joint motion into the table: world 2 (robot base 0.5 m down) and world 1 with its table 0.5 m up instead."""
    env.reset()
    place(env, HEIGHTS + 0.12)
    everywhere, geom = torch.ones(env.n, dtype=torch.bool), torch.tensor(env.mjm.geom_pos, dtype=torch.float32)
    pos = torch.stack([torch.as_tensor(m.geom_pos, dtype=torch.float32) for m in env.sim.models])
    pos[1, env.mjm.geom("table").id, 2] = geom[env.mjm.geom("table").id, 2] + 0.5
    env.sim.set_model(everywhere, "geom_pos", pos)
    q0, q1 = (lattice_q(env.start_axes, env.start_q, torch.tensor([[*env.cfg.zone.center, z]])) for z in (0.62, 0.55))
    env.sim.set_state(everywhere, env.sim.qpos.clone().index_copy(1, env.qadr[:6], q0.expand(env.n, 6)),
                      env.sim.qvel * 0)
    force = []
    for k in range(12):
        env.sim.set_ctrl(torch.cat([torch.lerp(q0, q1, min(k / 8, 1.0)).expand(env.n, 6), env.q_target[:, 6:]], 1))
        env.sim.step(25)
        force.append(env.flange_force()[[1, 2]])
    force = torch.stack(force)
    assert force[-1].norm(dim=-1).min() > 5.0 and force[0].norm(dim=-1).max() < 2.0  # free, then pressed
    assert torch.allclose(force[:, 0], force[:, 1], rtol=1e-3, atol=0.05)
