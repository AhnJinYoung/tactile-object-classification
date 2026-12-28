"""Search starts beside an object (tacfind/envs/beside.py) on the CPU sim: where the hand is, how many, what counts."""

import math
from copy import deepcopy

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_latent_hand import REPO, write_code
from test_resume import SMALL
from test_table_height import make

from tacfind.envs.beside import Beside
from tacfind.envs.outline import cloud_outline
from tacfind.train.logger import RunLogger, rates
from tacfind.train.trainer import Trainer

SLACK = 0.01  # m: outlines as a few points each, start joints interpolated between solved lattice points


def beside_env(cfg, p=1.0, n=12, **kw):
    cfg.start.beside.enabled = True
    env = make(cfg, n=n, **kw)
    env.beside.p = p
    return env


def deepest(env) -> torch.Tensor:
    """(N,) deepest contact of the hand or an arm link with an object or the table, m."""
    c = env.sim.contacts()
    robot = env.hand_geom | env.tables.arm_geom
    g = c["geom"]
    depth = (-c["dist"]).clamp(min=0) * (c["valid"] & (robot[g[:, 0]] ^ robot[g[:, 1]]))
    return torch.zeros(env.n).scatter_reduce(0, c["world"], depth.float(), "amax")


def seen_from_above(env, i: int, body: int) -> float:
    """Horizontal distance, m, of the hand from slot body `body` in world i: both as the convex pieces they collide
    as, the distance of two pieces as their largest separation over 720 directions (< 0: they overlap)."""
    m, d = env.sim.models[i], env.sim.datas[i]
    angle = torch.arange(720) * torch.pi / 360
    along = torch.stack([angle.cos(), angle.sin()]).double()  # (2, 720)

    def ends(g: int) -> tuple[torch.Tensor, torch.Tensor]:
        k = m.geom_dataid[g]
        if k < 0:  # a primitive: its bounding circle
            c = torch.tensor(d.geom_xpos[g][:2]) @ along
            return c - m.geom_rbound[g], c + m.geom_rbound[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:][:m.mesh_vertnum[k]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        return torch.aminmax(torch.tensor(v[:, :2]) @ along, dim=0)

    hand = [ends(g) for g in env.hand_geom.nonzero()[:, 0].tolist()]
    obj = [ends(g) for g in env.obj_geom.nonzero()[:, 0].tolist() if m.geom_bodyid[g] == body]
    return min(float((lo - hi).max()) for lo, _ in obj for _, hi in hand)


def test_outline_keeps_the_space_between_the_parts():
    """An L of two bars: points in both arms' outline, none in the notch; the true distance to a disc is kept."""
    x, y = torch.meshgrid(torch.linspace(0, 0.1, 41), torch.linspace(0, 0.1, 41), indexing="ij")
    cloud = torch.stack([x, y], -1).flatten(0, 1)
    cloud = cloud[(cloud < 0.02).any(1)][None]
    out = cloud_outline(cloud, 32)[0]
    assert (torch.cdist(out, cloud[0]).amin(1) < 1e-3).all() and torch.cdist(cloud[0], out).amin(1).max() < 0.015
    a = torch.arange(200) * torch.pi / 100
    disc = 0.03 * torch.stack([a.cos(), a.sin()], -1)[None]
    for angle in (0.0, 0.8, 2.0, 4.0):
        u = torch.tensor([[math.cos(angle), math.sin(angle)]])
        t = Beside._clear_of(disc, cloud, u, torch.tensor([0.02]))
        assert abs(torch.cdist(disc[0] + t * u, cloud[0]).min() - 0.02) < 1e-4
        assert torch.cdist(disc[0] + (t + 0.05) * u, cloud[0]).min() > 0.02


def test_hand_starts_within_the_gap_and_touches_nothing(cfg):
    env, used, heights = beside_env(cfg), [], []
    rows, zone = torch.arange(env.n), env.tables
    for gap in (0.02, 0.02, 0.15, 0.15):
        env.beside.gap = gap
        env.reset()
        on = env.from_beside
        tcp, aim = env.sim.site_xpos[:, env.tcp_site], env.active[rows, env.beside.aim]
        space = torch.tensor([seen_from_above(env, i, int(env.obj_body[aim[i]])) for i in range(env.n)])
        assert (space[on] > -SLACK / 2).all() and (space[on] < gap + SLACK).all()
        assert 0.005 < space[on].median() < gap
        assert ((tcp[on, :2] - zone.centre).abs() <= zone.size / 2 + SLACK).all()
        pads = env.sim.geom_xpos[:, env.tactile.pad_geom, 2] - env.table_z
        assert (pads[on] > 0).all() and (deepest(env)[on] < 0.002).all()
        used.append(on), heights.append(env.height.clone())
    assert torch.cat(used).float().mean() > 0.5 and torch.cat(heights).std() > 0.1
    env.sim.pool.shutdown()


def test_schedule_and_share(cfg):
    env = beside_env(cfg, p=0.0, n=4)
    b = env.beside
    b.schedule(0.0)
    assert (b.p, b.gap) == pytest.approx((0.7, 0.02))
    b.schedule(0.3)
    assert (b.p, b.gap) == pytest.approx((0.4, 0.085))
    b.schedule(0.9)
    assert (b.p, b.gap) == pytest.approx((0.1, 0.15))
    pick, tilted = torch.zeros(4, dtype=torch.long), torch.zeros(4, dtype=torch.bool)
    share = {}
    for p in (0.0, 0.5, 1.0):
        b.p = p
        share[p] = torch.stack([b(pick, tilted, torch.zeros(4, 3), pick) and b.use for _ in range(200)]).float().mean()
    assert share[0.0] == 0 and share[1.0] > 0.5 and abs(share[0.5] / share[1.0] - 0.5) < 0.1
    env.sim.pool.shutdown()


def test_off_and_zero_share_change_nothing(cfg):
    old, off, idle = deepcopy(cfg), deepcopy(cfg), deepcopy(cfg)
    del old.start["beside"], old.collect["cell_speed"]  # the config of an older run
    idle.start.beside.enabled = True
    out = []
    for c in (old, off, idle):
        e, gen = make(c), torch.Generator().manual_seed(3)
        obs = [e.reset()["o"], e.sim.qpos.clone()]
        for _ in range(6):
            o, r, _, _ = e.step(torch.rand(e.n, 28, generator=gen) * 2 - 1)
            obs += [o["o"], r]
        obs += [e.reset()["o"], e.gen.get_state(), e.tables.gen.get_state()]
        assert not e.from_beside.any() and (e.beside is not None) == c.start.get("beside", {}).get("enabled", False)
        out.append(obs)
        e.sim.pool.shutdown()
    assert all(torch.equal(a, b) and torch.equal(a, c) for a, b, c in zip(*out))


def test_counted_apart_from_the_search(cfg):
    env = beside_env(cfg, n=6)
    env.reset()
    env.from_beside = torch.tensor([True, True, True, False, False, False])
    env.from_pregrasp = torch.tensor([False, False, False, False, False, True])
    assert env.from_search.tolist() == [False, False, False, True, True, False]
    env.t[:] = env.max_steps  # every episode ends with this step
    info = env.step(torch.zeros(6, 28))[3]
    assert info["c/ep_beside"].tolist() == [1, 1, 1, 0, 0, 0] and info["c/ep_search"].tolist() == [0, 0, 0, 1, 1, 0]
    assert sum(info[f"c/ep_search_{b}"].sum() for b in ("low", "mid", "high")) == 2
    ones = {k: torch.tensor(1.0) for k in ("episodes", "steps", "ret", "success", "wrong", "len", "contact",
                                           "touch_target")}
    out = rates(ones | {"c/ep_beside": torch.tensor(4.0), "c/succ_beside": torch.tensor(1.0),
                        "c/ep_search": torch.tensor(2.0), "c/succ_search": torch.tensor(1.0)})
    assert out["rollout/success_beside"] == 0.25 and out["rollout/success_search"] == 0.5
    assert "rollout/success_pregrasp" not in out
    env.sim.pool.shutdown()


def test_v39_is_v37_but_for_the_named_changes():
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        old, new = (compose("config", [f"+experiment={e}"]) for e in ("blind_human_hand_ycb", "blind_touch_stop_ycb"))
    assert new.version == "v39" and new.env.obs_groups == [*old.env.obs_groups, "tip_table"]
    changed = {"env.obs_groups": 0, "env.start.beside.enabled": True, "env.start.beside.p_start": 0.6,
               "env.collect.cell_speed": [0.15, 0.30],
               "env.collect.w_new_cell": 0.3, "env.collect.overforce_max": 250.0, "ppo.target_kl": 0.03,
               "ppo.lr_adapt": 1.5, "ppo.critic_lr": 3e-4}
    for key, value in changed.items():
        assert value == 0 or OmegaConf.select(new, key) == value
        OmegaConf.update(old, key, OmegaConf.select(new, key))
    for key in ("name", "version", "description"):
        old[key] = new[key]
    assert old == new


def test_v39_preset_trains_and_evaluates(cfg, tmp_path):
    """The preset composes, two iterations run and log the new numbers; an evaluation never starts beside an object."""
    code, small = write_code(tmp_path / "code.pt"), [o for o in SMALL if not o.startswith("+experiment")]

    def trainer(training):
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            c = compose("config", ["+experiment=blind_touch_stop_ycb", *small, f"env.hand.code.path={code}",
                                   "env.start.pregrasp.steps=2", "train.stages.collector.iters=2",
                                   f"runs_dir={tmp_path / 'runs'}"])
        log = RunLogger(c)
        return Trainer(c, log, training=training), log

    tr, log = trainer(True)
    assert tr.env.spec.obs_dim == sum(tr.env.group_sizes[g] for g in tr.cfg.env.obs_groups)
    assert tr.cfg.env.obs_groups[-2:] == ["low_point", "tip_table"] and tr.env.beside.p == 0.0
    tr.run(), tr.close()
    assert tr.env.beside.p == pytest.approx(0.6 - 0.5 * 0.5 / 0.6)
    assert {"rollout/success_beside", "rollout/success_search", "rollout/p_beside", "rollout/sweep_speed",
            "reward/new_cell"} <= set(log.records[-1])
    ev, _ = trainer(False)
    ev.env.reset()
    assert ev.env.beside.p == 0.0 and not ev.env.from_beside.any()
    ev.close()
