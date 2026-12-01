"""Privileged teacher input and reach reward (tacfind/envs/privileged.py, the reach term of collect.py)."""

from types import SimpleNamespace

import torch
from test_collect import fake_env, make, reading

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.privileged import ACTOR_PER_SLOT, actor_priv_dim
from tacfind.networks.policy import ActorCritic


def brute_distance(p: torch.Tensor, centre: torch.Tensor, rot: torch.Tensor, half: torch.Tensor) -> torch.Tensor:
    """Distance from point p (3,) to a box by a dense grid over the box volume (independent of `closest_on_box`)."""
    u = torch.linspace(-1, 1, 41)
    grid = torch.stack(torch.meshgrid(u, u, u, indexing="ij"), -1).reshape(-1, 3) * half
    return ((grid @ rot.T + centre) - p).norm(dim=1).min()


def test_actor_input_size_and_nearest_object(cfg):
    cfg.task, cfg.actor_priv = "collect", True
    env = BinEnv(cfg, 3, history=10, device="cpu", seed=0)
    obs = env.reset()
    g = torch.Generator().manual_seed(1)
    for _ in range(5):
        obs, *_ = env.step(torch.rand(3, 28, generator=g) * 2 - 1)
    assert env.spec.actor_priv_dim == actor_priv_dim(cfg.n_slots) == 138
    x = obs["priv_actor"]
    assert x.shape == (3, 138) and torch.isfinite(x).all()
    centre, rot, half = env.geometry.boxes()
    pads = env.geometry.pads()
    tcp, tcp_rot = env.sim.site_xpos[:, env.tcp_site], env.sim.site_xmat[:, env.tcp_site]
    for i in range(3):
        avail = env.slot_valid[i] & ~env.off_table[i]
        # nearest by brute force: best thumb-finger midpoint distance to each available box
        d = torch.full((env.k,), torch.inf)
        for k in avail.nonzero()[:, 0].tolist():
            d[k] = min(brute_distance((pads[i, 0] + pads[i, f]) / 2, centre[i, k], rot[i, k], half[i, k])
                       for f in range(1, 5))
        k = int(d.argmin())
        slots = x[i, :ACTOR_PER_SLOT * cfg.n_slots].view(cfg.n_slots, ACTOR_PER_SLOT)
        assert slots[:, 0].sum() == avail.sum() and (slots[int(avail.sum()):] == 0).all()  # empty slots last, zero
        pos_tcp = tcp_rot[i].T @ (centre[i, k] - tcp[i])  # first slot = the nearest object, tcp frame
        assert torch.allclose(slots[0, 1:4] * 0.25, pos_tcp, atol=1e-5)
        assert torch.allclose(slots[0, 10:13] * 0.1, half[i, k], atol=1e-6)
        points = torch.cat([env.sim.geom_xpos[i, env.geometry.palm_geom, None], pads[i]])  # palm + 5 pads
        vec = x[i, -18:].view(6, 3) * 0.1 @ tcp_rot[i].T  # back to the base frame, m
        for p, v in zip(points, vec):  # each vector ends on the nearest box and is as long as the distance to it
            assert abs(v.norm() - brute_distance(p, centre[i, k], rot[i, k], half[i, k])) < 2e-3
            local = rot[i, k].T @ (p + v - centre[i, k])
            assert (local.abs() <= half[i, k] + 1e-4).all()
    env.sim.pool.shutdown()


def test_reach_is_zero_when_holding_and_falls_with_distance():
    env = fake_env()
    env.cfg.collect.w_reach, env.cfg.collect.reach_scale = 0.1, 0.1
    task = make(env)
    a, info = torch.zeros(2, 28), {"height": torch.full((2, 3), 0.05), "timeout": torch.zeros(2, dtype=torch.bool)}
    pays = []
    for dist in (0.0, 0.05, 0.2, torch.inf):
        rows = torch.tensor([[dist, torch.inf, torch.inf]] * 2)  # slot 0 at `dist`, nothing else on the table
        env.geometry = SimpleNamespace(grasp_distance=lambda rows=rows: rows)
        pays.append(task(reading({}), info, a, a)[2]["r/reach"][0].item())
    assert abs(pays[0] - 0.1) < 1e-6 and pays[0] > pays[1] > pays[2] > 0 and pays[3] == 0
    env.geometry = SimpleNamespace(grasp_distance=lambda: torch.zeros(2, 3))
    for _ in range(3):  # world 0 pinches slot 0 off the table: held after grab_time, then reach pays nothing
        out = task(reading({(0, 0): [0, 1]}), info, a, a)[2]
    assert out["grab"].tolist() == [True, False] and torch.allclose(out["r/reach"], torch.tensor([0.0, 0.1]))


def test_teacher_policy_takes_the_actor_input():
    pi = ActorCritic(obs_dim=24, act_dim=28, priv_dim=80, dim=16, hidden=(32,), blind=True, actor_priv_dim=138)
    z = torch.zeros(4, 16)
    dist, value = pi(torch.zeros(4, 24), z, z, z[:, 0], torch.zeros(4, 80), torch.randn(4, 138))
    assert pi.actor[0].in_features == 24 + 16 + 138 and pi.critic[0].in_features == 24 + 16 + 138 + 80
    assert dist.mean.shape == (4, 28) and value.shape == (4,)


def test_teacher_preset_acts_and_updates_on_the_same_input(tmp_path):
    """+experiment=teacher_touch_lift: the stored actor input is the one acted on (same weights -> same
    log-probabilities); novel touch and lift are paid / logged, every grab mode too; nothing is lifted at rest."""
    from test_train import make_cfg

    from tacfind.train.logger import RunLogger
    from tacfind.train.stages import parse_stages
    from tacfind.train.trainer import Trainer

    cfg = make_cfg(tmp_path, "+experiment=teacher_touch_lift", "env.render.field.enabled=false")
    assert cfg.env.actor_priv and cfg.policy.init_log_std == -1.0 and cfg.env.collect.sense_mode == "novel"
    tr = Trainer(cfg, RunLogger(cfg))
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    tr.model.set_trainable(stage.train)
    sums = tr.collect(stage, 0)
    assert {"r/new_point", "r/new_object", "r/lift", "m/held_carried_frac", "m/lifted_frac"} <= set(sums)
    assert "r/reach" not in sums and "r/success" not in sums and float(sums["r/sense"]) == float(sums["r/grab"]) == 0
    t, n = torch.arange(cfg.rollout_steps).repeat_interleave(2), torch.arange(2).repeat(cfg.rollout_steps)
    with torch.no_grad():
        w = tr.buf.window(t, n)
        p = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"], None)
        dist, _, _ = tr.model.act(w["obs_hist"], p, w["priv"], apriv=w["apriv"])
    assert w["apriv"].shape == (len(t), 138) and torch.isfinite(w["apriv"]).all()
    assert torch.allclose(dist.log_prob(tr.buf.step["action"][t, n]).sum(-1), tr.buf.step["logp"][t, n], atol=1e-3)
    tr.env.sim.pool.shutdown()
