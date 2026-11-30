"""Physical-validity options: stiff contact preset, pad-table touch, pad force clip, staggered starts, arm force
limit (CPU reference backend)."""

import torch

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.explorer import Explorer


def run(cfg, steps=120, **opts):
    for k, v in opts.items():
        setattr(cfg, k, v)
    cfg.task = "collect"
    env = BinEnv(cfg, 3, history=30, device="cpu", seed=0)
    ex, obs, reads = Explorer(env, seed=0), env.reset(), []
    for _ in range(steps):
        obs, *_ = env.step(ex.act(obs))
        reads.append({k: env.reading[k].clone() for k in ("valid", "slot_force", "force", "force_raw")})
    env.sim.pool.shutdown()
    return env, reads


def test_stiff_preset_sets_contact_time_constants(cfg):
    cfg.contact = "stiff"
    env = BinEnv(cfg, 2, history=30, device="cpu", seed=0)
    m = env.mjm
    pads = [g for g in range(m.ngeom) if m.geom(g).name.endswith("_elastomer")]
    assert all(m.geom_solref[g, 0] == cfg.contact_stiff.pad for g in pads)
    assert m.geom_solref[m.geom("table").id, 0] == cfg.contact_stiff.rigid
    env.sim.pool.shutdown()


def test_pads_feel_the_table_only_when_enabled(cfg):
    table_only = lambda reads: sum(int((r["valid"] & (r["slot_force"].sum(-1) == 0)).sum()) for r in reads)  # noqa
    _, off = run(cfg.copy())
    _, on = run(cfg.copy(), tactile_table=True)
    assert table_only(off) == 0 and table_only(on) > 0  # the explorer's descents put fingertips on the table


def test_pad_force_clip_and_staggered_start(cfg):
    env, reads = run(cfg, steps=60, pad_force_clip=1.0, stagger_start=True)
    assert max(float(r["force"].max()) for r in reads) <= 1.0 + 1e-5
    assert max(float(r["force_raw"].max()) for r in reads) > 1.0  # the clip saturates, the raw force does not


def test_staggered_start_and_arm_compliance(cfg):
    cfg.stagger_start, cfg.arm_force_limit, cfg.task = True, 1e-6, "collect"
    env = BinEnv(cfg, 6, history=30, device="cpu", seed=0)
    env.reset()
    assert len(set(env.t.tolist())) > 1  # random episode phases
    assert (env.comply_lead > 0).all() and (env.comply_lead < 1e-6).all()  # tiny limit: tiny allowed lead
    q = env.sim.qpos[:, env.qadr].clone()
    pressing = env.hand_contact_force().norm(dim=1) > cfg.arm_force_limit
    env.step(torch.ones(env.n, 28))
    lead = (env.q_target[:, :6] - q[:, :6]).abs()
    assert torch.equal(env.arm_limited, pressing) and (lead[pressing] <= env.comply_lead + 1e-9).all()
    assert (lead[~pressing] > 1e-3).all()  # no contact: the arm moves freely (no latch)
    env.sim.pool.shutdown()
