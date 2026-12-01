"""Structured blind policy (v7): touch memory, arm Jacobian and action map, gate / heads, belief and grasp labels,
the teacher, and rollout / update consistency with every switch on and each one off."""

import sys
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from tacfind.control.arm import ArmJacobian, dls_inverse
from tacfind.control.mapping import ActionMap
from tacfind.envs.bin_env import BinEnv
from tacfind.envs.memory import TouchMemory
from tacfind.networks.structured import StructuredPolicy
from tacfind.train import structured_loss as aux
from tacfind.train.rollout import future_flag

sys.path.insert(0, str(Path(__file__).parent))
SYN = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs" / "policy" / "structured.yaml").policy.synergies


def fake_memory_env(k: int = 3):
    """One world, a 1 m zone at the origin, tcp at (0.1, 0, 0.2) turned 90 deg about z."""
    rot = torch.tensor([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    sim = SimpleNamespace(site_xpos=torch.tensor([[[0.1, 0, 0.2]]]), site_xmat=rot[None, None],
                          geom_xpos=torch.full((1, 5, 3), 0.5))
    cfg = SimpleNamespace(memory=SimpleNamespace(k=k, merge_radius=0.01, hand_frame=True),
                          zone=SimpleNamespace(center=[0.0, 0.0], size=[0.9, 0.9]), table=SimpleNamespace(top_z=0.0),
                          collect=SimpleNamespace(cell_size=0.05, cell_height=0.02), timestep=0.002, substeps=25,
                          timeout=15.0)
    return SimpleNamespace(cfg=cfg, n=1, device=torch.device("cpu"), sim=sim, tcp_site=0, table_z=0.0,
                           tactile=SimpleNamespace(pad_geom=torch.arange(5)))


def touch(point, pad: int = 1) -> dict:
    """A reading where `pad` touches an object at `point` (base frame)."""
    r = {"valid": torch.zeros(1, 5, dtype=torch.bool), "slot_force": torch.zeros(1, 5, 2),
         "point_base": torch.zeros(1, 5, 3), "normal_base": torch.zeros(1, 5, 3), "force": torch.zeros(1, 5)}
    r["valid"][0, pad], r["slot_force"][0, pad, 0], r["force"][0, pad] = True, 1.0, 2.0
    r["point_base"][0, pad], r["normal_base"][0, pad] = torch.tensor(point), torch.tensor([0.0, 0, 1])
    return r


def test_memory_merge_replace_reset_and_hand_frame():
    env = fake_memory_env(k=3)
    mem = TouchMemory(env)
    for t, p in enumerate([[0.0, 0, 0.01], [0.1, 0, 0.01], [0.005, 0, 0.01]]):  # the third merges into the first
        mem.update(touch(p), torch.tensor([t]))
    assert mem.valid.sum() == 2 and torch.allclose(mem.point[0, 0], torch.tensor([0.005, 0, 0.01]))
    for t, p in enumerate([[0.2, 0, 0.01], [0.3, 0, 0.01]], start=3):  # full: the oldest (slot 1, t=1) goes
        mem.update(touch(p), torch.tensor([t]))
    assert mem.valid.all() and torch.allclose(mem.point[0, 1], torch.tensor([0.3, 0, 0.01]))
    events, valid, grid = mem.view(torch.tensor([5]))
    rot, tcp = env.sim.site_xmat[0, 0], env.sim.site_xpos[0, 0]
    assert torch.allclose(events[0, 0, :3] * 0.1, rot.T @ (mem.point[0, 0] - tcp), atol=1e-6)  # tcp frame
    assert torch.allclose(events[0, 0, 3:6], rot.T @ torch.tensor([0.0, 0, 1]))
    assert events[0, 0, 8] == 1 and torch.isclose(events[0, 0, -1], torch.tensor(3 * 0.05 / 15))  # finger, age
    assert grid.shape == (1, 3, 20, 20) and grid[0, 1].sum() >= 1 and grid[0, 2].sum() == 1  # contact cells, tcp
    mem.reset(torch.tensor([True]))
    assert not mem.valid.any() and not mem.cells.any()


@pytest.fixture
def env(cfg):
    cfg.task_space = True
    e = BinEnv(cfg, 1, history=10, device="cpu", seed=0)
    e.reset()
    yield e
    e.sim.pool.shutdown()


def test_jacobian_matches_mujoco_and_round_trip(env):
    m, d = env.mjm, mujoco.MjData(env.mjm)
    d.qpos[:] = env.sim.qpos[0].numpy()
    d.qpos[env.qadr[:6].numpy()] += np.array([0.1, -0.2, 0.15, 0.1, -0.1, 0.2])  # away from home
    mujoco.mj_kinematics(m, d), mujoco.mj_comPos(m, d)
    sim = SimpleNamespace(**{f: torch.tensor(getattr(d, f), dtype=torch.float32)[None]
                             for f in ("xpos", "xmat", "site_xpos", "site_xmat")})
    sim.xmat, sim.site_xmat = sim.xmat.view(1, -1, 3, 3), sim.site_xmat.view(1, -1, 3, 3)
    jac = env.arm_jac(sim)[0]
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, env.tcp_site)
    cols, rot = env.vadr[:6].numpy(), d.site_xmat[env.tcp_site].reshape(3, 3)
    assert np.allclose(jac[:3].numpy(), jp[:, cols], atol=1e-5)
    assert np.allclose(jac[3:].numpy(), rot.T @ jr[:, cols], atol=1e-5)
    twist = torch.tensor([0.004, -0.003, 0.005, 0.01, -0.02, 0.015])  # m and rad: one small control step
    dq = (dls_inverse(jac[None], 0.02)[0] @ twist).double().numpy()
    p0, r0 = d.site_xpos[env.tcp_site].copy(), rot.copy()
    d.qpos[env.qadr[:6].numpy()] += dq
    mujoco.mj_kinematics(m, d)
    r1 = d.site_xmat[env.tcp_site].reshape(3, 3)
    assert np.allclose(d.site_xpos[env.tcp_site] - p0, twist[:3].numpy(), atol=3e-4)
    w = r0.T @ r1  # rotation in the tcp frame ~ I + [w]x
    assert np.allclose([w[2, 1], w[0, 2], w[1, 0]], twist[3:].numpy(), atol=1e-3)


def test_synergies_close_and_shapes():
    amap = ActionMap(True, True, dict(SYN), 0.2, 0.01, 0.05, 0.03)
    assert amap.dim == 32
    u = torch.zeros(2, 32)
    u[:, 6] = 1.0  # "close"
    a = amap(u, torch.eye(6).expand(2, 6, 6))
    assert a.shape == (2, 28) and (a[:, :6] == 0).all()
    flex = [6, 8, 11, 15, 19, 24]  # thumb CMC_FE, MCP_FE and the four MCP_FE (env action order: arm first)
    assert (a[:, flex] > 0).all() and (a[:, [7, 9, 12, 16, 20, 25]] == 0).all()  # flexion only, no spread
    plain = ActionMap(False, False, dict(SYN), 0.2, 0.01, 0.05, 0.03)
    x = torch.randn(3, 28)
    assert plain.dim == 28 and torch.equal(plain(x, None), x)


def small_policy(**kw) -> StructuredPolicy:
    flags = dict(memory=True, task_space=True, synergy=True, gate=True, belief=True) | kw
    return StructuredPolicy(obs_dim=12, act_dim=28, priv_dim=4, dim=8, hidden=(32, 32), init_log_std=-1.0,
                            actor_priv_dim=6, mem_spec=(5, 13, (3, 6, 7)), synergies=dict(SYN), **flags)


def policy_inputs(b: int = 4) -> dict:
    return dict(obs=torch.randn(b, 12), z_touch=torch.randn(b, 8), z_diff=None, conf=None, priv=torch.randn(b, 4),
                apriv=torch.randn(b, 6), mem=torch.randn(b, 5, 13), mem_valid=torch.rand(b, 5) > 0.3,
                grid=torch.rand(b, 3, 6, 7))


def test_gate_sums_to_one_and_every_head_learns():
    pi = small_policy()
    dist, value, out = pi(**policy_inputs())
    assert torch.allclose(out["gate"].sum(1), torch.ones(4)) and dist.mean.shape == (4, 32) and value.shape == (4,)
    dist.mean.square().sum().backward()
    assert all(h[0].weight.grad.abs().sum() > 0 for h in pi.heads) and pi.gate[0].weight.grad.abs().sum() > 0
    assert pi.belief[0].weight.grad is None  # the belief enters the heads detached: PPO never reaches it
    assert all(t.is_contiguous() for t in pi.state_dict().values())  # the multi-GPU broadcast needs it


def test_belief_and_reach_labels_match_the_privileged_state(cfg):
    cfg.task, cfg.actor_priv = "collect", True
    e = BinEnv(cfg, 3, history=10, device="cpu", seed=0)
    obs = e.reset()
    for _ in range(3):
        obs, *_ = e.step(torch.zeros(3, 28))
    ap = obs["priv_actor"]
    centre, rot, half = e.geometry.boxes()
    k = e.geometry.grasp_distance().argmin(1)
    tcp, tr = e.sim.site_xpos[:, e.tcp_site], e.sim.site_xmat[:, e.tcp_site]
    for i in range(3):
        assert torch.allclose(ap[i, 1:4] * 0.25, tr[i].T @ (centre[i, k[i]] - tcp[i]), atol=1e-5)
        assert torch.allclose(ap[i, 10:13] * 0.1, half[i, k[i]], atol=1e-6)
    pts = torch.cat([e.sim.geom_xpos[:, e.geometry.palm_geom, None], e.geometry.pads()], 1)
    from tacfind.envs.privileged import closest_on_box
    pick = lambda x: x[torch.arange(3), k][:, None]  # noqa: E731
    d = (closest_on_box(pts, pick(centre), pick(rot), pick(half))[:, :, 0] - pts).norm(dim=-1).amin(1)
    assert torch.allclose(aux.hand_distance(ap), d, atol=1e-5)
    e.sim.pool.shutdown()


def test_grasp_labels_on_a_constructed_rollout():
    flag = torch.tensor([[0], [0], [0], [1], [0], [0]], dtype=torch.bool)  # carried after step 3
    done = torch.tensor([[0], [1], [0], [0], [0], [0]], dtype=torch.bool)  # an episode ended at step 1
    label, known = future_flag(flag, done, horizon=3)
    assert label[:, 0].tolist() == [False, False, True, True, False, False]  # step 0, 1: other episode
    assert known[:, 0].tolist() == [True, True, True, True, False, False]  # steps 4, 5: future beyond the rollout


@pytest.fixture
def teacher_ckpt(tmp_path):
    """A v5-preset model saved like a run directory (config.yaml + ckpt/last.pt): stands in for the real teacher."""
    from test_train import make_cfg

    from tacfind.networks.model import TacFind
    from tacfind.spec import EnvSpec
    cfg = make_cfg(tmp_path, "+experiment=teacher_touch_lift")
    model = TacFind(cfg, EnvSpec(obs_dim=192, priv_dim=80, actor_priv_dim=138)).eval()
    run = tmp_path / "teacher"
    (run / "ckpt").mkdir(parents=True)
    OmegaConf.save(cfg, run / "config.yaml")
    torch.save({"model": model.state_dict()}, run / "ckpt" / "last.pt")
    return run / "ckpt" / "last.pt", model


def test_teacher_matches_the_policy_it_loads(teacher_ckpt):
    from tacfind.networks.model import Percept
    from tacfind.spec import EnvSpec
    from tacfind.train.teacher import Teacher
    path, model = teacher_ckpt
    teacher = Teacher(path, EnvSpec(obs_dim=192, priv_dim=80, actor_priv_dim=138), "cpu")
    obs, mask, priv, apriv = torch.randn(3, 30, 192), torch.ones(3, 30, dtype=torch.bool), torch.randn(3, 80), \
        torch.randn(3, 138)
    h = teacher.history  # the teacher reads its own history length (the last h steps of the student's window)
    z = model.touch_encoder(obs[:, -h:], mask[:, -h:])
    zero = torch.zeros_like(z)
    own = model.act(obs, Percept(z, zero, zero[:, 0], zero), priv, apriv=apriv)[0].mean
    assert torch.allclose(teacher.action(obs, mask, priv, apriv), own, atol=1e-6)


def run_structured(tmp_path, ckpt, *overrides):
    """Two iterations (collect + update) of the v7 preset on the CPU; returns the trainer and the update terms."""
    from test_train import make_cfg

    from tacfind.train.logger import RunLogger
    from tacfind.train.stages import parse_stages
    from tacfind.train.trainer import Trainer
    cfg = make_cfg(tmp_path, "+experiment=structured_touch_lift", "rollout_steps=12",
                   f"policy.aux.imitate.ckpt={ckpt}", "policy.aux.imitate.dist=10.0", *overrides)
    tr = Trainer(cfg, RunLogger(cfg))
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    params = tr.model.set_trainable(stage.train)
    opt = torch.optim.Adam(params, lr=3e-4)
    for it in range(2):
        tr.collect(stage, it)
        terms = tr.update(stage, opt, params)
    return tr, terms


def test_rollout_update_consistency_every_switch_on(tmp_path, teacher_ckpt):
    from tacfind.networks.model import Percept
    from tacfind.train.stages import parse_stages
    tr, terms = run_structured(tmp_path, teacher_ckpt[0])
    for k in ("loss/policy", "loss/belief", "loss/grasp", "loss/imitate", "gate/w_search", "gate/switch_rate"):
        assert torch.isfinite(torch.as_tensor(terms[k])), k
    assert terms["imitate/active_frac"] > 0 and terms["imitate/weight"] > 0
    tr.collect(parse_stages(tr.cfg.train, tr.model, tr.cfg.optim)[0], 2)  # a fresh rollout, updated weights
    T = tr.cfg.rollout_steps
    t, n = torch.arange(T).repeat_interleave(2), torch.arange(2).repeat(T)
    with torch.no_grad():
        w = tr.buf.window(t, n)
        z = tr.model.touch_encoder(w["obs_hist"], w["hist_mask"])
        zero = torch.zeros_like(z)
        dist, _, _ = tr.model.act(w["obs_hist"], Percept(z, zero, zero[:, 0], zero), w["priv"], apriv=w["apriv"],
                                  extra=tr._extra(w))
    st = tr.buf.step
    assert torch.allclose(dist.log_prob(st["action"][t, n]).sum(-1), st["logp"][t, n], atol=1e-3)
    mapped = tr.model.policy.env_action(st["action"][t, n], w["jinv"])
    assert torch.allclose(mapped, st["env_action"][t, n], atol=1e-5)
    tr.env.sim.pool.shutdown()


@pytest.mark.parametrize("flag", ["memory", "hand_frame", "task_space", "synergy", "gate", "belief", "distill"])
def test_each_switch_off_still_runs(tmp_path, teacher_ckpt, flag):
    tr, terms = run_structured(tmp_path, teacher_ckpt[0], f"policy.{flag}=false")
    assert all(torch.isfinite(torch.as_tensor(v)) for k, v in terms.items() if k.startswith(("loss/", "ppo/")))
    tr.env.sim.pool.shutdown()
