"""Hand code actions (tacfind/control/latent_hand.py, `env.hand.mode: code`) in a small CPU env with an untrained code."""

import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from tacfind.control.latent_hand import FILE, use_run_code
from tacfind.envs.bin_env import GROUP_SIZES, BinEnv
from tacfind.envs.explorer import Explorer

REPO = Path(__file__).resolve().parents[1]
D, ACT = 10, 38


class StubCode:
    """Stand-in with the API of `tacfind.human.hand_code.HandCode`, for a tree without that module."""

    def __init__(self, lo, hi, names, dim=D):
        self.lo, self.hi, self.names, self.dim = lo, hi, names, dim
        self.basis = torch.linalg.qr(torch.randn(len(lo), dim))[0]

    def encode(self, q):
        return torch.logit((q - self.lo) / (self.hi - self.lo), 0.02) @ self.basis

    def decode(self, z):
        return self.lo + (self.hi - self.lo) * torch.sigmoid(z @ self.basis.T)

    def save(self, path):
        torch.save(vars(self), path)

    @classmethod
    def load(cls, path, device="cpu"):
        out = cls.__new__(cls)
        vars(out).update(torch.load(path, map_location=device))
        return out


def write_code(path: Path) -> str:
    """An untrained hand code file for the scene's hand; installs the stand-in class when the real one is missing."""
    try:
        from tacfind.human.hand_code import HandCode
    except ImportError:
        package, module = ModuleType("tacfind.human"), ModuleType("tacfind.human.hand_code")
        package.__path__, module.HandCode, HandCode = [], StubCode, StubCode
        sys.modules |= {"tacfind.human": package, "tacfind.human.hand_code": module}
    from tacfind.envs.bin_env import plain
    from tacfind.envs.scene import build_scene
    cfg = plain(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"))
    m = build_scene(cfg, REPO / cfg.assets, [])
    jnt = m.actuator_trnid[6:, 0]
    lo, hi = (torch.tensor(v, dtype=torch.float32) for v in m.jnt_range[jnt].T)
    torch.manual_seed(0)
    HandCode(lo, hi, [m.joint(int(j)).name for j in jnt]).save(path)
    return str(path)


def make_env(cfg, tmp_path, n=3, **hand):
    cfg = cfg.copy()
    cfg.task, cfg.obs_groups = "collect", [*GROUP_SIZES, "hand_code"]
    cfg.hand = OmegaConf.merge(cfg.hand, {"mode": "code", "code": {"path": write_code(tmp_path / FILE)}}, hand)
    return BinEnv(cfg, n, history=5, device="cpu", seed=0)


def desired(env):
    return env.latent.code.decode(env.latent.z) + env.latent.c


def test_joints_mode_ignores_the_new_keys(cfg):
    """The new config keys at their defaults change nothing: the same steps, bit for bit, as a config without them."""
    old = cfg.copy()
    del old.hand["code"], old.collect["tempo"], old.collect["skill"], old.collect["new_cell_free"]
    del old.collect.shake["hard_scale"]
    out = []
    for c in (cfg, old):
        c.task, c.collect.shake.enabled = "collect", True
        env, g = BinEnv(c, 2, history=5, device="cpu", seed=3), torch.Generator().manual_seed(1)
        obs = [env.reset()["o"]]
        for _ in range(15):
            o, r, _, _ = env.step(torch.rand(2, 28, generator=g) * 2 - 1)
            obs += [o["o"], r, env.q_target.clone()]
        assert env.latent is None and env.spec.act_dim == 28
        out.append(obs)
    assert all(torch.equal(a, b) for a, b in zip(*out))


def test_sizes_reset_and_prev_action(cfg, tmp_path):
    env = make_env(cfg, tmp_path)
    obs = env.reset()
    assert env.spec.act_dim == ACT and env.spec.obs_dim == sum(GROUP_SIZES.values()) + 10 + D == obs["o"].shape[1]
    assert torch.allclose(desired(env), env.q_target[:, 6:], atol=1e-6)
    hand = env.q_lo[6:] + (env.q_hi - env.q_lo)[6:] * torch.rand(3, 22)  # any start pose, whatever the code can say
    before = env.latent.z[1].clone()
    env._set(torch.tensor([True, False, True]), env._obj_rows(env.sim.qpos, env.obj_qadr, 7), None, hand)
    env.sim.forward()
    assert torch.equal(env.q_target[0, 6:], hand[0]) and torch.allclose(desired(env)[[0, 2]], hand[[0, 2]], atol=1e-6)
    assert torch.equal(env.latent.z[1], before) and (env.latent.z.abs() <= env.cfg.hand.code.z_max).all()
    assert torch.allclose(env.latent.cap, env.latent.c.abs().clamp(min=env.cfg.hand.code.corr))
    a = torch.rand(3, ACT) * 2 - 1
    obs, *_ = env.step(a)
    assert torch.equal(env.prev_action, a) and torch.equal(obs["o"][:, -D:], env.latent.z / env.cfg.hand.code.z_max)
    names = list(GROUP_SIZES)
    at = sum(GROUP_SIZES[g] for g in names[:names.index("prev_action")])
    assert torch.equal(obs["o"][:, at:at + ACT], a)


def test_speed_limits_and_corrections(cfg, tmp_path):
    env = make_env(cfg, tmp_path)
    env.reset()
    k, g = env.cfg.hand.code, torch.Generator().manual_seed(0)
    for t in range(40):
        a = (torch.rand(3, ACT, generator=g) * 6 - 3).clamp(-1, 1) if t < 30 else torch.ones(3, ACT)
        a[:, :6] = 0  # the arm stays up: free motion of the hand
        before = env.q_target.clone()
        *_, done, info = env.step(a)
        live = ~done
        assert ((env.q_target - before)[live, 6:].abs() <= env.cfg.hand_step + 1e-6).all()
        assert ((env.q_target >= env.q_lo) & (env.q_target <= env.q_hi)).all()
        assert (env.latent.z.abs() <= k.z_max).all() and (env.latent.c.abs() <= env.latent.cap + 1e-7).all()
        at_limit = (env.latent.z.abs() >= k.z_max - 1e-6).any(1).float()
        assert torch.equal(info["m/hand_z_limit"][live], at_limit[live])
    env.latent.c[:] = 0
    env.latent.cap[:] = k.corr
    for _ in range(15):
        env.latent(torch.ones(3, D + 22), env.latent.want)  # a target that keeps up
    assert torch.allclose(env.latent.c, env.latent.cap)
    c = env.latent.c.clone()
    env.step(torch.zeros(3, ACT))
    assert torch.allclose(env.latent.c, c * (1 - k.corr_leak))


def test_wanted_pose_stays_near_the_target(cfg, tmp_path):
    """A code that asks for 0.09 rad per step against 0.042: the target follows at full speed, the wanted pose stays
    within `lead`, and a reversed command turns the target within 4 steps (0.4 / 0.13 rad), also after a block."""
    hand = make_env(cfg, tmp_path).latent
    hand.code = SimpleNamespace(decode=lambda z: 0.6 * z[:, :1].expand(-1, 22))
    hand.z[:], hand.c[:], hand.cap[:] = 0, 0, 0.2
    hand.z[:, 0] = -hand.cfg.z_max
    q = hand.want = hand.code.decode(hand.z)
    a = torch.zeros(3, D + 22)
    a[:, 0] = 1
    for _ in range(40):
        new = hand(a, q)
        assert torch.allclose(new - q, torch.tensor(hand.step)) and (hand.want - q).abs().max() <= hand.cfg.lead + 1e-5
        q = new
    for blocked in (0, 30):
        for _ in range(blocked):
            hand(a, q)
        assert (hand.want - q).abs().max() <= hand.cfg.lead + 1e-5
        path = [q]
        for _ in range(4):
            path.append(hand(-a, path[-1]))
        assert (path[4] < path[3]).all()
        q = path[-1]
    far = hand.want + 0.5  # the target jumped away: moves towards it always pass
    z = hand.z.clone()
    hand(a, far)
    assert torch.allclose(hand.z[:, 0], (z[:, 0] + 0.15).clamp(max=hand.cfg.z_max))


def test_joint_increments_still_work_and_reencode(cfg, tmp_path):
    env, joints = make_env(cfg, tmp_path), cfg.copy()
    joints.task = "collect"
    plain_env = BinEnv(joints, 3, history=5, device="cpu", seed=0)
    env.reset(), plain_env.reset()
    g = torch.Generator().manual_seed(2)
    for _ in range(8):
        a = torch.rand(3, 28, generator=g) * 2 - 1
        env.step(a), plain_env.step(a)
        assert torch.equal(env.q_target, plain_env.q_target)
        assert torch.allclose(desired(env), env.q_target[:, 6:], atol=1e-6)
        assert torch.equal(env.prev_action[:, :6], a[:, :6]) and (env.prev_action[:, 6:] == 0).all()
    env.override(1, torch.full((28,), 0.5))  # a slider drives world 1 while the policy drives the others
    env.override(2, torch.ones(ACT))
    q, z = env.q_target.clone(), env.latent.z.clone()
    env.step(torch.zeros(3, ACT))
    assert torch.allclose(env.q_target[1], (q[1] + 0.5 * env.step_size).clamp(env.q_lo, env.q_hi), atol=1e-6)
    assert torch.equal(env.latent.z[0], z[0])
    assert torch.allclose(env.latent.z[2], (z[2] + env.cfg.hand.code.z_step).clamp(max=env.cfg.hand.code.z_max))
    ex = Explorer(env)
    assert ex.act(env.reset()).shape == (3, 28)


def test_run_directory_copy(cfg, tmp_path):
    env = make_env(cfg, tmp_path, n=1)
    run = tmp_path / "run"
    run.mkdir()
    env.latent.save(run)
    c = OmegaConf.create({"env": {"hand": {"code": {"path": "elsewhere.pt"}}}})
    use_run_code(c, tmp_path / "none")
    assert c.env.hand.code.path == "elsewhere.pt"
    use_run_code(c, run)
    assert Path(c.env.hand.code.path) == (run / FILE).resolve()


def test_preset():
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        c = compose("config", ["+experiment=blind_human_hand_ycb"])
    assert c.version == "v37" and c.policy_hidden == [1024, 1024, 1024] and c.init_from is None and c.ppo.max_kl == 0.2
    e = c.env
    assert e.hand.mode == "code" and e.hand.coupling == "none" and e.hand.self_contact and "hand_code" in e.obs_groups
    assert (e.start.pregrasp.p_start, e.start.pregrasp.p_end, e.start.pregrasp.anneal) == (0.7, 0.05, 0.85)
    assert e.collect.skill.enabled and e.collect.skill.goal == 0.6 and e.collect.tempo.w_fast == 30 and list(e.collect.shake.hard_scale) == [1.0, 2.5]
    assert c.train.stages.collector.iters * 8192 * 32 >= 600e6


@pytest.mark.skipif(not (REPO / "data" / "human" / "hand_code.pt").is_file(), reason="no trained hand code here")
def test_trained_code_reaches_the_explorers_grasps(cfg):
    from tacfind.human.hand_code import HandCode
    code = HandCode.load(REPO / "data" / "human" / "hand_code.pt")
    q = torch.tensor([list(cfg.explorer.open), list(cfg.explorer.close)])
    assert (code.decode(code.encode(q).clamp(-3, 3)) - q).abs().mean() < 0.3
