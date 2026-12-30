"""v40, what the hand does after a touch: reward terms (envs/after_touch.py), last contact (envs/last_touch.py), wider
corrections (control/latent_hand.py), widened weights, the critic warm-up. `test_env_*` build environments (server)."""

import copy
from types import SimpleNamespace

import mujoco
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from test_latent_hand import REPO, write_code
from test_resume import SMALL

from tacfind.control.latent_hand import LatentHand
from tacfind.envs.after_touch import GAMMA, AfterTouch, last_slot, pad_depth, wrap_potential
from tacfind.envs.last_touch import LastTouch
from tacfind.envs.novelty import Novelty
from tacfind.networks.policy import ActorCritic
from tacfind.networks.touch_encoder import TransformerEncoder
from tacfind.networks.widen import widen_obs
from tacfind.train.trainer import Trainer

DT = 0.05  # s, control period
PAD = 0.005  # m, pad centre to surface of the hands below
no = lambda *s: torch.zeros(*s, dtype=torch.bool)  # noqa: E731


def preset(name: str, *more: str):
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        return compose("config", [f"+experiment={name}", *more])


# ------------------------------------------------------------------------------------------------ reward terms --
def slab(half: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Points and outward normals (1, P, 3) of the two faces x = +-half, 1 cm grid over 10 x 10 cm."""
    y, z = torch.meshgrid(torch.linspace(-0.05, 0.05, 11), torch.linspace(-0.05, 0.05, 11), indexing="ij")
    face = torch.stack([torch.full_like(y, half), y, z], -1).flatten(0, 1)
    out = torch.tensor([1.0, 0.0, 0.0]).expand_as(face)
    return torch.cat([face, face * torch.tensor([-1.0, 1.0, 1.0])])[None], torch.cat([out, -out])[None]


def wrap(thumb_x: float, finger_x: float, half: float = 0.03) -> float:
    pads = torch.tensor([[[thumb_x, 0.0, 0.0]] + [[finger_x, y, 0.0] for y in (-0.03, -0.01, 0.01, 0.03)]])
    return float(wrap_potential(pads, *slab(half), torch.full((5,), PAD), 0.03))


def test_wrap_potential():
    on = 0.03 + PAD
    assert wrap(-on, on) == pytest.approx(1.0)
    assert wrap(on, on) == pytest.approx(0.0, abs=1e-6)  # both on the same side
    assert wrap(-0.3, 0.3) < 1e-3
    assert wrap(-0.05, 0.05) > wrap(-0.08, 0.08) > 0  # closing in pays
    wide = 0.07 + PAD  # a 14 cm object: a hand opened to its width beats the 10 cm hand beside it
    assert wrap(-wide, wide, half=0.07) == pytest.approx(1.0)
    assert wrap(wide, wide + 0.10, half=0.07) < 0.1


def test_the_object_touched_last():
    touch = no(5, 5, 3)
    touch[1, 0, 2] = touch[2, :2, 1] = touch[2, 3, 0] = touch[3, :2, 1] = touch[3, 3, 0] = touch[4, 0, 0] = True
    slot = last_slot(torch.tensor([1, -1, -1, 0, 2]), touch)
    # nothing touched: kept; first touch; most pads; still touched although another has more pads; replaced
    assert slot.tolist() == [1, 2, 1, 0, 0]
    assert last_slot(torch.tensor([-1]), no(1, 5, 3)).tolist() == [-1]


def box_pads() -> mujoco.MjModel:
    """Five mesh pads of 4 x 1 x 2 cm."""
    corners = " ".join(f"{x} {y} {z}" for x in (-0.02, 0.02) for y in (-PAD, PAD) for z in (-0.01, 0.01))
    return mujoco.MjModel.from_xml_string(f'<mujoco><asset><mesh name="pad" vertex="{corners}"/></asset><worldbody>'
                                          + '<geom type="mesh" mesh="pad"/>' * 5 + "</worldbody></mujoco>")


def test_pad_depth_is_the_half_thickness():
    assert torch.allclose(pad_depth(box_pads(), [0, 4]), torch.tensor(PAD), atol=1e-3)


def fake(n: int = 1, k: int = 2, **weights) -> AfterTouch:
    """The terms on a stub env whose potentials are set by hand (`phi`)."""
    env = SimpleNamespace(n=n, k=k, device="cpu", cfg=SimpleNamespace(timestep=0.002, substeps=25),
                          t=torch.zeros(n).long(), slot_valid=torch.ones(n, k).bool(), from_pregrasp=no(n))
    cfg = {"w_follow": 0.0, "w_wrap": 0.0, "w_quick": 0.0, "follow_scale": 0.1, "wrap_scale": 0.03, "quick_time": 3.0}
    env.mjm, env.tactile = box_pads(), SimpleNamespace(pad_geom=torch.arange(5))
    return AfterTouch(env, SimpleNamespace(**cfg | weights))


def test_potential_terms_cycle_terminal_and_reset():
    a = fake(w_follow=10.0, w_wrap=5.0)

    def pay(phi: float, terminal: bool = False) -> float:
        a._potentials = lambda: {k: torch.tensor([phi]) for k in ("follow", "wrap")}
        terms, _ = a(no(1, 5, 2), no(1, 2), torch.tensor([terminal]))
        assert terms["r/follow"].item() == pytest.approx(2 * terms["r/wrap"].item(), abs=1e-5, nan_ok=True)
        return terms["r/follow"].item()

    assert pay(0.8) == pytest.approx(10 * GAMMA * 0.8)
    assert pay(0.2) == pytest.approx(10 * (GAMMA * 0.2 - 0.8))  # moving away costs
    pay(0.0)
    assert sum(pay(p) for p in (0.5, 0.9, 0.5, 0.0)) <= 0  # there and back
    gain = [pay(0.7), pay(0.9, terminal=True)]  # the end as a failure takes back what was paid
    assert gain[0] + GAMMA * gain[1] == pytest.approx(0, abs=1e-5)
    pay(float("nan"))  # broken physics: the world restarts
    a.reset(torch.tensor([True]))
    assert pay(0.5) == pytest.approx(10 * GAMMA * 0.5) and a.slot.tolist() == [-1]


def test_potentials_follow_the_touched_object():
    """The real `_potentials` on stub geometry: the slot's own distance, 0 without a slot or off the table."""
    a = fake(n=3, w_follow=1.0)
    points, normals = slab(0.03)
    on = 0.03 + PAD
    pads = torch.tensor([[-on, 0.0, 0.0]] + [[on, y, 0.0] for y in (-0.03, -0.01, 0.01, 0.03)]) + 1.0
    a.env.active, a.env.obj_body = torch.tensor([[1, 0]] * 3), torch.tensor([0, 1])
    a.env.lib_of, a.env.clouds = lambda b: torch.zeros_like(b), torch.cat([points, normals], -1)
    a.env.sim = SimpleNamespace(xpos=torch.tensor([[9.0] * 3, [1.0] * 3]).expand(3, 2, 3),
                                xmat=torch.eye(3).expand(3, 2, 3, 3))  # slot 0 is body 1, between the pads
    a.env.geometry = SimpleNamespace(pads=lambda: pads.expand(3, 5, 3), available=lambda: torch.tensor(
        [[True, True], [True, True], [False, True]]), grasp_distance=lambda: torch.tensor(
        [[0.1, 5.0], [0.1, 5.0], [torch.inf, 5.0]]))
    a.slot = torch.tensor([0, -1, 0])
    phi = a._potentials()
    assert phi["follow"].tolist() == pytest.approx([1 - torch.tanh(torch.tensor(1.0)).item(), 0, 0])
    assert phi["wrap"].tolist() == pytest.approx([1, 0, 0], abs=1e-5)


def quick(a: AfterTouch, t: int, touch: bool, clamp: bool, slot: int = 0) -> list[float]:
    a.env.t[:] = t
    one = torch.arange(2) == slot
    return a._quick(torch.full((a.env.n, 2), touch) & one, torch.full((a.env.n, 2), clamp) & one).tolist()


def test_quick_grip_once_and_in_time():
    a = fake(n=2)
    a.env.from_pregrasp = torch.tensor([False, True])  # an episode that starts around an object earns nothing
    assert quick(a, 10, True, False) == [0, 0]
    assert quick(a, 40, True, True) == pytest.approx([1 - 30 * DT / 3, 0])
    assert quick(a, 41, True, False) == [0, 0] and quick(a, 42, True, True) == [0, 0]  # once
    assert quick(a, 43, True, True, slot=1) == [0, 0]  # nor for the next object: no clamping one after the other
    a.reset(torch.tensor([True, False]))
    assert quick(a, 5, True, False) == [0, 0] and quick(a, 5 + 61, True, True) == [0, 0]  # later than 3 s
    a.reset(torch.tensor([True, True]))
    a.env.from_pregrasp = no(2)
    assert quick(a, 7, False, True) == [1, 1]  # clamped by other links before a pad felt it


def test_novel_cap():
    """10 points in a row, one pad: with a cap of 0.3 nothing pays any more once 3 points were felt."""
    def felt(cap):
        line = torch.zeros(1, 10, 6)
        line[0, :, 0] = torch.arange(10) * 0.1
        collect = SimpleNamespace(novel_points=10, **({} if cap == "old" else {"novel_cap": cap}))
        env = SimpleNamespace(n=1, k=1, device="cpu", clouds=line, table_z=0.0, slot_valid=torch.ones(1, 1).bool(),
                              cfg=SimpleNamespace(collect=collect, coverage=SimpleNamespace(radius=0.01),
                                                  zone=SimpleNamespace(size=[1.0, 1.0], center=[0.0, 0.0])),
                              active=torch.zeros(1, 1).long(), obj_body=torch.zeros(1).long(), lib_of=lambda b: b,
                              tactile=SimpleNamespace(pad_geom=torch.arange(5)),
                              sim=SimpleNamespace(xpos=torch.zeros(1, 1, 3), xmat=torch.eye(3)[None, None],
                                                  geom_xpos=torch.ones(1, 5, 3)))
        nov, out = Novelty(env), []
        for i in range(6):
            force, point = torch.zeros(1, 5, 1), torch.zeros(1, 5, 1, 3)
            force[0, 1], point[0, 1, 0, 0] = 1.0, 0.1 * i
            out.append(nov({"slot_force": force, "slot_point": point}))
        return [float(o["new_points"]) for o in out], float(out[-1]["coverage"])

    assert felt(0.3) == ([1, 1, 1, 0, 0, 0], pytest.approx(0.6))  # the coverage still counts every point
    assert felt(None) == felt("old") == ([1] * 6, pytest.approx(0.6))


# ------------------------------------------------------------------------------- last contact and corrections --
def test_last_touch_frame_age_and_reset():
    turn = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # tcp x axis = world y
    env = SimpleNamespace(n=2, device="cpu", cfg=SimpleNamespace(timestep=0.002, substeps=25))
    see = lambda at=1.0: felt.obs(torch.full((2, 3), at), turn.expand(2, 3, 3))  # noqa: E731
    felt, points, none = LastTouch(env), torch.zeros(2, 5, 3), no(2, 5)
    felt.update(points, none, torch.tensor([True, True]))
    assert (see() == 0).all() and not felt.recent(2.0).any()
    points[0, 1], points[0, 2], points[0, 3] = torch.tensor([1.0, 1.1, 1.0]), torch.tensor([1.0, 1.3, 1.0]), 50.0
    on = none.clone()
    on[0, 1:3] = True  # pad 3 is not counted (probably the table)
    felt.update(points, on, no(2))
    assert torch.allclose(see(), torch.tensor([[1.0, 2.0, 0, 0, 0], [0.0] * 5]), atol=1e-5)
    for _ in range(30):
        felt.update(points, none, no(2))
    assert see()[0].tolist() == pytest.approx([1, 2, 0, 0, 0.5], abs=1e-5)
    assert felt.recent(1.5).tolist() == [True, False] and not felt.recent(1.4).any()
    assert see(-5.0).abs().max() == 3  # far away: clamped
    felt.update(points, on, torch.tensor([True, False]))
    assert felt.age[0] == 0 and felt.seen.tolist() == [True, False]  # a first step's own reading counts
    felt.update(points, none, torch.tensor([True, False]))
    assert not felt.seen.any() and (see() == 0).all()


def hand(corr_touch: float | None, n: int = 2) -> LatentHand:
    """A hand code without its file: the decoder gives 0 for every z."""
    h = LatentHand.__new__(LatentHand)
    k = {"z_step": 0.15, "z_max": 3.0, "corr": 0.3, "corr_step": 0.03, "corr_leak": 0.02, "lead": 0.4}
    h.cfg, h.dim, h.step, h.wide = SimpleNamespace(**k), 10, 0.04, corr_touch
    h.code = SimpleNamespace(decode=lambda z: torch.zeros(len(z), 22), encode=lambda q: torch.zeros(len(q), 10))
    h.z, h.c, h.want = torch.zeros(n, 10), torch.zeros(n, 22), torch.zeros(n, 22)
    h.cap = torch.full((n, 22), 0.3)
    h.usual, h.free = h.cap.clone(), no(n)
    return h


def test_corrections_open_after_a_touch_and_fall_back():
    h, up = hand(0.6), torch.ones(2, 32)
    for _ in range(60):
        h(up, h.want, torch.tensor([True, False]))
    assert torch.allclose(h.c[0], torch.tensor(0.6)) and torch.allclose(h.c[1], torch.tensor(0.3))
    assert h.metrics()["m/hand_free_frac"].tolist() == [1, 0]
    caps = []
    for _ in range(15):
        before = h.c.clone()
        h(up, h.want, no(2))
        caps.append(h.cap[0, 0].item())
        assert (before - h.c).max() <= h.cfg.corr_step + 1e-6
    assert caps[:3] == pytest.approx([0.57, 0.54, 0.51]) and caps[-1] == pytest.approx(0.3)
    assert torch.allclose(h.c, torch.tensor(0.3))
    h(up, h.want, torch.tensor([True, True]))
    h.sync(torch.tensor([True, False]), torch.full((2, 22), 0.45))  # an episode starts: its own limit
    assert torch.allclose(h.cap[0], torch.tensor(0.45)) and torch.allclose(h.cap[1], torch.tensor(0.6))
    h(torch.zeros(2, 32), h.want, no(2))
    assert torch.allclose(h.cap[0], torch.tensor(0.45))  # never below it


def test_corrections_without_the_option():
    h = hand(None)
    for _ in range(40):
        h(torch.ones(2, 32), h.want)
    assert torch.allclose(h.c, torch.tensor(0.3)) and "m/hand_free_frac" not in h.metrics()


# ------------------------------------------------------------------------------------- weights and the warm-up --
class Net(torch.nn.Module):
    """The two parts of `TacFind` that read o_t, under their names."""

    def __init__(self, obs: int):
        super().__init__()
        self.touch_encoder = TransformerEncoder(obs, 6, 16, 1, heads=2)
        self.policy = ActorCritic(obs, 7, 9, 16, (32, 32), blind=True)

    def forward(self, hist, mask, priv):
        z = self.touch_encoder(hist, mask)
        dist, value = self.policy(hist[:, -1], z, None, None, priv)
        return dist.mean, dist.stddev, value


def test_widened_weights_act_the_same():
    torch.manual_seed(0)
    old, new = Net(12), Net(17)
    torch.nn.init.normal_(old.policy.actor[-1].weight)  # fresh actions are near zero: make a difference visible
    new.load_state_dict(widen_obs(old.state_dict(), 17))
    hist, mask, priv = torch.randn(64, 6, 17), torch.rand(64, 6) > 0.3, torch.randn(64, 9)
    for a, b in zip(old(hist[..., :12], mask, priv), new(hist, mask, priv)):
        assert torch.allclose(a, b, atol=1e-5)
    assert old(hist[..., :12], mask, priv)[0].std() > 0.1
    state = old.state_dict()
    assert widen_obs(state, 12) is state
    with pytest.raises(AssertionError):
        widen_obs(state, 11)


class Learner(Trainer):
    """`Trainer.update` alone: random targets in place of the rollout and of the model's inputs."""

    def __init__(self, **ppo):
        torch.manual_seed(0)
        self.world, self.dev, self.N, self.T = 1, torch.device("cpu"), 8, 4
        self.net = torch.nn.ModuleDict({"actor": torch.nn.Linear(3, 1), "critic": torch.nn.Linear(3, 1)})
        base = {"gamma": 0.99, "lam": 0.95, "target_kl": 1e-9, "max_kl": 1e-9, "lr_adapt": 1.5}
        self.cfg = OmegaConf.create({"ppo": base | ppo, "optim": {"max_grad_norm": 1.0}, "policy": {}})
        self.model, self.structured, self.last_value = self.net, False, torch.zeros(8)
        step = {k: torch.zeros(4, 8) for k in ("value", "trunc")} | {"reward": torch.randn(4, 8), "done": no(4, 8)}
        self.buf = SimpleNamespace(step=step, has_contact=lambda: torch.ones(4, 8).bool())
        self.x = torch.randn(4, 8, 3)

    def losses(self, stage, t, n, adv, ret):
        value, policy = self.net["critic"](self.x[t, n])[:, 0], self.net["actor"](self.x[t, n])[:, 0]
        total = (value - ret).square().mean() + (policy * adv).mean()
        return total, {"ppo/kl": torch.tensor(1.0), "loss/value": total}


def test_the_warm_up_trains_only_the_critic():
    tr = Learner()
    opt = torch.optim.Adam([{"params": list(tr.net[k].parameters())} for k in ("actor", "critic")], lr=1e-2)
    stage = SimpleNamespace(loss={"ppo": 1.0}, contact_only=False, epochs=3, batch_size=16, lr=1e-2)
    start = copy.deepcopy(tr.net.state_dict())
    out = tr.update(stage, opt, list(tr.net.parameters()), warmup=True)
    now = tr.net.state_dict()
    assert all(torch.equal(now[k], v) == k.startswith("actor") for k, v in start.items())
    assert not any(p in opt.state for p in tr.net["actor"].parameters())
    assert out["ppo/epochs"] == 3 and out["ppo/halted"] == 0  # every pass, although the KL is above both limits
    assert [g["lr"] for g in opt.param_groups] == [1e-2, 1e-2]
    tr.cfg.ppo.max_kl = None
    tr.update(stage, opt, list(tr.net.parameters()))
    assert not torch.equal(tr.net["actor"].weight, start["actor.weight"])
    assert opt.param_groups[0]["lr"] == pytest.approx(1e-2 / 1.5)


# ------------------------------------------------------------------------------------------------------ configs --
def test_preset():
    """v40 against v39: exactly these values differ."""
    old, new = preset("blind_touch_stop_ycb"), preset("blind_after_touch_ycb")
    changed = {"init_widen": True, "ppo.critic_warmup": 10, "ckpt_steps": 50_000_000,
               "train.stages.collector.iters": 573, "train.stages.collector.lr": 1e-4,
               "env.obs_groups": [*old.env.obs_groups, "last_touch"], "env.hand.code.corr_touch": 0.6,
               "env.start.pregrasp.p_start": 0.15, "env.start.pregrasp.anneal": 0.8, "env.start.beside.p_start": 0.4,
               "env.start.beside.anneal": 0.8, "env.start.beside.gap": [0.15, 0.15],
               "env.collect.after.w_follow": 10.0, "env.collect.after.w_wrap": 10.0, "env.collect.after.w_quick": 10.0,
               "env.collect.posture.carry_only": True, "env.collect.w_first_touch": 5.0,
               "env.collect.w_new_point": 0.15, "env.collect.novel_cap": 0.3}
    for key, value in changed.items():
        assert OmegaConf.select(old, key) != value
        OmegaConf.update(old, key, value)
    for key in ("name", "version", "description"):
        old[key] = new[key]
    assert old == new and new.version == "v40" and new.init_from is None
    assert (new.env.start.pregrasp.p_end, new.env.start.beside.p_end) == (0.05, 0.1)
    assert preset("blind_after_touch_ycb", "env.collect.posture=null").env.collect.posture is None  # the G1's setting


def test_v42_is_v39_but_for_the_named_changes():
    old, new = preset("blind_touch_stop_ycb"), preset("blind_feel_then_grip_ycb")
    changed = {"train.stages.collector.iters": 3815, "history": 60,
               "touch_encoder.dilations": [1, 1, 2, 2, 4, 4, 8, 8],
               "env.start.pregrasp.anneal": 0.6, "env.start.beside.anneal": 0.4,
               "env.obs_groups": [*old.env.obs_groups, "last_touch"], "env.hand.code.corr_touch": 0.6,
               "env.randomize.hand_friction": None, "env.collect.after.w_follow": 10.0,
               "env.collect.after.w_wrap": 10.0, "env.collect.w_first_touch": 10.0, "env.collect.w_new_point": 0.15,
               "env.collect.novel_cap": 0.5, "env.collect.thumb_point_scale": 1.0,
               "env.collect.point_speed": [0.10, 0.25], "env.collect.w_off": -30.0, "env.collect.clamp.level": "grab",
               "env.collect.clamp.q_low": 0.0, "env.collect.grip.tight": 0.2, "env.collect.grip.best": True,
               "env.collect.posture.w": 0.0}
    for key, value in changed.items():
        assert OmegaConf.select(old, key) != value
        OmegaConf.update(old, key, value)
    for key in ("name", "version", "description"):
        old[key] = new[key]
    assert old == new and new.version == "v42" and new.init_from is None and new.touch_encoder.depth == 8
    assert new.env.collect.after.w_quick == 0


def test_everything_is_off_by_default():
    env, root = (OmegaConf.load(REPO / "configs" / f) for f in ("env/bin.yaml", "config.yaml"))
    after = env.collect.after
    assert not (after.w_follow or after.w_wrap or after.w_quick or env.collect.posture.carry_only)
    assert env.hand.code.corr_touch is None and env.collect.novel_cap is None and "last_touch" not in env.obs_groups
    c = env.collect
    assert c.w_off == 0 and c.point_speed is None and c.grip.tight is None and not c.grip.best
    assert not root.init_widen and not root.ppo.critic_warmup


# --------------------------------------------------------------------------- environments (run on a server only) --
def small(tmp_path, name: str, *more: str):
    """The preset at test size, with an untrained hand code."""
    sizes = [o for o in SMALL if not o.startswith("+experiment")]
    return preset(name, *sizes, f"env.hand.code.path={write_code(tmp_path / 'code.pt')}", "env.start.pregrasp.steps=2",
                  "train.stages.collector.iters=2", f"runs_dir={tmp_path / 'runs'}", *more)


@pytest.mark.parametrize("posture", ["-0.2", "null"])
def test_env_preset_steps(cfg, tmp_path, posture):
    from tacfind.envs.bin_env import BinEnv
    c = small(tmp_path, "blind_after_touch_ycb", *["env.collect.posture=null"] * (posture == "null"))
    env = BinEnv(c.env, 4, history=5, device="cpu", seed=0)
    env.reset()
    calls, marks = [], env.table_touch
    env.table_touch = lambda r, first: calls.append(1) or marks(r, first)
    gen = torch.Generator().manual_seed(1)
    for _ in range(20):
        obs, reward, _, info = env.step(torch.rand(4, env.spec.act_dim, generator=gen) * 2 - 1)
        assert reward.isfinite().all() and obs["o"].isfinite().all() and obs["o"].shape[1] == env.spec.obs_dim
    assert len(calls) == 20  # the table marks are made once per step
    assert {"r/follow", "r/wrap", "r/quick", "m/follow", "m/wrap", "c/quick_grip", "m/hand_free_frac"} <= set(info)
    env.sim.pool.shutdown()


def test_env_v42_preset_steps(cfg, tmp_path):
    from tacfind.envs.bin_env import BinEnv
    env = BinEnv(small(tmp_path, "blind_feel_then_grip_ycb").env, 4, history=5, device="cpu", seed=0)
    env.reset()
    gen = torch.Generator().manual_seed(1)
    for _ in range(20):
        obs, reward, _, info = env.step(torch.rand(4, env.spec.act_dim, generator=gen) * 2 - 1)
        assert reward.isfinite().all() and obs["o"].isfinite().all() and (info["r/grip"] >= 0).all()
    assert {"r/off", "r/follow", "r/wrap", "c/off_table", "c/lift_tight", "m/sweep_speed"} <= set(info)
    assert "r/posture" not in info
    env.sim.pool.shutdown()


def test_env_defaults_change_nothing(cfg):
    """The new keys at their defaults: the same steps, bit for bit, as a config without them."""
    from tacfind.envs.bin_env import BinEnv
    cfg.task, cfg.tactile_table, cfg.collect.posture.w = "collect", True, -0.2
    cfg.collect.sense_mode, cfg.obs_groups = "novel", [*cfg.obs_groups, "tip_table"]
    old, out = cfg.copy(), []
    del old.collect["after"], old.collect["novel_cap"], old.collect.posture["carry_only"]
    del old.collect["w_off"], old.collect["point_speed"], old.collect.grip["tight"], old.collect.grip["best"]
    del old.hand.code["corr_touch"], old.hand.code["corr_window"]
    for c in (cfg, old):
        env, gen = BinEnv(c, 2, history=5, device="cpu", seed=3), torch.Generator().manual_seed(1)
        seen = [env.reset()["o"]]
        for _ in range(15):
            o, r, _, info = env.step(torch.rand(2, 28, generator=gen) * 2 - 1)
            seen += [o["o"], r]
        assert env.felt is None and env.task.after is None and "r/follow" not in info
        out.append(seen + [env.gen.get_state()])
        env.sim.pool.shutdown()
    assert all(torch.equal(a, b) for a, b in zip(*out))


def test_env_v42_trains(cfg, tmp_path):
    """Two iterations at test size with a window longer than the rollout (60 > 8 steps) and dilated convolutions."""
    tr = Trainer(small(tmp_path, "blind_feel_then_grip_ycb", "history=60", "touch_encoder.depth=2",
                       "touch_encoder.dilations=[1,4]"), None, training=True)
    start = {k: v.clone() for k, v in tr.model.state_dict().items()}
    assert tr.H == 60 and tr.model.touch_encoder.convs[1].dilation == (4,)
    tr.run(), tr.close()
    now = tr.model.state_dict()
    assert all(v.isfinite().all() for v in now.values() if v.is_floating_point())
    assert not torch.equal(now["touch_encoder.convs.1.weight"], start["touch_encoder.convs.1.weight"])


def test_env_training_from_a_narrower_policy(cfg, tmp_path):
    """v39-shaped weights start v40: the same actions; the first iteration (warm-up) leaves all but the critic alone."""
    old = Trainer(small(tmp_path, "blind_touch_stop_ycb"), None, training=True)
    torch.save({"model": old.model.state_dict()}, tmp_path / "old.pt")
    old.close()
    tr = Trainer(small(tmp_path, "blind_after_touch_ycb", f"init_from={tmp_path / 'old.pt'}", "ppo.critic_warmup=1",
                       "train.stages.collector.iters=1"), None, training=True)
    start = {k: v.clone() for k, v in tr.model.state_dict().items()}
    hist, mask = torch.randn(3, tr.H, tr.env.spec.obs_dim), torch.ones(3, tr.H).bool()
    narrow = hist[..., :old.env.spec.obs_dim]
    assert torch.allclose(tr.model.touch_encoder(hist, mask), old.model.touch_encoder(narrow, mask), atol=1e-5)
    tr.run(), tr.close()
    changed = {k for k, v in tr.model.state_dict().items() if not torch.equal(v, start[k])}
    assert changed and all(k.startswith("policy.critic.") for k in changed)
