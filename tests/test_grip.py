"""Firm grip (tacfind/envs/grip.py, `collect.grip`) and the loose-grasp starts (`start.pregrasp.loose`)."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf
from test_clamp import X, clamp_env, reading, step
from test_collect import make

from tacfind.envs.bin_env import BinEnv, plain
from tacfind.envs.grip import Grip, hand_contacts, lift_share, squeeze
from tacfind.envs.pregrasp import PregraspBank
from tacfind.envs.tempo import Tempo
from tacfind.train.logger import rates

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
GRIP = plain(OmegaConf.load(CONFIGS / "env" / "bin.yaml").collect.grip)
# geoms: 0 table, 1 the object, 2-6 the digits thumb..pinky, 7 palm
DIGIT = torch.tensor([-1, -1, 0, 1, 2, 3, 4, -1])


def grip_env(rows, mass=0.05, extent=0.02, com=0.0):
    """One world with one object (centre of mass `com` m along y from the origin) and the given contacts
    (hand geom, contact point m, outward object normal, force N)."""
    n = len(rows)
    frame = torch.zeros(n, 3, 3)
    frame[:, 0] = torch.tensor([r[2] for r in rows]).reshape(n, 3)
    c = {"world": torch.zeros(n, dtype=torch.long),
         "geom": torch.tensor([(1, r[0]) for r in rows], dtype=torch.long).reshape(n, 2),
         "pos": torch.tensor([r[1] for r in rows]).reshape(n, 3), "frame": frame,
         "force": torch.tensor([[r[3], 0.0, 0.0] for r in rows]).reshape(n, 3),
         "valid": torch.ones(n, dtype=torch.bool)}
    eye = torch.eye(3).expand(1, 2, 3, 3)
    sim = SimpleNamespace(contacts=lambda: c, xpos=torch.zeros(1, 2, 3), xmat=eye.clone())
    return SimpleNamespace(
        n=1, k=1, device=torch.device("cpu"), sim=sim, hand_geom=torch.arange(8) >= 2, digit_of_geom=DIGIT, hand_root=1,
        tactile=SimpleNamespace(obj_of_geom=torch.tensor([-1, 0] + [-1] * 6)), obj_slot=torch.zeros(1, 1, dtype=int),
        active=torch.zeros(1, 1, dtype=int), obj_body=torch.zeros(1, dtype=int), gravity=torch.tensor([0, 0, -9.81]),
        randomizer=SimpleNamespace(mass=torch.tensor([[mass, 0.0]]),
                                   ipos0=torch.tensor([[[0.0, com, 0.0], [0.0] * 3]])),
        geometry=SimpleNamespace(box_h=torch.full((1, 3), extent / 2)), lib_of=lambda b: b,
        slot_valid=torch.ones(1, 1, dtype=torch.bool), cfg=SimpleNamespace(timestep=0.002, substeps=25))


def pinch(fingers, force=6.0, y=0.02):
    """Thumb at -x against `fingers` (1-4) at +x, sharing its force, spread along y with pitch `y` m."""
    centre = (len(fingers) - 1) / 2
    return [(2, [-0.01, 0.0, 0.0], [-1.0, 0, 0], force)] + [
        (2 + f, [0.01, (i - centre) * y, 0.0], [1.0, 0, 0], force / len(fingers)) for i, f in enumerate(fingers)]


def measure(rows, **kw):
    env = grip_env(rows, **kw)
    pads = torch.zeros(1, 5, 1)
    for g, _, _, f in rows:
        if g < 7:
            pads[0, g - 2, 0] += f
    return {k: v[0, 0].item() for k, v in Grip(env, GRIP).measure(pads).items() if v.dim() == 2}


def test_squeeze_is_the_weaker_side_of_an_opposed_pair():
    env = grip_env(pinch([1, 2], 6.0))
    x = hand_contacts(env.sim.contacts(), torch.where(DIGIT < 0, -1, DIGIT), env.tactile.obj_of_geom, env.obj_slot, 1)
    assert x["force"][0, 0].tolist() == [6.0, 3.0, 3.0, 0.0, 0.0, 0.0]
    s, axis = squeeze(x["push"])
    assert abs(s.item() - 6.0) < 1e-5 and axis[0, 0].tolist() == [-1.0, 0.0, 0.0]
    x["push"][0, 0, 1:] *= 0.5  # the fingers push back with half the force
    assert abs(squeeze(x["push"])[0].item() - 3.0) < 1e-5


def test_a_small_object_is_firm_between_two_digits_a_large_one_needs_more():
    assert measure(pinch([1]), mass=0.005, extent=0.017)["raw"] == pytest.approx(1.0)  # a die: thumb + index
    two, five = measure(pinch([1]), extent=0.12), measure(pinch([1, 2, 3, 4], 8.0), extent=0.12)
    assert two["contact"] == pytest.approx(0.4) and two["raw"] == pytest.approx(0.4)  # 2 of the 5 pads that fit
    assert five["raw"] == pytest.approx(1.0) and five["digits"] == 5


def test_margin_needs_squeeze_for_the_weight_near_the_centre_and_saturates_at_the_force_limit():
    held = measure(pinch([1, 2], 10.0), mass=1.0)  # pull 2 x 0.8 x 10 = 16 N against 2.5 x 9.81 N
    assert held["margin"] == pytest.approx(16 / (2.5 * 9.81), rel=1e-3)
    off = measure(pinch([1, 2], 10.0), mass=1.0, com=0.05)
    assert off["lever"] == pytest.approx(0.05, abs=1e-6)
    assert off["margin"] == pytest.approx(held["margin"] / (1 + 0.05 / off["width"]), rel=1e-3)
    wide = measure(pinch([1, 2], 10.0, y=0.06), mass=1.0, com=0.05)
    assert wide["margin"] > off["margin"]  # a wider contact resists the twist
    limit, above = (measure(pinch([1, 2, 3], f), mass=2.0)["margin"] for f in (16.0, 40.0))
    assert above == pytest.approx(limit, rel=1e-3) and above <= 2 * 0.8 * 16 / (2.5 * 2 * 9.81) + 1e-6
    assert measure(pinch([1, 2])[1:])["raw"] == 0.0 and measure([])["raw"] == 0.0  # no thumb; no contact


def test_slip_in_the_hand_lowers_g_but_moving_with_the_hand_does_not():
    env, pads = grip_env(pinch([1])), torch.tensor([6.0, 6.0, 0, 0, 0])[None, :, None]
    grip = Grip(env, GRIP)
    assert grip.update(pads)["slip"].item() == 0.0
    env.sim.xpos[0] += torch.tensor([0.0, 0.0, 0.005])  # hand and object rise together
    assert grip.update(pads)["slip"].item() == pytest.approx(0.0, abs=1e-6)
    env.sim.xpos[0, 0, 2] -= 0.001  # the object sinks 1 mm in 0.05 s: slip_scale
    x = grip.update(pads)
    assert x["slip"].item() == pytest.approx(0.02, rel=1e-3) and x["steady"].item() == pytest.approx(0.5, rel=1e-3)
    grip.reset(torch.tensor([True]))
    env.sim.xpos[0, 0, 2] += 1.0  # a new episode's pose is not a slip
    assert grip.update(pads)["slip"].item() == 0.0


def test_improvement_telescopes_and_a_drop_costs_what_the_grasp_earned():
    env = grip_env(pinch([1]))
    grip, no = Grip(env, GRIP), torch.tensor([False])
    path, total = [0.2, 0.7, 0.4, 0.9, 0.9, 0.1, 0.8], 0.0
    for t, g in enumerate(path):
        grip.g[:] = g
        total += GRIP.gamma ** t * grip.improve(no).item()
    assert total == pytest.approx(GRIP.w_improve * GRIP.gamma ** len(path) * path[-1], rel=1e-5)  # only the end counts
    grip.g[:] = 0.0  # dropped
    total += GRIP.gamma ** len(path) * grip.improve(no).item()
    assert total == pytest.approx(0.0, abs=1e-5)
    grip.g[:] = 0.6
    grip.improve(no)
    assert grip.improve(torch.tensor([True])).item() == pytest.approx(-GRIP.w_improve * 0.6)  # a terminal costs all
    grip.reset(torch.tensor([True]))
    assert grip.phi.item() == 0.0 and grip.g.item() == 0.0


def test_dropping_the_object_zeroes_g_at_once_and_nan_does_not_survive_a_reset():
    env, pads = grip_env(pinch([1])), torch.tensor([6.0, 6.0, 0, 0, 0])[None, :, None]
    grip = Grip(env, GRIP)
    grip.update(pads)
    assert grip.g.item() == pytest.approx(GRIP.smooth, rel=1e-3)
    env.sim.contacts = grip_env([]).sim.contacts
    grip.update(torch.zeros(1, 5, 1))
    assert grip.g.item() == 0.0
    grip.g[:], grip.phi[:], grip.prev[0][:] = torch.nan, torch.nan, torch.nan
    grip.reset(torch.tensor([True]))
    env.sim.contacts = grip_env(pinch([1])).sim.contacts
    grip.update(pads)
    assert torch.isfinite(grip.g).all() and torch.isfinite(grip.improve(torch.tensor([False]))).all()


class StubGrip:
    """Grip with a set quality (the fake env of test_collect has no simulator)."""

    def __init__(self, g):
        self.cfg, self.g = GRIP, torch.tensor([[g, 0.0, 0.0], [0.0, 0.0, 0.0]])
        self.phi = torch.zeros(2)
        self.improve = lambda terminal: Grip.improve(self, terminal)
        self.counts = lambda up, x: {}

    def update(self, pads):
        return {}


def test_lift_pays_the_floor_for_a_bare_clamp_and_everything_when_firm():
    clamp = reading({0: (0, X), 1: (0, [-1.0, 0, 0])})
    for g, share in ((0.0, GRIP.floor), (0.5, (1 + GRIP.floor) / 2), (1.0, 1.0)):
        for carry_budget in (None, 1.0):  # both paths of the lift reward
            _, task = clamp_env(carry_budget=carry_budget)
            task.grip = StubGrip(g)
            out = step(task, clamp, 0.1)
            assert out["r/lift"][0].item() == pytest.approx(5.0 * share)
            assert out["r/grip"][0].item() == pytest.approx(GRIP.w_improve * GRIP.gamma * g)


def test_grip_off_leaves_the_reward_and_the_logs_unchanged():
    clamp, wedge = reading({0: (0, X), 1: (0, [-1.0, 0, 0])}), reading({1: (0, X), 2: (0, [-1.0, 0, 0])})
    (_, old), (env, off) = clamp_env(), clamp_env()
    env.cfg.collect.grip = SimpleNamespace(**(vars(GRIP) | {"enabled": False}))
    grab, off = off.grab, make(env)  # rebuilt with the option present
    off.grab = grab
    assert off.grip is None
    for r, h in ((clamp, 0.02), (wedge, 0.05), (clamp, 0.12), (clamp, 0.12)):
        a, b = step(old, r, h), step(off, r, h)
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a) and "r/grip" not in b


def with_options(**kw) -> SimpleNamespace:
    return SimpleNamespace(**(vars(GRIP) | kw))


def test_best_pays_only_a_firmer_grip_than_before():
    grip, no, yes = Grip(grip_env(pinch([1])), with_options(best=True)), torch.tensor([False]), torch.tensor([True])
    paid = []
    for g in (0.5, 0.0, 0.5, 0.7):  # grip, open the hand, grip again, firmer
        grip.g[:] = g
        paid.append(grip.improve(no).item())
    assert paid == pytest.approx([5.0, 0.0, 0.0, 2.0])
    grip.g[:] = 0.9
    assert grip.improve(yes).item() == 0.0  # a failure neither pays nor charges
    grip.reset(yes)
    grip.g[:] = 0.3
    assert grip.improve(no).item() == pytest.approx(3.0)  # a new episode starts from 0


def test_tight_pays_no_lift_for_a_loose_grip():
    cfg = with_options(tight=0.2)  # firm 0.6
    assert lift_share(torch.tensor([0.0, 0.2, 0.3, 0.6, 1.0]), cfg).tolist() == pytest.approx([0, 0, 0.25, 1, 1])
    clamp, wedge = reading({0: (0, X), 1: (0, [-1.0, 0, 0])}), reading({1: (0, X), 2: (0, [-1.0, 0, 0])})
    for g, share in ((0.1, 0.0), (0.3, 0.25), (0.6, 1.0)):
        for carry_budget in (None, 1.0):  # both paths of the lift reward
            _, task = clamp_env(carry_budget=carry_budget)
            task.grip = StubGrip(g)
            task.grip.cfg = cfg
            assert step(task, clamp, 0.1)["r/lift"][0].item() == pytest.approx(5.0 * share)
            assert step(task, wedge, 0.1)["r/lift"][0].item() == pytest.approx(5.0 * 0.15 * share)  # x q_low


def test_tight_scales_the_early_finish_bonus_but_not_the_success():
    clamp = reading({0: (0, X), 1: (0, [-1.0, 0, 0])})
    for tight, g, share in ((None, 0.1, 1.0), (0.2, 0.1, 0.0), (0.2, 0.3, 0.25), (0.2, 0.8, 1.0)):
        env, task = clamp_env()
        env.max_steps, env.hand_move, env.cfg.hand_step, env.t = 300, torch.zeros(2), 0.04, torch.tensor([75, 75])
        task.tempo = Tempo(env, SimpleNamespace(w_fast=30.0, w_jerk=0.0, w_motion=0.0))
        task.grip = StubGrip(g)
        task.grip.cfg = with_options(tight=tight)
        first, last = step(task, clamp, 0.12), step(task, clamp, 0.12)  # hold_time: 2 steps
        assert first["r/fast"][0] == 0 and last["success"].tolist() == [True, False]
        assert last["r/fast"].tolist() == pytest.approx([30 * 0.75 * share, 0.0])


def test_tight_steps_are_counted_on_the_best_gripped_carried_object():
    x = {"digits": torch.tensor([[2, 3]]), "slip": torch.zeros(1, 2)}
    for g, up, tight in (([0.3, 0.1], [True, True], 1), ([0.3, 0.1], [False, True], 0), ([0.3, 0.1], [False] * 2, 0)):
        me = SimpleNamespace(cfg=with_options(tight=0.2), g=torch.tensor([g]))
        assert Grip.counts(me, torch.tensor([up]), x)["c/lift_tight"].item() == tight
    assert "c/lift_tight" not in Grip.counts(SimpleNamespace(cfg=GRIP, g=me.g), torch.tensor([[True, True]]), x)


def test_a_carried_object_counts_as_held_for_the_reach_term():
    env, task = clamp_env()  # world 0 carries slot 0, not held by the pinch rule
    env.cfg.collect.w_reach, env.cfg.collect.reach_scale = 1.0, 0.1
    env.geometry = SimpleNamespace(grasp_distance=lambda: torch.zeros(2, 3))
    assert step(task, reading({}), 0.05)["r/reach"].tolist() == [1.0, 1.0]
    task.grip = StubGrip(0.5)
    assert step(task, reading({}), 0.05)["r/reach"].tolist() == [0.0, 1.0]


def test_logged_rates():
    s = {k: torch.tensor(v) for k, v in dict(episodes=4.0, steps=10.0, ret=0.0, success=2.0, wrong=0.0, len=1.0,
                                             contact=0.0, touch_target=0.0).items()}
    s |= {f"c/{k}": torch.tensor(v) for k, v in dict(grip_quality=3.0, grip_firm=2.0, grip_digits=20.0, grip_slip=0.1,
                                                     lift_steps=5.0, ep_loose=4.0, succ_loose=1.0,
                                                     lift_tight=3.0, off_table=1.0).items()}
    out = rates(s)
    got = [out[f"rollout/{k}"].item() for k in ("grip_quality", "grip_firm_frac", "grip_digits", "grip_slip",
                                                "success_loose", "grip_tight_frac", "off_table_rate")]
    assert got == pytest.approx([0.6, 0.4, 4.0, 0.02, 0.25, 0.6, 0.25])


def test_preset_changes_only_rewards_start_states_and_hand_friction():
    """v35 against v32 (v29's setup) at the same network size: the same observation groups and limits."""
    from hydra import compose, initialize_config_dir
    with initialize_config_dir(str(CONFIGS), version_base="1.3"):
        old, new = (OmegaConf.to_container(compose("config", [f"+experiment={p}", "scale=grasp_8m"]), resolve=True) for p in (
            "blind_pinch_lift_ycb_scratch", "blind_firm_grip_ycb_scratch"))
        assert compose("config", ["+experiment=blind_firm_grip_ycb_scratch"]).touch_encoder.depth == 8  # its default
    assert (old["env"]["randomize"].pop("hand_friction"), new["env"]["randomize"].pop("hand_friction")) == (
        None, [0.6, 1.0])
    assert new["env"]["collect"].pop("grip")["gamma"] == new["ppo"]["gamma"]
    assert new["env"]["start"]["pregrasp"].pop("loose")["enabled"]
    assert not old["env"]["collect"].pop("grip")["enabled"]
    assert not old["env"]["start"]["pregrasp"].pop("loose")["enabled"]
    assert (old["env"]["start"]["pregrasp"].pop("p_end"), new["env"]["start"]["pregrasp"].pop("p_end")) == (0.05, 0.15)
    for c in (old, new):
        for key in ("name", "version", "description"):
            c.pop(key)
    assert old == new


def test_loose_starts(cfg):
    """A real bank: loose states are carried objects with part of the squeeze; their worlds are flagged and counted."""
    cfg.task, cfg.start.random, cfg.start.hand_posture, cfg.start.tilt_prob = "collect", True, "pinch", 1.0
    cfg.hand.coupling, cfg.collect.clamp.enabled, cfg.collect.grip.enabled = "claw", True, True
    cfg.start.pregrasp.merge_with(dict(enabled=True, steps=300, capture="touch", p_start=1.0, noise=0.0))
    cfg.start.pregrasp.loose.merge_with(dict(enabled=True, share=1.0, squeeze=[0.5, 0.5]))
    env = BinEnv(cfg, 16, history=10, device="cpu", seed=0)
    stats = PregraspBank(env, env.cfg.start.pregrasp).build()
    bank, n_sets = env.pregrasp, len(env.object_sets)
    assert stats["kept_loose"] == int(bank.count[n_sets:].sum()) > 0 and len(bank.count) == 2 * n_sets
    assert (bank.state["lead"][bank.state["loose"] == 0] == 0).all()
    env.reset()
    has = bank.count[n_sets:][env.world_set] > 0
    assert torch.equal(env.from_loose, has)
    assert ((env._extent_z() * env.slot_valid).amax(1)[has] >= env.cfg.start.pregrasp.loose.height[0] - 1e-4).all()
    lead = (env.q_target - env.sim.qpos[:, env.qadr])[:, 6:].abs().amax(1)
    assert (lead[has] > 0.01).all() and (env.task.grip.phi == 0).all()
    _, _, _, info = env.step(torch.zeros(16, 28))
    assert {"c/ep_loose", "c/succ_loose", "r/grip", "c/grip_quality"} <= set(info)
    env.sim.pool.shutdown()
