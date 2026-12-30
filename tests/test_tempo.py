"""Speed, smoothness and the skill schedule of the collect task (tacfind/envs/tempo.py), the sweep pay while carrying, and
the shake's range."""

import os
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from test_clamp import clamp_env, reading
from test_latent_hand import REPO, write_code
from test_resume import SMALL

from tacfind.envs.clamp import Shake
from tacfind.envs.tempo import Skill, Tempo
from tacfind.train.logger import RunLogger
from tacfind.train.trainer import Trainer

SKILL = SimpleNamespace(goal=0.7, rate=0.004, decay=0.9)


def tempo_env(t=(75, 300)):
    return SimpleNamespace(cfg=SimpleNamespace(hand_step=0.04), max_steps=300, t=torch.tensor(t),
                           hand_move=torch.tensor([0.02, 0.04]))


def test_fast_and_smooth_terms():
    term = Tempo(tempo_env(), SimpleNamespace(w_fast=30.0, w_jerk=0.3, w_motion=0.1))
    a, prev = torch.ones(2, 38), torch.zeros(2, 38)
    yes, free = torch.tensor([True, True]), torch.tensor([True, False])
    r, m = term(yes, free, a, prev, 0.0)
    assert r["r/fast"].tolist() == [22.5, 0.0] and (r["r/smooth"] == 0).all()  # a quarter of the time used; time out
    assert term(~yes, free, a, prev, 0.0)[0]["r/fast"].abs().max() == 0
    r, m = term(yes, free, a, prev, 0.5)
    assert torch.allclose(r["r/smooth"], -0.5 * torch.tensor([0.3 + 0.1 * 0.5, 0.3]))  # motion only while free
    assert m["m/hand_target_speed"].tolist() == [0.5, 1.0] and m["m/action_change"].tolist() == [1.0, 1.0]


def test_skill_rises_falls_and_survives_a_checkpoint():
    s = Skill(SKILL)
    s.update(5, 100)
    assert s.value == 0.0  # floor
    for _ in range(60):
        s.update(90, 100)
    top = s.value
    assert 0.1 < top <= 60 * 0.004 and s.mean > 0.85
    again = Skill(SKILL, s.state())
    for x in (s, again):
        x.update(0, 1000)
    assert again.value == s.value == pytest.approx(top - 0.004) and again.state() == s.state()
    for _ in range(400):
        s.update(1, 1)
    assert s.value == 1.0


def test_new_cells_pay_nothing_while_carrying():
    env, task = clamp_env()  # world 0 carries slot 0
    env.cfg.collect.w_new_cell = 0.03
    task.novelty = lambda r: {k: torch.full((2,), 2) for k in ("new_points", "new_objects", "new_cells", "objects",
                                                              "coverage")}
    task.novelty.reset = lambda mask: None
    info = {"height": torch.full((2, 3), 0.05), "timeout": torch.zeros(2, dtype=torch.bool)}
    pay = lambda: task(reading({}), info, torch.zeros(2, 28), torch.zeros(2, 28))[2]["r/new_cell"]  # noqa: E731
    assert torch.allclose(pay(), torch.tensor([0.06, 0.06]))
    env.cfg.collect.new_cell_free = True
    assert torch.allclose(pay(), torch.tensor([0.0, 0.06]))


def test_new_cells_pay_only_until_the_first_touch():
    env, task = clamp_env()
    env.cfg.collect.w_new_cell, env.cfg.collect.new_cell_search = 0.03, True
    task.novelty = lambda r: {k: torch.full((2,), 2) for k in ("new_points", "new_objects", "new_cells", "objects",
                                                              "coverage")}
    task.novelty.reset = lambda mask: None
    info = {"height": torch.zeros(2, 3), "timeout": torch.zeros(2, dtype=torch.bool)}
    pay = lambda r: task(r, info, torch.zeros(2, 28), torch.zeros(2, 28))[2]["r/new_cell"]  # noqa: E731
    touch = reading({1: (0, [1.0, 0.0, 0.0])})  # world 0: the index on slot 0
    assert torch.allclose(pay(touch), torch.tensor([0.06, 0.06]))  # the step of the touch still pays
    assert torch.allclose(pay(reading({})), torch.tensor([0.0, 0.06]))
    task.reset(torch.tensor([True, False]))
    assert torch.allclose(pay(reading({})), torch.tensor([0.06, 0.06]))


def test_new_cells_pay_less_when_swept_fast():
    """0.05 s per step: 5 mm = 0.1 m/s, 11.25 mm = 0.225 m/s, 20 mm = 0.4 m/s."""
    env, task = clamp_env()
    env.table_z, env.tcp_site, env.sim = 0.0, 0, SimpleNamespace(site_xpos=torch.zeros(2, 1, 3))
    env.cfg.collect.w_new_cell = 0.03
    task.novelty = lambda r: {k: torch.full((2,), 2) for k in ("new_points", "new_objects", "new_cells", "objects",
                                                              "coverage")}
    task.novelty.reset = lambda mask: None
    info = {"height": torch.zeros(2, 3), "timeout": torch.zeros(2, dtype=torch.bool)}

    def pay(dx: float) -> dict:
        env.sim.site_xpos[:, 0, 0] += dx
        return task(reading({}), info, torch.zeros(2, 28), torch.zeros(2, 28))[2]

    out = pay(0.02)
    assert torch.allclose(out["r/new_cell"], torch.tensor([0.06, 0.06])) and "m/sweep_speed" not in out  # off
    task.cell_speed = [0.15, 0.30]
    assert torch.allclose(pay(0.5)["r/new_cell"], torch.tensor([0.06, 0.06]))  # the first step: no speed yet
    assert torch.allclose(pay(0.005)["r/new_cell"], torch.tensor([0.06, 0.06]))
    out = pay(0.01125)
    assert torch.allclose(out["r/new_cell"], torch.tensor([0.03, 0.03]), atol=1e-5)
    assert torch.allclose(out["m/sweep_speed"], torch.full((2,), 0.225), atol=1e-4)
    assert (pay(0.02)["r/new_cell"] == 0).all()
    task.reset(torch.tensor([True, False]))
    out = pay(0.02)  # world 0 jumped to a new start: the metric is world 1's alone
    assert torch.allclose(out["r/new_cell"], torch.tensor([0.06, 0.0]))
    assert torch.allclose(out["m/sweep_speed"], torch.full((2,), 0.4), atol=1e-4)


def test_new_points_pay_less_when_felt_fast():
    """0.05 s per step: 5 mm = 0.1 m/s, 8.75 mm = 0.175 m/s, 12.5 mm = 0.25 m/s."""
    env, task = clamp_env()
    env.table_z, env.tcp_site, env.sim = 0.0, 0, SimpleNamespace(site_xpos=torch.zeros(2, 1, 3))
    env.cfg.collect.w_new_point, env.cfg.collect.w_new_object, env.cfg.collect.w_new_cell = 0.15, 0.0, 0.03
    task.novel = True
    task.novelty = lambda r: {k: torch.full((2,), 2) for k in ("new_points", "new_objects", "new_cells", "objects",
                                                              "coverage")}
    info = {"height": torch.zeros(2, 3), "timeout": torch.zeros(2, dtype=torch.bool)}

    def pay(dx: float) -> list[float]:
        env.sim.site_xpos[:, 0, 0] += dx
        out = task(reading({}), info, torch.zeros(2, 28), torch.zeros(2, 28))[2]
        return [out[k][0].item() for k in ("r/new_point", "r/new_cell")]

    assert pay(0.02) == pytest.approx([0.3, 0.06])  # off
    task.point_speed, task.cell_speed = [0.10, 0.25], [0.15, 0.30]
    assert pay(0.5) == pytest.approx([0.3, 0.06])  # the first step: no speed yet
    assert pay(0.005) == pytest.approx([0.3, 0.06], abs=1e-5)
    assert pay(0.00875) == pytest.approx([0.15, 0.05], abs=1e-5)  # both options read the one speed of the step
    assert pay(0.0125) == pytest.approx([0.0, 0.02], abs=1e-5)


@pytest.mark.parametrize("skill, lo, hi", [(0.0, 0.5, 1.5), (0.5, 0.75, 2.0), (1.0, 1.0, 2.5)])
def test_shake_range_follows_the_skill(skill, lo, hi):
    n, k = 500, 2
    env = SimpleNamespace(n=n, k=k, device="cpu", t=torch.zeros(n, dtype=torch.long), gen=torch.Generator(),
                          cfg=SimpleNamespace(timestep=0.002, substeps=25), obj_body=torch.tensor([1, 2]),
                          active=torch.arange(k).expand(n, k), gravity=torch.tensor([0, 0, -10.0]),
                          randomizer=SimpleNamespace(mass=torch.full((n, 3), 0.1)), xfrc_shake=torch.zeros(n, 3, 6),
                          task=SimpleNamespace(skill=skill))
    sh = Shake(env, SimpleNamespace(scale=[0.5, 1.5], hard_scale=[1.0, 2.5], period=0.2, min_height=0.05))
    sh(torch.ones(n, k, dtype=torch.bool), torch.full((n, k), 0.1))
    f = sh.force.norm(dim=-1)  # weight: 1 N
    assert lo <= f.min() < lo + 0.05 and hi - 0.05 < f.max() <= hi + 1e-5


def test_v37_run_pauses_resumes_and_evaluates(cfg, tmp_path):
    """Two iterations of the preset, a resume to three with the saved skill, numbered step checkpoints, the hand code
    copy; an evaluation trainer keeps skill 0 (the easy shake)."""
    code = write_code(tmp_path / "code.pt")
    small = [o for o in SMALL if not o.startswith("+experiment")]

    def run(*more, training=True):
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            c = compose("config", ["+experiment=blind_human_hand_ycb", *small, f"env.hand.code.path={code}",
                                   "env.start.pregrasp.steps=2", "env.collect.skill.goal=0.0", "ckpt_steps=16",
                                   f"runs_dir={tmp_path / 'runs'}", *more])
        r = torch.load(f"{c.resume}/ckpt/latest.pt", weights_only=False) if c.resume else None
        log = RunLogger(c, None, r and r["env_steps"], r and r["time"])
        return Trainer(c, log, training=training), log

    tr, log = run("train.stages.collector.iters=2")
    tr.run(), tr.close()
    assert tr.buf.step["action"].shape[-1] == 38 and tr.skill.value == pytest.approx(0.008)
    assert (log.dir / "hand_code.pt").is_file() and len(list((log.dir / "ckpt").glob("collector_*M.pt"))) >= 1
    assert {"skill/value", "reward/fast", "reward/smooth", "reward/new_cell", "rollout/hand_corr",
            "rollout/hand_z_limit"} <= set(log.records[-1])
    old = log.dir / "ckpt" / "collector_9M.pt"
    old.touch(), os.utime(old, (0, 0))  # an earlier numbered copy: ckpt_steps_keep removes it
    again, _ = run("train.stages.collector.iters=3", f"resume={log.dir}", "ckpt_steps_keep=1")
    assert again.skill.value == pytest.approx(0.008) and str(again.env.latent.path).startswith(str(log.dir.resolve()))
    again.run(), again.close()
    assert [p.name for p in (log.dir / "ckpt").glob("collector_*M.pt")] == ["collector_0M.pt"]
    assert again.env.task.skill == pytest.approx(0.008) and again.skill.value == pytest.approx(0.012)
    ev, _ = run(training=False)
    assert ev.skill is None and ev.env.task.skill == 0.0
    ev.close()
