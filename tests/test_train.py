"""Trainer tests: history windows vs a brute-force reconstruction, GAE by hand, and every stage of every scheme for one
iteration on the CPU reference backend with 2 worlds (losses finite, the right modules learn, run-directory files)."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import imageio  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from tacfind.networks.model import Percept  # noqa: E402
from tacfind.train.find import candidates  # noqa: E402
from tacfind.train.logger import RunLogger  # noqa: E402
from tacfind.train.rollout import Rollout, gae  # noqa: E402
from tacfind.train.stages import parse_stages  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402

torch.set_num_threads(4)
REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------------- windows --
def test_windows_match_brute_force():
    """Two iterations with episode boundaries inside and across them: indexed windows == per-world reconstruction."""
    N, T, H, n_lib, D = 3, 6, 4, 5, 2
    g = torch.Generator().manual_seed(0)
    buf, timeline = Rollout(N, T, H, n_lib, torch.device("cpu")), [[] for _ in range(N)]
    firsts = {0: [0, 1, 2], 3: [1], 5: [0], 7: [2], 8: [1], 10: [0, 2]}  # global step -> worlds starting an episode

    def add(k, step):
        first = torch.zeros(N, dtype=torch.bool)
        first[firsts.get(step, [])] = True
        f = dict(o=torch.randn(N, D, generator=g), pts=torch.randn(N, 5, 7, generator=g),
                 valid=torch.rand(N, 5, generator=g) < 0.1, first=first, target=torch.randint(n_lib, (N,), generator=g),
                 obj=torch.randint(-1, n_lib, (N, 5), generator=g), conf_gt=torch.rand(N, generator=g),
                 priv=torch.randn(N, 3, generator=g))
        buf.add_obs(k, **f)
        for n in range(N):
            timeline[n].append({key: v[n] for key, v in f.items()})

    def brute(n, step):
        start = max(s for s in range(step + 1) if timeline[n][s]["first"])
        rows = []
        for j in range(H):
            s = step - H + 1 + j
            ok = s >= start
            e = timeline[n][s] if ok else None
            age = (H - 1 - j) / (H - 1)
            valid = e["valid"] & ok if ok else torch.zeros(5, dtype=torch.bool)
            pts = torch.cat([e["pts"], torch.full((5, 1), age)], -1) * valid[:, None] if ok else torch.zeros(5, 8)
            rows.append((e["o"] if ok else torch.zeros(D), ok, pts, valid, e["obj"] if ok else None))
        objs = Counter(int(o) for _, ok, _, v, obj in rows if ok for o, vv in zip(obj, v) if vv and o >= 0)
        top = max(objs.values()) if objs else 0
        touched = min(o for o, c in objs.items() if c == top) if objs else -1
        return (torch.stack([r[0] for r in rows]), torch.tensor([r[1] for r in rows]),
                torch.cat([r[2] for r in rows]), torch.cat([r[3] for r in rows]), touched, timeline[n][step])

    add(T + H - 1, 0)  # the "next observation" slot; advance() moves it to step 0
    step = 0
    for _ in range(2):
        buf.advance()
        for t in range(T):
            step += 1
            add(t + H, step)
        t_idx, n_idx = torch.arange(T + 1).repeat_interleave(N), torch.arange(N).repeat(T + 1)
        w = buf.window(t_idx, n_idx)
        for b, (t, n) in enumerate(zip(t_idx.tolist(), n_idx.tolist())):
            o, hm, pts, tm, touched, last = brute(n, step - T + t)
            assert torch.equal(w["obs_hist"][b], o) and torch.equal(w["hist_mask"][b], hm)
            assert torch.allclose(w["touch_pts"][b], pts) and torch.equal(w["touch_mask"][b], tm)
            assert int(w["touched"][b]) == touched and w["conf_gt"][b] == last["conf_gt"]
            assert w["target"][b] == last["target"] and torch.equal(w["priv"][b], last["priv"])
        has = buf.has_contact()
        assert torch.equal(has, w["touch_mask"].any(1).view(T + 1, N)[:T]) and has.any() and not has.all()
    assert not w["hist_mask"].all() and w["hist_mask"].any()  # the case covers masked and unmasked steps


def test_gae_by_hand():
    reward, value = torch.tensor([[1.0], [2.0], [3.0]]), torch.full((3, 1), 0.5)
    done = torch.tensor([[False], [True], [False]])
    adv, ret = gae(reward, value, done, torch.tensor([1.0]), gamma=0.9, lam=0.8)
    # t=2: 3 + 0.9 * 1 - 0.5 = 3.4; t=1 (terminal): 2 - 0.5 = 1.5; t=0: 1 + 0.45 - 0.5 + 0.72 * 1.5 = 2.03
    assert torch.allclose(adv[:, 0], torch.tensor([2.03, 1.5, 3.4])) and torch.allclose(ret, adv + 0.5)


# ------------------------------------------------------------------------------------------------- stages --
SMALL = ["env.sim=cpu", "env.bank_size=4", "n_envs=2", "rollout_steps=8", "history=10", "scale=small",
         "optim.batch_size.perception=8", "optim.batch_size.ppo=8", "optim.epochs=1", "max_iters=1", "viz_every=1", "viz_steps=3", "perceive_chunk=1",
         "device=cpu", "env.objects.n_points=192"]


@pytest.fixture(autouse=True)
def assets():
    if not (REPO / "third_party" / "sharpa").is_dir():
        pytest.skip("robot assets missing: run scripts/fetch_assets.py")


def make_cfg(tmp_path, *overrides):
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        return compose("config", [*SMALL, f"runs_dir={tmp_path}", *overrides])


def snapshot(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def changed(before, after, prefix):
    return any(not torch.equal(before[k], after[k]) for k in before if k.startswith(f"{prefix}."))


def run_checked(cfg) -> tuple[Trainer, RunLogger]:
    """Run every stage; after each, the trained modules changed and all others did not."""
    logger = RunLogger(cfg)
    tr = Trainer(cfg, logger)
    warm = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    for _ in range(25):  # explorer steps until some windows hold contacts (the hand needs a few s to touch)
        tr.collect(warm, 0)
        if tr.buf.pos["valid"][-1].any():
            break
    assert tr.buf.pos["valid"].any()
    sampled, losses = [], tr.losses

    def recording_losses(stage, t, n, adv, ret):  # which windows each stage trains on
        sampled.append((len(t), bool(tr.buf.has_contact()[t, n].all())))
        return losses(stage, t, n, adv, ret)

    tr.losses = recording_losses
    for stage in parse_stages(cfg.train, tr.model, cfg.optim, max_iters=cfg.max_iters):
        before = snapshot(tr.model)
        sampled.clear()
        tr.run_stage(stage)
        after = snapshot(tr.model)
        n_contact = int(tr.buf.has_contact().sum())
        if stage.contact_only:  # contrastive (+ uniform, chamfer): only windows that hold a touch
            assert all(ok for _, ok in sampled) and sum(k for k, _ in sampled) == n_contact > 0, stage.name
        else:  # confidence / PPO: every window, in minibatches of at most batch_size
            assert sum(k for k, _ in sampled) == cfg.rollout_steps * cfg.n_envs * stage.epochs, stage.name
        assert max(k for k, _ in sampled) <= stage.batch_size
        for name in ["touch_encoder", "target_encoder", "matcher.embed", "matcher.confidence", "policy"]:
            trained = any(name == s or name.startswith(f"{s}.") for s in stage.train)
            assert changed(before, after, name) == trained, (stage.name, name)
    logger.close("done")
    tr.env.sim.pool.shutdown()
    return tr, logger


def check_run_dir(run: Path, stages: list[str]):
    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    assert {r["stage"] for r in rows} == set(stages)
    for r in rows:
        assert {"step", "iter", "stage", "time", "rollout/contact_frac", "rollout/contact_window_frac",
                "perf/env_steps_per_s"} <= set(r)
        assert all(v is None or abs(v) < 1e9 for k, v in r.items() if "/" in k)  # finite (NaN -> null)
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "done" and summary["params"]["total"] > 0 and summary["env_steps"] > 0
    assert set(summary["stages"]) == set(stages)
    for s in stages:
        assert (run / "ckpt" / f"{s}.pt").is_file() and list((run / "videos").glob(f"{s}_*.mp4"))
    assert (run / "ckpt" / "last.pt").is_file() and (run / "figures" / "curves.png").is_file()
    assert (run / "config.yaml").is_file() and (run / "git.txt").is_file() and list((run / "tb").iterdir())
    return rows


@pytest.mark.parametrize("matcher", ["points", "latent", "latent_head"])
def test_staged(tmp_path, matcher):
    cfg = make_cfg(tmp_path, f"matcher={matcher}", f"name=staged_{matcher}")
    tr, logger = run_checked(cfg)
    rows = check_run_dir(logger.dir, ["contrastive", "confidence", "encoder_ppo", "policy_ppo"])
    by_stage = {r["stage"]: r for r in rows}
    assert by_stage["contrastive"]["loss/uniform"] is not None and by_stage["confidence"]["conf/mae"] is not None
    assert by_stage["encoder_ppo"]["loss/policy"] is not None and by_stage["policy_ppo"]["ppo/entropy"] is not None
    for key in ["loss/contrastive", "loss/chamfer", "loss/confidence", "loss/policy", "loss/value"]:
        assert all(r[key] is not None for r in rows if key in r)
    if matcher != "points":  # the alias touch_side includes the touch encoder for these matchers
        assert "touch_encoder" in parse_stages(cfg.train, tr.model, cfg.optim)[0].train
    if matcher == "points":  # a second run starts from the first one's weights and runs only the PPO stages
        ckpt = torch.load(logger.dir / "ckpt" / "last.pt")
        cfg2 = make_cfg(tmp_path, f"init_from={logger.dir}", "run_stages=[policy_ppo]", "name=second")
        logger2 = RunLogger(cfg2)
        tr2 = Trainer(cfg2, logger2)
        assert all(torch.equal(v, ckpt["model"][k]) for k, v in tr2.model.state_dict().items())
        tr2.run()
        logger2.close("done")
        tr2.env.sim.pool.shutdown()
        check_run_dir(logger2.dir, ["policy_ppo"])
        evaluate_script(tmp_path, logger.dir)


def evaluate_script(tmp_path, run: Path):
    """scripts/evaluate.py on the zero-shot objects: one eval row with finished episodes, a video, status done."""
    out = subprocess.run([sys.executable, str(REPO / "scripts" / "evaluate.py"), "--run", str(run), "--episodes", "2",
                          "--split", "test", "env.timeout=0.4", "viz_steps=3", "perceive_chunk=4"],
                         cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    (ev,) = tmp_path.glob("*_eval_*_test_policy")
    (row,) = [json.loads(line) for line in (ev / "metrics.jsonl").read_text().splitlines()]
    assert row["stage"] == "eval" and row["rollout/episodes"] >= 2 and row["rollout/success_rate"] is not None
    assert row["conf/mae"] is not None and (ev / "videos" / "eval_policy.mp4").is_file()
    assert json.loads((ev / "summary.json").read_text())["status"] == "done"


def test_rollout_logp_equals_update_logp(tmp_path):
    """The window used when acting is the one rebuilt in the update: same weights -> same log-probabilities."""
    cfg = make_cfg(tmp_path, "train=joint")
    tr = Trainer(cfg, RunLogger(cfg))
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    tr.model.set_trainable(stage.train)
    tr.collect(stage, 0)
    tr.collect(stage, 1)  # the second iteration's windows reach back into the first one
    t, n = torch.arange(cfg.rollout_steps).repeat_interleave(2), torch.arange(2).repeat(cfg.rollout_steps)
    with torch.no_grad():
        w = tr.buf.window(t, n)
        p = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"],
                              tr.model.encode_target(tr.clouds)[tr.lib_pos[w["target"]]])
        dist, value, _ = tr.model.act(w["obs_hist"], p, w["priv"])
    st = tr.buf.step
    assert torch.allclose(dist.log_prob(st["action"][t, n]).sum(-1), st["logp"][t, n], atol=1e-3)
    assert torch.allclose(value, st["value"][t, n], atol=1e-4)
    tr.env.sim.pool.shutdown()


def test_joint_via_hydra_cli(tmp_path):
    """scripts/train.py end to end: Hydra keeps the working directory, the run lands in runs_dir."""
    out = subprocess.run([sys.executable, str(REPO / "scripts" / "train.py"), *SMALL, f"runs_dir={tmp_path}",
                          "train=joint", "name=joint"], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    (run,) = tmp_path.glob("*_joint")
    rows = check_run_dir(run, ["joint"])
    assert all(rows[-1][k] is not None for k in ["loss/policy", "loss/contrastive", "loss/confidence", "ppo/kl"])
    summary = json.loads((run / "summary.json").read_text())
    assert summary["choices"]["train"] == "joint" and summary["choices"]["experiment"] is None
    assert "train=joint" in summary["overrides"]
    assert sorted(p.name for p in tmp_path.iterdir()) == [run.name]  # Hydra wrote nothing else


def test_experiment_presets():
    """Every preset composes, names itself after its file, and has a one-line description."""
    for path in sorted((REPO / "configs" / "experiment").glob("*.yaml")):
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            cfg = compose("config", [f"+experiment={path.stem}"])
        assert cfg.name == path.stem and cfg.description and "\n" not in cfg.description, path.stem
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", ["+experiment=E004_matcher_latent_head"])
    assert cfg.matcher.tokenizer._target_.endswith("LatentHeadTokenizer")


def test_live_view_spectates_only(tmp_path, monkeypatch):
    """live_port set: one viewer sync per env step; a browser push, driver switch, reset or pause changes nothing."""
    from types import SimpleNamespace

    from tacfind.viz import live

    syncs = []

    def fake_start(self):  # stands in for the web server
        self.handle = SimpleNamespace(sync=lambda m, d: syncs.append(1), send_to_viewer=lambda msg: None,
                                      is_running=lambda: True, close=lambda: None)
        self.port = 0
        return self

    monkeypatch.setattr(live.LiveViewer, "start", fake_start)
    cfg = make_cfg(tmp_path, "live_port=0", "viz_world=1")
    tr = Trainer(cfg, RunLogger(cfg))
    pushes = []
    tr.env.perturb = lambda w, f: pushes.append(w)
    bridge = tr.live.bridge
    bridge.xfrc[:] = 1.0  # the browser user drags a body ...
    bridge.cmd.driver, bridge.cmd.paused, bridge.cmd.resets = "manual", True, [0]  # ... and asks for control
    t_before = tr.env.t.clone()
    tr.collect(parse_stages(cfg.train, tr.model, cfg.optim)[0], 0)
    assert len(syncs) == cfg.rollout_steps and tr.live.world == 1
    assert not pushes and not tr.env.override_mask.any() and (tr.env.t - t_before == cfg.rollout_steps).all()
    tr.close()


def test_collector_preset(tmp_path):
    """+experiment=collector: one blind PPO stage on the collect task; per-term rewards, rates and per-object lift
    success in metrics.jsonl, a three-view video, curves and the per-object figure; the matcher is never used."""
    cfg = make_cfg(tmp_path, "+experiment=collector", "name=collector")
    assert cfg.env.task == "collect" and cfg.policy.blind and list(cfg.train.stages) == ["collector"]
    logger = RunLogger(cfg)
    tr = Trainer(cfg, logger)
    before = snapshot(tr.model)
    tr.run()
    logger.close("done")
    tr.env.sim.pool.shutdown()
    after = snapshot(tr.model)
    assert changed(before, after, "policy") and changed(before, after, "touch_encoder")
    assert not changed(before, after, "matcher") and not changed(before, after, "target_encoder")
    rows = check_run_dir(logger.dir, ["collector"])
    for key in ["reward/sense", "reward/grab", "reward/lift", "reward/action_rate", "rollout/grab_frac",
                "rollout/contact_frac", "rollout/success_rate", "loss/policy"]:
        assert key in rows[-1], key
    assert {f"lift_obj/{o.family}" for o in tr.env.split_objects} <= set(rows[-1])
    assert (logger.dir / "figures" / "lift_per_object.png").is_file()
    (video,) = [v for v in (logger.dir / "videos").glob("collector_*.mp4") if not v.stem.endswith("_field")]
    assert len(list((logger.dir / "videos").glob("collector_*_field.mp4"))) == 1  # the many-robot field view too
    frame = imageio.get_reader(video).get_data(0)
    w, h = cfg.env.render.view_size
    assert frame.shape[1] == 3 * w and frame.shape[0] > h  # overview, side, hand side by side, caption below


@pytest.mark.parametrize("preset", ["perception_points", "perception_latent"])
def test_perception_with_frozen_actor(tmp_path, preset):
    """Stage 1 presets: the pretrained blind policy and touch encoder (`init_only`) act frozen with their own action
    noise; contrastive trains target encoder + matcher.embed, confidence trains matcher.confidence; retrieval,
    confidence, coverage and zero-shot metrics are logged; the video caption carries the matcher's view."""
    small = ["heldout_probe.n_envs=2", "env.start.tilt_prob=0.0"]
    base = make_cfg(tmp_path, "+experiment=perception_points", "init_from=null", "heldout_probe.every=0")
    source = Trainer(base, None)
    with torch.no_grad():  # a "pretrained" checkpoint that differs from a fresh initialisation everywhere
        for v in source.model.parameters():
            v.add_(0.01)
    torch.save({"model": source.model.state_dict()}, tmp_path / "pretrained.pt")
    source.close()
    ckpt = torch.load(tmp_path / "pretrained.pt")["model"]
    cfg = make_cfg(tmp_path, f"+experiment={preset}", f"init_from={tmp_path / 'pretrained.pt'}", f"name={preset}",
                   *small)
    logger = RunLogger(cfg)
    tr = Trainer(cfg, logger)
    frozen = lambda k: k.startswith(("policy.", "touch_encoder."))  # noqa: E731
    assert all(torch.equal(v, ckpt[k]) == frozen(k) for k, v in tr.model.named_parameters() if k in ckpt)
    warm = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    warm.actor = "explorer"
    for _ in range(25):  # explorer steps until the last window holds contacts: the policy's windows reach back to it
        tr.collect(warm, 0)
        if tr.buf.pos["valid"][-1].any():
            break
    before = snapshot(tr.model)
    tr.run()
    logger.close("done")
    after = snapshot(tr.model)
    tr.close()
    assert not changed(before, after, "policy") and not changed(before, after, "touch_encoder")
    assert changed(before, after, "target_encoder") and changed(before, after, "matcher.embed")
    assert changed(before, after, "matcher.confidence")
    rows = check_run_dir(logger.dir, ["contrastive", "confidence"])
    first = rows[0]
    for key in ["loss/contrastive", "loss/uniform", "acc/top1_library", "acc/top1_scene", "acc/chance_scene",
                "conf/auroc_target", "data/touch_points", "ctime/top1_library_0-1s", "heldout/acc_top1_library",
                "heldout/acc_top1_scene", "heldout/loss_contrastive", "heldout/loss_confidence", "heldout/contact_frac"]:
        assert key in first, key
    assert ("data/touch_tokens" in first) == (preset == "perception_points")
    assert {f"data_obj/{o.family}" for o in tr.env.split_objects} <= set(first)
    assert {f"heldout_obj/{o.family}" for o in tr.probe.state["env"].split_objects} <= set(first)
    assert rows[-1]["loss/confidence"] is not None and "heldout/conf_auroc_target" in rows[-1]
    assert (logger.dir / "figures" / "data_per_object.png").is_file()
    assert (logger.dir / "figures" / "heldout_data_per_object.png").is_file()
    (video,) = [v for v in (logger.dir / "videos").glob("contrastive_*.mp4")]
    frame = imageio.get_reader(video).get_data(0)
    assert frame.shape[0] == cfg.env.render.view_size[1] + 14 * 4 + 6  # caption: 3 collect lines + the matcher line


def stored_percept_rebuilds_the_actor_input(tr):
    """The PPO update of a scene-set actor (frozen perception) reads the stored statistics: the Percept that `losses`
    hands to `act` gives exactly the rollout's actor input (rel, z_diff, confidence) and log-probabilities."""
    stage = parse_stages(tr.cfg.train, tr.model, tr.cfg.optim)[0]
    tr.model.set_trainable(stage.train)
    tr.recompute = (False, False)
    for _ in range(25):
        tr.collect(stage, 0)
        if tr.buf.has_contact().any():
            break
    t, n = torch.arange(tr.T).repeat_interleave(tr.N), torch.arange(tr.N).repeat(tr.T)
    w, st = tr.buf.window(t, n), {k: v[t, n] for k, v in tr.buf.step.items()}
    with torch.no_grad():
        lib = tr.model.encode_target(tr.clouds)
        fresh = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"],
                                  lib[tr.lib_pos[w["target"]]], candidates(w, tr.lib_pos, lib))
    seen, real = {}, tr.model.act
    tr.model.act = lambda obs, p, *a, **k: seen.update(p=p) or real(obs, p, *a, **k)
    zero = torch.zeros(len(t))
    with torch.no_grad():
        tr.losses(stage, t, n, zero, zero)
    del tr.model.act
    p = seen["p"]
    assert torch.equal(p.rel, st["rel"]) and torch.equal(p.z_diff, st["z_diff"])
    assert torch.allclose(p.rel, fresh.rel, atol=1e-5) and torch.allclose(p.conf_logit, fresh.conf_logit, atol=1e-5)
    with torch.no_grad():
        dist = real(w["obs_hist"], p, w["priv"])[0]
    assert torch.allclose(dist.log_prob(st["action"]).sum(-1), st["logp"], atol=1e-4)


def test_find_presets(tmp_path):
    """v15 find_perception / v16 find_blind / v17 find_direct / v18 find_scene_set from a v14-like checkpoint (blind
    policy + trained perception): every module loads; at step 0 the sighted, direct and scene-set policies act and
    value exactly as the blind one on the same windows (zero columns), while they really receive the matcher's outputs
    / z_target / scene statistics and the blind one zeros; v18's update rebuilds its rollout input from the stored
    statistics; only the policy trains; the task metrics (v18: the scene statistics during holds),
    the confidence at its events and the zero-shot task probe are logged; the video caption carries the task lines."""
    small = ["heldout_probe.n_envs=2", "heldout_probe.iters=1", "env.start.tilt_prob=0.0", "viz_steps=3"]
    base = make_cfg(tmp_path, "+experiment=perception_latent", "init_from=null", "heldout_probe.every=0")
    source = Trainer(base, None)
    with torch.no_grad():
        for v in source.model.parameters():
            v.add_(0.01 * torch.randn_like(v))
    torch.save({"model": source.model.state_dict()}, tmp_path / "v14.pt")
    source.close()
    ckpt = torch.load(tmp_path / "v14.pt")["model"]
    trainers = {}
    for preset in ("find_perception", "find_blind", "find_direct", "find_scene_set"):
        cfg = make_cfg(tmp_path, f"+experiment={preset}", f"init_from={tmp_path / 'v14.pt'}", f"name={preset}",
                       *small)
        assert cfg.env.collect.target.enabled and cfg.env.timeout == 20.0 and list(cfg.train.stages) == ["find"]
        trainers[preset] = (cfg, Trainer(cfg, RunLogger(cfg)))
    sighted, blind, direct, scene = (trainers[k][1] for k in ("find_perception", "find_blind", "find_direct",
                                                              "find_scene_set"))
    assert sighted.find and not sighted.model.blind and blind.model.blind and direct.model.direct
    assert scene.model.scene_set and not sighted.model.scene_set
    for k, v in ckpt.items():
        same = [torch.equal(tr.model.state_dict()[k], v) for tr in (sighted, blind, direct, scene)
                if k in tr.model.state_dict()]
        assert all(same) or k.startswith("policy.") and k.endswith(("0.weight", "log_std")), k
    assert (blind.model.policy.log_std >= -1.0).all()
    warm = parse_stages(trainers["find_blind"][0].train, blind.model, blind.cfg.optim)[0]
    for _ in range(25):  # until the windows hold contacts (the confidence then varies)
        blind.collect(warm, 0)
        if blind.buf.pos["valid"][-1].any():
            break
    n, t = torch.arange(blind.N), torch.full((blind.N,), blind.T - 1)
    w = blind.buf.window(t, n)
    lib = blind.model.encode_target(blind.clouds)
    code = lib[blind.lib_pos[w["target"]]]
    outs = {}
    for name, tr in (("sighted", sighted), ("blind", blind), ("direct", direct), ("scene", scene)):
        cand = candidates(w, blind.lib_pos, lib) if tr.model.scene_set else None
        p = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"], code, cand)
        outs[name] = tr.model.act(w["obs_hist"], p, w["priv"])[:2]
    assert torch.equal(cand.target, blind.lib_pos[w["target"]]) and (cand.scene >= 0).any(1).all()
    assert p.rel.std(0).sum() > 0 and p.rel[:, 0].le(1).all()  # the scene-set actor really gets statistics
    assert torch.allclose(outs["sighted"][0].mean, outs["blind"][0].mean, atol=1e-6)
    assert torch.allclose(outs["sighted"][1], outs["blind"][1], atol=1e-6)
    assert torch.allclose(outs["direct"][0].mean, outs["blind"][0].mean, atol=1e-6)
    assert torch.allclose(outs["direct"][1], outs["blind"][1], atol=1e-6)
    assert torch.allclose(outs["scene"][0].mean, outs["blind"][0].mean, atol=1e-6)
    assert torch.allclose(outs["scene"][1], outs["blind"][1], atol=1e-6)
    stored_percept_rebuilds_the_actor_input(scene)
    for preset, (cfg, tr) in trainers.items():
        before = snapshot(tr.model)
        tr.run()
        tr.log.close("done")
        after = snapshot(tr.model)
        tr.close()
        assert changed(before, after, "policy")
        assert not any(changed(before, after, m) for m in ("touch_encoder", "target_encoder", "matcher"))
        rows = check_run_dir(tr.log.dir, ["find"])
        for key in ["rollout/success_rate", "rollout/wrong_pick_rate", "rollout/timeout_rate", "reward/lift",
                    "reward/carry_distractor", "reward/wrong_pick", "reward/target_success", "heldout/success_rate",
                    "heldout/wrong_pick_rate", "loss/policy", "rollout/carry_distractor_frac"] + [
                    "rel/p_target_hold_target", "rel/margin_hold_distractor", "rel/top1_hold",
                    "heldout/rel_top1_hold"] * (preset == "find_scene_set"):
            assert key in rows[-1], (preset, key)
        (video,) = list((tr.log.dir / "videos").glob("find_*.mp4"))
        frame = imageio.get_reader(video).get_data(0)
        assert frame.shape[0] == cfg.env.render.view_size[1] + 14 * 3 + 6 and frame.shape[1] == 3 * \
            cfg.env.render.view_size[0]


@pytest.mark.parametrize("preset", ["find_memory", "find_memory_scene", "find_dwell"])
def test_find_memory(tmp_path, preset):
    """v19 find_memory (v20 find_memory_scene) from a v14-like checkpoint: at step 0 it acts and values exactly as the
    blind actor on the same windows while it really receives a non-empty memory block; the PPO update rebuilds the
    rollout's actor input from the stored block (same input, same log-probabilities); only the policy trains; the
    memory metrics, the bonus term and the zero-shot probe's memory rates are logged; the video carries the inset."""
    small = ["heldout_probe.n_envs=2", "heldout_probe.iters=1", "env.start.tilt_prob=0.0", "viz_steps=3"]
    base = make_cfg(tmp_path, "+experiment=perception_latent", "init_from=null", "heldout_probe.every=0")
    source = Trainer(base, None)
    torch.save({"model": source.model.state_dict()}, tmp_path / "v14.pt")
    source.close()
    blind_cfg = make_cfg(tmp_path, "+experiment=find_blind", f"init_from={tmp_path / 'v14.pt'}", "name=blind", *small)
    cfg = make_cfg(tmp_path, f"+experiment={preset}", f"init_from={tmp_path / 'v14.pt'}", f"name={preset}", *small)
    assert cfg.version == {"find_memory": "v19", "find_memory_scene": "v20", "find_dwell": "v22"}[preset]
    assert cfg.env.timeout == 20.0
    blind, tr = Trainer(blind_cfg, None), Trainer(cfg, RunLogger(cfg))
    assert tr.model.spatial and tr.memory is not None and tr.model.scene_set == (preset != "find_memory")
    assert tr.memory.clean == tr.memory.dwell == (preset == "find_dwell")
    stage = parse_stages(cfg.train, tr.model, cfg.optim)[0]
    tr.model.set_trainable(stage.train)
    for _ in range(25):  # until the windows hold contacts (the memory then holds confidences)
        tr.collect(stage, 0)
        if tr.buf.has_contact().any() and tr.memory.contact.any():
            break
    st = tr.buf.step
    assert st["spatial"].shape == (tr.T, tr.N, 327) and st["spatial"][..., -1].gt(0).all()  # time left
    assert st["spatial"][..., 320].std() > 0  # the hand's x moves
    t, n = torch.arange(tr.T).repeat_interleave(tr.N), torch.arange(tr.N).repeat(tr.T)
    w = tr.buf.window(t, n)
    with torch.no_grad():
        lib = tr.model.encode_target(tr.clouds)
        cand = candidates(w, tr.lib_pos, lib) if tr.model.scene_set else None
        p = tr.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"],
                              lib[tr.lib_pos[w["target"]]], cand)
        d1, v1, _ = tr.model.act(w["obs_hist"], p, w["priv"], extra={"spatial": st["spatial"][t, n]})
        pb = blind.model.perceive(w["obs_hist"], w["hist_mask"], w["touch_pts"], w["touch_mask"], None)
        d0, v0, _ = blind.model.act(w["obs_hist"], pb, w["priv"])
    blind.close()
    assert torch.allclose(d0.mean, d1.mean, atol=1e-6) and torch.allclose(v0, v1, atol=1e-6)  # step 0 == v12
    seen, real = {}, tr.model.act
    tr.model.act = lambda obs, p, *a, **k: seen.update(extra=a[3] if len(a) > 3 else k.get("extra")) or real(
        obs, p, *a, **k)
    tr.recompute = (False, False)
    zero = torch.zeros(len(t))
    with torch.no_grad():
        tr.losses(stage, t, n, zero, zero)
    del tr.model.act
    assert torch.equal(seen["extra"]["spatial"], st["spatial"][t, n])  # the stored block is the actor's input
    with torch.no_grad():
        dist = tr.model.act(w["obs_hist"], Percept(p.z_touch, st["z_diff"][t, n], st["conf_logit"][t, n], None,
                                                   rel=st["rel"][t, n] if "rel" in st else None),
                            w["priv"], extra={"spatial": st["spatial"][t, n]})[0]
    assert torch.allclose(dist.log_prob(st["action"][t, n]).sum(-1), st["logp"][t, n], atol=1e-4)
    before = snapshot(tr.model)
    tr.run()
    tr.log.close("done")
    after = snapshot(tr.model)
    tr.close()
    assert changed(before, after, "policy")
    assert not any(changed(before, after, m) for m in ("touch_encoder", "target_encoder", "matcher"))
    rows = check_run_dir(tr.log.dir, ["find"])
    bonus = "reward/mem_dwell" if preset == "find_dwell" else "reward/mem_cell"
    for key in [bonus, "rollout/target_contact_before_lift_s", "mem/visited_frac", "mem/cells_contact", "mem/conf_max", "mem/lift_at_best",
                "heldout/mem_visited_frac", "rollout/success_rate"]:
        assert key in rows[-1], key
    (video,) = list((tr.log.dir / "videos").glob("find_*.mp4"))
    frame = imageio.get_reader(video).get_data(0)
    assert frame.shape[1] == 3 * cfg.env.render.view_size[0]
