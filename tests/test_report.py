"""Report page (tacfind/report, docs/report/src): module specs against the real tensors, the export round trip
through Hydra, and the page build from run directories (fake runs in a temporary directory)."""

import json
import shlex
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from omegaconf import OmegaConf
from PIL import Image

from tacfind.networks.model import TacFind
from tacfind.networks.scene_set import Candidates
from tacfind.networks.target_encoder import TargetCode
from tacfind.report.configs import CONFIGS, compose_preset, config_sources
from tacfind.report.page import IDEA_FIGURES, build, object_gallery, render_html
from tacfind.report.runs import downsample, parse_overrides
from tacfind.report.specs import active_modules, expand_steps, load_specs, shape_numbers, symbol_values
from tacfind.report.sprites import sheet
from tacfind.report.versions import README_BEGIN, README_END, load_versions, update_readme
from tacfind.spec import EnvSpec

REPO = Path(__file__).resolve().parents[1]
PRESETS = sorted(p.stem for p in (CONFIGS / "experiment").glob("*.yaml"))
NODE = shutil.which("node")
B = 2


def dummy_batch(cfg: dict, sym: dict) -> tuple:
    """Inputs of TacFind.forward with every step and contact real (so T = min(L, max_tokens)); the memory block
    (policy=memory) and a 4-object scene library (scene-set policies) when the policy reads them."""
    H, L = sym["H"], sym["L"]
    normal = torch.nn.functional.normalize(torch.randn(B, L, 3), dim=-1)
    touch_pts = torch.cat([0.02 * torch.randn(B, L, 3), normal, torch.rand(B, L, 1) + 0.5, torch.rand(B, L, 1)], -1)
    cloud_xyz = 0.03 * torch.randn(B, sym["N"], 3)
    cloud = torch.cat([cloud_xyz, torch.nn.functional.normalize(cloud_xyz, dim=-1)], -1)
    extra = {"mem": torch.randn(B, sym["K_e"], 13), "mem_valid": torch.rand(B, sym["K_e"]) > 0.5,
             "grid": torch.rand(B, 3, sym["G_h"], sym["G_w"])} if "K_e" in sym else None
    if sym.get("S_m"):
        extra = {"spatial": torch.rand(B, sym["S_m"])}
    M, dim = sym["M"], sym["dim"]
    code = TargetCode(torch.randn(4, M, dim), 0.03 * torch.randn(4, M, 3), torch.randn(4, dim))
    cand = Candidates(code, torch.tensor([[0, 2, -1], [3, 1, 2]]), torch.tensor([0, 1])) if sym.get("S_c") else None
    return (torch.randn(B, H, sym["D_o"]), torch.ones(B, H, dtype=torch.bool), touch_pts,
            torch.ones(B, L, dtype=torch.bool), cloud, torch.randn(B, sym["P"]), True,
            torch.randn(B, sym["P_a"]) if sym["P_a"] else None, extra, cand)


@pytest.mark.parametrize("preset", PRESETS)
def test_spec_shapes_match_the_networks(preset):
    """Every step shape of every active module spec equals the traced tensor shape of the real model."""
    torch.manual_seed(0)
    cfg, choices = compose_preset(preset)
    specs = load_specs()
    sym = symbol_values(cfg, choices, specs)
    mem = {"mem_k": sym["K_e"], "mem_dim": 13, "grid_shape": (3, sym["G_h"], sym["G_w"])} if "K_e" in sym else {}
    model = TacFind(OmegaConf.create(cfg), EnvSpec(obs_dim=sym["D_o"], act_dim=sym["A"], priv_dim=sym["P"],
                                                   actor_priv_dim=sym["P_a"], **mem))
    model.train()  # no fused inference path: every submodule is called, so every hook fires
    active = active_modules(choices, specs)
    assert {"policy", "structured_policy"} & set(active), f"{preset}: no policy spec for policy={choices['policy']}"
    seen, steps = {}, []
    for module in active.values():
        steps += expand_steps(module, cfg, sym)
    for step in steps:
        t = step["trace"]
        if "module" not in t:
            continue
        index = t.get("index", 0)
        key, mod = (t["module"], t["io"], index), model.get_submodule(t["module"])
        def record(key, x, i):  # returns None: a hook's return value would replace the module's input / output
            seen.setdefault(key, tuple((x[i] if isinstance(x, tuple) else x).shape))

        if t["io"] == "in":
            mod.register_forward_pre_hook(lambda m, a, key=key, i=index: record(key, a, i))
        else:
            mod.register_forward_hook(lambda m, a, o, key=key, i=index: record(key, o, i))
    with torch.no_grad():
        model(*dummy_batch(cfg, sym))
    for step in steps:
        t = step["trace"]
        actual = (tuple(model.get_parameter(t["param"]).shape) if "param" in t
                  else seen.get((t["module"], t["io"], t.get("index", 0))))
        expected = tuple(shape_numbers(step["shape"], cfg, step["symbols"], B))
        assert actual == expected, f"{preset}: {step['name']} ({t})"


def test_observation_groups_sum_to_d_o():
    cfg, choices = compose_preset("E001_baseline")
    specs = load_specs()
    assert sum(specs["obs_groups"][g] for g in cfg["env"]["obs_groups"]) == symbol_values(cfg, choices)["D_o"] == 192


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_export_round_trip_through_hydra(tmp_path):
    """Files exported by the page (tests/js/export_cases.js) compose with Hydra to exactly the edited config."""
    configs = tmp_path / "configs"
    shutil.copytree(CONFIGS, configs)
    (tmp_path / "sources.json").write_text(json.dumps(config_sources(configs)))
    out = tmp_path / "out"
    out.mkdir()
    subprocess.run([NODE, str(REPO / "tests" / "js" / "export_cases.js"), str(tmp_path / "sources.json"), str(out)],
                   check=True)
    expected = json.loads((out / "expected.json").read_text())
    for name, exp in expected.items():
        shutil.copy(out / f"{name}.yaml", configs / "experiment" / f"{name}.yaml")
        cfg, choices = compose_preset(name, configs)
        assert {g: choices[g] for g in exp["choices"]} == exp["choices"], name
        assert cfg == exp["cfg"], name
        for path, value in exp["edits"].items():
            node = cfg
            for key in path.split("."):
                node = node[key]
            assert node == value, f"{name}: {path}"
        assert (cfg["name"], cfg["description"]) == (exp["name"], exp["description"])
        args = shlex.split(exp["command"])[2:]  # the command-line form gives the same config
        assert compose_preset(None, configs, args)[0] == cfg, name


def write_run(root: Path, name: str, stages: list[tuple[str, int]], status: str, partial: bool = False) -> Path:
    run = root / f"20261201-1000{len(list(root.glob('*'))):02d}_{name}"
    run.mkdir(parents=True)
    rows, step = [], 0
    for stage, iters in stages:
        for it in range(iters):
            step += 1024
            rows.append({"step": step, "iter": it, "stage": stage, "time": it * 0.5,
                         f"loss/{stage}": 1.0 / (it + 1), "perf/env_steps_per_s": 5e4 + it})
    text = "\n".join(json.dumps(r) for r in rows) + ("\n{\"step\": 99" if partial else "\n")
    (run / "metrics.jsonl").write_text(text)
    (run / "summary.json").write_text(json.dumps({
        "status": status, "name": name, "description": f"fake {name}", "gpu_name": "TEST GPU", "n_envs": 64,
        "env_steps": step, "choices": {"matcher": "latent", "train": "staged", "experiment": None},
        "overrides": ["matcher=latent", "history=10", "init_from=/home/someone/runs/x"]}))
    return run


def test_build_with_fake_runs(tmp_path):
    runs = tmp_path / "runs"
    write_run(runs, "E003_matcher_latent", [("contrastive", 400), ("confidence", 50), ("policy_ppo", 20)], "done")
    write_run(runs, "live", [("contrastive", 7)], "running", partial=True)
    (runs / "dev").mkdir()
    (runs / "dev" / "table_sanity.mp4").write_bytes(b"video")
    page, data, copied = build(runs, tmp_path / "build")
    first, live = data["runs"]
    assert [r["status"] for r in data["runs"]] == ["done", "running"]
    assert len(first["curves"]["step"]) <= 260 and first["curves"]["step"][-1] == 470 * 1024
    assert {"loss/contrastive", "loss/confidence", "perf/env_steps_per_s"} <= set(first["curves"]["metrics"])
    assert first["arch"] == {"choices": {"matcher": "latent", "train": "staged"},
                             "values": {"history": 10}}
    assert len(live["curves"]["step"]) == 7  # the partly written line is skipped
    assert "videos/dev/table_sanity.mp4" in copied
    html = page.read_text()
    assert html.startswith("<title>Tactile Object Classification</title>") and "{{" not in html.split("<script")[0]
    assert "/home/someone" not in html and str(tmp_path) not in html and "data:" not in html  # no inlined files


def test_ideas_tab_is_inlined_and_cannot_break_the_page(tmp_path):
    html = render_html({"note": "{{IDEAS}}"})
    body, script = html.split("<script", 1)
    section = body.split('<section id="view-ideas" aria-labelledby="tab-ideas" hidden>')[1].split("</section>")[0]
    assert 'href="#ideas" id="tab-ideas"' in body and "{{" not in body and "#view-ideas .ideas-cards" in body
    assert section.count('<li class="panel">') == section.count("Tight nut: ") == 8 and "data:" not in section
    (tmp_path / "ideas.html").write_text("<p>{{DATA}} {{SCRIPTS}}</p>")
    other = render_html({"note": "{{IDEAS}}"}, ideas=tmp_path / "ideas.html")
    assert "<p>{{DATA}} {{SCRIPTS}}</p>" in other and other.split("<script", 1)[1] == script


def test_empty_state_has_no_numbers(tmp_path):
    """No runs: nothing measured on the page; the only side files are the versions' architecture figures and the Ideas
    tab's figures, which are drawings committed under docs/figures, not run outputs."""
    (tmp_path / "runs").mkdir()
    (tmp_path / "queue.yaml").write_text("running: [{version: v39, what: w, machine: m}]\nnext: [{version: v24d}]\n")
    page, data, copied = build(tmp_path / "runs", tmp_path / "build", queue=tmp_path / "queue.yaml")
    ideas = {f"images/ideas/{f.name}" for f in IDEA_FIGURES.glob("*")}
    figures = {f"reports/arch/{Path(e['architecture']['src']).name}" for e in load_versions() if "architecture" in e}
    assert data["runs"] == [] and data["envCheck"] is None and data["gallery"] is None and set(copied) == figures | ideas
    _, _, copied = build(tmp_path / "runs", tmp_path / "bare", versions=tmp_path / "no.yaml")
    assert set(copied) == ideas and all(path in page.read_text() for path in ideas)
    running = data["queue"]["running"]  # listed by name; nothing fetched, so nothing measured
    assert running and all("measured_at" not in q and "health" not in q for q in running) and data["queue"]["next"]
    assert "root.TF.queue = " in page.read_text()


def test_downsample_keeps_stage_edges():
    rows = [{"step": i, "stage": "a" if i < 1000 else "b", "loss/x": float(i)} for i in range(2000)]
    d = downsample(rows, 100)
    assert len(d["step"]) < 120 and {999, 1000, 1999} <= set(d["step"])


def test_parse_overrides():
    assert parse_overrides(["+experiment=E007_history_10", "matcher=latent", "train.stages.joint.lr=1e-4",
                            "hydra.verbose=true"], {"matcher"}) == ("E007_history_10", {"matcher": "latent"},
                                                                    {"train.stages.joint.lr": 1e-4})


def test_object_gallery_packs_the_images_into_one_sprite_per_view(tmp_path):
    cache = tmp_path / "dev" / "objects"
    cache.mkdir(parents=True)
    objects = [{"name": "plum", "split": "heldout", "grasp": {"views": ["grasp_side", "grasp_wide"]}},
               {"name": "lemon", "split": "train", "grasp": None}, {"name": "pear", "split": None, "grasp": None}]
    (cache / "objects.json").write_text(json.dumps({"views": ["top", "hand"], "objects": objects}))
    colours = {"plum_top": (255, 0, 0), "pear_top": (0, 0, 255), "plum_grasp_side": (0, 255, 0)}
    for name, rgb in colours.items():  # grasp_wide and every hand view are missing: not listed
        Image.new("RGB", (40, 30), rgb).save(cache / f"{name}.webp", lossless=True)
    gallery = object_gallery(cache)
    plum, lemon, pear = gallery["objects"]
    assert plum["images"] == {"top": 0} and lemon["images"] == {} and pear["images"] == {"top": 1}
    assert plum["grasp"]["images"] == {"grasp_side": 0}
    assert [o["split"] for o in gallery["objects"]] == [None, None, "train"]  # the latest split (v2), not the cache's
    assert gallery["sprites"] == {"top": {"src": "objects/top.webp", "cols": 2, "rows": 1, "w": 40, "h": 30},
                                  "grasp_side": {"src": "objects/grasp_side.webp", "cols": 1, "rows": 1, "w": 40,
                                                 "h": 30}}
    top = np.asarray(Image.open(cache / "sprites" / "top.webp").convert("RGB"), dtype=int)  # (H, W, 3)
    assert top.shape == (30, 80, 3)
    assert np.abs(top[15, 20] - (255, 0, 0)).max() <= 4 and np.abs(top[15, 60] - (0, 0, 255)).max() <= 4
    assert object_gallery(cache)["sprites"] == gallery["sprites"]  # the cached sprites are kept
    assert object_gallery(tmp_path / "missing") is None


def test_sprite_sheet_grid_and_cell_positions(tmp_path):
    images = []
    for i in range(11):
        images.append(tmp_path / f"im{i}.png")
        Image.new("RGB", (20, 10) if i else (40, 20), (20 * i, 0, 0)).save(images[-1])  # the first sets the size
    grid = sheet(images, tmp_path / "s.webp", quality=100, cols=4)
    assert grid == {"cols": 4, "rows": 3, "w": 40, "h": 20}
    out = Image.open(tmp_path / "s.webp").convert("RGB")
    assert out.size == (160, 60)
    for i in (0, 5, 10):  # cell i at column i % cols, row i // cols
        r = out.getpixel(((i % 4) * 40 + 20, (i // 4) * 20 + 10))[0]
        assert abs(r - 20 * i) <= 4


def test_selection_rule_reasons():
    from tacfind.envs import ycb

    assert ycb.unused_reasons("apple", 0.068, [0.071, 0.075, 0.075]) == []
    assert ycb.unused_reasons("hammer", 0.665, [0.032, 0.126, 0.336]) == ["too heavy", "too long"]
    assert ycb.unused_reasons("dice", 0.0052, [0.017, 0.017, 0.018]) == ["too small"]
    assert ycb.unused_reasons("sponge", 0.0062, [0.03, 0.05, 0.08]) == ["soft or deformable"]
    assert ycb.unused_reasons("padlock", 0.1, [0.03, 0.05, 0.07]) == ["articulated"]
    assert ycb.unused_reasons("c_toy_airplane", 0.114, [0.03, 0.03, 0.07]) == ["part of a set"]
    assert ycb.unused_reasons("apple", 0.068, None) == ["mesh missing or broken"]
    assert set(ycb.OBJECTS) | set(ycb.OBJECTS_V2) <= set(ycb.CATALOGUE) and len(ycb.CATALOGUE) == 78
    assert {m for m, _ in ycb.CATALOGUE.values()} <= set(ycb.FRICTION)


def test_lift_verdict_and_variant_args():
    from tacfind.envs.lift_variants import VARIANTS, variant_args, verdict

    lv = OmegaConf.load(VARIANTS)
    env = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    ex = env.explorer
    base = variant_args(env, lv, {})
    assert np.allclose(base["pre"], ex.grasp_pre * np.asarray(ex.close)) and not base["align"]
    power = variant_args(env, lv, lv.variants.power)
    assert np.allclose(power["pre"], ex.open) and np.allclose(power["close"][lv.flex_joints] - 0.4,
                                                              np.asarray(ex.close)[lv.flex_joints])
    assert np.allclose(variant_args(env, lv, {"shift_up": -0.015})["shift"], np.asarray(ex.grasp_shift) - [0, 0, 0.015])
    v = lambda k, depth=0.001: {"successes": k, "trials": 3, "penetration_m": [[0.004, depth]] * k}  # noqa: E731
    entry = {"variants": {"pinch": v(1), "wide": v(2, 0.005)}, "best": "wide"}
    assert verdict(entry, lv) == {"status": "grabbable", "variant": "wide", "successes": 2, "trials": 3,
                                  "pad_depth_mm": 4.0, "link_depth_mm": 5.0, "nonphysical": True}
    assert verdict({"variants": {"pinch": v(0)}, "best": "pinch"}, lv)["status"] == "not lifted"
    assert verdict({"name": "x", "error": "mesh missing or broken"}, lv)["status"] == "mesh missing"


def test_pca_extents_of_a_rotated_box():
    from tacfind.report.gallery import pca_extents

    box = np.mgrid[-1:1:11j, -1:1:11j, -1:1:11j].reshape(3, -1).T * [0.01, 0.03, 0.05]  # 2 x 6 x 10 cm lattice
    angle = 0.6
    rot = np.array([[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    assert np.allclose(pca_extents(box @ rot.T, box @ rot.T), [0.02, 0.06, 0.10])


def write_version(store: Path, version: str, steps: int, w_grab: float) -> None:
    """Fetched files of a fake run version (metrics, config, summary, git.txt, video)."""
    run = store / version
    run.mkdir(parents=True)
    rows = [{"step": 1024 * (i + 1), "iter": i, "stage": "collector", "rollout/return": 0.1 * i,
             "rollout/return_std": 0.05, "reward/sense": 0.01, "reward/grab": 0.0, "rollout/contact_frac": 0.2,
             "rollout/grab_frac": 0.01 * i, "lift_obj/apple": 0.5 if i else None, "perf/env_steps_per_s": 5e4,
             "perf/iter_s": 1.0, "rollout/episodes": 3.0, "ppo/kl": 0.01, "ppo/entropy": 1.0, "loss/policy": 0.1,
             "loss/value": 0.2} for i in range(steps)]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    collect = {"w_sense": 0.05, "w_grab": w_grab, "w_lift": 0.0, "grab_time": 0.2, "held_clearance": 0.01,
               "lift_height": 0.1}
    (run / "config.yaml").write_text(yaml.safe_dump({
        "n_envs": 4, "rollout_steps": 256, "train": {"stages": {"collector": {"iters": 100}}},
        "env": {"collect": collect, "contact": "stiff", "contact_stiff": {"rigid": 0.004, "pad": 0.012}}}))
    (run / "summary.json").write_text(json.dumps({"status": "paused", "run_dir": f"20261201-000000_{version}"}))
    (run / "git.txt").write_text("commit: 0123456789abcdef0123456789abcdef01234567\n")
    (run / "latest.mp4").write_bytes(b"video")


def test_reports_tab_lists_versions_newest_first(tmp_path):
    runs = tmp_path / "runs"
    write_version(runs / "reports", "v1", 12, 0.0)
    write_version(runs / "reports", "v2", 8, 1.0)
    versions = tmp_path / "runs.yaml"
    versions.write_text(yaml.safe_dump([
        {"version": "v1", "stage": "matcher", "date": "2026-11-01", "run": "x_v1", "status": "invalid",
         "warnings": ["Invalid."], "hf": "someone/repo"},
        {"version": "v2", "stage": "actor", "size": "8M", "remark": "second", "star": True, "date": "2026-11-02",
         "run": "x_v2", "status": "stopped"},
        {"version": "v3", "stage": "representation", "remark": "not fetched", "date": "2026-11-01", "run": "x_v3"}]))
    page, data, copied = build(runs, tmp_path / "build", versions=versions)
    tab = data["reports"]
    assert [v["version"] for v in tab["versions"]] == ["v3", "v2", "v1"]  # by version number, not by date
    v3, v2, v1 = tab["versions"]
    assert v2["title"] == "v2 - actor - 8M - second ★" and v1["title"] == "v1 - matcher"
    assert v2["steps"] == 8 * 1024 and v2["rewardShort"] == "sense, grab"
    assert ["contacts", "stiff (rigid 0.004 s, pad 0.012 s)"] in v2["defines"] and v2["lifted"] == 1
    assert not v3["fetched"] and v3["figures"] == {} and v1["warnings"] == ["Invalid."]
    assert [link["label"] for link in v1["links"]] == ["Hugging Face: someone/repo", "commit 0123456"]
    assert set(v2["figures"]) == {"return", "rewards", "behaviour", "objects", "health"}
    assert tab["compare"] == {"top": 5, "figures": {"return": "reports/compare_return.webp",
                                                    "behaviour": "reports/compare_behaviour.webp"}}
    assert (v2["rank"], v1["rank"], v3["rank"]) == (1, 2, None) and v1["plotted"]  # v1 invalid: ranked after v2
    assert v2["video"] == "reports/v2/latest.mp4"
    for rel in [*tab["compare"]["figures"].values(), v2["video"], *v1["figures"].values(), *v2["figures"].values()]:
        assert (tmp_path / "build" / rel).is_file() and rel in copied
    html = page.read_text()
    assert 'id="tab-reports"' in html and 'id="view-reports"' in html
    readme = tmp_path / "README.md"
    readme.write_text(f"# x\n{README_BEGIN}\nold\n{README_END}\nrest\n")
    assert update_readme(tab, readme)
    assert readme.read_text().splitlines()[5].startswith("| v2 | actor - 8M - second ★ |")  # v3 is on line 4


def test_ranking_picks_the_top_versions_without_the_reward():
    """Seven fake versions: objects lifted first, then the hold share, then contact; invalid ones only to fill."""
    from tacfind.report.ranking import TOP_N, rank, score

    def rows(lifted: int, hold: float, contact: float, carried: bool = False) -> list[dict]:
        key = "rollout/held_carried_frac" if carried else "rollout/grab_frac"
        return [{"step": 1024 * (i + 1), key: hold, "rollout/contact_frac": contact,
                 **{f"lift_obj/o{k}": 1.0 for k in range(lifted)}} for i in range(12)]

    runs = {"a": (rows(0, 0.0, 0.0), False), "b": (rows(2, 0.1, 0.3), False), "c": (rows(2, 0.2, 0.1), False),
            "d": (rows(0, 0.05, 0.5, carried=True), False), "e": (rows(0, 0.05, 0.2), False),
            "f": (rows(9, 0.9, 0.9), True), "g": (rows(1, 0.0, 0.0), False)}
    assert np.allclose(score(runs["d"][0]), (0.0, 0.05, 0.5))
    assert TOP_N == 5 and rank(runs)[:TOP_N] == ["c", "b", "g", "d", "e"]  # invalid f and the zero run a left out
    assert rank(runs)[5:] == ["a", "f"]
    few = {k: runs[k] for k in ("a", "f", "g")}
    assert rank(few)[:TOP_N] == ["g", "a", "f"]  # fewer than five valid: the invalid one is drawn too


def test_showcase_summary_table_and_grouping(tmp_path):
    """Two objects (one clip stub): split counts, worst first within a split, only filmed objects in the gallery."""
    from tacfind.report.showcase import import_showcase, showcase_data

    src = tmp_path / "showcase"
    (src / "train").mkdir(parents=True)
    (src / "train" / "apple.mp4").write_bytes(b"not a video")  # no poster can be made: the tile shows text only
    (src / "failures").mkdir()
    (src / "failures" / "train_plum.mp4").write_bytes(b"not a video")
    obj = lambda name, split, ok, clip: {"object": name, "split": split, "attempts": 20, "successes": ok,  # noqa: E731
                                         "median_time_to_lift_s": 1.5, "peak_pad_force_n": 60.0,
                                         "max_penetration_mm": 2.0, "clip": clip, "clip_outcome": "SUCCESS"}
    (src / "results_train.json").write_text(json.dumps({"label": "fake (mean action)", "clutter": [], "objects": [
        obj("apple", "train", 18, "train/apple.mp4"), obj("plum", "train", 5, "train/plum.mp4")]}))
    (src / "results_heldout.json").write_text(json.dumps({"label": "fake (mean action)", "clutter": [], "objects": [
        obj("pear", "heldout", 20, None)]}))
    folder = import_showcase(src, "v9", tmp_path / "store")
    data, files = showcase_data(folder, "reports/v9/showcase")
    assert data["summary"][0] == ("Lift success, fake (mean action): training objects 23/40 (57.5 %, 2 objects); "
                                  "zero-shot objects 20/20 (100.0 %, 1 objects).")
    assert [o["object"] for o in data["objects"]] == ["plum", "apple", "pear"]  # train first, worst first
    assert [(g["title"], [t["label"] for t in g["tiles"]], g["sprite"]) for g in data["groups"]] == [
        ("Training objects", ["apple · 18/20"], None),
        ("Failures (failed attempts of weak objects)", ["plum · 5/20"], None)]
    assert data["groups"][1]["tiles"][0]["caption"] == "plum (training objects): a failed attempt; 5/20 lifts overall."
    assert files == {"reports/v9/showcase/train/apple.mp4": folder / "train" / "apple.mp4",
                     "reports/v9/showcase/failures/train_plum.mp4": folder / "failures" / "train_plum.mp4"}
    assert showcase_data(tmp_path / "missing", "x") is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_poster_sprite_has_one_cell_per_clip(tmp_path):
    """Three tiny clips -> one sprite, 2 columns x 2 rows of 48-px cells, cached on the second call."""
    from PIL import Image

    from tacfind.report.showcase import sprite

    clips = []
    for i in range(3):
        clips.append(tmp_path / f"c{i}.mp4")
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=96x32:d=1", "-y", str(clips[-1])],
                       check=True)
    grid = sprite(clips, tmp_path / "s.webp", width=48, cols=2)
    assert grid == {"cols": 2, "rows": 2, "w": 48, "h": 16}
    assert Image.open(tmp_path / "s.webp").size == (96, 32) and sprite(clips, tmp_path / "s.webp", 48, 2) == grid


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_gallery_group_joins_its_clips_into_one_file(tmp_path):
    """Two 1-s clips -> one joined 2-s clip, tiles with their spans, one published clip and one sprite."""
    from tacfind.report.showcase import duration, gallery_group

    for name in ("a", "b"):
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=96x32:d=1:r=10", "-c:v",
                        "libx264", "-pix_fmt", "yuv420p", "-y", str(tmp_path / f"{name}.mp4")], check=True)
    files = {}
    group = gallery_group("T", "train", [("a.mp4", "a", "A"), ("b.mp4", "b", "B")], tmp_path, "p", files)
    assert [(t["clip"], t["start"]) for t in group["tiles"]] == [("p/derived/pack_train.mp4", 0.0),
                                                                 ("p/derived/pack_train.mp4", 1.0)]
    assert group["tiles"][1]["end"] == pytest.approx(2.0, abs=0.05)
    assert duration(tmp_path / "derived" / "pack_train.mp4") == pytest.approx(2.0, abs=0.15)
    assert sorted(files) == ["p/derived/pack_train.mp4", "p/derived/sprite_train.webp"]


def test_build_refuses_too_many_files(tmp_path):
    (tmp_path / "runs" / "dev").mkdir(parents=True)
    (tmp_path / "runs" / "dev" / "table_sanity.mp4").write_bytes(b"video")
    with pytest.raises(SystemExit, match="more than 1"):
        build(tmp_path / "runs", tmp_path / "build", max_files=1)
    assert not (tmp_path / "build").exists()


def perception_rows(n: int = 30) -> list[dict]:
    """Metrics of a fake perception run: training every iteration, the zero-shot probe every 10."""
    rows = []
    for i in range(n):
        r = {"step": 1024 * (i + 1), "iter": i, "stage": "contrastive" if i < 20 else "confidence",
             "acc/top1_scene": 0.5 + 0.01 * i, "acc/top1_library": 0.1 + 0.01 * i, "acc/chance_scene": 0.25,
             "conf/auroc_target": 0.6, "conf/pred_mean": 0.4, "conf/gt_mean": 0.2, "loss/contrastive": 3.0 - 0.05 * i,
             "loss/uniform": -3.0, "rollout/return": 5.0, "perf/env_steps_per_s": 1e4,
             **{f"ctime/top1_library_{b}": 0.3 for b in ("0-1s", "1-3s", "3-5s", "5s+")},
             **{f"data_obj/o{k}": 0.25 for k in range(4)}}
        if i >= 20:
            r["loss/confidence"] = 0.7
        if i % 10 == 9:
            r |= {"heldout/acc_top1_scene": 0.4, "heldout/acc_top1_library": 0.2, "heldout/conf_auroc_target": 0.55,
                  "heldout_obj/h0": 0.5, "heldout_obj/h1": 0.5}
        rows.append(r)
    return rows


def test_perception_summary_and_figures(tmp_path):
    from tacfind.report.perception_figs import is_perception, perception_figures, perception_summary

    rows = perception_rows()
    assert is_perception(rows) and not is_perception([{"step": 1, "rollout/return": 1.0}])
    s = perception_summary(rows)
    assert (s["nTrain"], s["nHeld"], s["sceneHeld"], s["libraryHeld"]) == (4, 2, 0.4, 0.2)
    assert np.isclose(s["scene"], 0.5 + 0.01 * np.mean(range(20, 30)))
    assert "top-1 in the scene 0.74 / 0.40 (chance 0.25)" in s["line"] and "(chance 0.250 / 0.500)" in s["line"]
    files = perception_figures(rows, tmp_path)
    assert set(files) == {"recognition", "losses", "confidence", "touches", "ctime", "health"}
    assert all((tmp_path / f).stat().st_size > 1000 for f in files.values())


def test_perception_versions_stay_out_of_the_ranking(tmp_path):
    runs = tmp_path / "runs"
    write_version(runs / "reports", "v1", 12, 1.0)
    store = runs / "reports" / "v2"
    write_version(runs / "reports", "v2", 8, 1.0)
    (store / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in perception_rows()) + "\n")
    versions = tmp_path / "runs.yaml"
    versions.write_text(yaml.safe_dump([{"version": "v1", "stage": "matcher", "date": "2026-11-01", "run": "a"},
                                        {"version": "v2", "stage": "representation", "date": "2026-11-02",
                                         "run": "b"}]))
    _, data, copied = build(runs, tmp_path / "build", versions=versions)
    tab = data["reports"]
    v2, v1 = tab["versions"]
    assert v2["rank"] is None and not v2["plotted"] and v1["rank"] == 1
    assert set(v2["figures"]) == {"recognition", "losses", "confidence", "touches", "ctime", "health"}
    assert [p["version"] for p in tab["perception"]] == ["v2"] and tab["perception"][0]["sceneHeld"] == 0.4
    assert "reports/v2/recognition.webp" in copied and "reports/v2/return.webp" not in copied


def test_trace_block_lists_scenarios_in_page_order(tmp_path):
    from tacfind.report.trace import import_trace, trace_data

    src = tmp_path / "trace_out"
    src.mkdir()
    head = lambda key: {"key": key, "objects": ["a", "b", "c"], "target": "a", "lifted": "a", "steps": 5,  # noqa: E731
                        "dt": 0.05, "first_contact_s": 0.1, "selection": {"n": 3}, "views": ["overview"],
                        "clip": f"{key}.mp4", "data": f"{key}.json", "label": "v9 last"}
    for split, keys in (("train", ["train_distractor", "train_target"]), ("heldout", ["heldout_target"])):
        (src / f"trace_{split}.json").write_text(json.dumps({"split": split, "worlds": 8, "lifts": {"target": 2},
                                                             "episodes": [head(k) for k in keys]}))
        for k in keys:
            (src / f"{k}.mp4").write_bytes(b"video")
            (src / f"{k}.json").write_text("{}")
    (src / "notes.txt").write_text("not copied")
    dest = import_trace(src, "v9", tmp_path / "store")
    assert not (dest / "notes.txt").exists()
    (dest / "heldout_target.mp4").unlink()  # a scenario without its clip is left out
    data, files = trace_data(dest, "reports/v9/trace")
    assert [s["letter"] for s in data["scenarios"]] == ["A", "B"] and data["label"] == "v9 last"
    a = data["scenarios"][0]
    assert a["clip"] == "reports/v9/trace/train_target.mp4" and a["scan"] == {"worlds": 8, "lifts": {"target": 2}}
    assert set(files) == {f"reports/v9/trace/train_{k}.{e}" for k in ("target", "distractor") for e in ("mp4", "json")}
    assert "video" not in data
    (dest / "recognition.mp4").write_bytes(b"video")  # the composed explainer is published with the block
    data, files = trace_data(dest, "reports/v9/trace")
    assert data["video"] == "reports/v9/trace/recognition.mp4" and data["video"] in files
    assert trace_data(tmp_path / "missing", "x") is None
