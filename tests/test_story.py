"""Story block of a version report (tacfind/report/story.py) and the Reports tab order (tacfind/report/versions.py):
captions and decisions come from the notes, figures are published under the given prefix; planned versions are listed
after the ones that ran."""

import json
from pathlib import Path

import yaml

from tacfind.report import story_search
from tacfind.report.find_tables import compare_section
from tacfind.report.story import story_data
from tacfind.report.story_diag import contact_table, near, responses
from tacfind.report.story_fail import config_diff, failure_table
from tacfind.report.story_find import confusion_table, object_table, probe_table
from tacfind.report.story_free import grip_log
from tacfind.report.story_grip import object_table as checkpoint_table, scene_table
from tacfind.report.versions import load_versions


def test_story_data_captions_figures_decisions(tmp_path: Path) -> None:
    folder = tmp_path / "story"
    folder.mkdir()
    (folder / "story.json").write_text(json.dumps({"sections": [
        {"id": "night", "heading": "Night", "table": {"head": ["a"], "rows": [["1"]]}},
        {"id": "curves", "heading": "Curves", "figure": "curves.webp"},
        {"id": "clips", "heading": "Clips", "video": "t.mp4"}]}))
    notes = tmp_path / "notes.yaml"
    notes.write_text(yaml.safe_dump({"story/v9/curves": "Two lines.", "story/v9/decision/2": "second",
                                     "story/v9/decision/1": "first", "story/v8/curves": "other version"}))
    data, files = story_data(folder, "reports/v9/story", "v9", notes)
    assert [s["caption"] for s in data["sections"]] == ["", "Two lines.", ""]
    assert data["sections"][1]["figure"] == "reports/v9/story/curves.webp"
    assert files == {"reports/v9/story/curves.webp": folder / "curves.webp", "reports/v9/story/t.mp4": folder / "t.mp4"}
    assert data["decisions"] == ["first", "second"]
    assert story_data(tmp_path / "none", "x", "v9", notes) is None


def test_versions_listed_by_number(tmp_path: Path) -> None:
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump([{"version": "v3", "date": "2026-12-15", "status": "planned"},
                                    {"version": "v2", "date": "2026-12-14", "status": "stopped"},
                                    {"version": "v1", "date": "2026-12-01", "status": "done"},
                                    {"version": "v0", "date": "2026-11-30", "status": "planned"}]))
    assert [e["version"] for e in load_versions(path)] == ["v3", "v2", "v1", "v0"]


def test_failure_table_counts_per_phase(tmp_path: Path) -> None:
    labels = tmp_path / "labels.yaml"
    labels.write_text(yaml.safe_dump({0: {"type": "stays_high"}, 10: {"type": "touch_no_close", "objects": [1]},
                                      20: {"type": "touch_no_close", "objects": [0, 1]}}))
    t = failure_table(labels, 10, ["Mug", "Bowl"], split=100)
    assert t["rows"][0][1:3] == ["1", "0"]
    assert t["rows"][1][1:] == ["0", "2", "Bowl, Mug"]
    assert t["rows"][-1][1:3] == ["1", "2"]


def test_config_diff_skips_names_and_render() -> None:
    a = {"name": "a", "env": {"njmax": 2, "render": {"d": 1}, "hand_force_cap": 0.8, "same": 1}}
    b = {"name": "b", "env": {"njmax": 1, "render": {"d": 2}, "same": 1}}
    assert config_diff(a, b, ("a", "b"))["rows"] == [["env.njmax", "2", "1"], ["env.hand_force_cap", "0.8", "(absent)"]]


def test_find_story_tables_put_the_versions_next_to_each_other() -> None:
    counts = {"tp": 1000, "fp": 1, "fn": 2, "tn": 3, "precision": 0.5, "recall": 0.25, "f1": 0.3, "accuracy": 0.4}
    ev = {s: {"mean": {"detection": counts, "decisions": counts}} for s in ("train", "heldout")}
    rows = confusion_table({"v31": ev, "v15": ev})["rows"]
    assert [r[:2] for r in rows[:3]] == [["v31, training", "episode"], ["v15, training", "episode"],
                                         ["v31, zero-shot", "episode"]]
    assert rows[4][1] == "lift" and rows[0][2:] == ["1,000", "1", "2", "3", "0.500", "0.250", "0.300", "0.400"]

    rates = {"v31": {"a_cup": {"rate": 0.1}, "b": {"rate": 0.9}, "c": {"rate": 0.5}}, "v15": {"b": {"rate": 0.8}}}
    stats = {"v31": dict.fromkeys("bc", (0.2, 0.3)) | {"a_cup": (0.2, 0.3)}, "v15": {"b": (0.4, 0.6)}}
    assert object_table(rates, stats, {"c": {}})["rows"] == [
        ["b", "0.90", "0.80", "0.20", "0.40", "0.30", "0.60"],
        ["c", "0.50", "was a training object", "0.20", "-", "0.30", "-"],
        ["a cup", "0.10", "not in its set", "0.20", "-", "0.30", "-"]]

    half = {"conf_head": {"v30": 0.79}, "t2": {"z_diff:v30": {"linear": {"auroc": 0.934}}}}
    assert [r[2:] for r in probe_table({"v30": {"train": half, "heldout": half}})["rows"]] == [["0.790"] * 2,
                                                                                               ["0.934"] * 2]


def test_compare_caption_names_different_object_lists() -> None:
    def ev(name: str) -> dict:
        return {"train": {"conditions": {"present_mean": {"objects": [{"object": name}]}},
                          "mean": {k: {"f1": 0.5} for k in ("detection", "decisions")}}}
    caption = lambda a, b: compare_section("v31", ev(a), "v15", ev(b))["tables"][0]["caption"]  # noqa: E731
    assert caption("mug", "mug").startswith("Same seeds, scenes")
    assert "different object lists" in caption("mug", "bowl")


def test_checkpoint_tables_add_parts_and_sort_milestones(tmp_path: Path) -> None:
    for m, wins in ((201, 6), (100, 2)):
        for start in ("near", "search"):
            for part in (0, 1):
                folder = tmp_path / "milestones" / f"{m}M" / f"{start}{m}_{part}"
                folder.mkdir(parents=True)
                (folder / "results_train.json").write_text(json.dumps({"objects": [{"successes": wins, "attempts": 10}]}))
            folder = tmp_path / "milestones" / f"{m}M" / f"fail_{start}{m}"
            folder.mkdir()
            (folder / "clutter_failures_train.json").write_text(json.dumps(
                [{"episodes": 64, "failures": 60, "types": {"never touched": 41, "hold dropped": 19}}, {"clip": "x"}]))
    assert checkpoint_table(tmp_path)["rows"] == [["100 M", "4 of 20", "4 of 20"], ["201 M", "12 of 20", "12 of 20"]]
    rows = scene_table(tmp_path)["rows"]
    assert [r[0] for r in rows[:3]] == ["100 M, search start", "201 M, search start", "100 M, start near an object"]
    assert rows[0][1:] == [64, 4, 41, 0, 0, 0, 19, 0]


def test_grip_log_reads_the_grip_check_table() -> None:
    text = """765 episodes, success 0.916, 922 carries, 36815 clamped carried steps; label shares lost 0.104, dropped 0.020, moved 0.460
feature       median: kept  lost | AUROC lost: all  <1 N  1-3 N  >3 N | dropped  moved | percentiles 5 25 50 75 95
pads            4.000    3.000 | 0.711 0.737 0.709 0.728 | 0.695 0.451 | 2.000 3.000 4.000 5.000 5.000
pad_max        17.855   22.335 | 0.387 nan 0.482 0.467 | 0.370 0.544 | 9.281 13.755 18.275 24.177 33.147
steps with an odd posture 0.120, non-palmar force share 0.034
g while carried: mean 0.430, >= 0.6: 0.296"""
    assert grip_log(text) == {"success": 0.916, "g": 0.43, "firm": 0.296, "moved": 0.46, "dropped": 0.02,
                              "pad_max": 18.275, "odd": 0.12, "nonpalmar": 0.034}
    old = grip_log(text.replace("steps with an odd posture", "-"))  # logs older than the posture line
    assert old["odd"] != old["odd"] and old["success"] == 0.916


def test_v37_tables_find_every_milestone(tmp_path: Path) -> None:
    for m, wins in ((201, 6), (101, 2)):
        for start in ("near", "search"):
            for part in (1, 2):
                folder = tmp_path / f"tests_{m}M" / f"{start}_{part}"
                folder.mkdir(parents=True)
                (folder / "results_train.json").write_text(json.dumps(
                    {"objects": [{"object": f"o{part}", "successes": wins, "attempts": 10,
                                  "pushed_off_attempts": part}]}))
            folder = tmp_path / f"tests_{m}M" / f"fail_{start}"
            folder.mkdir()
            (folder / "clutter_failures_train.json").write_text(json.dumps(
                [{"episodes": 64, "failures": 60, "types": {"never touched": 60}}, {"clip": "x"}]))
    tests = story_search.milestone_tests(tmp_path)
    assert story_search.checkpoint_table(tests)["rows"] == [["101 M", "4 of 20", "4 of 20", "3", "3"],
                                                            ["201 M", "12 of 20", "12 of 20", "3", "3"]]
    rows = story_search.scene_table(tests)["rows"]
    assert [r[0] for r in rows] == [f"{m} M, {s}" for s in ("search start", "near start") for m in (101, 201)]
    pair = story_search.versus(story_search.checkpoint_table, {101: tests[101]}, tests, ("a", "b"))["rows"]
    assert pair == [[f"{v}, 101 M", "4 of 20", "4 of 20", "3", "3"] for v in "ab"]
    table = story_search.result_table([{"step": 1e6, "rollout/left_end_rate": 0.06}], [{"step": 1e6}], ("a", "b"), 1e6)
    assert [r[-1] for r in table["rows"]] == ["6.0 %", "not logged"]
    behind = story_search.result_table([{"step": 3e6}], [{"step": 1e6}, {"step": 2e6}], ("a", "b"), 3e6)["rows"]
    assert [r[0] for r in behind] == ["a, 3 M", "b, 2 M"]  # the reference is not there yet: its own step is shown


def test_v37_diagnosis_reads_the_touch_measurements(tmp_path: Path) -> None:
    kind = {"begins": 20, "speed_before": 0.25, "speed_after": 0.1}
    (tmp_path / "touch_response").mkdir()
    for v, m in (("v37", 403), ("v36b", 101)):
        (tmp_path / "touch_response" / f"{v}_{m}M.json").write_text(json.dumps(
            {"version": v, "env_steps": m * 1e6, "worlds": 10, "separation": {"hidden": {"auc": 0.784}},
             "contacts": {"object": kind, "table": {"begins": 0, "speed_before": None, "speed_after": None}}}))
    rows = contact_table(responses(tmp_path))["rows"]
    assert rows == [["v36b, 101 M", "2.0", "0.0", "25 to 10 cm/s", "- to - cm/s", "0.78"],
                    ["v37, 403 M", "2.0", "0.0", "25 to 10 cm/s", "- to - cm/s", "0.78"]]
    assert story_search.checkpoint_step(403, 262144) == 1536 * 262144
    assert story_search.checkpoint_step(100, 262144) == 100_000_000
    assert (near(100, [101, 201]), near(400, [302, 403]), near(150, [101, 201])) == (101, 403, None)
    assert story_search.collapse_step([{"step": 1e6, "loss/value": 9.0}, {"step": 2e6}]) == 1.0


def test_final_table_shows_the_last_checkpoint_of_both_versions(tmp_path: Path) -> None:
    def tests(name: str, lifts: int) -> Path:
        for start in ("near", "search"):
            for i in (1, 2):
                f = tmp_path / name / f"{start}_{i}" / "results_train.json"
                f.parent.mkdir(parents=True)
                f.write_text(json.dumps({"objects": [{"object": f"o{i}", "successes": lifts, "attempts": 10}]}))
            f = tmp_path / name / f"fail_{start}" / "clutter_failures_train.json"
            f.parent.mkdir(parents=True)
            f.write_text(json.dumps([{"episodes": 8, "failures": 2, "types": {}}]))
        return tmp_path / name

    t = story_search.final_table({50: tests("a", 1), 150: tests("b", 4)}, {600: tests("c", 3)}, ("v2", "v1"))
    assert t["head"] == ["Final evaluation", "v2, 150 M", "v1, 600 M"]
    assert t["rows"][0][1:] == ["40 % (8 of 20)", "30 % (6 of 20)"]
    assert t["rows"][2][1:] == ["75 % (6 of 8)"] * 2
