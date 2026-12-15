"""Story block of a version report (tacfind/report/story.py) and the Reports tab order (tacfind/report/versions.py):
captions and decisions come from the notes, figures are published under the given prefix; planned versions are listed
after the ones that ran."""

import json
from pathlib import Path

import yaml

from tacfind.report.story import story_data
from tacfind.report.story_fail import config_diff, failure_table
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


def test_planned_versions_listed_last(tmp_path: Path) -> None:
    path = tmp_path / "runs.yaml"
    path.write_text(yaml.safe_dump([{"version": "v3", "date": "2026-12-15", "status": "planned"},
                                    {"version": "v2", "date": "2026-12-14", "status": "stopped"},
                                    {"version": "v1", "date": "2026-12-01", "status": "done"},
                                    {"version": "v0", "date": "2026-11-30", "status": "planned"}]))
    assert [e["version"] for e in load_versions(path)] == ["v2", "v1", "v3", "v0"]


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
