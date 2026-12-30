"""The run queue of the report's Running tab (tacfind/report/queue.py) on fake run files: progress and end time, each
health rule at its limits, the reference at the same step, and which versions are listed."""

import json
import os
from datetime import datetime
from pathlib import Path

import pytest
import yaml

from tacfind.report.queue import (NEAR, SEARCH, check_compare, check_goal, check_learning, check_running, health,
                                  queue_data)

M = 1_000_000


def rows(n: int, near=0.5, search=0.1, **extra) -> list[dict]:
    """n iterations of 1 M env steps; near / search are numbers or functions of the row index."""
    at = lambda v, i: v(i) if callable(v) else v  # noqa: E731
    return [{"step": (i + 1) * M, "iter": i, NEAR: at(near, i), SEARCH: at(search, i), "perf/iter_s": 10.0,
             "ppo/halted": 0.0, "ppo/lr": 1e-4, **{k.replace("__", "/"): at(v, i) for k, v in extra.items()}}
            for i in range(n)]


def write(store: Path, version: str, metrics: list[dict], measured: int) -> None:
    run = store / version
    run.mkdir(parents=True)
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in metrics) + '\n{"step": 9')  # still writing
    os.utime(run / "metrics.jsonl", (measured, measured))
    cfg = {"n_envs": 5000, "rollout_steps": 100, "train": {"stages": {"collector": {"iters": 999}}}}
    (run / "config.yaml").write_text(yaml.safe_dump(cfg))
    cfg["train"]["stages"]["collector"]["iters"] = 400
    (run / "config_resume10.yaml").write_text(yaml.safe_dump(cfg))  # the latest: 10 after 9
    (run / "config_resume9.yaml").write_text(yaml.safe_dump(cfg | {"n_envs": 1}))
    (run / "summary.json").write_text(json.dumps({"workers": 2, "start_time": "2026-12-28T01:00:00",
                                                  "end_time": "2026-12-28T09:00:00"}))


@pytest.fixture
def data(tmp_path):
    write(tmp_path / "store", "v9", rows(100, perf__iter_s=lambda i: 500.0 if i == 99 else 10.0), 1_800_000_000)
    entry = {"stage": "matcher", "remark": "r", "date": "2026-12-01", "outcome": "One. Two at 1.5 M. Three."}
    entries = [entry | {"version": f"v{i}", "status": s} for i, s in
               enumerate(["done", "done", "done", "done", "invalid", "stopped", "withdrawn", "planned"], 1)]
    entries.append(entry | {"version": "v9", "status": "running", "star": True, "compare_with": "v5"})
    (tmp_path / "runs.yaml").write_text(yaml.safe_dump(entries))
    (tmp_path / "queue.yaml").write_text(yaml.safe_dump({
        "running": [{"version": "v9", "what": "w", "machine": "m"}],
        "next": [{"version": "v8", "what": "n", "waits_for": "v9"}, {"version": "v99", "what": "?"}]}))
    return queue_data(tmp_path / "runs.yaml", tmp_path / "store", tmp_path / "queue.yaml")


def test_progress_and_end_time(data):
    run = data["running"][0]
    assert run["title"] == "v9 - matcher - r ★" and run["measured_at"] == 1_800_000_000
    assert (run["steps"], run["planned"], run["percent"]) == (100 * M, 400 * M, 25.0)  # the last resume's 400 x 1 M
    assert run["iter_s"] == 10.0 and run["eta"] == 1_800_000_000 + 300 * 10  # the median ignores one slow iteration
    assert run["started"] == int(datetime(2026, 12, 28, 1).timestamp())
    assert (run["near"], run["search"], run["goal"]) == (pytest.approx(0.5), pytest.approx(0.1), 0.95)
    assert [len(run["series"][k]) for k in ("steps", "near", "search")] == [40] * 3
    assert run["series"]["steps"][-1] == 100 * M


def test_next_and_recent_lists(data):
    assert [q["title"] for q in data["next"]] == ["v8 - matcher - r"]  # v99 is not in runs.yaml
    assert [r["version"] for r in data["recent"]] == ["v6", "v4", "v3", "v2"]  # not the invalid or withdrawn ones
    assert data["recent"][0]["outcome"] == "One. Two at 1.5 M."


def undone(n: int) -> dict:
    """n of the latest 30 updates undone (the metric is 0 or 1 per iteration)."""
    return {"ppo__halted": lambda i: float(i >= 100 - n)}


@pytest.mark.parametrize("extra, level", [
    ({}, 1), (undone(9), 1), (undone(10), 0.5), (undone(21), 0.5), (undone(22), 0),
    ({"ppo__lr": 1.9e-5}, 0.5), ({"ppo__lr": 2e-5}, 1)])
def test_running_check(extra, level):
    assert check_running(rows(100, **extra))["level"] == level


def test_running_check_sees_a_collapse_from_240_rows_on():
    fall = lambda n, low: rows(n, near=lambda i: 0.6 if i < n - 30 else low)  # noqa: E731
    assert check_running(fall(240, 0.29))["level"] == 0 and check_running(fall(240, 0.31))["level"] == 1
    assert check_running(fall(239, 0.0))["level"] == 1


@pytest.mark.parametrize("points, level", [(2.0, 1), (1.8, 0.5), (0.0, 0.5), (-2.8, 0.5), (-3.0, 0)])
def test_learning_check(points, level):
    """0.5 M steps per row: the last 100 rows and the 100 rows before them are 50 M steps apart."""
    moved = lambda start: lambda i: start + points / 100 * (i >= 100)  # noqa: E731
    halves = [r | {"step": r["step"] // 2} for r in rows(200, near=moved(0.5), search=moved(0.2))]
    assert check_learning(halves)["level"] == level


def test_learning_check_needs_60_m_steps():
    assert check_learning(rows(59)) == {"key": "learning", "level": None, "text": "too early to say"}
    assert check_learning(rows(60))["level"] == 0.5


@pytest.mark.parametrize("points, level", [(3.0, 1), (2.8, 0.5), (-4.8, 0.5), (-5.0, 0)])
def test_compare_check_at_the_same_step(points, level):
    ref = rows(300, near=lambda i: 0.5 if i < 120 else 0.9)  # better later: must not count
    out = check_compare(rows(120, near=0.5 + 2 * points / 100), ref, "v5")
    assert out["level"] == level and out["text"].endswith("than v5 at the same step")


def test_compare_check_with_a_reference_behind_or_missing():
    ours = rows(300, near=lambda i: 0.5 if i < 120 else 0.9)
    out = check_compare(ours, rows(120), "v5")
    assert out["level"] == 0.5 and out["text"] == "equal to v5 at 120 M steps, where v5 is now"
    assert check_compare(ours, [], None)["level"] is None


def test_compare_check_of_a_continued_run_uses_the_end_of_the_reference():
    ref = rows(120, near=0.1) + [r | {"step": r["step"] + rows(120)[-1]["step"]} for r in rows(120, near=0.5)]
    out = check_compare(rows(120, near=0.5), ref, "v5", continued=True)
    assert out["level"] == 0.5 and out["text"].endswith("v5 at its end")


@pytest.mark.parametrize("points, level", [(9.0, 1), (6.0, 0.5), (4.0, 0.5), (3.0, 0), (-9.0, 0)])
def test_goal_check_follows_the_present_pace(points, level):
    """Search success 0.2 -> 0.2 + points in 50 M steps, 400 M steps to go: it ends at 0.2 + 9 x points (at most 1)."""
    halves = [r | {"step": r["step"] // 2} for r in rows(200, search=lambda i: 0.2 + points / 100 * (i >= 100))]
    out, end = check_goal(halves, 500 * M), min(max(20 + 9 * points, 0), 100)
    assert out["level"] == level and out["text"].startswith(f"at this pace about {end:.0f} %")
    assert check_goal(rows(59), 500 * M)["level"] is None


def test_score_and_word():
    better, plan = rows(200, near=0.2), 600 * M
    good = health(rows(200, search=0.8), better, "v5", plan)
    assert good | {"checks": 0} == {"score": 0.875, "word": "Going well", "checks": 0}  # flat: 0.5, the others 1
    assert health(rows(50), [], None, plan)["score"] == 1.0  # only the first check has an answer
    assert health(rows(200, ppo__lr=1e-5), rows(200, near=0.9), "v5", plan)["word"] == "In trouble"  # 0.5, 0.5, 0, 0
    broken = health(rows(200, ppo__halted=1.0), better, "v5", plan)
    assert broken["score"] == 0.15 and broken["word"] == "In trouble"
