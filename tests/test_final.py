"""Final evaluation block at the top of a run's report (`tacfind/report/final.py`)."""

import json
from pathlib import Path

from tacfind.report.final import final_data


def write(path: Path, data: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def grasp_test(folder: Path, lifts: int) -> None:
    """Two halves of 10 attempts from each start, and 8 episodes with several objects of which 2 fail."""
    for start in ("near", "search"):
        for i in (1, 2):
            write(folder / f"{start}_{i}" / "results_train.json", {"objects": [{"successes": lifts, "attempts": 10}]})
        write(folder / f"fail_{start}" / "clutter_failures_train.json", [{"episodes": 8, "failures": 2, "types": {}}])


def test_last_grasp_test_beside_the_compared_version(tmp_path: Path) -> None:
    grasp_test(tmp_path / "v2" / "tests_50M", 1)
    grasp_test(tmp_path / "v2" / "tests_150M", 4)
    grasp_test(tmp_path / "v1" / "tests_600M", 3)
    table = final_data(tmp_path, "v2", [], "v1")["table"]
    assert table["head"] == ["", "v2, 150 M steps", "v1, 600 M steps"]
    assert table["rows"][0] == ["Success rate, search start", "40 % (8 of 20)", "30 % (6 of 20)"]
    assert table["rows"][3] == ["Success rate, several objects, near start", *["75 % (6 of 8)"] * 2]


def test_showcase_then_training_when_there_is_no_grasp_test(tmp_path: Path) -> None:
    rows = [{"step": i, "rollout/success_rate": 0.8} for i in range(30)]
    assert final_data(tmp_path, "v1", rows)["table"]["rows"] == [["Success rate in training", "80 %"]]
    write(tmp_path / "v1" / "showcase" / "results_train.json", {"objects": [{"successes": 15, "attempts": 20}]})
    block = final_data(tmp_path, "v1", rows, running=True)
    assert block["heading"] == "Latest evaluation" and block["table"]["rows"] == [["Success rate", "75 % (15 of 20)"]]


def test_nothing_measured_gives_no_block(tmp_path: Path) -> None:
    assert final_data(tmp_path, "v1", [{"step": 1}]) is None
