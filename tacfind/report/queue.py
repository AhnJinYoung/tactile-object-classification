"""The run queue at the top of the report's Running tab: what is running, how well, until when, and what comes next.

Input: `docs/report/queue.yaml` (order, one plain sentence and the machine of each run; `stop_at`: the env step where it
ends before its config's length), `docs/report/runs.yaml` (names, outcomes) and the fetched run files in
`runs/reports/<version>/`; every number comes from those files. The page draws it with `docs/report/src/queue.js`.
Between page builds the running part can be written to the page's database
(document `queue/status`):

    python -m tacfind.report.queue           # prints {"running": [...]}, compact JSON
"""

import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from tacfind.report.configs import REPO
from tacfind.report.runs import read_metrics
from tacfind.report.versions import STORE, VERSIONS, load_versions, version_name

QUEUE = REPO / "docs" / "report" / "queue.yaml"
NEAR, SEARCH = "rollout/success_pregrasp", "rollout/success_search"  # hand starts near the object / must search first
GOAL = 0.95  # success rate the user wants from a grasp policy
RECENT = 4  # finished runs listed: about the last week of work
RAN = ("done", "stopped")  # runs.yaml statuses of runs that trained and ended (invalid ones are left out)
SUCCESS_ROWS = 20  # rows behind the success numbers: recent, but not one noisy iteration
SPEED_ROWS = 30  # rows behind the time per iteration (median: a test on the same GPU slows single iterations)
SERIES = 40  # points of a sparkline: more cannot be told apart at its width
HALT_ROWS = 30  # rows behind the share of undone updates
HALT_BAD, HALT_MIXED = 0.7, 0.3  # v37's second collapse passed 0.7; before it, 95 % of its windows stayed under 0.2
BEST_ROWS, BEST_MIN_ROWS = 60, 240  # window of the best success so far; earlier than 240 rows a "best" is noise
COLLAPSE = 0.5  # near success under this share of its best: the policy is collapsing
LR_SMALL = 2e-5  # below this learning rate progress is slow (the runs start at 3e-4)
TREND_ROWS, TREND_STEPS, TREND_MIN_STEPS = 100, 50e6, 60e6  # 100 rows average the noise out; 50 M steps show a trend
TREND_GOOD, TREND_BAD = 2.0, -3.0  # points in 50 M steps; smaller changes are within the noise
COMPARE_GOOD, COMPARE_BAD = 3.0, -5.0  # points against the reference at the same step
GOAL_GOOD, GOAL_BAD = 0.8, 0.5  # share of the goal that the run reaches at its present pace
BAD_CAP = 0.15  # a run with errors is in trouble whatever the other checks say
WORDS = ((0.75, "Going well"), (0.4, "Mixed"), (0.0, "In trouble"))  # lowest score of each word


def mean(rows: list[dict], key: str) -> float | None:
    """Mean of a metric over the rows that log it (None when none does)."""
    values = [r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None


def success(rows: list[dict], step: float) -> float | None:
    """Mean of near and search success, in percent, over the `TREND_ROWS` rows that end at env step `step`."""
    window = [r for r in rows if r["step"] <= step][-TREND_ROWS:]
    both = [m for m in (mean(window, NEAR), mean(window, SEARCH)) if m is not None]
    return 100 * float(np.mean(both)) if both else None


def check_running(rows: list[dict]) -> dict:
    """Is the training itself sound: updates that are kept, no collapse, learning steps of a useful size."""
    halted, lr = mean(rows[-HALT_ROWS:], "ppo/halted") or 0.0, mean(rows[-SUCCESS_ROWS:], "ppo/lr")
    near = np.array([r[NEAR] for r in rows if r.get(NEAR) is not None])
    level, text = 1, "no errors"
    if halted > HALT_MIXED:
        level, text = 0 if halted > HALT_BAD else 0.5, f"{100 * halted:.0f} % of the latest updates had to be undone"
    elif lr is not None and lr < LR_SMALL:
        level, text = 0.5, "no errors, but the learning steps have become very small"
    if len(rows) >= BEST_MIN_ROWS and len(near) >= BEST_ROWS:
        best, now = np.convolve(near, np.ones(BEST_ROWS) / BEST_ROWS, "valid").max(), near[-HALT_ROWS:].mean()
        if now < COLLAPSE * best:
            level, text = 0, f"success near the object fell from {100 * best:.0f} % to {100 * now:.0f} %"
    return {"key": "running", "level": level, "text": text}


def check_learning(rows: list[dict]) -> dict:
    """Success now against `TREND_STEPS` env steps earlier."""
    step, out = rows[-1]["step"], {"key": "learning", "level": None, "text": "too early to say"}
    now, before = success(rows, step), success(rows, step - TREND_STEPS)
    if step < TREND_MIN_STEPS or now is None or before is None:
        return out
    d, span = round(now - before, 1), f"in the last {TREND_STEPS / 1e6:.0f} M steps"  # judged as it is shown
    if d >= TREND_GOOD:
        return out | {"level": 1, "text": f"success rose by {d:.1f} points {span}"}
    if d <= TREND_BAD:
        return out | {"level": 0, "text": f"success fell by {-d:.1f} points {span}"}
    return out | {"level": 0.5, "text": f"almost flat {span} ({d:+.1f} points)"}


def check_compare(rows: list[dict], ref: list[dict], name: str | None, continued: bool = False) -> dict:
    """Success against the reference version at the same env step (its last one when it has not come as far). A run
    `continued` from trained weights did not start at zero, so it is held against the end of the reference."""
    out = {"key": "compare", "level": None, "text": "no earlier run to compare with"}
    if not ref:
        return out
    step = rows[-1]["step"] if continued else min(rows[-1]["step"], ref[-1]["step"])
    ours, theirs = success(rows, step), success(ref, ref[-1]["step"] if continued else step)
    if ours is None or theirs is None:
        return out
    d = round(ours - theirs, 1)
    size = f"{abs(d):.1f} points {'better' if d > 0 else 'worse'} than" if d else "equal to"
    where = "at the same step" if step == rows[-1]["step"] else f"at {step / 1e6:.0f} M steps, where {name} is now"
    where = "at its end" if continued else where
    return out | {"level": 1 if d >= COMPARE_GOOD else 0 if d <= COMPARE_BAD else 0.5, "text": f"{size} {name} {where}"}


def check_goal(rows: list[dict], planned: float) -> dict:
    """Where success from search starts ends when it goes on as in the last `TREND_STEPS` env steps (straight line)."""
    step, out = rows[-1]["step"], {"key": "goal", "level": None, "text": "too early to say"}
    now, before = (mean([r for r in rows if r["step"] <= s][-TREND_ROWS:], SEARCH) for s in (step, step - TREND_STEPS))
    if step < TREND_MIN_STEPS or now is None or before is None:
        return out
    end = min(max(now + (now - before) * (planned - step) / TREND_STEPS, 0.0), 1.0)
    level = 1 if end >= GOAL_GOOD * GOAL else 0 if end < GOAL_BAD * GOAL else 0.5
    return out | {"level": level, "text": f"at this pace about {100 * end:.0f} % success rate at the end, "
                                          f"the goal is {100 * GOAL:.0f} %"}


def health(rows: list[dict], ref: list[dict], name: str | None, planned: float, continued: bool = False) -> dict:
    """The four checks, their mean as `score` (0 to 1) and its `word`."""
    checks = [check_running(rows), check_learning(rows), check_compare(rows, ref, name, continued),
              check_goal(rows, planned)]
    score = float(np.mean([c["level"] for c in checks if c["level"] is not None]))
    if checks[0]["level"] == 0:
        score = min(score, BAD_CAP)
    return {"score": round(score, 3), "word": next(w for low, w in WORDS if score >= low), "checks": checks}


def series(rows: list[dict]) -> dict:
    """Both success rates over env steps, averaged in about `SERIES` equal pieces: {"steps", "near", "search"}."""
    rows = [r for r in rows if r.get(NEAR) is not None and r.get(SEARCH) is not None]
    parts = [[rows[i] for i in idx] for idx in np.array_split(np.arange(len(rows)), min(SERIES, len(rows)) or 1)]
    return {"steps": [p[-1]["step"] for p in parts if p]} | {
        name: [round(mean(p, key), 4) for p in parts if p] for name, key in (("near", NEAR), ("search", SEARCH))}


def last_config(run: Path) -> dict:
    """The config the run uses now: the one of its latest resume, else config.yaml."""
    resumed = sorted(run.glob("config_resume*.yaml"), key=lambda p: int(re.sub(r"\D", "", p.stem)))
    return yaml.safe_load((resumed[-1] if resumed else run / "config.yaml").read_text())


def measure(run: Path, ref: list[dict], ref_name: str | None, stop: float | None = None) -> dict | None:
    """Progress, end time, success and health of one fetched run (None without its files), planned until env step `stop`
    (None: the config's length). Times are unix seconds; `start_time` in summary.json has no time zone and is read as
    this machine's (all machines in use share it)."""
    rows = read_metrics(run / "metrics.jsonl")
    if not rows or not (run / "config.yaml").is_file():
        return None
    cfg, summary = last_config(run), json.loads((run / "summary.json").read_text())
    per_iter = cfg["n_envs"] * cfg["rollout_steps"] * summary.get("workers", 1)
    planned, steps = stop or cfg["train"]["stages"]["collector"]["iters"] * per_iter, rows[-1]["step"]
    iter_s = float(np.median([r["perf/iter_s"] for r in rows[-SPEED_ROWS:]]))
    measured = int((run / "metrics.jsonl").stat().st_mtime)
    start = summary.get("start_time")
    return {"measured_at": measured, "started": int(datetime.fromisoformat(start).timestamp()) if start else None,
            "steps": steps, "planned": planned, "percent": round(100 * steps / planned, 2), "iter_s": round(iter_s, 2),
            "steps_per_iter": per_iter, "eta": round(measured + (planned - steps) / per_iter * iter_s),
            "near": mean(rows[-SUCCESS_ROWS:], NEAR), "search": mean(rows[-SUCCESS_ROWS:], SEARCH), "goal": GOAL,
            "series": series(rows), "health": health(rows, ref, ref_name, planned, bool(cfg.get("init_from")))}


def recent(entries: list[dict], running: set[str], store: Path) -> list[dict]:
    """The newest versions that ran and ended: name, status, end date and the first two sentences of the outcome."""
    out = []
    for e in [e for e in entries if e.get("status") in RAN and str(e["version"]) not in running][:RECENT]:
        summary = store / str(e["version"]) / "summary.json"
        ended = json.loads(summary.read_text()).get("end_time") if summary.is_file() else None
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", e.get("outcome", "").strip())
        out.append({"version": str(e["version"]), "title": f"{e['version']} - {version_name(e)}", "status": e["status"],
                    "date": (ended or str(e.get("date", "")))[:10], "outcome": " ".join(sentences[:2])})
    return out


def queue_data(versions: Path = VERSIONS, store: Path = STORE, path: Path = QUEUE) -> dict:
    """Page data of the queue: {"running": [...], "next": [...], "next_note": str, "recent": [...]}. A running version
    whose files are not fetched yet has no `measured_at`; versions missing in runs.yaml are left out."""
    listed, entries = yaml.safe_load(path.read_text()), load_versions(versions)
    known = {str(e["version"]): e for e in entries}

    def named(kind: str) -> list[dict]:
        return [q | {"title": f"{q['version']} - {version_name(known[q['version']])}"}
                for q in listed.get(kind) or [] if q["version"] in known]

    running = named("running")
    for q in running:
        ref = known[q["version"]].get("compare_with")
        ref_rows = read_metrics(store / str(ref) / "metrics.jsonl")
        q |= measure(store / q["version"], ref_rows, ref, q.get("stop_at")) or {}
    return {"running": running, "next": named("next"), "next_note": listed.get("next_note", ""),
            "recent": recent(entries, {q["version"] for q in running}, store)}


def main() -> None:
    """Print the measured running part, as the page's database document `queue/status` holds it."""
    running = [q for q in queue_data()["running"] if "measured_at" in q]
    print(json.dumps({"running": running}, separators=(",", ":"), ensure_ascii=False))


if __name__ == "__main__":
    main()
