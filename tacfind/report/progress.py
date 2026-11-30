"""Progress report of a live training run (laptop side, CPU only): learning-curve figures in the RL-paper style
(light grey-lilac panels, white grid, smoothed mean line with a shaded band, x in million env steps) and one HTML
page with a short status computed from the numbers.

Input: a local copy of the run directory's small files (`scripts/fetch_live.sh`: metrics.jsonl, summary.json,
config.yaml, figures/curves.png, the latest three-view video). Output: <out>/index.html + fig_*.png (+ latest.mp4),
stable names, so the page can be republished at every milestone. <out>/state.json keeps the previous report's
numbers for the "since the last report" lines.
    python -m tacfind.report.progress --live runs/dev/blind_collector/live --out runs/dev/blind_collector/report
"""

import argparse
import html
import json
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

STYLE = {"axes.facecolor": "#EAEAF2", "axes.edgecolor": "white", "axes.grid": True, "grid.color": "white",
         "grid.linewidth": 1.2, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
         "axes.spines.left": False, "axes.spines.bottom": False, "xtick.color": "#4d4d4d", "ytick.color": "#4d4d4d",
         "axes.labelcolor": "#262626", "font.size": 10, "figure.facecolor": "white"}
COLORS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860")
PANELS = {"fig_rewards.png": ("reward/sense", "reward/grab", "reward/lift", "rollout/contact_frac",
                              "rollout/grab_frac", "rollout/success_rate"),
          "fig_health.png": ("perf/env_steps_per_s", "sim/overflow_worlds", "sim/nefc_max", "ppo/kl", "ppo/entropy",
                             "loss/value")}


def series(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    """(million steps, values) of the rows where `key` is logged and finite."""
    pts = [(r["step"] / 1e6, r[key]) for r in rows if isinstance(r.get(key), (int, float)) and math.isfinite(r[key])]
    return (np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if pts else (np.zeros(0), np.zeros(0))


def smooth(y: np.ndarray, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Rolling mean and rolling std over the last `w` points (trailing window)."""
    mean, std = np.empty_like(y, dtype=float), np.empty_like(y, dtype=float)
    for i in range(len(y)):
        win = y[max(0, i - w + 1):i + 1]
        mean[i], std[i] = win.mean(), win.std()
    return mean, std


def curve(ax, x: np.ndarray, y: np.ndarray, color: str, label: str, ylabel: str,
          spread: np.ndarray | None = None) -> None:
    """Smoothed mean line with a shaded band, in the paper style: the band is the smoothed `spread` (the logged
    std of episode returns) when given, else the rolling std of the line's own points."""
    ax.set_xlabel("million steps")
    ax.set_ylabel(ylabel)
    if not len(y):
        ax.text(0.5, 0.5, "not logged yet", transform=ax.transAxes, ha="center", color="#808080")
        return
    m, s = smooth(y, max(3, len(y) // 20))
    if spread is not None and len(spread) == len(y):
        s = smooth(spread, max(3, len(y) // 20))[0]
    ax.plot(x, m, color=color, lw=2, label=label, marker="o" if len(y) < 20 else None, ms=4)
    ax.fill_between(x, m - s, m + s, color=color, alpha=0.25, lw=0)
    ax.set_xlim(0, ax.dataLim.intervalx[1])  # all lines drawn so far (set_xlim(left=0) froze the right end)


def figures(rows: list[dict], out: Path) -> None:
    """fig_return.png, fig_rewards.png, fig_health.png, fig_objects.png."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        x, y = series(rows, "rollout/return")
        _, sd = series(rows, "rollout/return_std")  # logged by runs started after this report existed
        curve(ax, x, y, COLORS[0], "blind collector", "average return", sd if len(sd) == len(y) else None)
        ax.set_title("Average episode return", fontsize=11)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_return.png", dpi=110)
        plt.close(fig)
        for name, keys in PANELS.items():
            fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
            for ax, key, color in zip(axes.flat, keys, COLORS):
                curve(ax, *series(rows, key), color, key, key.split("/")[1])
                ax.set_title(key, fontsize=10)
            fig.tight_layout()
            fig.savefig(out / name, dpi=100)
            plt.close(fig)
        rates = object_rates(rows)
        fig, ax = plt.subplots(figsize=(12, 3.8))
        names = sorted(rates, key=lambda k: -rates[k][0])
        ax.bar(range(len(names)), [rates[k][0] for k in names], color=COLORS[2])
        ax.set_xticks(range(len(names)), names, rotation=70, fontsize=7)
        ax.set_ylabel("lift success rate")
        ax.set_title("Per-object lift success (episodes that ended since the start; objects without an ended "
                     "episode show 0)", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_objects.png", dpi=100)
        plt.close(fig)


def object_rates(rows: list[dict]) -> dict[str, tuple[float, int]]:
    """{object: (mean logged lift success rate, number of logs with a value)} over the whole run."""
    keys = sorted({k for r in rows for k in r if k.startswith("lift_obj/")})
    out = {}
    for k in keys:
        _, v = series(rows, k)
        out[k.split("/", 1)[1]] = (float(v.mean()) if len(v) else 0.0, len(v))
    return out


def last(rows: list[dict], key: str, n: int = 10) -> float | None:
    """Mean of the last `n` logged values of `key` (None when never logged)."""
    _, v = series(rows, key)
    return float(v[-n:].mean()) if len(v) else None


def status(rows: list[dict], summary: dict, cfg: dict, prev: dict, live: bool = True) -> tuple[list[str], dict]:
    """Plain-language status lines (with their numbers) and the numbers to remember for the next report; `live`
    False (a stopped run) leaves out the time left."""
    r, stage = rows[-1], next(iter(cfg["train"]["stages"].values()))
    per_iter = cfg["n_envs"] * cfg["rollout_steps"] * summary.get("workers", 1)
    total, it_s = stage["iters"] * per_iter, last(rows, "perf/iter_s", 20) or 0.0
    left_h = (stage["iters"] - r["iter"] - 1) * it_s / 3600
    keys = ("rollout/return", "reward/sense", "reward/grab", "reward/lift", "rollout/contact_frac",
            "rollout/success_rate")
    now = {k: last(rows, k) for k in keys} | {"step": r["step"]}
    fmt = lambda v: "n/a" if v is None else f"{v:.4g}"  # noqa: E731
    lines = [f"{r['step'] / 1e6:.1f} M of {total / 1e6:.0f} M env steps ({100 * r['step'] / total:.0f} %), iteration "
             f"{r['iter'] + 1} of {stage['iters']}; {fmt(last(rows, 'perf/env_steps_per_s', 20))} env steps/s"
             + (f", about {left_h:.1f} h left." if live else ".")]
    if prev:
        moves = [f"{k.split('/')[1]} {fmt(prev.get(k))} -> {fmt(now[k])}" for k in keys
                 if now[k] is not None and prev.get(k) is not None]
        lines.append(f"Since the last report ({prev['step'] / 1e6:.1f} M steps): " + "; ".join(moves) + ".")
    better = [k.split("/")[1] for k in keys if now[k] is not None and prev.get(k) is not None and now[k] > prev[k]]
    if prev:
        lines.append(f"Improved: {', '.join(better) or 'none'}; not improved: "
                     f"{', '.join(k.split('/')[1] for k in keys if k.split('/')[1] not in better) or 'none'}.")
    lines.append(f"Episodes per iteration (mean of the last 10 logs): {fmt(last(rows, 'rollout/episodes'))}; "
                 f"objects with a lift success so far: {sum(v > 0 for v, _ in object_rates(rows).values())}.")
    faults = []
    _, ov = series(rows, "sim/overflow_worlds")
    if len(ov) and ov.max() > 0:
        faults.append(f"buffer overflow in {int((ov > 0).sum())} logs (max {int(ov.max())} worlds)")
    _, kl = series(rows, "ppo/kl")
    if len(kl) and kl[-10:].max() > 0.1:
        faults.append(f"PPO KL spike {kl[-10:].max():.3f}")
    nan = [k for k in ("loss/policy", "loss/value", "ppo/entropy") if r.get(k) is None or not math.isfinite(r[k])]
    if nan:
        faults.append(f"non-finite {', '.join(nan)}")
    _, ent = series(rows, "ppo/entropy")
    if len(ent) > 20 and ent[-5:].mean() < 0.3 * ent[:5].mean():
        faults.append(f"policy entropy collapsed ({ent[:5].mean():.3g} -> {ent[-5:].mean():.3g})")
    lines.append("Faults: " + ("; ".join(faults) if faults else "none (no overflow, finite losses, KL < 0.1)") + ".")
    return lines, now


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>Run progress</title><style>
:root {{ --bg:#f7f8fa; --panel:#fff; --fg:#1b2230; --muted:#5b6475; --line:#d6dbe4; --accent:#1d5f8c;
--bad:#b3261e; --sans: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Arial, sans-serif; }}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{ --bg:#12161c; --panel:#1a2029; --fg:#e6e9ef;
--muted:#9aa3b2; --line:#313a47; --accent:#6fb3e6; --bad:#f07067; color-scheme: dark; }} }}
:root[data-theme="dark"] {{ --bg:#12161c; --panel:#1a2029; --fg:#e6e9ef; --muted:#9aa3b2; --line:#313a47;
--accent:#6fb3e6; --bad:#f07067; color-scheme: dark; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 var(--sans); }}
main {{ max-width:1100px; margin:0 auto; padding:24px 16px 48px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} h2 {{ font-size:17px; margin:28px 0 8px; }}
.sub {{ color:var(--muted); margin:0 0 16px; }}
.status {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:12px 16px; }}
.status li {{ margin:4px 0; }} .fault {{ color:var(--bad); }}
figure {{ margin:12px 0; background:#fff; border:1px solid var(--line); border-radius:8px; padding:8px; }}
figure img, video {{ max-width:100%; height:auto; display:block; }}
figcaption {{ color:#5b6475; font-size:13px; margin-top:4px; }}
details {{ background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:8px 12px; }}
pre {{ font-size:12px; overflow-x:auto; }}
</style></head><body><main>
<h1>{run}: {mstep:.0f} M env steps</h1>
<p class="sub">Run {run}. Report built from metrics.jsonl ({n} logged iterations). Numbers are measured.</p>
<ul class="status">{status}</ul>
<h2>Average return</h2>
<figure><img src="fig_return.png" alt="Average episode return against million env steps">
<figcaption>Line: rolling mean over a trailing window of logged iterations (window = max(3, logs / 20)); band:
{band}. Return is logged only on iterations in which episodes ended.</figcaption></figure>
<h2>Reward terms and rates</h2>
<figure><img src="fig_rewards.png" alt="Reward terms, contact, grab and success rates"><figcaption>Per-step reward
terms and rates, same smoothing and band.</figcaption></figure>
<h2>Per-object lift success</h2>
<figure><img src="fig_objects.png" alt="Per-object lift success rates"></figure>
<h2>Health</h2>
<figure><img src="fig_health.png" alt="Throughput, buffer overflow, constraint rows, KL, entropy, value loss">
<figcaption>Env steps/s (rollout), worlds with a buffer overflow, constraint rows per world, PPO KL, policy
entropy, value loss.</figcaption></figure>
{video}
<h2>Run settings</h2>
<details><summary>Resolved config</summary><pre>{config}</pre></details>
</main></body></html>
"""


def build(live: Path, out: Path, version: str | None = None) -> Path:
    """Write the report for the run copy in `live`, titled `<version> <name>` (version: the run's own, else the
    `version` argument, a label for runs started before versions existed); returns index.html."""
    out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in (live / "metrics.jsonl").read_text().splitlines() if line.strip()]
    summary = json.loads((live / "summary.json").read_text()) if (live / "summary.json").is_file() else {}
    cfg = yaml.safe_load((live / "config.yaml").read_text())
    state = out / "state.json"  # numbers of every earlier report, oldest first
    history = json.loads(state.read_text()) if state.is_file() else []
    earlier = [h for h in history if h["step"] < rows[-1]["step"]]
    lines, now = status(rows, summary, cfg, earlier[-1] if earlier else {})
    figures(rows, out)
    video = ""
    if (live / "latest.mp4").is_file():
        shutil.copyfile(live / "latest.mp4", out / "latest.mp4")
        video = ('<h2>Latest training video</h2><figure><video src="latest.mp4" controls muted loop playsinline>'
                 '</video><figcaption>World 0 in three views (overview, side, hand close-up).</figcaption></figure>')
    items = "".join(f'<li{" class=fault" if l.startswith("Faults:") and "none" not in l else ""}>'
                    f"{html.escape(l)}</li>" for l in lines)
    version = summary.get("version") or cfg.get("version") or version
    run = " ".join(filter(None, (version, summary.get("name", cfg.get("name")))))
    page = PAGE.format(mstep=rows[-1]["step"] / 1e6, run=html.escape(run),
                       n=len(rows), status=items, video=video, band="the smoothed standard deviation of the episode "
                       "returns" if any("rollout/return_std" in r for r in rows) else "rolling standard deviation of "
                       "the logged means over the same window (this run logs no per-episode spread)",
                       config=html.escape(yaml.safe_dump(cfg, sort_keys=False)))
    (out / "index.html").write_text(page)
    state.write_text(json.dumps(earlier + [now]))  # a rebuild at the same step replaces that report's numbers
    return out / "index.html"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--live", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    print(f"wrote {build(args.live, args.out)}")
