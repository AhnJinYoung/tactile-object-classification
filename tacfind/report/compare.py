"""Side-by-side progress of several live runs (e.g. the reward variants of the collector): one average-return figure
with a smoothed line and a shaded band per run, in the RL-paper style of `progress.py`, and a comparison table.

Input: one local copy per run (`scripts/fetch_live.sh` into <dir>, named on the command line). Output:
<out>/index.html + fig_compare_return.png + fig_compare_rates.png (stable names, republishable).
    python -m tacfind.report.compare --out runs/dev/v4/report <dir> <dir> ... | label=<dir> ...
Runs without a label are named by their config's `<version>_<name>`.
"""

import argparse
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402

from tacfind.proc import run_label  # noqa: E402
from tacfind.report.progress import COLORS, PAGE, STYLE, curve, last, object_rates, series  # noqa: E402

RATES = ("reward/sense", "rollout/contact_frac", "rollout/grab_frac", "rollout/success_rate")


def load(live: Path) -> tuple[list[dict], dict]:
    """metrics rows and the resolved config of one fetched run."""
    rows = [json.loads(line) for line in (live / "metrics.jsonl").read_text().splitlines() if line.strip()]
    return rows, yaml.safe_load((live / "config.yaml").read_text())


def settings(cfg: dict) -> str:
    """The reward options that differ from the defaults, as one short line."""
    c = cfg["env"]["collect"]
    opts = {k: c.get(k) for k in ("sense_budget", "w_multi", "w_oppose", "ladder_budget", "w_success") if c.get(k)}
    return ", ".join([f"{k} {v}" for k, v in opts.items()] + [f"init_log_std {cfg['policy']['init_log_std']}"])


def build(runs: dict[str, Path], out: Path) -> Path:
    """Write the comparison page for {label: fetched run dir}; returns index.html."""
    out.mkdir(parents=True, exist_ok=True)
    data = {k: load(v) for k, v in runs.items()}
    versions = sorted({c["version"] for _, c in data.values() if c.get("version")})
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for (label, (rows, _)), color in zip(data.items(), COLORS):
            x, y = series(rows, "rollout/return")
            _, sd = series(rows, "rollout/return_std")
            curve(ax, x, y, color, label, "average return", sd if len(sd) == len(y) else None)
        ax.set_title("Average episode return", fontsize=11)
        ax.legend(loc="upper left", frameon=False)
        fig.tight_layout()
        fig.savefig(out / "fig_compare_return.png", dpi=110)
        plt.close(fig)
        fig, axes = plt.subplots(1, len(RATES), figsize=(4 * len(RATES), 3.4))
        for ax, key in zip(axes, RATES):
            for (label, (rows, _)), color in zip(data.items(), COLORS):
                curve(ax, *series(rows, key), color, label, key.split("/")[1])
            ax.set_title(key, fontsize=10)
        fig.tight_layout()
        fig.savefig(out / "fig_compare_rates.png", dpi=100)
        plt.close(fig)
    fmt = lambda v: "n/a" if v is None else f"{v:.4g}"  # noqa: E731
    table = ["<tr><th>run</th><th>settings</th><th>M steps</th><th>return</th><th>grab_frac</th><th>success_rate</th>"
             "<th>objects lifted</th></tr>"]
    for label, (rows, cfg) in data.items():
        lifted = sum(v > 0 for v, _ in object_rates(rows).values())
        table.append(f"<tr><td>{html.escape(label)}</td><td>{html.escape(settings(cfg))}</td>"
                     f"<td>{rows[-1]['step'] / 1e6:.1f}</td><td>{fmt(last(rows, 'rollout/return'))}</td>"
                     f"<td>{fmt(last(rows, 'rollout/grab_frac'))}</td><td>{fmt(last(rows, 'rollout/success_rate'))}"
                     f"</td><td>{lifted}</td></tr>")
    head = PAGE.split("<main>")[0].replace("{{", "{").replace("}}", "}")
    head = head.replace("Run progress", "Run comparison")
    page = (head + "<main><h1>Run comparison" + html.escape(f": {', '.join(versions)}" if versions else "")
            + "</h1><p class=\"sub\">Values: mean of the last 10 logged "
            "iterations; objects lifted: objects with any lift success so far. Measured numbers.</p>"
            "<table style=\"border-collapse:collapse\" border=\"1\" cellpadding=\"6\">" + "".join(table) + "</table>"
            "<h2>Average return</h2><figure><img src=\"fig_compare_return.png\" alt=\"Average return per run\">"
            "<figcaption>Line: rolling mean over a trailing window of logged iterations; band: the smoothed standard "
            "deviation of episode returns.</figcaption></figure><h2>Rates</h2><figure><img "
            "src=\"fig_compare_rates.png\" alt=\"Sense reward, contact, grab and success rates per run\"></figure>"
            "</main></body></html>\n")
    (out / "index.html").write_text(page)
    return out / "index.html"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("runs", nargs="+", help="label=fetched run dir")
    args = ap.parse_args()
    named = [r.split("=", 1) if "=" in r else [None, r] for r in args.runs]
    runs = {k or run_label(yaml.safe_load((Path(d) / "config.yaml").read_text())): Path(d) for k, d in named}
    print(f"wrote {build(runs, args.out)}")
