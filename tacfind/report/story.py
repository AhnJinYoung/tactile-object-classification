"""Story block of a version's report: a visual summary of a night's work (figures and tables), shown at the top of the
version in the Reports tab. The block is built once, on the laptop, from the run's fetched files and the saved
outputs of diagnostics, into `runs/reports/<version>/story/` (story.json + figures, git-ignored); the report picks it
up whenever that folder holds story.json. Captions and the open decisions are the brief comments of
docs/report/notes.yaml (`story/<version>/<section id>`, `story/<version>/decision/<n>`).

    python -m tacfind.report.story v24a --ref v6 --soft <softness logs> --reach <reach.npz> --diag <diag dir>
    python -m tacfind.report.story v24e
    python -m tacfind.report.story v29        (v29 against v12; v30 against v14; v31 against v15; v35, v36b and
                                               v36a against v29; v37 against v36b; v39 against v37;
                                               v38, v40 and v42 against v39; v43 against v38; v44 and v45 against v42;
                                               v46 against v43)

v24a's sections are wired here (`build_v24a`), v24e's in `tacfind.report.story_noise`, v29's and v30's in
`tacfind.report.story_ycb`, v31's in `tacfind.report.story_find`, v35's in `tacfind.report.story_grip`, v36b's and
v36a's in `tacfind.report.story_free`, v37's to v43's in `tacfind.report.story_search`.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from tacfind.report.configs import REPO

NOTES = REPO / "docs" / "report" / "notes.yaml"
STORE = REPO / "runs" / "reports"
# The overnight chain of 2026-12-14 and its planned budgets, million env steps (docs/report/runs.yaml "changes").
CHAIN = (("v24a", "touch + lift from random weights (as v6)", 1000), ("v24b", "pinch, pregrasp curriculum (as v10)", 500),
         ("v24c", "pinch, continued (as v12)", 500), ("v25", "perception (as v14)", 150),
         ("v26", "find the target (as v15)", 300))


def story_data(folder: Path, prefix: str, version: str, notes: Path = NOTES) -> tuple[dict, dict[str, Path]] | None:
    """Page data {"sections": [...]} of `folder`/story.json with captions and decisions from `notes`, and the
    {published path: file} of its figures; None without story.json."""
    if not (folder / "story.json").is_file():
        return None
    story = json.loads((folder / "story.json").read_text())
    text = {str(k): str(v) for k, v in (yaml.safe_load(notes.read_text()) or {}).items()} if notes.is_file() else {}
    files = {}
    for s in story["sections"]:
        s["caption"] = text.get(f"story/{version}/{s['id']}", "")
        for kind in ("figure", "video"):
            if s.get(kind):
                files[f"{prefix}/{s[kind]}"] = folder / s[kind]
                s[kind] = f"{prefix}/{s[kind]}"
    story["decisions"] = [v for k, v in sorted(text.items()) if k.startswith(f"story/{version}/decision/")]
    return story, files


def last_mean(rows: list[dict], key: str, step: float, n: int = 10) -> float:
    """Mean of the last `n` logged values of `key` at or before `step` (env steps)."""
    vals = [r[key] for r in rows if r["step"] <= step and isinstance(r.get(key), (int, float))]
    return float(np.mean(vals[-n:])) if vals else float("nan")


def pct(v: float) -> str:
    return f"{100 * v:.1f} %"


def chain_table(rows: list[dict]) -> dict:
    """Planned vs what ran, per stage of the chain."""
    end = rows[-1]["step"]
    ran = {"v24a": f"{end / 1e6:.0f} M, then stopped by the user; success {pct(last_mean(rows, 'rollout/success_rate', end))} "
                   f"(mean of the last 10 logs)"}
    return {"head": ["Stage", "What", "Planned", "Ran"],
            "rows": [[v, what, f"{steps / 1000:g} B steps" if steps >= 1000 else f"{steps} M steps",
                      ran.get(v, "not started")] for v, what, steps in CHAIN]}


def side_by_side(run: list[dict], ref: list[dict], names: tuple[str, str], at: tuple = (100e6, 300e6)) -> dict:
    """Success and contact share of run and reference at the same steps (mean of the last 10 logs)."""
    at = (*at, run[-1]["step"])
    keys = (("rollout/success_rate", "success"), ("rollout/contact_frac", "time in contact"))
    return {"head": ["Env steps", *[f"{label}, {n}" for _, label in keys for n in names]],
            "rows": [[f"{s / 1e6:.0f} M", *[pct(last_mean(r, k, s)) for k, _ in keys for r in (run, ref)]]
                     for s in at]}


def force_table(soft: Path) -> dict:
    """Share of fingertip contact readings above 80 % of the vendor's 20 N maximum (press_stats outputs)."""
    from tacfind.envs.proprio import effort
    from tacfind.envs.scene import torque_limit
    rows = [["v12 policy, YCB objects, no cap", "ps_v12.json"],
            ["v12 policy, new objects, torque cap 0.7 x URDF effort", "ps_pol.json"]]
    joints = (("thumb CMC", "thumb_CMC_FE"), ("finger MCP", "index_MCP_FE"), ("PIP / thumb IP", "index_PIP"),
              ("DIP", "index_DIP"), ("pinky CMC", "pinky_CMC"))
    return {"force": {"head": ["Collector", "Contact readings above 16 N"],
                      "rows": [[n, pct(json.loads((soft / f).read_text())["share_above_80pct_tip_max"])]
                               for n, f in rows]},
            "limits": {"head": ["Joint", "Repo table (N m)", "Vendor URDF effort (N m)"],
                       "rows": [[n, f"{torque_limit(j):.3g}", f"{effort(j):.3g}"] for n, j in joints]}}


def stack(parts: list[Path], out: Path) -> None:
    """One WebP of images stacked top to bottom (fewer files on the page); the parts are removed."""
    ims = [Image.open(p).convert("RGB") for p in parts]
    sheet = Image.new("RGB", (max(i.width for i in ims), sum(i.height for i in ims)), "white")
    for i, y in zip(ims, np.cumsum([0] + [i.height for i in ims[:-1]])):
        sheet.paste(i, (0, int(y)))
    sheet.save(out, "WEBP", quality=80, method=4)
    for p in parts:
        p.unlink()


def failure_sections(run: dict, base: dict, ref: str, diag: Path, out: Path) -> list[dict]:
    """The failure-case sections: table of the watched clips, timeline and per-type videos, config differences."""
    from tacfind.envs.gso import labels
    from tacfind.report.story_fail import config_diff, failure_table
    for name in ("v24a_timeline.mp4", "v24a_failures.mp4", "v24a_vs_v6.mp4"):
        shutil.copy(diag / name, out / name)
    table = failure_table(diag / "labels.yaml", run["rows"][0]["step"], list(labels().values()))
    return [{"id": "fail/table", "heading": "Failure cases", "level": 3, "table": table},
            {"id": "fail/timeline", "heading": "Timeline: 8 moments of training", "video": "v24a_timeline.mp4"},
            {"id": "fail/types", "heading": "One chapter per failure type (0.5x and a red frame at the moment)",
             "video": "v24a_failures.mp4"},
            {"id": "fail/v6", "heading": "v24a above, v6 below", "video": "v24a_vs_v6.mp4"},
            {"id": "fail/config", "heading": f"Settings that differ from {ref}",
             "table": config_diff(run["cfg"], base["cfg"], ("v24a", ref))}]


def build_v24a(out: Path, ref: str, soft: Path, reach: Path | None, diag: Path | None = None) -> None:
    """Figures and story.json of v24a (the night of 2026-12-14/15)."""
    from tacfind.report.story_run import curves_figure, frames_figure, torque_figure
    from tacfind.report.story_scenes import scenes_figure
    from tacfind.report.story_soft import CUES, decode_figure, table_figure
    from tacfind.report.versions import read_run
    run, base = read_run(STORE / "v24a"), read_run(STORE / ref)
    rows, per_iter = run["rows"], run["rows"][0]["step"]
    out.mkdir(parents=True, exist_ok=True)
    curves_figure(rows, base["rows"], ("v24a", ref), out / "curves.webp")
    torque_figure(rows, run["cfg"]["env"]["hand_force_cap"], out / "torque.webp")
    videos = STORE / "v24a" / "videos"
    it = lambda v: int(v.stem.split("_")[1])  # noqa: E731
    clips = sorted(videos.glob("collector_*.mp4"), key=it)
    pick = lambda m: min(clips, key=lambda v: abs(it(v) * per_iter - m * 1e6))  # noqa: E731
    latest = clips[-1]
    moments = [(pick(0), 3.0, "random start\n0 M steps"), (pick(200), 5.5, "no contact\n~200 M"),
               (pick(350), 8.0, "first contacts\n~350 M")]
    moments += [(latest, t, f"latest ~{it(latest) * per_iter / 1e6:.0f} M\nat {t:g} s") for t in (2.5, 5.0, 7.5)]
    frames_figure(moments, out / "frames.webp")
    scenes_figure(out / "scenes.webp", reach)
    dec = decode_figure(soft, out / "soft_touch.webp")
    table_figure(soft / "sq2" / "squeeze_cpu.json", out / "soft_tables.webp")
    stack([out / "soft_touch.webp", out / "soft_tables.webp"], out / "soft.webp")
    forces = force_table(soft)
    sections = [
        {"id": "night", "heading": "The night in one table", "table": chain_table(rows)},
        {"id": "curves", "heading": "v24a against v6 (same task, YCB objects)", "figure": "curves.webp",
         "table": side_by_side(rows, base["rows"], ("v24a", ref))},
        {"id": "frames", "heading": "What the hand does (training videos)", "figure": "frames.webp"},
        {"id": "torque", "heading": "Finger force cap", "figure": "torque.webp", "table": forces["limits"]},
        {"id": "force", "heading": "Fingertip force with the cap", "table": forces["force"]},
        {"id": "scenes", "heading": "Scenes for the 67 new objects", "figure": "scenes.webp"},
        {"id": "softness", "heading": "Softness checks (diagnostics, nothing trained)", "level": 3,
         "figure": "soft.webp",
         "table": {"head": ["Collector", "Touch windows", "Unseen objects", "Rigid share",
                            *[c.replace("\n", " ") for _, c in CUES]],
                   "rows": [[r[0], f"{r[1]:,}", str(r[2]), pct(r[3]), *[f"{v:.2f}" for v in r[4:]]] for r in dec]}},
        {"id": "calibration", "heading": "Contact stiffness: calibration and the new rigidity scale (lower figure)"}]
    if diag is not None:
        sections[3:3] = failure_sections(run, base, ref, diag, out)
    (out / "story.json").write_text(json.dumps({"sections": sections}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", choices=["v24a", "v24e", "v29", "v30", "v31", "v35", "v36b", "v36a", "v37", "v38",
                                            "v39", "v40", "v42", "v43", "v44", "v45", "v46"])
    parser.add_argument("--ref", default="v6", help="reference version on the shared step axis")
    parser.add_argument("--soft", type=Path, help="softness diagnostics outputs (dec_*, ps_*, sq2/); v24a only")
    parser.add_argument("--reach", type=Path, help="reach.npz of tacfind.diagnostics.reach_map")
    parser.add_argument("--diag", type=Path, help="diagnosis videos and labels.yaml of the watched clips")
    args = parser.parse_args()
    if args.version == "v24e":
        from tacfind.report.story_noise import build_v24e
        build_v24e(STORE / "v24e")
    elif args.version in ("v29", "v30", "v31", "v35", "v36b", "v36a", "v37", "v38", "v39", "v40", "v42",
                          "v43", "v44", "v45", "v46"):
        from tacfind.report import story_find, story_free, story_grip, story_search, story_ycb
        build, ref = {"v29": (story_ycb.build_v29, "v12"), "v30": (story_ycb.build_v30, "v14"),
                      "v31": (story_find.build_v31, "v15"), "v35": (story_grip.build_v35, "v29"),
                      "v36b": (story_free.build_v36b, "v29"), "v36a": (story_free.build_v36a, "v29"),
                      "v37": (story_search.build, "v36b"), "v39": (story_search.build, "v37"),
                      "v38": (story_search.build, "v39"), "v40": (story_search.build, "v39"),
                      "v42": (story_search.build, "v39"), "v43": (story_search.build, "v38"),
                      "v44": (story_search.build, "v42"), "v45": (story_search.build, "v42"), "v46": (story_search.build, "v43")}[args.version]
        build(STORE / args.version, STORE / ref)
    elif args.soft is None:
        parser.error("v24a needs --soft")
    else:
        build_v24a(STORE / args.version / "story", args.ref, args.soft, args.reach, args.diag)
    print(f"story written to {STORE / args.version / 'story'}")


if __name__ == "__main__":
    main()
