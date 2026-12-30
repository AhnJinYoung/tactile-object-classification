"""Run versions for the report page's Reports tab and the README "Runs" table.

Input: `docs/report/runs.yaml` (the hand-typed facts of each version: stage, size, remark and star, which make its
name; date, run directory, status, changes, outcome, warnings, Hugging Face repo, the version to compare with in the
Evaluation block) and the fetched small files of each run in `runs/reports/<version>/` (metrics.jsonl, config.yaml,
summary.json, git.txt, latest.mp4; `scripts/milestone.py` fetches them). Everything
numeric comes from the fetched files. Output: the page data of the tab (versions newest first) and the figure /
video side files (`tacfind.report.version_figs`), published under `reports/`.
"""

import json
import re
from pathlib import Path

import yaml

from tacfind.report.configs import REPO
from tacfind.report.confuse_block import confuse_data
from tacfind.report.evaluation import eval_data
from tacfind.report.failure_block import failures_data
from tacfind.report.final import final_data
from tacfind.report.perception_figs import is_perception, perception_figures, perception_summary
from tacfind.report.probe import probe_data
from tacfind.report.progress import object_rates, status
from tacfind.report.ranking import TOP_N, best, hold_key, rank
from tacfind.report.showcase import showcase_data
from tacfind.report.story import story_data
from tacfind.report.trace import trace_data
from tacfind.report.version_figs import compare_figures, version_figures

VERSIONS = REPO / "docs" / "report" / "runs.yaml"
STORE = REPO / "runs" / "reports"
STAGES = ("matcher", "representation", "actor")  # what a run trains: collector policy, perception, find policy
GITHUB = "https://github.com/AhnJinYoung/tactile-object-classification"
README_BEGIN, README_END = "<!-- runs:begin (generated from docs/report/runs.yaml) -->", "<!-- runs:end -->"


def version_key(entry: dict) -> tuple:
    """Sort key: version number, then suffix (v2 < v10 < v10b); date and status do not matter."""
    m = re.match(r"v?(\d+)(.*)", str(entry["version"]))
    return (int(m.group(1)), m.group(2)) if m else (0, str(entry["version"]))


def load_versions(path: Path = VERSIONS) -> list[dict]:
    """Entries of runs.yaml, highest version number first (empty when the file is missing)."""
    entries = yaml.safe_load(path.read_text()) if path.is_file() else []
    return sorted(entries or [], key=version_key, reverse=True)


def reward_terms(cfg: dict) -> list[str]:
    """The reward terms a run's config pays, with their weights, e.g. "lift 0.5 x min(h / 0.1 m, 1) per step"."""
    c, w = cfg["env"]["collect"], lambda k: (cfg["env"]["collect"].get(k) or 0.0)  # noqa: E731
    novel = c.get("sense_mode") == "novel"
    out = [f"sense {c['w_sense']} per step with a pad on an object"] if w("w_sense") and not novel else []
    if novel:
        out += [f"new_point {c['w_new_point']} per new surface point", f"new_object {c['w_new_object']} per new object"]
    if w("w_grab"):
        out.append(f"grab {c['w_grab']} per step held ({c['grab_time']} s pinch, {c['held_clearance']} m clearance)")
    if w("w_lift"):
        frac = f"min(h / {c['lift_height']} m, 1)"
        carried = c.get("lift_mode") == "carried"
        out.append(f"lift {c['w_lift']} x {f'sqrt({frac})' if c.get('lift_shape') == 'sqrt' else frac} per step "
                   + (f"carried (hand only, {c['carried_steps']} steps, > {c['carried_clearance']} m)" if carried
                      else "held"))
    if w("w_reach"):
        out.append(f"reach {c['w_reach']} x (1 - tanh(d / {c['reach_scale']} m)) per step, none while holding")
    out += [f"{k[2:]} {c[k]}" for k in ("w_oppose", "w_multi", "w_new_cell", "w_success", "w_overforce") if w(k)]
    tg = c.get("target") or {}
    if tg.get("enabled"):  # target gate (envs/target_gate.py)
        out = [f"{t} (target only, as clamp, pinch, thumb_touch)" if t.split()[0] in ("grab", "lift") else t
               for t in out]
        out += [f"target_success {tg['success']} once", f"wrong_pick {tg['wrong_pick']} once (ends the episode)",
                f"carry_distractor {tg['w_carry_distractor']} per step a distractor is carried"]
    rate = (cfg["env"].get("reward") or {}).get("action_rate")
    return out + ([f"action_rate {rate} x mean squared action change"] if rate else [])


def reward_keys(cfg: dict, rows: list[dict]) -> list[str]:
    """Metric keys of the terms paid: the active terms, plus any reward/* term logged non-zero."""
    active = [t.split()[0] for t in reward_terms(cfg)]
    nonzero = sorted(k.split("/")[1] for r in rows for k, v in r.items() if k.startswith("reward/") and v)
    return [f"reward/{t}" for t in dict.fromkeys(active + nonzero)]


def physics(cfg: dict) -> list[list[str]]:
    """[setting, value] rows of the physical-validity options."""
    env, stiff = cfg["env"], cfg["env"].get("contact_stiff") or {}
    contact = env.get("contact") or "soft"
    detail = f" (rigid {stiff.get('rigid')} s, pad {stiff.get('pad')} s)" if contact == "stiff" else \
        " (MJCF time constants: pads 0.06 s, rest 0.02 s)"
    limit = env.get("arm_force_limit")
    rows = [["contacts", contact + detail], ["arm force limit", f"{limit} N" if limit else "none"],
            ["staggered starts", "yes" if env.get("stagger_start") else "no"]]
    obj, rnd = env.get("objects") or {}, env.get("randomize") or {}
    if obj.get("inertia", "legacy") != "legacy" or obj.get("mass_fix"):  # configs/physics/realistic.yaml
        rows.append(["object physics", f"{obj.get('inertia', 'legacy')} inertia; mass fix "
                     f"{'yes' if obj.get('mass_fix') else 'no'}; mass x{rnd.get('mass_scale')}, friction "
                     f"x{rnd.get('friction_scale')}, centre of mass shift {rnd.get('com_axis_shift')} of the length"])
    return rows


def read_run(run: Path) -> dict | None:
    """The fetched files of one version (None when metrics.jsonl or config.yaml is missing)."""
    if not (run / "metrics.jsonl").is_file() or not (run / "config.yaml").is_file():
        return None
    rows = []
    for line in (run / "metrics.jsonl").read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:  # a partly written last line
            continue
    git = (run / "git.txt").read_text() if (run / "git.txt").is_file() else ""
    commit = re.search(r"commit:\s*([0-9a-f]{7,40})", git)
    summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").is_file() else {}
    return {"rows": rows, "cfg": yaml.safe_load((run / "config.yaml").read_text()), "summary": summary,
            "commit": commit.group(1) if commit else None} if rows else None


def version_name(entry: dict) -> str:
    """"matcher - 8M - firm grip ★" from an entry's stage, size and remark (empty ones left out) and its star."""
    if entry.get("stage") not in STAGES:
        raise ValueError(f"{entry['version']}: stage {entry.get('stage')!r} is not one of {STAGES}")
    return " - ".join(str(entry[k]) for k in ("stage", "size", "remark") if entry.get(k)) + " ★" * bool(entry.get("star"))


def version_data(entry: dict, run: dict | None, figs: dict[str, str]) -> dict:
    """Page data of one version; `figs` = {figure key: published path}."""
    v = str(entry["version"])
    out = {"version": v, "name": version_name(entry), "title": f"{v} - {version_name(entry)}",
           "date": str(entry.get("date", "")), "warnings": entry.get("warnings") or [], "fetched": run is not None,
           "outcome": entry.get("outcome", ""), "figures": figs, "links": []}
    if entry.get("hf"):
        out["links"].append({"label": f"Hugging Face: {entry['hf']}", "href": f"https://huggingface.co/{entry['hf']}"})
    if run is None:
        out |= {"status": entry.get("status") or "not fetched", "steps": None, "defines": [], "lines": []}
        return out
    rows, cfg, summary = run["rows"], run["cfg"], run["summary"]
    state = entry.get("status") or summary.get("status", "unknown")
    lines, _ = status(rows, summary, cfg, {}, live=state == "running")
    stage = next(iter(cfg["train"]["stages"].values()))
    per_iter = cfg["n_envs"] * cfg["rollout_steps"] * summary.get("workers", 1)
    if run["commit"]:
        out["links"].append({"label": f"commit {run['commit'][:7]}", "href": f"{GITHUB}/commit/{run['commit']}"})
    terms = reward_terms(cfg)
    out |= {"status": state, "steps": rows[-1]["step"], "start": summary.get("start_time"),
            "end": summary.get("end_time"), "lines": lines, "rewardShort": ", ".join(t.split()[0] for t in terms),
            "defines": [["reward terms", "; ".join(terms) or "none"], *physics(cfg),
                        ["object model", entry.get("model", "")],
                        ["worlds", f"{summary.get('workers', 1)} GPU(s) x {cfg['n_envs']}; planned "
                                   f"{stage['iters'] * per_iter / 1e6:.0f} M env steps"],
                        ["run directory", summary.get("run_dir", entry.get("run", ""))],
                        ["changes versus the previous version", entry.get("changes", "")],
                        ["why it ended", entry.get("outcome", "")]],
            "bestHold": best(rows, hold_key(rows)), "bestReturn": best(rows, "rollout/return"),
            "lifted": sum(r > 0 for r, _ in object_rates(rows).values())}
    return out


def collect_versions(path: Path = VERSIONS, store: Path = STORE, top_n: int = TOP_N) -> tuple[dict, dict[str, Path]]:
    """Render every fetched version's figures into `store/<version>/figures/` and the all-versions figures of the
    `top_n` best-ranked versions (`tacfind.report.ranking`) into `store/compare_*.webp`. Perception versions
    (`perception_figs`: a frozen actor) get recognition figures instead and stay out of the ranking and comparison.

    Returns:
        (tab data {"versions": [newest first, each with its "rank" and whether it is "plotted"],
                   "compare": {"top": top_n, "figures": {key: published path}} | None,
                   "perception": [latest recognition values of the perception versions, newest first]},
         {published path: source file} of the side files).
    """
    versions, files, runs = [], {}, {}
    for entry in load_versions(path):
        v, run = str(entry["version"]), read_run(store / str(entry["version"]))
        figs = {}
        if run is not None:
            label = f"{v} - {version_name(entry)}"
            perception = is_perception(run["rows"])  # frozen actor: its return says nothing about this run
            names = perception_figures(run["rows"], store / v / "figures") if perception else \
                version_figures(run["rows"], reward_keys(run["cfg"], run["rows"]), label, store / v / "figures")
            for key, name in names.items():
                figs[key] = f"reports/{v}/{name}"
                files[figs[key]] = store / v / "figures" / name
            if not perception:
                runs[v] = (run["rows"], entry.get("status") == "invalid")
        data = version_data(entry, run, figs)
        arch = entry.get("architecture")  # a figure of docs/figures/, shown at the top of the report
        if arch and (REPO / arch["src"]).is_file():
            data["architecture"] = {"src": f"reports/arch/{Path(arch['src']).name}", "caption": arch.get("caption", "")}
            files[data["architecture"]["src"]] = REPO / arch["src"]
        if run is not None and is_perception(run["rows"]):
            data["perception"] = perception_summary(run["rows"])
        if (store / v / "latest.mp4").is_file() and run is not None:
            data["video"] = f"reports/{v}/latest.mp4"
            files[data["video"]] = store / v / "latest.mp4"
        if run is not None:
            data["final"] = final_data(store, v, run["rows"], entry.get("compare_with"),
                                       entry.get("status") == "running")
        told = story_data(store / v / "story", f"reports/{v}/story", v)
        if told:
            data["story"], side = told
            files |= side
        show = showcase_data(store / v / "showcase", f"reports/{v}/showcase")
        if show:
            data["showcase"], side = show
            files |= side
        traced = trace_data(store / v / "trace", f"reports/{v}/trace")
        if traced:
            data["trace"], side = traced
            files |= side
        evaluated = eval_data(store, v, entry.get("compare_with"), data.get("perception"))
        if evaluated:
            data["evaluation"], side = evaluated
            files |= side
        probed = probe_data(store / v / "probe", f"reports/{v}/probe")
        if probed:
            data["probe"], side = probed
            files |= side
        failed = failures_data(store, v)
        if failed:
            data["failures"], side = failed
            files |= side
        confused = confuse_data(store, v)
        if confused:
            data["confuse"], side = confused
            files |= side
        versions.append(data)
    ranked = rank(runs)
    for d in versions:
        d["rank"] = ranked.index(d["version"]) + 1 if d["version"] in ranked else None
        d["plotted"] = d["version"] in ranked[:top_n]
    compare = None
    if runs:  # oldest first, so a version keeps its colour as newer ones are added
        shown = {d["version"] + (" (invalid)" if runs[d["version"]][1] else ""): runs[d["version"]][0]
                 for d in reversed(versions) if d["plotted"]}
        names = compare_figures(shown, store)
        compare = {"top": top_n, "figures": {k: f"reports/{n}" for k, n in names.items()}}
        files |= {f"reports/{n}": store / n for n in names.values()}
    return {"versions": versions, "compare": compare,
            "perception": [{"version": d["version"], "title": d["title"], "steps": d["steps"], **d["perception"]}
                           for d in versions if d.get("perception")]}, files


def readme_table(tab: dict) -> str:
    """Markdown "Runs" table of the versions (newest first)."""
    head = ["| Version | Name | Date | Reward | Physics | Env steps | Status | Outcome |", "|---" * 8 + "|"]
    for v in tab["versions"]:
        phys = "; ".join(f"{k} {val.split(' (')[0]}" for k, val in v["defines"][1:4]) if v["defines"] else ""
        steps = f"{v['steps'] / 1e6:.1f} M" if v["steps"] else "n/a"
        head.append(f"| {v['version']} | {v['name']} | {v['date']} | {v.get('rewardShort', '')} | {phys} | {steps} "
                    f"| {v['status']} | {v['outcome']} |")
    return "\n".join(head)


def update_readme(tab: dict, readme: Path = REPO / "README.md") -> bool:
    """Replace the table between the README's runs markers; returns whether the file changed."""
    text = readme.read_text()
    if README_BEGIN not in text or README_END not in text:
        return False
    pre, rest = text.split(README_BEGIN, 1)
    new = f"{pre}{README_BEGIN}\n{readme_table(tab)}\n{README_END}{rest.split(README_END, 1)[1]}"
    if new != text:
        readme.write_text(new)
    return new != text


if __name__ == "__main__":
    tab, side = collect_versions()
    print(readme_table(tab))
    print(f"{len(side)} side files; best returns: {[(v['version'], v.get('bestReturn')) for v in tab['versions']]}")
