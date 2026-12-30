"""Run directory and logging: resolved config, git state, metrics.jsonl, summary.json, TensorBoard, optional W&B.

Every run writes only to its own `runs/<YYYYMMDD-HHMMSS>_<name>/`, so parallel runs never share a file; tables over
runs are built by scanning `runs/*/summary.json` (`scan_runs`).
"""

import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from tacfind.proc import run_label

REPO = Path(__file__).resolve().parents[2]


def make_run_dir(root: Path, name: str) -> Path:
    """Create `root/<timestamp>_<name>` atomically, adding a suffix when it exists (runs start concurrently)."""
    base = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
    root.mkdir(parents=True, exist_ok=True)
    for k in range(1000):
        path = root / (base if k == 0 else f"{base}_{k}")
        try:
            path.mkdir()
            return path
        except FileExistsError:
            continue
    raise RuntimeError(f"no free run directory for {base}")


def finite(v):
    """JSON-safe scalar: None / NaN / inf -> None."""
    return None if v is None or not math.isfinite(v := float(v)) else v


def git_state(run_dir: Path) -> None:
    """Write git.txt (commit, branch, dirty flag) and patch.diff when the work tree is dirty."""
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()
    try:
        status = git("status", "--porcelain")
        (run_dir / "git.txt").write_text(f"commit: {git('rev-parse', 'HEAD')}\n"
                                         f"branch: {git('rev-parse', '--abbrev-ref', 'HEAD')}\ndirty: {bool(status)}\n")
        if status:
            (run_dir / "patch.diff").write_text(git("diff", "HEAD") + "\n")
    except OSError:  # no git on this machine
        (run_dir / "git.txt").write_text("commit: unknown\n")


class RunLogger:
    """Writes one run directory.

    Args:
        cfg: resolved root config (keys name, description, runs_dir, wandb, resume).
        meta: extra summary fields (choices, overrides, kind, ...).
        resume_at: with `cfg.resume`: continue that run directory after global env step `resume_at` (rows logged
            after it are dropped, so the step axis stays continuous; the clock continues from the saved time).
        resume_time: elapsed run time at the resumed checkpoint, s (None: the last kept row's).
    """

    def __init__(self, cfg: DictConfig, meta: dict | None = None, resume_at: int | None = None,
                 resume_time: float | None = None):
        if cfg.get("resume"):
            from tacfind.train.checkpoint import run_dir
            self.dir = run_dir(cfg.resume)
            rows = [json.loads(line) for line in (self.dir / "metrics.jsonl").read_text().splitlines() if line]
            self.records = [r for r in rows if r["step"] <= resume_at]
            (self.dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in self.records))
            n = len(list(self.dir.glob("config_resume*.yaml")))
            OmegaConf.save(cfg, self.dir / f"config_resume{n + 1}.yaml", resolve=True)  # what changed on resume
            self.t0 = time.time() - (resume_time if resume_time is not None else
                                     (self.records[-1]["time"] if self.records else 0.0))
            old = json.loads((self.dir / "summary.json").read_text())
            self.summary = old | {"status": "running", "end_time": None, **(meta or {}),
                                  "resumes": old.get("resumes", 0) + 1}
        else:
            self.dir = make_run_dir(REPO / cfg.runs_dir, run_label(cfg))
            for sub in ("videos", "figures", "ckpt"):
                (self.dir / sub).mkdir()
            OmegaConf.save(cfg, self.dir / "config.yaml", resolve=True)
            self.t0, self.records = time.time(), []
            self.summary = {"status": "running", "name": cfg.name, "version": cfg.get("version"), "description": cfg.get("description", ""),
                            "start_time": datetime.now().isoformat(timespec="seconds"), "end_time": None,
                            "run_dir": self.dir.name, **(meta or {}), "stages": {}}
        git_state(self.dir)
        from torch.utils.tensorboard import SummaryWriter
        self.tb = SummaryWriter(str(self.dir / "tb"))
        self.wandb = None
        if cfg.wandb.enabled:
            import wandb  # optional dependency: pip install wandb
            self.wandb = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, name=self.dir.name,
                                    dir=str(self.dir), config=OmegaConf.to_container(cfg, resolve=True))
        self.write_summary()

    def elapsed(self) -> float:
        """Run time so far, s (continues across resumes)."""
        return time.time() - self.t0

    def write_summary(self, **fields) -> None:
        """Update and atomically rewrite summary.json."""
        self.summary |= fields
        tmp = self.dir / "summary.json.tmp"
        tmp.write_text(json.dumps(self.summary, indent=1))
        tmp.replace(self.dir / "summary.json")

    def log(self, step: int, it: int, stage: str, scalars: dict[str, float]) -> dict:
        """Append one record to metrics.jsonl, TensorBoard and W&B; update the summary. Returns the record."""
        rec = {"step": step, "iter": it, "stage": stage, "time": round(time.time() - self.t0, 2)}
        rec |= {k: finite(v) for k, v in sorted(scalars.items())}
        with open(self.dir / "metrics.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        self.records.append(rec)
        for k, v in rec.items():
            if "/" in k and v is not None:
                self.tb.add_scalar(k, v, step)
        if self.wandb:
            self.wandb.log({k: v for k, v in rec.items() if "/" in k} | {"iter": it}, step=step)
        self.summary["stages"][stage] = {k: v for k, v in rec.items() if k != "stage"}
        self.write_summary(env_steps=step, peak_gpu_mem_gb=gpu_mem_gb())
        return rec

    def video(self, path: Path, step: int) -> None:
        """Send a written video to W&B (TensorBoard holds only scalars)."""
        if self.wandb:
            import wandb
            self.wandb.log({"video": wandb.Video(str(path), format="mp4")}, step=step)

    def close(self, status: str) -> None:
        """Final summary (status "done" | "failed")."""
        self.write_summary(status=status, end_time=datetime.now().isoformat(timespec="seconds"),
                           peak_gpu_mem_gb=gpu_mem_gb())
        self.tb.close()
        if self.wandb:
            self.wandb.finish(exit_code=0 if status == "done" else 1)


def gpu_mem_gb() -> float | None:
    """Peak GPU memory allocated by this process, GB (None on the CPU)."""
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else None


def scan_runs(root: Path = REPO / "runs") -> list[dict]:
    """All run summaries under `root`, oldest first (the table of runs; there is no shared index file)."""
    return [json.loads(p.read_text()) for p in sorted(root.glob("*/summary.json"))]


def rates(s: dict) -> dict:
    """Rollout sums -> logged rates (NaN when no episode finished). In the collect task the success rate is the lift
    success rate (episodes that ended with an object lifted and held)."""
    n, steps = s["episodes"], s["steps"]
    out = {"rollout/return": s["ret"] / n, "rollout/success_rate": s["success"] / n,
           "rollout/return_std": (s["ret2"] / n - (s["ret"] / n) ** 2).clamp(min=0).sqrt() if "ret2" in s else n * 0,
           "rollout/wrong_pick_rate": s["wrong"] / n, "rollout/episode_len": s["len"] / n,
           "rollout/episodes": n, "rollout/contact_frac": s["contact"] / steps,
           "rollout/touch_target_frac": s["touch_target"] / steps}
    if "grab" in s:  # collect task: mean reward per step of each term, fraction of steps holding an object
        out |= {f"reward/{k[2:]}": v / steps for k, v in s.items() if k.startswith("r/")}
        out |= {f"rollout/{k[3:]}": v / n for k, v in s.items() if k.startswith("ep/")}  # per finished episode
        out |= {f"rollout/{k[2:]}": v / steps for k, v in s.items() if k.startswith("m/")}  # physical validity
        out["rollout/grab_frac"] = s["grab"] / steps
    if "c/first_touch" in s:  # event counts of the collect task (collect.py `_counts`)
        out |= {"rollout/time_to_first_touch": s["c/first_touch_s"] / s["c/first_touch"],
                "rollout/first_touch_within_5s": s["c/first_touch_5s"] / n,
                "rollout/clamp_frac": s["c/lift_clamped"] / s["c/lift_steps"],
                "rollout/hold_survived": s["c/hold_done"] / s["c/hold_start"],
                "rollout/drop_rate": s["c/hold_drop"] / s["c/hold_start"],  # the clamp rule broke, often for one step
                "rollout/object_lost_rate": s["c/hold_lost"] / s["c/hold_start"]}  # the object really left the hand
    if "m/grip_mean" in s:  # grab primitive: the held-tight share of lifted steps is the clamp share (level grab)
        out["rollout/grab_tight_frac"] = s["c/lift_clamped"] / s["c/lift_steps"]
    if "c/lift_clamped_strict" in s:  # the strict pad clamp's share of lifted steps, whatever level pays
        out["rollout/clamp_strict_frac"] = s["c/lift_clamped_strict"] / s["c/lift_steps"]
    for kind in ("pregrasp", "beside"):  # success by start kind (envs/pregrasp.py, envs/beside.py)
        if f"c/ep_{kind}" in s:
            out[f"rollout/success_{kind}"] = s[f"c/succ_{kind}"] / s[f"c/ep_{kind}"]
    if "c/ep_search" in s:  # the usual search starts, without the two above
        out["rollout/success_search"] = s["c/succ_search"] / s["c/ep_search"]
        if "c/first_touch_search" in s:  # normal-start (search) episodes only
            out |= {"rollout/time_to_first_touch_search": s["c/first_touch_s_search"] / s["c/first_touch_search"],
                    "rollout/first_touch_within_5s_search": s["c/first_touch_5s_search"] / s["c/ep_search"]}
        if "c/grab_attempt_search" in s:
            out["rollout/grab_attempts_search"] = s["c/grab_attempt_search"] / s["c/ep_search"]  # per episode
    for key in [k for k in s if k.startswith("c/ep_search_")]:  # search starts by table height (envs/table_height.py),
        part = key.removeprefix("c/ep_search_")  # delay and lean (envs/realism.py)
        out[f"rollout/success_search_{part}"] = s[f"c/succ_search_{part}"] / s[key]
    if "c/grip_quality" in s:  # firm grip (envs/grip.py): means over the carried steps
        out |= {"rollout/grip_quality": s["c/grip_quality"] / s["c/lift_steps"],
                "rollout/grip_firm_frac": s["c/grip_firm"] / s["c/lift_steps"],
                "rollout/grip_digits": s["c/grip_digits"] / s["c/lift_steps"],
                "rollout/grip_slip": s["c/grip_slip"] / s["c/lift_steps"]}
    if "c/lift_tight" in s:  # share of the carried steps that earn lift reward (`collect.grip.tight`)
        out["rollout/grip_tight_frac"] = s["c/lift_tight"] / s["c/lift_steps"]
    if "c/off_table" in s:  # steps in which an object left the table, per finished episode
        out["rollout/off_table_rate"] = s["c/off_table"] / n
    if "c/quick_grip" in s:  # share of episodes whose first grip came soon after the touch (envs/after_touch.py)
        out["rollout/quick_grips"] = s["c/quick_grip"] / n
    if "c/ep_loose" in s:  # episodes that began in a loose grasp (pregrasp.loose)
        out["rollout/success_loose"] = s["c/succ_loose"] / s["c/ep_loose"]
    if "c/wedge_end" in s:
        out["rollout/wedge_end_rate"] = s["c/wedge_end"] / n  # episodes ended by a carry without a clamp
    if "c/left_end" in s:
        out["rollout/left_end_rate"] = s["c/left_end"] / n  # ended: empty hand away from the search space
    if "c/timeout_end" in s:  # target gate (envs/target_gate.py): outcomes, picks, and the confidence the actor saw
        picks = s["success"] + s["wrong"]
        out |= {"rollout/timeout_rate": s["c/timeout_end"] / n, "rollout/pick_precision": s["success"] / picks,
                "rollout/lift_target_share": s["c/lift_start_target"] / s["c/lift_start"],
                "rollout/lifts_per_episode": s["c/lift_start"] / n,
                "rollout/time_to_success": s["c/success_s"] / s["success"]}
        if "c/target_dwell_n" in s:  # s of pad contact on the target before its first lift (episodes touching it)
            out["rollout/target_contact_before_lift_s"] = s["c/target_dwell_s"] / s["c/target_dwell_n"]
        out |= {f"conf/{k}": s[f"c/conf_{k}"] / s[f"c/n_{k}"] for k in CONF_EVENTS if f"c/n_{k}" in s}
    if "c/n_hold" in s:  # scene-set actor (find.add_rel_sums): its scene statistics while holding something
        out |= {f"rel/{v}_{k}": s[f"c/rel_{v}_{k}"] / s[f"c/n_{k}"] for k in HOLD_EVENTS
                for v in ("p_target", "margin")}
        out["rel/top1_hold"] = s["c/rel_top1_hold"] / s["c/n_hold"]
    if "c/mem_n" in s:  # memory actor (SpatialMemory.add_sums): its grid at the episode end, lifts at the best cell
        m = s["c/mem_n"]
        out |= {"mem/visited_frac": s["c/mem_visited"] / m, "mem/cells_contact": s["c/mem_contact"] / m,
                "mem/cells_rejected": s["c/mem_rejected"] / m, "mem/conf_max": s["c/mem_conf"] / m,
                "mem/lift_at_best": s["c/mem_lift_best"] / s["c/mem_lift"]}
    return out


CONF_EVENTS = ("touch_target", "touch_distractor", "lift_target", "lift_distractor")  # "f/<event>" flags
HOLD_EVENTS = ("hold_target", "hold_distractor")  # "f/<event>" flags: a step carrying the target / a distractor


def to_floats(scalars: dict, device) -> dict[str, float]:
    """Scalar tensors on the device -> floats with one host sync."""
    names = list(scalars)
    return dict(zip(names, torch.stack([torch.as_tensor(scalars[k], device=device).float() for k in names]).tolist()))
