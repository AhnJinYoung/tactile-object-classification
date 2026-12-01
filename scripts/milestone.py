"""Milestone of a run version, run on the laptop: fetch its small files, rebuild the project report page and back up
the newest checkpoint to a public Hugging Face model repo.

    python scripts/milestone.py <version> [--host <ssh alias>] [--runs-root <remote runs dir>] [--no-upload]
        [--ssh ssh] [--scp scp] [--repo <hf repo name>] [--showcase <local showcase dir>]

The version must have an entry in docs/report/runs.yaml (its `run` is the run directory or a glob under the remote
runs dir; `hf` names the model repo). Host and remote runs dir default to TACFIND_HOST / TACFIND_RUNS_ROOT from the
environment or the git-ignored .env (the server address never enters the repository).
1. `scripts/fetch_live.sh` (metrics, summary, config, git.txt, curves, newest three-view video) into
   runs/reports/<version>/ (git-ignored; also the local backup of the run's small files).
   With --showcase <dir>, the showcase material (`scripts/evaluate.py --showcase`) is copied there too.
2. Rebuild docs/report/build/ (`tacfind.report.page.build`, the Reports tab included) and the README "Runs" table;
   print the build files that are new, changed or removed (pass them to the publish call).
3. Unless --no-upload: copy the newest checkpoint (ckpt/latest.pt, else ckpt/last.pt) into a temporary folder, read
   its step, and upload to <hf user>/<repo>: latest.pt (overwritten), checkpoints/step_<N>M.pt (every milestone; the
   files are small), config.yaml, metrics.jsonl, curves.png and a README model card; commit message
   "<version> step <N>M".
   The temporary copy is deleted afterwards. The token is read from HF_TOKEN in the git-ignored .env and only sent to
   huggingface.co; it is never printed.
ssh / scp calls are retried (the link drops connections now and then).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tacfind.report.page import build  # noqa: E402
from tacfind.report.showcase import import_showcase  # noqa: E402
from tacfind.report.versions import load_versions, update_readme  # noqa: E402

GITHUB = "https://github.com/AhnJinYoung/tactile-object-classification"
FAULT_NOTE = ("- Note: checkpoints up to step 103 M came from a run with faulty object contacts (32 of the 40 objects "
              "collided\n  with single-point contacts; fixed on 2026-11-30); do not draw conclusions from them.\n")


def retry(cmd: list[str], tries: int = 5, **kw) -> subprocess.CompletedProcess:
    """Run `cmd`, retrying on failure (dropped ssh connections)."""
    for k in range(tries):
        out = subprocess.run(cmd, capture_output=True, text=True, **kw)
        if out.returncode == 0:
            return out
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{cmd[0]} failed {tries} times: {out.stderr.strip()[-300:]}")


def env_value(key: str, required: bool = True) -> str | None:
    """`key` from the environment or the git-ignored .env (never printed)."""
    if os.environ.get(key):
        return os.environ[key]
    env = REPO / ".env"
    for line in env.read_text().splitlines() if env.is_file() else []:
        name, _, value = line.partition("=")
        if name.strip().removeprefix("export ").strip() == key:
            return value.strip().strip("'\"")
    if required:
        raise SystemExit(f"{key} not found in the environment or .env")
    return None


def model_card(cfg: dict, step: int, summary: dict, version: str | None) -> str:
    """README.md of the model repo, generated from the run config."""
    stage = next(iter(cfg["train"]["stages"].values()))
    c = cfg["env"]["collect"]
    return f"""---
tags: [reinforcement-learning, robotics, tactile, mujoco, ppo]
---
# Blind tactile data-collection policy {version or ""} (research checkpoint)

A PPO policy for a simulated UR10e arm with a Sharpa Wave hand that touches, grabs and lifts objects on a table
**without vision**, using only proprioception and five fingertip tactile pads. It is trained only to collect touch
data for later perception training; it is not a finished manipulation policy. Code: {GITHUB}
(branch `exp/blind-collector`). Run version **{version or "unversioned"}** (`{summary.get("run_dir", "")}`); the
README's "Runs" table says what each version changed.

- Checkpoint step: **{step / 1e6:.1f} M** global env steps of {stage['iters'] * cfg['n_envs'] * cfg['rollout_steps'] *
  summary.get('workers', 1) / 1e6:.0f} M planned ({summary.get('workers', 1)} GPUs x {cfg['n_envs']} worlds).
- Observation: {summary.get('obs_dim', 'see config')} values (joint angles / velocities / targets, tcp pose, flange
  wrench, per-pad tactile wrench, contact flag, point, normal, previous action) plus a 1-D CNN touch encoding of the
  last {cfg['history']} steps. Action: 28 joint-target increments (6 arm, 22 hand) at 20 Hz.
- Reward per step: sense {c['w_sense']}, grab {c['w_grab']} (thumb + another pad on one object for {c['grab_time']} s,
  off the table), lift {c['w_lift']} x min(height / {c['lift_height']} m, 1). Simulation: MuJoCo Warp, 40 YCB objects,
  {cfg['env'].get('contact', 'soft')} contacts.
{FAULT_NOTE if version in (None, "v1") else ""}\
- Files: `latest.pt` (newest; with `optim` when saved by a resumable run), `checkpoints/step_<N>M.pt`, `config.yaml`,
  `metrics.jsonl`, `curves.png`. Load with `torch.load(path)["model"]` into `tacfind.networks.model.TacFind`.
"""


def upload(live: Path, ckpt: Path, step: int, repo_name: str, version: str | None) -> str:
    """Upload the checkpoint and the run's small files; returns the repo id."""
    import yaml
    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi(token=env_value("HF_TOKEN"))
    repo = f"{api.whoami()['name']}/{repo_name}"
    api.create_repo(repo, repo_type="model", private=False, exist_ok=True)
    cfg = yaml.safe_load((live / "config.yaml").read_text())
    summary = json.loads((live / "summary.json").read_text())
    tag = f"{step / 1e6:.1f}M"
    ops = [CommitOperationAdd("latest.pt", str(ckpt)), CommitOperationAdd(f"checkpoints/step_{tag}.pt", str(ckpt)),
           CommitOperationAdd("README.md", model_card(cfg, step, summary, version).encode())]
    ops += [CommitOperationAdd(f.name, str(f)) for f in (live / "config.yaml", live / "metrics.jsonl",
                                                          live / "curves.png") if f.is_file()]
    api.create_commit(repo, ops, commit_message=" ".join(filter(None, (version, f"step {tag}"))), repo_type="model")
    return repo


def digests(folder: Path) -> dict[str, str]:
    """{relative path: sha256} of every file under `folder`."""
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()} if folder.is_dir() else {}


def rebuild() -> None:
    """Rebuild the report page and the README runs table; print the build files that changed."""
    out = REPO / "docs" / "report" / "build"
    before = digests(out)
    page, data, _ = build(REPO / "runs", out, REPO / "docs" / "report" / "notes.yaml")
    readme = "updated" if update_readme(data["reports"]) else "unchanged"
    print(f"page: {page.relative_to(REPO)}; README runs table {readme}")
    after = digests(out)
    for label, names in (("new", after.keys() - before.keys()), ("changed", {k for k in after.keys() & before.keys()
                                                                            if after[k] != before[k]}),
                         ("removed", before.keys() - after.keys())):
        print(f"{label} ({len(names)}):" + "".join(f"\n  {n}" for n in sorted(names)))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"build total: {size / 1e6:.1f} MB in {len(after)} files", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("version", help="run version with an entry in docs/report/runs.yaml, e.g. v5")
    ap.add_argument("--host", help="ssh alias of the training machine (default: TACFIND_HOST)")
    ap.add_argument("--runs-root", help="remote runs directory (default: TACFIND_RUNS_ROOT)")
    ap.add_argument("--repo", help="Hugging Face model repo name (default: the entry's `hf`, else tactile-<version>)")
    ap.add_argument("--ssh", default="ssh")
    ap.add_argument("--scp", default="scp")
    ap.add_argument("--no-upload", action="store_true")
    ap.add_argument("--showcase", type=Path, help="local output of scripts/evaluate.py --showcase to add to the report")
    args = ap.parse_args()
    entry = next((e for e in load_versions() if str(e["version"]) == args.version), None)
    if entry is None:
        raise SystemExit(f"{args.version}: add an entry to docs/report/runs.yaml first")
    host = args.host or env_value("TACFIND_HOST")
    pattern = f"{args.runs_root or env_value('TACFIND_RUNS_ROOT')}/{entry['run']}"
    store = REPO / "runs" / "reports" / args.version
    env = os.environ | {"SSH": args.ssh, "SCP": args.scp}
    print(retry(["bash", str(REPO / "scripts" / "fetch_live.sh"), host, pattern, str(store)], env=env).stdout.strip(),
          flush=True)
    if args.showcase:
        print(f"showcase copied into {import_showcase(args.showcase, args.version)}", flush=True)
    rebuild()
    if args.no_upload:
        return
    run = retry([args.ssh, host, f"ls -td {pattern} | head -1"]).stdout.strip()
    remote = retry([args.ssh, host, f"ls -t {run}/ckpt/latest.pt {run}/ckpt/last.pt 2>/dev/null | head -1; "
                    "true"]).stdout.strip()
    if not remote:
        print("no checkpoint yet: nothing uploaded", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(dir=store))  # only the newest copy, deleted below
    try:
        retry([args.scp, "-q", f"{host}:{remote}", str(tmp / "ckpt.pt")])
        step = int(torch.load(tmp / "ckpt.pt", map_location="cpu", weights_only=False)["env_steps"])
        size = (tmp / "ckpt.pt").stat().st_size / 1e6
        print(f"checkpoint {Path(remote).name}: step {step / 1e6:.1f} M, {size:.1f} MB", flush=True)
        name = args.repo or (entry["hf"].split("/")[-1] if entry.get("hf") else f"tactile-{args.version}")
        repo = upload(store, tmp / "ckpt.pt", step, name, args.version)
        print(f"uploaded to https://huggingface.co/{repo}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
