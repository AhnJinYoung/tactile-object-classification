"""Milestone of a live run, run on the laptop: fetch the small files, build the progress report and back up the
newest checkpoint to a public Hugging Face model repo.

    python scripts/milestone.py --host <ssh alias> --runs '<remote runs dir>/*_v3_sparse_grablift' --version v3
        --name sparse_grablift [--repo tactile-sparse-grablift] [--no-upload] [--ssh ssh] [--scp scp]

`--version` labels the report, the local folder and the upload; it is needed only for runs that started before the
`version` config existed (a newer run's own version wins). The local folder is runs/dev/<version>_<name>.
1. `scripts/fetch_live.sh` (metrics, summary, config, curves, newest three-view video) into runs/dev/<label>/live.
2. `tacfind.report.progress` -> runs/dev/<label>/report/index.html, titled "<version> <name>".
3. Unless --no-upload: copy the newest checkpoint (ckpt/latest.pt, else ckpt/last.pt) into a temporary folder, read
   its step, and upload to <hf user>/<repo>: latest.pt (overwritten), checkpoints/step_<N>M.pt (every milestone; the
   files are small), config.yaml, metrics.jsonl, curves.png and a README model card; commit message
   "<version> step <N>M".
   The temporary copy is deleted afterwards. The token is read from HF_TOKEN in the git-ignored .env and only sent to
   huggingface.co; it is never printed.
ssh / scp calls are retried (the link drops connections now and then).
"""

import argparse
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
from tacfind.proc import run_label  # noqa: E402
from tacfind.report.progress import build  # noqa: E402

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


def token() -> str:
    """HF_TOKEN from the environment or the git-ignored .env (never printed)."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    for line in (REPO / ".env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip().removeprefix("export ").strip() == "HF_TOKEN":
            return value.strip().strip("'\"")
    raise SystemExit("HF_TOKEN not found in the environment or .env")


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

    api = HfApi(token=token())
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="ssh alias of the training machine")
    ap.add_argument("--runs", required=True, help="remote glob of the run directory (newest match is used)")
    ap.add_argument("--name", default="blind_collector", help="run name")
    ap.add_argument("--version", help="run version label, e.g. v3 (the run's own version wins)")
    ap.add_argument("--repo", help="Hugging Face model repo name (default: tactile-<name>)")
    ap.add_argument("--ssh", default="ssh")
    ap.add_argument("--scp", default="scp")
    ap.add_argument("--no-upload", action="store_true")
    args = ap.parse_args()
    base = REPO / "runs" / "dev" / run_label({"version": args.version, "name": args.name})
    env = os.environ | {"SSH": args.ssh, "SCP": args.scp}
    print(retry(["bash", str(REPO / "scripts" / "fetch_live.sh"), args.host, args.runs, str(base / "live")],
                env=env).stdout.strip(), flush=True)
    own = json.loads((base / "live" / "summary.json").read_text()).get("version")
    version = own or args.version
    print(f"report: {build(base / 'live', base / 'report', version)}", flush=True)
    if args.no_upload:
        return
    run = retry([args.ssh, args.host, f"ls -td {args.runs} | head -1"]).stdout.strip()
    remote = retry([args.ssh, args.host, f"ls -t {run}/ckpt/latest.pt {run}/ckpt/last.pt 2>/dev/null | head -1; "
                    "true"]).stdout.strip()
    if not remote:
        print("no checkpoint yet: nothing uploaded", flush=True)
        return
    tmp = Path(tempfile.mkdtemp(dir=base))  # only the newest copy, deleted below
    try:
        retry([args.scp, "-q", f"{args.host}:{remote}", str(tmp / "ckpt.pt")])
        step = int(torch.load(tmp / "ckpt.pt", map_location="cpu", weights_only=False)["env_steps"])
        size = (tmp / "ckpt.pt").stat().st_size / 1e6
        print(f"checkpoint {Path(remote).name}: step {step / 1e6:.1f} M, {size:.1f} MB", flush=True)
        repo = upload(base / "live", tmp / "ckpt.pt", step, args.repo or f"tactile-{args.name.replace('_', '-')}",
                      version)
        print(f"uploaded to https://huggingface.co/{repo}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
