"""Run one command with hard CPU and memory caps (shared servers): the standard wrapper for every job we start there.

    python scripts/capped.py --cpus 16 --mem-gb 64 -- python scripts/train.py +experiment=collector
    python scripts/capped.py --total-cpus 128 --total-mem-gb 512 --cpus 16 --mem-gb 64 -- <cmd ...>

With a systemd user manager the command runs in a transient scope (`CPUQuota`, `MemoryMax`, no swap) inside the
slice `--slice`, whose own caps bound all our jobs together. Without one (or if it refuses) it falls back to
`taskset` on `--cpus` cores + `nice -n 19`, and the memory cap is NOT enforced (a warning says so). Either way the
thread pools (OpenMP, MKL, OpenBLAS, torch) are capped at `--cpus`. `--cpus 0` runs the command unchanged.
`scripts/launch.py` wraps each child this way.
"""

import argparse
import os
import shutil
import subprocess
import sys
import time

THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def systemd_ok() -> bool:
    """True when `systemd-run --user --scope` works here (needs a running user manager)."""
    if not shutil.which("systemd-run"):
        return False
    probe = subprocess.run(["systemd-run", "--user", "--scope", "--quiet", "true"], capture_output=True)
    return probe.returncode == 0


def set_slice_caps(name: str, cpus: int, mem_gb: float) -> bool:
    """Runtime caps (cleared on reboot) of the user slice that holds all our scopes; True on success."""
    cmd = ["systemctl", "--user", "set-property", "--runtime", f"{name}.slice", f"CPUQuota={100 * cpus}%",
           f"MemoryMax={int(mem_gb)}G", "MemorySwapMax=0"]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def capped_argv(argv: list[str], cpus: int, mem_gb: float, slice_name: str = "tacfind",
                unit: str | None = None, systemd: bool | None = None) -> list[str]:
    """The command line that runs `argv` under the caps (see the module docstring).

    Args:
        argv: command. cpus: cores (0: no caps). mem_gb: memory cap, GB. slice_name: user slice of all our jobs.
        unit: scope unit name prefix (shown by `systemctl --user list-units`). systemd: force the mechanism (None:
            probe).
    Returns:
        argv to run (thread caps go into the environment: see `capped_env`).
    """
    if cpus <= 0:
        return list(argv)
    if systemd_ok() if systemd is None else systemd:
        scope = ["systemd-run", "--user", "--scope", "--quiet", f"--slice={slice_name}.slice",
                 "-p", f"CPUQuota={100 * cpus}%", "-p", f"MemoryMax={int(mem_gb)}G", "-p", "MemorySwapMax=0"]
        return scope + ([f"--unit={unit}-{time.time_ns()}"] if unit else []) + list(argv)
    print(f"capped: no systemd user scope here: taskset {cpus} cores + nice 19, memory cap {mem_gb} GB NOT enforced",
          file=sys.stderr, flush=True)
    cores = sorted(os.sched_getaffinity(0))[:cpus]
    return ["nice", "-n", "19", "taskset", "-c", ",".join(map(str, cores)), *argv]


def capped_env(cpus: int, env: dict | None = None) -> dict:
    """`env` (default: this process's) with the thread-pool variables set to `cpus` (unchanged when cpus <= 0)."""
    env = dict(os.environ if env is None else env)
    return env | ({k: str(cpus) for k in THREAD_VARS} if cpus > 0 else {})


def add_cap_args(ap: argparse.ArgumentParser) -> None:
    """The cap options shared by this script and `launch.py`."""
    ap.add_argument("--cpus", type=int, default=16, help="cores per job (0: no caps)")
    ap.add_argument("--mem-gb", type=float, default=64, help="memory cap per job, GB")
    ap.add_argument("--total-cpus", type=int, default=128, help="cores of all our jobs together (slice cap)")
    ap.add_argument("--total-mem-gb", type=float, default=512, help="memory of all our jobs together, GB")
    ap.add_argument("--slice", default="tacfind", help="systemd user slice of all our jobs")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_cap_args(ap)
    ap.add_argument("--unit", default=None, help="scope unit name prefix")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- command ...")
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    if not cmd:
        ap.error("no command")
    use = args.cpus > 0 and systemd_ok()
    if use and not set_slice_caps(args.slice, args.total_cpus, args.total_mem_gb):
        print(f"capped: could not set the {args.slice}.slice caps", file=sys.stderr, flush=True)
    argv = capped_argv(cmd, args.cpus, args.mem_gb, args.slice, args.unit, use)
    os.execvpe(argv[0], argv, capped_env(args.cpus))
