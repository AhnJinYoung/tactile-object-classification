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
import sys

from tacfind.proc import capped_argv, capped_env, set_slice_caps, systemd_ok  # noqa: F401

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
