"""Process concerns on shared servers: titles, hard CPU / memory caps, and which GPUs are idle.

Titles: every job of ours shows in ps / top / nvidia-smi as `<name><suffix>`; the suffix (e.g. the user's tag,
`_ahn`) comes from the environment variable `TACFIND_PROC_SUFFIX`, set in the shell or the git-ignored `.env`, so
nothing personal lives in this public repository. Entry points call `set_title` first.

Caps: with a systemd user manager a command runs in a transient scope (`CPUQuota`, `MemoryMax`, no swap) inside one
slice whose own caps bound all our jobs together; without one it falls back to `taskset` + `nice -n 19` and the
memory cap is NOT enforced (a warning says so). Thread pools are capped either way. CLI: `scripts/capped.py`.
"""

import math
import os
import shutil
import subprocess
import sys
import time

from setproctitle import setproctitle


def set_title(name: str) -> str:
    """Set this process's title to `name` + $TACFIND_PROC_SUFFIX (spaces become underscores); returns the title."""
    title = f"{name}{os.environ.get('TACFIND_PROC_SUFFIX', '')}".replace(" ", "_")
    setproctitle(title)
    return title


def run_label(cfg) -> str:
    """`<version>_<name>` of a run config (just `<name>` without a version): run directory suffix and title."""
    version, name = cfg.get("version"), cfg["name"]  # a DictConfig or a plain dict (a loaded config.yaml)
    return f"{version}_{name}" if version else str(name)


def proc_title(cfg) -> str:
    """Process title of a run config: `proc_name`, else its `run_label`."""
    return cfg.get("proc_name") or run_label(cfg)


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


def smi(query: str, what: str = "gpu") -> list[list[str]]:
    """Rows of an nvidia-smi query (`what`: gpu | compute-apps)."""
    out = subprocess.run(["nvidia-smi", f"--query-{what}={query}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line.strip()]


def refused(gpus: list[int], max_mb: float) -> dict[int, str]:
    """GPU index -> why it is not idle (another compute process, or memory in use)."""
    gpu = {int(i): (bus, float(mem)) for i, bus, mem in smi("index,pci.bus_id,memory.used")}
    apps = smi("gpu_bus_id,pid,process_name,used_memory", "compute-apps")
    out = {}
    for g in gpus:
        bus, mem = gpu.get(g, ("", math.inf))
        procs = [f"pid {p} {name} {m} MiB" for b, p, name, m in apps if b == bus]
        if g not in gpu or procs or mem > max_mb:
            out[g] = "not found" if g not in gpu else "; ".join(procs) or f"{mem:.0f} MiB in use"
    return out
