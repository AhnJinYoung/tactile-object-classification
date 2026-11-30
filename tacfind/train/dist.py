"""Data-parallel training on several GPUs: one worker process per GPU, each with its own batched env and a replica of
the model; gradients are averaged over the workers at every minibatch step, so the replicas stay identical.

Launch (one experiment, one run directory): `python scripts/train.py ... gpus=[0,1,2,3]`. That first process is only
the launcher (`spawn`): it refuses to start if any requested GPU is in use, then starts one capped worker per GPU
(`tacfind.proc`: systemd scope or taskset fallback; CUDA_VISIBLE_DEVICES = that GPU, so each worker lives entirely on
it) with RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT set, waits for them, forwards Ctrl-C / SIGTERM to all, and
stops the others when one fails. Workers join the process group in `init` (NCCL on CUDA, gloo on the CPU). Rank 0
logs (metrics summed / averaged over the workers), renders videos from its own env and saves checkpoints.
"""

import os
import signal
import socket
import subprocess
import sys
import time

import torch
import torch.distributed as tdist

from tacfind.proc import capped_argv, capped_env, refused, set_slice_caps, systemd_ok


def rank_world() -> tuple[int, int]:
    """(rank, number of workers) of this process from the launcher's environment ((0, 1) when run alone)."""
    return int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))


def init(device: torch.device) -> tuple[int, int]:
    """Join the worker group (once) and return (rank, number of workers)."""
    rank, world = rank_world()
    if world > 1 and not tdist.is_initialized():
        cuda = device.type == "cuda"
        if cuda:  # the worker sees only its own GPU
            torch.cuda.set_device(device.index or 0)
        tdist.init_process_group("nccl" if cuda else "gloo",
                                 device_id=torch.device("cuda", device.index or 0) if cuda else None)
    return rank, world


def close() -> None:
    """Leave the worker group (no-op when alone)."""
    if tdist.is_initialized():
        tdist.destroy_process_group()


def broadcast_module(module: torch.nn.Module) -> None:
    """Copy rank 0's parameters and buffers to every worker (identical replicas at the start)."""
    for t in [*module.parameters(), *module.buffers()]:
        tdist.broadcast(t.data, 0)


def mean_grads(params: list[torch.Tensor], world: int) -> None:
    """Average the gradients of `params` over the workers in one flat all-reduce (a missing gradient counts as 0)."""
    grads = [p.grad if p.grad is not None else torch.zeros_like(p) for p in params]
    flat = torch.cat([g.flatten() for g in grads])
    tdist.all_reduce(flat)
    flat /= world
    for p, g in zip(params, flat.split([g.numel() for g in grads])):
        p.grad = g.view_as(p)


def reduce_dict(d: dict, world: int, mean: bool) -> dict:
    """Scalars (tensors or numbers) summed, or averaged, over the workers in one all-reduce."""
    if world == 1 or not d:
        return d
    names = list(d)
    nccl = tdist.get_backend() == "nccl"  # NCCL reduces only GPU tensors
    dev = torch.device("cuda") if nccl else torch.device("cpu")
    flat = torch.stack([torch.as_tensor(d[k], dtype=torch.float32, device=dev).reshape(()) for k in names])
    tdist.all_reduce(flat)
    return dict(zip(names, flat / world if mean else flat))


def all_sum(t: torch.Tensor, world: int) -> torch.Tensor:
    """Element-wise sum of a tensor over the workers (returned; the input is not changed)."""
    if world == 1:
        return t
    t = t.clone()
    tdist.all_reduce(t)
    return t


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def spawn(argv: list[str], gpus: list[int], caps, max_idle_mb: float = 500.0) -> int:
    """Run `python argv` as one worker per GPU in `gpus` (the launcher; see the module docstring).

    Args:
        argv: script and its arguments (the same command line for every worker). gpus: GPU indices.
        caps: `worker_caps` config (cpus, mem_gb per worker; total_cpus, total_mem_gb of all our jobs).
        max_idle_mb: a GPU with more memory in use, or any compute process, is refused.
    Returns:
        exit code: 0 when every worker finished cleanly.
    """
    bad = refused(gpus, max_idle_mb)
    for g, why in bad.items():
        print(f"refusing to start: GPU {g} is in use ({why})", flush=True)
    if bad:
        return 2
    if caps.cpus * len(gpus) > caps.total_cpus:
        print(f"refusing to start: {caps.cpus} cores x {len(gpus)} workers > total_cpus {caps.total_cpus}")
        return 2
    systemd = systemd_ok()
    if systemd and not set_slice_caps("tacfind", caps.total_cpus, caps.total_mem_gb):
        print("warning: could not set the slice caps (per-worker caps still apply)", flush=True)
    port, procs = free_port(), []
    for rank, g in enumerate(gpus):
        env = capped_env(caps.cpus) | {"RANK": str(rank), "WORLD_SIZE": str(len(gpus)), "MASTER_ADDR": "127.0.0.1",
                                       "MASTER_PORT": str(port), "CUDA_VISIBLE_DEVICES": str(g),
                                       "MUJOCO_EGL_DEVICE_ID": str(g)}
        cmd = capped_argv([sys.executable, *argv], caps.cpus, caps.mem_gb, "tacfind", f"worker{rank}", systemd)
        procs.append(subprocess.Popen(cmd, env=env, start_new_session=True))
        print(f"[launcher] worker {rank} on GPU {g}: pid {procs[-1].pid}", flush=True)

    stopping = []  # time of the first stop request

    def stop(*_) -> None:
        stopping.append(stopping[0] if stopping else time.time())
        for p in procs:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGINT)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while any(p.poll() is None for p in procs):
        if not stopping and any(p.poll() not in (None, 0) for p in procs):  # the others would wait for it forever
            print("[launcher] a worker failed: stopping the others", flush=True)
            stop()
        if stopping and time.time() - stopping[0] > 60:  # a worker stuck in a collective with a dead peer
            for p in procs:
                if p.poll() is None:
                    os.killpg(p.pid, signal.SIGKILL)
        time.sleep(1)
    codes = [p.wait() for p in procs]
    print(f"[launcher] workers exited with {codes}", flush=True)
    return max(abs(c) for c in codes)
