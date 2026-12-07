"""Search and memory trace of a find evaluation, for the "why did the memory not help" analysis of v19 (torch, run on
the server; the numpy analysis is `memory_use.py`).

`MemoryTrace` drives a shadow `SpatialMemory` (v19's grid, `configs/policy/memory.yaml`) with exactly the actor's
inputs - every observation it acted on and the matcher's confidence of it - for any find actor, so v15 (no memory)
gets the same coverage numbers as v19. `FailureRecorder` (`train/find_failures.py`) adds its per-episode fields
(`m_*`): the grids at the episode end (visited, contact, conf_max, rejected), which contact and conf_max cells were
painted while the actor's own lift state said "carrying", the new-cell bonus earned (per 5 s bin, when the cap was
reached), entries into cells where an object had been set down, leaving / returning to the best-confidence cell,
lifts at the best cell and the hand-to-target distance once per second (privileged, for the analysis only).

`memory_probe` plays mean-action episodes with the target on the table, optionally with v19's memory input ablated
(`ABLATIONS`); `weights` writes the first-layer column norms per input group of a checkpoint:

    python scripts/evaluate.py --run <run> --split train --memory-probe <dir> --ablate zero --find-episodes 8 ...
    python -m tacfind.diagnostics.memory_trace <run dir> <out.json>
"""

import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from tacfind.envs.spatial_memory import CHANNELS, SCALARS, SpatialMemory

REPO = Path(__file__).resolve().parents[2]
ABLATIONS = ("none", "zero", "reset", "time_left", "cells")  # what the actor reads instead of its memory block
BIN_S, DIST_S, STRONG = 5.0, 1.0, 0.5  # s per bonus bin; s between distance samples; a "strong" best cell's conf_max


class MemoryTrace:
    """Shadow grid memory and search counters of every world (module docstring). `before` once per step, before the
    actor's action is applied; `rows` when episodes end.

    Args:
        tr: the evaluation trainer.
    """

    def __init__(self, tr):
        env, dev = tr.env, tr.dev
        mcfg = tr.cfg.policy.get("memory") or OmegaConf.load(REPO / "configs" / "policy" / "memory.yaml").memory
        self.tr, self.env, self.mem, self.last = tr, env, SpatialMemory(env, mcfg), None
        self.dt, self.cap = env.cfg.timestep * env.cfg.substeps, float(mcfg.cell_cap)
        self.bin, self.every = round(BIN_S / self.dt), round(DIST_S / self.dt)
        n, g2, self.n_dist = env.n, mcfg.grid ** 2, round(env.cfg.timeout / DIST_S)
        z = lambda *s, dt=torch.float32: torch.zeros(n, *s, dtype=dt, device=dev)  # noqa: E731
        self.x = {"paint": z(g2, dt=torch.bool), "conf_carry": z(g2, dt=torch.bool), "paid_bins": z(4),
                  "t_cap": z() - 1, "rej_entries": z(), "best_left": z(), "best_back": z(), "lifts": z(),
                  "lifts_best": z(), "dist": z(self.n_dist) + float("nan")}
        self.steps, self.cell, self.best_prev = z(dt=torch.long), z(dt=torch.long) - 1, z(dt=torch.long) - 1
        self.away, self.was_here = z(dt=torch.bool), z(dt=torch.bool)  # left the strong best cell; in it last step

    def after(self, info: dict, done: torch.Tensor) -> None:
        """Keep the step's flags for the bonus and the lifts (read at the next `before`, as the trainer does)."""
        self.last = (info["f/hold_target"], done, info["f/lift_target"] | info["f/lift_distractor"])

    def before(self, obs: dict, conf: torch.Tensor) -> None:
        """Observation `obs` the actor acts on now and the confidence (N,) it reads."""
        mem, x, env = self.mem, self.x, self.env
        if self.last is not None:  # lifts of the step just taken, at the grid state the actor saw (as add_sums)
            best_conf, best = mem.best(slice(None))
            at_best = (mem.touch_ok & (mem.touch_idx == best[:, None])).any(1) & (best_conf > 0)
            x["lifts"] += self.last[2]
            x["lifts_best"] += self.last[2] & at_best
        contact = mem.contact.clone()
        mem.observe(obs)
        first = obs["first"]
        for k, v in x.items():  # a new episode starts from its defaults
            fresh = -1.0 if k == "t_cap" else float("nan") if k == "dist" else 0.0
            x[k] = torch.where(first.view(-1, *[1] * (v.dim() - 1)), torch.full_like(v, fresh), v)
        self.steps = torch.where(first, 0, self.steps + 1)
        self.away &= ~first
        x["paint"] |= mem.contact & ~contact & ~first[:, None] & mem.carried[:, None]
        if self.last is not None:
            pay = mem.bonus(self.last[0], self.last[1])
            x["paid_bins"].scatter_add_(1, (self.steps // self.bin).clamp(max=3)[:, None], pay[:, None])
            x["t_cap"] = torch.where((mem.paid >= self.cap - 1e-6) & (x["t_cap"] < 0) & (pay > 0),
                                     self.steps * self.dt, x["t_cap"])
        self._moves(first)
        conf_prev = mem.conf.clone()
        mem.feel(torch.arange(env.n, device=env.device), conf)
        x["conf_carry"] = torch.where(mem.conf > conf_prev, mem.carried[:, None], x["conf_carry"])

    def _moves(self, first: torch.Tensor) -> None:
        """Entries into set-down cells, leaving / returning to a strong best cell, hand-to-target distance."""
        mem, x, env = self.mem, self.x, self.env
        pads = env.sim.geom_xpos[:, env.tactile.pad_geom]  # (N, 5, 3)
        cell, ok = mem.cell_of(mem.hand)
        low = ok & (pads[..., 2].amin(1) < env.table_z + mem.cfg.visit_height)
        cell = torch.where(low, cell, -1)
        entered = low & (cell != self.cell) & ~first
        x["rej_entries"] += entered & mem.rejected.gather(1, cell.clamp(min=0)[:, None])[:, 0]
        self.cell = cell
        best_conf, best = mem.best(slice(None))
        strong, here = best_conf >= STRONG, ok & (mem.cell_of(mem.hand)[0] == best)
        self.away &= best == self.best_prev  # a new best cell starts a new count
        left = strong & ~here & ~self.away & (self.best_prev == best) & self.was_here & ~mem.carried
        x["best_left"] += left
        x["best_back"] += self.away & here & strong
        self.away = (self.away | left) & ~here
        self.was_here, self.best_prev = here & ~first, best
        rows = torch.arange(env.n, device=env.device)
        slot = env.target.clamp(min=0)
        tgt = env.sim.xpos[rows, env.obj_body[env.active[rows, slot]]][:, :2]  # privileged, analysis only
        d = torch.where(env.target_present, (mem.hand - tgt).norm(dim=-1), float("nan"))
        k = self.steps // self.every
        sample = (self.steps % self.every == 0) & (k < self.n_dist)
        x["dist"][rows[sample], k[sample]] = d[sample]

    def rows(self, d: torch.Tensor) -> dict[str, torch.Tensor]:
        """Per-episode fields (`m_*`) of the worlds `d` (N,) bool whose episodes end now."""
        mem = self.mem
        grids = {"m_visited": mem.visited, "m_contact": mem.contact, "m_conf": mem.conf.half(),
                 "m_rejected": mem.rejected, "m_paid": mem.paid}
        return {k: v[d].cpu() for k, v in grids.items()} | {f"m_{k}": v[d].cpu() for k, v in self.x.items()}


def ablate(tr, variant: str) -> None:
    """Replace the memory actor's input block by `variant` (`ABLATIONS`): zero = all zeros; reset = the block of the
    episode's first observation, frozen (empty grid, age 1, the start hand xy and time left); time_left = reset but
    the time left live; cells = reset but the hand xy and the time left live. The grid itself still runs."""
    if variant == "none":
        return
    mem, g2 = tr.memory, tr.memory.g ** 2
    assert mem is not None, "ablations need a memory actor"
    view, start = mem.view, torch.zeros(tr.env.n, 5 * g2 + len(SCALARS), device=tr.dev)
    live = {"time_left": [5 * g2 + 6], "cells": [5 * g2, 5 * g2 + 1, 5 * g2 + 6]}.get(variant, [])

    def patched(idx: torch.Tensor) -> torch.Tensor:
        v = view(idx)
        if variant == "zero":
            return torch.zeros_like(v)
        start[idx] = torch.where(tr.obs["first"][idx, None], v, start[idx])
        out = start[idx].clone()
        out[:, live] = v[:, live]
        return out

    mem.view = patched


def memory_probe(cfg, out: Path, split: str, episodes: int, variant: str, seed: int = 0) -> dict:
    """Mean-action episodes (target on the table) with the memory input `variant`; failure records with the trace in
    `out`/<variant>/failures_<split>.npz (present condition only). Returns the outcome counts."""
    from tacfind.train.find_eval import play
    from tacfind.train.find_failures import FailureRecorder, save_records
    from tacfind.viz.showcase import build
    tr = build(cfg, split, cfg.n_envs, {"env.objects.sets": None, "init_only": None, "heldout_probe.every": 0,
                                        "env.render.view_size": [320, 240]})
    ablate(tr, variant)
    names = {int(j): o.family for j, o in zip(tr.env.lib_ids, tr.env.split_objects)}
    rec = play(tr, False, False, episodes, seed, recorder=FailureRecorder)
    tr.close()
    return save_records({False: rec}, names, out / variant, split)


def weights(run: Path, out: Path) -> dict:
    """L2 norm of the first-layer weight columns of actor and critic per input group (o_t, z_touch, z_diff,
    confidence, and per memory channel / scalar when present): mean column norm and the group's Frobenius norm."""
    cfg = OmegaConf.load(run / "config.yaml")
    state = torch.load(run / "ckpt" / "last.pt", map_location="cpu", weights_only=False)["model"]
    dim, n_mem = cfg.dim, (len(CHANNELS) * cfg.policy.memory.grid ** 2 + len(SCALARS)) if "memory" in cfg.policy \
        else 0
    n_obs = state["policy.actor.0.weight"].shape[1] - 2 * dim - 1 - n_mem  # the actor has no privileged columns
    res = {net: _groups(state[f"policy.{net}.0.weight"].float(), n_obs, dim, n_mem, cfg) for net in ("actor", "critic")}
    out.write_text(json.dumps(res, indent=1))
    return res


def _groups(w: torch.Tensor, n_obs: int, dim: int, n_mem: int, cfg) -> dict:
    """Column-norm statistics of one first-layer weight (hidden, in) per input group. The critic's privileged columns
    come last and are left out."""
    g2 = cfg.policy.memory.grid ** 2 if n_mem else 0
    spans, at = {}, 0
    for k, width in {"o_t": n_obs, "z_touch": dim, "z_diff": dim, "confidence": 1}.items():
        spans[k], at = (at, at + width), at + width
    for c in CHANNELS if n_mem else ():
        spans[f"mem {c}"], at = (at, at + g2), at + g2
    for s in SCALARS if n_mem else ():
        spans[f"mem {s}"], at = (at, at + 1), at + 1
    col = w.norm(dim=0)
    return {k: {"cols": b - a, "mean_col": float(col[a:b].mean()), "max_col": float(col[a:b].max()),
                "frob": float(w[:, a:b].norm())} for k, (a, b) in spans.items()}


if __name__ == "__main__":
    print(json.dumps(weights(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
