"""Which grip features predict losing a carried object? Rolls out a trained collector on the CPU, records the grip
features (`envs/grip.py`) of every object at every control step, and scores them against what happens in the next 1 s.

Not part of the training pipeline; the measurements behind the grip quality. Several independent workers (one process,
one seed each) run the policy with sampled actions on the training objects, search starts only (no pregrasp bank).
Labels of a step with an object carried in the configured clamp (steps whose next 1 s is cut off are left out):
    lost     the clamp or the carry breaks within 1 s, before the success
    dropped  the carry itself breaks within 1 s
    moved    the object turns more than 15 deg or shifts more than 2 cm in the hand within 1 s (carried throughout)
    python -m tacfind.diagnostics.grip_check --run runs/<run> [--workers 14 --worlds 8 --iters 30] [overrides ...]
    python -m tacfind.diagnostics.grip_check --tag <tag>        # table of the saved steps only
The table also compares the clamp rules `relaxed` and `stable` (envs/palmar.py) on the same steps, for a grid of the stable
rule's thresholds: share of the carried steps accepted, and how often a hold at lift height breaks.
Overrides are config keys on top of the run's own config, e.g. env.collect.grip.enabled=true to log its reward terms.
Writes runs/dev/grip_check/<tag>/steps_<seed>.npz and table.txt.
"""

import argparse
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.clamp import relaxed_clamp, tip_contacts
from tacfind.envs.grip import Grip
from tacfind.envs.palmar import Palmar, Stable
from tacfind.control.latent_hand import use_run_code
from tacfind.proc import set_title

HORIZON = 20  # control steps = 1 s
LIFT_H = 0.1  # m: height of a hold
CLASSES = ((0, 99), (0, 1), (1, 3), (3, 99))  # object weight, N


class Recorder:
    """Stands in for `env.task`: runs it, then stores the features of the step just taken (before the auto-reset)."""

    def __init__(self, env, cfg):
        self.env, self.task, self.grip, self.rows = env, env.task, Grip(env, cfg.grip), []
        self.palmar, self.stable = Palmar(env), Stable(env, cfg.clamp)

    def __getattr__(self, name):
        return getattr(self.__dict__["task"], name)

    def reset(self, mask):
        self.task.reset(mask)
        self.grip.reset(mask)
        self.stable.reset(mask)

    def __call__(self, r, info, action, prev_action):
        env, sim, pads = self.env, self.env.sim, r["slot_force"]
        out = self.task(r, info, action, prev_action)
        x, c = self.grip.update(pads), env.cfg.collect
        self.stable.update(self.palmar())
        up = (self.task.grab.count["carried"] >= c.carried_steps) & env.slot_valid & (
            info["height"] > c.carried_clearance)
        rows, body = torch.arange(env.n)[:, None], env.obj_body[env.active]
        palm, palm_mat = sim.xpos[:, env.hand_root], sim.xmat[:, env.hand_root]
        lead = (env.q_target - sim.qpos[:, env.qadr])[:, 6:].abs().mean(1, keepdim=True).expand(env.n, env.k)
        t = env.tactile
        relaxed = relaxed_clamp(*tip_contacts(sim.contacts(), t.tip_of_geom, t.pad_geom, t.obj_of_geom, env.obj_slot,
                                              env.k), 100.0) & env.slot_valid
        self.rows.append({k: v.cpu().numpy() for k, v in {
            **x, "up": up, "clamp": self.task._clamps(r, pads > 0, up)[1], "g": self.grip.g,
            "relaxed": relaxed, "share": self.stable.share(), "slip_mean": self.stable.slip,
            "pads": (pads > 0).sum(1), "pad_max": pads.amax(1), "palm": x["force"][..., 5] > 0, "lead": lead,
            "angle": self._angle(), "h": info["height"], "lib": env.lib_of(env.active),
            "pos": torch.einsum("nji,nkj->nki", palm_mat, sim.xpos[rows, body] - palm[:, None]),
            "rot": torch.einsum("nji,nkjl->nkil", palm_mat, sim.xmat[rows, body]), "done": out[1],
            **{k: v for k, v in out[2].items() if k.startswith("r/") or k in (
                "success", "m/pose_odd_frac", "m/nonpalmar_frac")}}.items()})
        return out

    def _angle(self) -> torch.Tensor:
        """(N, K) largest angle between the thumb's and another fingertip's object normals (the clamp's angle), deg;
        0 when no such pair touches the object with one of the two on its pad."""
        env, t = self.env, self.env.tactile
        touch, on_pad, normal = tip_contacts(env.sim.contacts(), t.tip_of_geom, t.pad_geom, t.obj_of_geom,
                                             env.obj_slot, env.k)
        u = torch.nn.functional.normalize(normal, dim=-1)
        ang = torch.rad2deg(torch.acos(torch.einsum("nki,nfki->nfk", u[:, 0], u[:, 1:]).clamp(-1, 1)))
        return (ang * (touch[:, :1] & touch[:, 1:] & (on_pad[:, :1] | on_pad[:, 1:]))).amax(1)


def rollout(job: tuple) -> None:
    """One worker: the run's policy on `worlds` CPU worlds for `iters` rollouts; saves its steps (T, N, K)."""
    run, seed, worlds, iters, out, overrides = job
    from tacfind.train.stages import Stage
    from tacfind.train.trainer import Trainer
    torch.set_num_threads(2)
    cfg = OmegaConf.load(Path(run) / "config.yaml")
    cfg.env = OmegaConf.merge(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml"), cfg.env)  # keys newer than the run
    use_run_code(cfg, Path(run))
    cfg.merge_with(OmegaConf.from_dotlist([
        "env.sim=cpu", "device=cpu", "gpus=null", "env.bank_size=32", f"n_envs={worlds}", f"seed={seed}",
        "env.n_threads=2", f"env.objects.n_sets={min(worlds, 5)}", "env.start.pregrasp.enabled=false",
        f"init_from={Path(run) / 'ckpt' / 'last.pt'}", "heldout_probe.every=0", *overrides]))
    tr = Trainer(cfg, None)
    tr.model.set_trainable([])
    tr.env.task = rec = Recorder(tr.env, plain(cfg.env.collect))
    stage = Stage("grip", "policy", 0, [], {}, 0.0, 1, cfg.perceive_chunk)
    for it in range(iters):
        tr.collect(stage, it)
    names = [""] * len(tr.env.clouds)
    for j, i in enumerate(tr.env.lib_ids.tolist()):
        names[i] = tr.env.split_objects[j].family
    np.savez_compressed(out / f"steps_{seed}.npz", names=names,
                        **{k.replace("/", "."): np.stack([r[k] for r in rec.rows]) for k in rec.rows[0]})
    tr.close()


def auroc(x: np.ndarray, y: np.ndarray) -> float:
    """Area under the ROC curve of score x (M,) for label y (M,) bool, ties averaged (NaN with one class only)."""
    pos, neg = int(y.sum()), int((~y).sum())
    if not pos or not neg:
        return float("nan")
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    rank = (cnt.cumsum() - (cnt - 1) / 2)[inv]
    return float((rank[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def ends_within(ok: np.ndarray, done: np.ndarray, success: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Does the condition `ok` (T, N, K) break within HORIZON steps, before the episode's success? Returns (T, N, K)
    bool: broken, and known (it broke, the success came first, or it held to the horizon; not a cut-off episode)."""
    T = len(ok)
    lost, known, live = np.zeros_like(ok), np.zeros_like(ok), np.ones_like(ok)
    for j in range(1, min(HORIZON, T - 1) + 1):
        now = slice(0, T - j)
        end = live[now] & done[j - 1:T - 1, :, None]
        known[now] |= end & success[j - 1:T - 1, :, None]
        live[now] &= ~end
        gone = live[now] & ~ok[j:]
        lost[now] |= gone
        known[now] |= gone
        live[now] &= ok[j:]
        live[T - j:] = False
    return lost, known | live


def moved(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """(T, N, K) bool: the object moved in the hand within HORIZON steps (module docstring); known: carried so long."""
    out, known = np.zeros_like(d["up"]), np.zeros_like(d["up"])
    broken, sure = ends_within(d["up"], d["done"], np.zeros_like(d["success"]))
    a, b = slice(0, -HORIZON), slice(HORIZON, None)
    known[a] = (sure & ~broken)[a]
    shift = np.linalg.norm(d["pos"][b] - d["pos"][a], axis=-1)
    trace = np.einsum("tnkij,tnkij->tnk", d["rot"][a], d["rot"][b])
    turn = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
    out[a] = (turn > 15) | (shift > 0.02)
    return out, known


def rule_line(name: str, rule: np.ndarray, d: dict) -> str:
    """One clamp rule (T, N, K) bool on the saved steps: share of carried steps it accepts, and the holds at LIFT_H."""
    up, done = d["up"], d["done"]
    ok = up & rule
    hold = ok & (d["h"] >= LIFT_H)
    broke = hold[:-1] & ~hold[1:] & ~done[:-1, :, None]
    flicker = broke[:-1] & up[1:-1] & ok[2:]
    return (f"{name:22s} accepts {ok.sum() / max(up.sum(), 1):.3f} of the carried steps, holds "
            f"{int((hold[1:] & ~hold[:-1]).sum())}, broken {int(broke.sum())}: carry lost {int((broke & ~up[1:]).sum())}, "
            f"rule lost while carried {int((broke & up[1:]).sum())} (back one step later {int(flicker.sum())})")


def table(out: Path) -> str:
    """The report of the saved steps: feature table, distributions, hold breaks, quality per object, reward terms."""
    files = [np.load(f) for f in sorted(out.glob("steps_*.npz"))]
    d = {k: np.concatenate([f[k] for f in files], 1) for k in files[0].files if k != "names"}
    names, up, done, w = files[0]["names"], d["up"], d["done"], d["weight"]
    ok, n_ep, lines = up & d["clamp"], int(done.sum()), []
    labels = {"lost": ends_within(ok, done, d["success"]), "dropped": ends_within(up, done, d["success"]),
              "moved": moved(d)}
    lines.append(f"{n_ep} episodes, success {d['success'].sum() / n_ep:.3f}, {int((up[1:] & ~up[:-1]).sum())} carries, "
                 f"{int(ok.sum())} clamped carried steps; label shares " + ", ".join(
                     f"{k} {y[ok & s].mean():.3f}" for k, (y, s) in labels.items()))
    feats = {k: d[k].astype(float) for k in ("squeeze", "digits", "pads", "palm", "width", "pad_max", "lead", "angle",
                                             "margin", "contact", "steady", "raw", "g")}
    feats |= {"pull/weight": 1.6 * d["squeeze"] / w} | {f"-{k}": -d[k] for k in ("lever", "slip")}
    lines.append(f"{'feature':12s}  median: kept  lost | AUROC lost: all  <1 N  1-3 N  >3 N | dropped  moved | "
                 "percentiles 5 25 50 75 95")
    for k, v in feats.items() if ok.any() else ():  # e.g. v6: nothing is ever clamped
        (y, s), row = labels["lost"], []
        for lo, hi in CLASSES:
            m = ok & s & (w >= lo) & (w < hi)
            row.append(auroc(-v[m], y[m]))
        other = [auroc(-v[ok & s], y[ok & s]) for y, s in (labels["dropped"], labels["moved"])]
        med = [np.median(v[ok & s & ~y]), np.median(v[ok & s & y])]
        lines.append(f"{k:12s} {med[0]:8.3f} {med[1]:8.3f} | " + " ".join(f"{a:.3f}" for a in row) + " | " + " ".join(
            f"{a:.3f}" for a in other) + " | " + " ".join(
            f"{a:.3f}" for a in np.percentile(v[ok], [5, 25, 50, 75, 95])))
    lines.append(rule_line("configured", d["clamp"], d))
    if "share" in d:
        lines.append(rule_line("relaxed", d["relaxed"], d))
        lines += [rule_line(f"stable {p:.1f} {s:.2f} m/s", (d["share"] >= p) & (d["slip_mean"] < s), d)
                  for p, s in ((0.4, 0.08), (0.5, 0.05), (0.5, 0.08), (0.5, 9.0), (0.6, 0.05), (0.6, 0.08), (0.7, 0.08))]
        lines.append("carried steps, percentiles 5 25 50 75 95: " + "; ".join(k + " " + " ".join(
            f"{v:.3f}" for v in np.percentile(d[k][up], [5, 25, 50, 75, 95])) for k in ("share", "slip_mean")))
        lines.append(f"steps with an odd posture {d['m.pose_odd_frac'].mean():.3f}, "
                     f"non-palmar force share {d['m.nonpalmar_frac'].mean():.3f}")
    terms = {k: d[k].sum() / n_ep for k in d if k.startswith("r.")}
    lines.append("reward per episode: " + ", ".join(f"{k[2:]} {v:.2f}" for k, v in terms.items()))
    if "r.grip" in d:
        lines.append(f"grip term: mean |r| {np.abs(d['r.grip']).mean():.3f} per step, sum of the positive steps "
                     f"{d['r.grip'].clip(min=0).sum() / n_ep:.2f} per episode")
    lines.append(f"g while carried: mean {d['g'][up].mean():.3f}, >= 0.6: {(d['g'][up] >= 0.6).mean():.3f}")
    lines.append("object              steps  weight N | g median  p90 | margin contact steady | lost  moved")
    for i in np.unique(d["lib"][ok]):
        m = ok & (d["lib"] == i)
        share = [y[m & s].mean() for y, s in (labels["lost"], labels["moved"])]
        lines.append(f"{names[i]:18s} {int(m.sum()):6d} {np.median(w[m]):8.2f}  | {np.median(d['g'][m]):.2f} "
                     f"{np.percentile(d['g'][m], 90):.2f} | " + " ".join(f"{np.median(d[k][m]):.2f}" for k in (
                         "margin", "contact", "steady")) + f" | {share[0]:.2f} {share[1]:.2f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=None, help="run directory (config.yaml, ckpt/last.pt); none: table only")
    ap.add_argument("--tag", default="v29")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--worlds", type=int, default=8)
    ap.add_argument("--iters", type=int, default=30, help="rollouts of rollout_steps control steps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    set_title("grip_check")
    out_dir = REPO / "runs" / "dev" / "grip_check" / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.run:
        jobs = [(a.run, a.seed + i, a.worlds, a.iters, out_dir, a.overrides) for i in range(a.workers)]
        with get_context("spawn").Pool(a.workers) as pool:
            pool.map(rollout, jobs, chunksize=1)
    text = table(out_dir)
    (out_dir / "table.txt").write_text(text + "\n")
    print(text)
