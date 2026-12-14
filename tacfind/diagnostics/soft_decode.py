"""Decodability of softness from touch (go / no-go of the softness experiment): from recordings of `soft_touch.py`
(softness on), fit small classifiers on the raw 1.5 s window before a contact step to predict the rigidity class
(5 bins of r) of the part under the pressing pad, from (a) tactile signals only, (b) proprioception only (with and
without joint torque), (c) both. Objects are split into training / test objects (no object in both), so a classifier
cannot name the object and look its softness up; accuracies are balanced (chance 0.2), separately for windows whose
peak pad force is above / below `--force` N. Also the physical cue: joint torque vs joint travel slope of the
pressing finger during a close, per rigidity class.

    python -m tacfind.diagnostics.soft_decode <out.json> <recording.npz> [...] [--force 2] [--window 30]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from tacfind.proc import set_title

GROUPS = {"tactile": ("wrench_tip", "point_tip", "normal_tip", "valid"),
          "proprio_no_tau": ("hand_q", "hand_qd", "hand_target", "err"),
          "proprio": ("hand_q", "hand_qd", "hand_target", "err", "hand_tau"),
          "both": ("wrench_tip", "point_tip", "normal_tip", "valid", "hand_q", "hand_qd", "hand_target", "err",
                   "hand_tau")}
FINGER_JOINTS = ((2, 4), (5, 7, 8), (9, 11, 12), (13, 15, 16), (18, 20, 21))  # flexion joints per digit (thumb first)


def windows(d: dict, h: int, stride: int) -> dict[str, np.ndarray]:
    """Contact windows: end step t (stride apart per world) with a pad on an object, no episode start inside."""
    first, rig, force = d["first"], d["tip_rig"], d["pad_force"].astype(np.float32)
    steps, n = first.shape
    start = np.maximum.accumulate(np.where(first, np.arange(steps)[:, None], 0), axis=0)  # episode start per step
    out = {"t": [], "n": [], "label": [], "pad": [], "obj": []}
    for t in range(h - 1, steps, stride):
        ok = (start[t] <= t - h + 1) & (rig[t] >= 0).any(1)
        for w in np.flatnonzero(ok):
            pad = int(np.argmax(np.where(rig[t, w] >= 0, force[t, w], -1)))
            out["t"].append(t), out["n"].append(w), out["pad"].append(pad)
            out["label"].append(rig[t, w, pad]), out["obj"].append(d["tip_obj"][t, w, pad])
    return {k: np.asarray(v) for k, v in out.items()}


def features(d: dict, win: dict, h: int, group: str) -> np.ndarray:
    """(B, h x D) flattened window of the group's signals."""
    rows = win["t"][:, None] - np.arange(h)[::-1]  # (B, h)
    parts = []
    for k in GROUPS[group]:
        x = (d["hand_target"].astype(np.float32) - d["hand_q"].astype(np.float32)) if k == "err" else \
            d[k].astype(np.float32)
        parts.append(x[rows, win["n"][:, None]])
    return np.concatenate(parts, -1).reshape(len(rows), -1)


def fit(x_tr, y_tr, x_te, y_te, epochs: int = 150, seed: int = 0) -> np.ndarray:
    """Class-balanced MLP (one hidden layer of 256) on standardised features; predicted classes of the test rows."""
    torch.manual_seed(seed)
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt, xe = torch.as_tensor((x_tr - mu) / sd), torch.as_tensor((x_te - mu) / sd)
    yt = torch.as_tensor(y_tr)
    w = torch.as_tensor(len(y_tr) / (5 * np.maximum(np.bincount(y_tr, minlength=5), 1)), dtype=torch.float32)
    net = nn.Sequential(nn.Dropout(0.2), nn.Linear(xt.shape[1], 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 5))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    for _ in range(epochs):
        for idx in torch.randperm(len(xt)).split(4096):
            loss = nn.functional.cross_entropy(net(xt[idx]), yt[idx], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    with torch.no_grad():
        return net(xe).argmax(1).numpy()


def balanced(y: np.ndarray, p: np.ndarray) -> float:
    """Mean per-class recall over the classes present."""
    return float(np.mean([(p[y == c] == c).mean() for c in np.unique(y)]))


def slopes(d: dict, win: dict) -> dict:
    """Median |torque| / joint travel slope (N m / rad) of the pressing digit over each window, per class: from a
    least-squares line of the digit's summed flexion torque on its summed flexion angle."""
    out = {c: [] for c in range(5)}
    for t, n, pad, y in zip(win["t"], win["n"], win["pad"], win["label"]):
        j = list(FINGER_JOINTS[pad])
        q = d["hand_q"][t - 29:t + 1, n][:, j].astype(np.float64).sum(1)
        tau = d["hand_tau"][t - 29:t + 1, n][:, j].astype(np.float64).sum(1)
        if np.ptp(q) > 0.02 and np.ptp(tau) > 0.01:
            out[min(int(y * 5), 4)].append(abs(np.polyfit(q, tau, 1)[0]))
    return {c: {"median": float(np.median(v)) if v else None, "n": len(v)} for c, v in out.items()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("recordings", type=Path, nargs="+")
    ap.add_argument("--force", type=float, default=2.0)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--test-frac", type=float, default=0.3)
    a = ap.parse_args()
    set_title("soft_decode")
    res = {"force_split_n": a.force, "recordings": [str(p) for p in a.recordings], "groups": {}}
    rng = np.random.default_rng(0)
    for path in a.recordings:
        d = dict(np.load(path))
        win = windows(d, a.window, a.stride)
        y = np.minimum((win["label"] * 5).astype(int), 4)
        peak = d["pad_force"][win["t"][:, None] - np.arange(a.window), win["n"][:, None]].astype(np.float32).max((1, 2))
        objs = np.unique(win["obj"])
        test_objs = rng.choice(objs, max(1, round(a.test_frac * len(objs))), replace=False)
        te = np.isin(win["obj"], test_objs)
        res |= {"windows": int(len(y)), "classes": np.bincount(y, minlength=5).tolist(), "objects": len(objs),
                "test_objects": len(test_objs), "slope": slopes(d, win)}
        for g in GROUPS:
            x = features(d, win, a.window, g)
            p = fit(x[~te], y[~te], x[te], y[te])
            row = {"all": balanced(y[te], p)}
            for name, sel in (("above", peak[te] >= a.force), ("below", peak[te] < a.force)):
                row[name] = balanced(y[te][sel], p[sel]) if sel.sum() >= 20 else None
                row[f"n_{name}"] = int(sel.sum())
            res["groups"][g] = row
            print(g, row, flush=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
