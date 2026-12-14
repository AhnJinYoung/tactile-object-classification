"""How hard and how long a collection behaviour presses (softness experiment, "press" design): from a `soft_touch.py`
recording, the pad normal-force and contact-duration distributions and the hand joint torques relative to the real
hand's limits (vendor URDF effort, `envs/proprio.py`) and to the 80 % / 70 % caps.

    python -m tacfind.diagnostics.press_stats <out.json> <recording.npz>
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np

from tacfind.envs.proprio import FINGERTIP_FORCE_MAX
from tacfind.envs.scene import torque_limit
from tacfind.proc import set_title

TOUCH_N = 0.05  # N: a pad is in contact above this reading
GROUPS = (("thumb_CMC", "thumb_CMC"), ("thumb_MCP", "thumb_MCP"), ("thumb_IP", "thumb_IP"), ("pinky_CMC", "pinky_CMC"),
          ("MCP_FE", "MCP_FE"), ("MCP_AA", "MCP_AA"), ("PIP", "_PIP$"), ("DIP", "_DIP$"))  # (group, name pattern)


def runs(on: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Lengths (steps) of the contact runs of `on` (steps, N, 5), cut at episode starts `first` (steps, N)."""
    out = []
    for w in range(on.shape[1]):
        for p in range(on.shape[2]):
            n = 0
            for t in range(on.shape[0]):
                if on[t, w, p] and not first[t, w]:
                    n += 1
                elif n:
                    out.append(n)
                    n = 0 if not on[t, w, p] else 1
            if n:
                out.append(n)
    return np.asarray(out)


def pct(x: np.ndarray) -> dict:
    """Median, 90th, 99th percentile and maximum of x."""
    if not len(x):
        return {}
    q = np.percentile(x, [50, 90, 99])
    return {"p50": float(q[0]), "p90": float(q[1]), "p99": float(q[2]), "max": float(x.max())}


def stats(d: dict) -> dict:
    """Force, duration and torque statistics of one recording (see the module docstring)."""
    force, first = d["pad_force"].astype(np.float32), d["first"]
    on = force > TOUCH_N
    tau, names = np.abs(d["hand_tau"].astype(np.float32)), [str(n) for n in d["joints"]]
    ratio = tau / d["tau_scale"]  # |tau| / URDF effort
    ratio_table = tau / np.array([torque_limit(n) for n in names], np.float32)  # / scene.TORQUE_LIMIT
    dur = runs(on, first) * float(d["dt"])
    out = {"steps": int(force.shape[0]), "worlds": int(force.shape[1]), "touch_n": TOUCH_N,
           "pad_force_n": pct(force[on]), "share_above_2n": float((force[on] > 2).mean()),
           "share_above_80pct_tip_max": float((force[on] > 0.8 * FINGERTIP_FORCE_MAX).mean()),
           "share_at_sensor_max_30n": float((force[on] >= 29.9).mean()), "contact_s": pct(dur),
           "torque_over_urdf_effort": {}, "torque_over_scene_limit": {}}
    for g, pattern in GROUPS:
        j = [i for i, n in enumerate(names) if re.search(pattern, n)]
        for key, x in (("torque_over_urdf_effort", ratio), ("torque_over_scene_limit", ratio_table)):
            r = x[..., j].ravel()
            out[key][g] = pct(r) | {"share_above_0.8": float((r > 0.8).mean()), "share_above_1": float((r > 1).mean())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("recording", type=Path)
    a = ap.parse_args()
    set_title("press_stats")
    res = stats(dict(np.load(a.recording)))
    a.out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
