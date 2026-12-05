"""Confusability of the objects (`scripts/evaluate.py --run <find run> --confusability <dir>`): how different the
objects are as shapes, as shape codes and as touches; the data the analysis (`confuse_report.py`) links to the run's
picking errors. Server CPU job; writes into <dir>:

- library.npz / library.json (with the zero-shot split's job, or when missing): geometry of the whole library
  (`confuse_shapes.library_geometry`), every object's target code (z_target (L, dim), tokens (L, M, dim), token
  positions), the target encoder's clouds, the fingertip pad sizes;
- touch_<split>.npz / touch_<split>.json: the touch-level heads and confidence tables (`confuse_touch.score`).
"""

import json
from pathlib import Path

import numpy as np
import torch

from tacfind.diagnostics.confuse_shapes import library_geometry
from tacfind.diagnostics.confuse_touch import collect, score
from tacfind.envs import ycb


@torch.no_grad()
def library(tr, out: Path) -> None:
    """Shape codes and geometry of every library object (order of `ycb.OBJECTS`) into out/library.npz, .json."""
    env, code = tr.env, tr.model.encode_target(tr.env.clouds)
    clouds = env.clouds.cpu().numpy()
    geo = library_geometry(env.root, clouds)
    box = env.tactile.pad_box.cpu().numpy()  # (5, 2, 3) pad bounding boxes in the distal-phalanx frames, m
    np.savez_compressed(out / "library.npz", z=code.z.cpu().numpy(), tokens=code.tokens.half().cpu().numpy(),
                        token_pos=code.pos.cpu().numpy(), cloud=clouds, pad_box=box, **geo)
    meta = {"names": list(ycb.OBJECTS), "split": [v[2] for v in ycb.OBJECTS.values()],
            "pad_extent_mm": ((box[:, 1] - box[:, 0]) * 1000).round(1).tolist(),
            "units": "m (chamfer_shape: units of the RMS radius); volume m^3"}
    (out / "library.json").write_text(json.dumps(meta, indent=1))


def run(cfg, out: Path, split: str, n_worlds: int, samples: int, stride: int, cap: int, max_iters: int) -> None:
    """Library part (see the module docstring) and the touch part of one split ("train" | "heldout")."""
    import torch._dynamo  # noqa: F401  (osmesa CPU route: importing triton after the first render segfaults)

    from tacfind.viz.showcase import build
    out.mkdir(parents=True, exist_ok=True)
    tr = build(cfg, split, n_worlds, {"env.objects.sets": None, "init_only": None, "heldout_probe.every": 0})
    if split == "heldout" or not (out / "library.npz").exists():
        library(tr, out)
        print("confuse: library written", flush=True)
    d = collect(tr, samples, stride, max_iters)
    summary, arrays = score(d, len(tr.env.lib_ids), cap)
    summary |= {"split": split, "lib_ids": tr.env.lib_ids.tolist(), "worlds": n_worlds, "stride": stride,
                "cap": cap, "kept_before_cap": len(d["label"]), "actions": "mean",
                "grasp": ">= 2 pads at the newest step", "conf_high_level": 0.3}
    np.savez_compressed(out / f"touch_{split}.npz", **arrays)
    (out / f"touch_{split}.json").write_text(json.dumps(summary, indent=1))
    print(f"confuse {split}: " + ", ".join(f"{k} top-1 {summary[k]['top1']:.3f}" for k in summary
                                           if isinstance(summary[k], dict) and "top1" in summary[k]), flush=True)
    tr.close()
