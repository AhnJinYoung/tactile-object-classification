"""Seeded train / zero-shot split of the GSO dataset (`gso67.yaml`), written into the definition as a lockfile.

Rule (the user's, 2026-12-14): draw 17 zero-shot objects at random, stratified by size (fits our hand by size:
`ycb.LIMITS`' longest / shortest side on the scan's own axes, as the report page counts them, 16 of 67; or larger) in
proportion to the strata, and redraw until no look-alike pair lies inside one set: every pair of
`gso_dataset.near_pairs` (aligned surface distance < 4 mm and sides within 12 mm, from the stored shape distances) has
one object in each set. The inputs read from the page's files (strata, pairs) are written next to the result, so
`tests/test_gso_split.py` regenerates the lists without them.
    python -m tacfind.envs.gso_split [gso dir]      # default runs/dev/gso (gso.json, shapes.npz); rewrites `split`
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

from tacfind.envs.gso import DEFINITION, names
from tacfind.envs.ycb import LIMITS
from tacfind.report.gso_dataset import near_pairs
from tacfind.report.gso_types import fits_size

SEED, N_ZERO_SHOT = 0, 17
PAGE = Path(__file__).resolve().parents[2] / "runs" / "dev" / "gso"  # catalogue gso.json, shapes.npz
MARK = "\n# --- split (generated"


def inputs(objects: list[str], page: Path) -> tuple[list[str], list[list[str]]]:
    """Names that fit our hand by size (definition order; catalogue `gso.json`) and look-alike pairs [[a, b]]
    (`shapes.npz`) of the report page's GSO files in `page`."""
    size = {o["name"]: o.get("size_mm") for o in json.loads((page / "gso.json").read_text())["objects"]}
    hand = [n for n in objects if fits_size(size[n], LIMITS)]
    return hand, [[objects[p["a"]], objects[p["b"]]] for p in near_pairs(objects, page / "shapes.npz")]


def draw(objects: list[str], hand: list[str], pairs: list[list[str]], n: int = N_ZERO_SHOT,
         seed: int = SEED) -> list[str]:
    """Zero-shot names (definition order): n drawn uniformly, stratified (hand / larger, rounded proportion),
    redrawn until each pair is split between the two sets."""
    rng = np.random.default_rng(seed)
    small = [o for o in objects if o in hand]
    large = [o for o in objects if o not in hand]
    k = round(n * len(small) / len(objects))
    for _ in range(100_000):
        pick = set(rng.choice(small, k, replace=False)) | set(rng.choice(large, n - k, replace=False))
        if all((a in pick) != (b in pick) for a, b in pairs):
            return [o for o in objects if o in pick]
    raise RuntimeError("no split separates every look-alike pair")


def block(objects: list[str], hand: list[str], pairs: list[list[str]], zero: list[str]) -> str:
    """The lockfile text appended to the definition."""
    data = {"split": {"seed": SEED, "n_zero_shot": N_ZERO_SHOT, "hand_size": hand, "pairs": pairs,
                      "zero_shot": zero, "train": [o for o in objects if o not in zero]}}
    head = (f"{MARK} by `python -m tacfind.envs.gso_split`; do not edit by hand) ---\n"
            "# Train / zero-shot split: seeded draw stratified by size (hand_size = fits our hand by size), redrawn\n"
            "# until every look-alike pair (pairs) has one object in each set. tests/test_gso_split.py checks it.\n")
    return head + yaml.safe_dump(data, sort_keys=False, width=120)


def write(page: Path = PAGE, path: Path = DEFINITION) -> dict:
    """Compute the split and (re)write the definition's lockfile block; returns the block's data."""
    objects = names(path)
    hand, pairs = inputs(objects, page)
    text = path.read_text().split(MARK)[0].rstrip("\n") + "\n"
    path.write_text(text + block(objects, hand, pairs, draw(objects, hand, pairs)))
    return yaml.safe_load(path.read_text())["split"]


if __name__ == "__main__":
    out = write(Path(sys.argv[1]) if len(sys.argv) > 1 else PAGE)
    print(f"zero-shot {len(out['zero_shot'])}, train {len(out['train'])}, pairs {out['pairs']}")
