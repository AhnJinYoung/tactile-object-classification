"""Scene figure of the v24a story block (`tacfind.report.story`): objects per training scene with the old random spawn
and with shelf packing, and a top view of the table with the reachable area, the old and the new object zone and
example shelf-packed layouts. Laptop side, CPU: the layouts come from `ShelfPacker` (tensor ops, no simulation) on the
GSO clouds of `data/gso67/`; the reachable area from the `reach.npz` of `tacfind.diagnostics.reach_map`.
"""

from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from tacfind.report.story_run import BIG, REF  # noqa: E402
from tacfind.report.version_figs import save  # noqa: E402

OLD_ZONE = ((-0.625, -0.05), (0.45, 0.60))  # centre, size (x, y) of the YCB zone, m (reach_map.OLD_ZONE)
OLD = "#8c8c8c"
# Objects per GSO training scene before settling, 20,000 scenes with 3-8 objects asked: shares of 1 / 2 / 3 / 4+ (%).
# Measured on 2026-12-14 for commit e7e74fb (README "Current state" of that commit); not recomputed here.
PER_SCENE = {"old: random spawn,\n0.45 x 0.60 m zone": (20.1, 42.1, 28.7, 9.1),
             "new: shelf packing,\n0.40 x 1.05 m zone": (0.0, 0.0, 22.2, 77.8)}
MEANS = (2.28, 4.55)


def layouts(n: int = 3, seed: int = 3) -> tuple[list, SimpleNamespace]:
    """`n` shelf-packed GSO training scenes: per scene [(label, (P, 2) footprint points xy, m)], and the env config."""
    from omegaconf import OmegaConf

    from tacfind.envs.bin_env import REPO, plain
    from tacfind.envs.object_sets import draw_sets
    from tacfind.envs.objects import build_library, split_indices
    from tacfind.envs.packing import ShelfPacker
    c = OmegaConf.load(REPO / "configs/env/bin.yaml")
    c.merge_with(OmegaConf.load(REPO / "configs/object_set/gso67.yaml"))
    cfg = plain(OmegaConf.to_container(c, resolve=True))
    lib = build_library(cfg.objects, REPO / cfg.assets)
    objs = [lib[i] for i in split_indices(cfg.objects, "train").tolist()]
    k, gen = 8, torch.Generator().manual_seed(seed)
    sets = torch.as_tensor(draw_sets(len(objs), k, 7, 0))[torch.arange(n) % 7]
    clouds = torch.as_tensor(np.stack([o.cloud for o in objs]), dtype=torch.float32)
    env = SimpleNamespace(cfg=SimpleNamespace(zone=cfg.zone, objects=cfg.objects), n=n, k=k, device="cpu", gen=gen,
                          clouds=clouds, table_z=0.0)
    env.active = torch.rand(n, k, generator=gen).argsort(1)
    env.lib_of = lambda a: sets.gather(1, a)
    env.slot_valid = torch.arange(k) < torch.randint(4, 9, (n,), generator=gen)[:, None]
    xy, _, quat = ShelfPacker(env).place(torch.ones(n, dtype=torch.bool))
    scenes = []
    for i in range(n):
        scene = []
        for j in torch.nonzero(env.slot_valid[i])[:, 0].tolist():
            o = int(env.lib_of(env.active)[i, j])
            rot = quat_to_mat(quat[i, j].numpy())
            scene.append((objs[o].label, clouds[o, :, :3].numpy() @ rot.T[:, :2] + xy[i, j].numpy()))
        scenes.append(scene)
    return scenes, cfg


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Rotation matrix (3, 3) of a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def zone_box(ax, zone, **kw) -> None:
    """A zone (centre, size in table x / y, m) as a rectangle in the top view (horizontal: y, vertical: x)."""
    (cx, cy), (sx, sy) = zone
    ax.add_patch(plt.Rectangle((cy - sy / 2, cx - sx / 2), sy, sx, fill=False, **kw))


def table(ax, reach: dict | None, new_zone) -> None:
    """Top view of the table: reachable area (green), old zone (dashed grey), new zone (blue); the robot stands at
    x = 0 (top edge)."""
    ax.add_patch(plt.Rectangle((-0.9, -0.9), 1.8, 0.8, color="#e8dcc8", lw=0))
    if reach is not None:
        ys, xs = np.meshgrid(reach["y"], reach["x"])
        m = reach["mask"]
        ax.scatter(ys[m], xs[m], s=60, marker="s", color="#cfe8d2", lw=0, zorder=1)
    zone_box(ax, OLD_ZONE, ec=OLD, lw=2.2, ls="--", zorder=3)
    zone_box(ax, new_zone, ec=REF, lw=2.6, zorder=3)
    ax.set_xlim(-0.95, 0.95)
    ax.set_ylim(-0.95, -0.05)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def scenes_figure(path: Path, reach_npz: Path | None, n_examples: int = 2) -> None:
    """Bars of objects per scene (old vs new) and the table top view, then example layouts zoomed on the zone."""
    scenes, cfg = layouts(n_examples)
    new_zone = (tuple(cfg.zone.center), tuple(cfg.zone.size))
    reach = dict(np.load(reach_npz)) if reach_npz and reach_npz.is_file() else None
    (cx, cy), (sx, sy) = new_zone
    with plt.rc_context(BIG):
        fig = plt.figure(figsize=(13, 6.2 + 3.1 * n_examples))
        grid = fig.add_gridspec(1 + n_examples, 3, height_ratios=(2.1, *[1] * n_examples))
        bars, top = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1:])
        x = np.arange(4)
        for i, ((name, share), color) in enumerate(zip(PER_SCENE.items(), (OLD, REF))):
            bars.bar(x + (i - 0.5) * 0.38, share, 0.38, color=color, label=f"{name} (mean {MEANS[i]})")
        bars.set_xticks(x, ["1", "2", "3", "4+"])
        bars.set_xlabel("objects in the scene")
        bars.set_ylabel("% of training scenes")
        bars.legend(frameon=False, fontsize=11, loc="upper left")
        bars.set_ylim(0, 110)
        bars.set_title("objects per scene", loc="left")
        table(top, reach, new_zone)
        top.set_title("table seen from above (robot at the top edge)", loc="left")
        top.plot([], [], color=OLD, ls="--", lw=2.2, label="old zone 0.45 x 0.60 m")
        top.plot([], [], color=REF, lw=2.6, label="new zone 0.40 x 1.05 m")
        top.scatter([], [], s=60, marker="s", color="#cfe8d2", label="reachable by the hand")
        top.legend(frameon=False, fontsize=12, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
        for i, scene in enumerate(scenes):
            ax = fig.add_subplot(grid[1 + i, :])
            table(ax, None, new_zone)
            ax.set_xlim(cy - sy / 2 - 0.03, cy + sy / 2 + 0.03)
            ax.set_ylim(cx - sx / 2 - 0.03, cx + sx / 2 + 0.03)
            for j, (label, pts) in enumerate(scene):
                ax.scatter(pts[:, 1], pts[:, 0], s=3, color=plt.cm.tab10(j % 10), zorder=4)
                ax.text(pts[:, 1].mean(), pts[:, 0].mean() + (0.06 if j % 2 else -0.06), label, fontsize=12,
                        ha="center", va="center", zorder=5, bbox={"fc": "white", "ec": "none", "alpha": 0.75,
                                                                  "pad": 1})
            ax.set_title(f"example training scene {i + 1}: {len(scene)} objects, shelf packing", loc="left",
                         fontsize=13)
        fig.tight_layout()
        save(fig, path)
