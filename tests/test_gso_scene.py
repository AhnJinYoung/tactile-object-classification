"""GSO objects in the scene (`objects.set: gso67`): library, slot padding of the pieces, explicit inertial, the
friction a finger-object contact uses, and the YCB scene unchanged by the GSO code. Light tests (no batched env);
the GSO ones need the built objects (`data/gso67` or `runs/dev/gso67`)."""

import hashlib

import mujoco
import numpy as np
import pytest
from omegaconf import OmegaConf

from tacfind.assets import mjcf
from tacfind.envs.bin_env import REPO, plain
from tacfind.envs.object_sets import NULL_MESH, object_rows, slot_geoms, world_fields
from tacfind.envs.objects import build_library, split_indices
from tacfind.envs.scene import GSO_PRIORITY, build_scene

GSO_DIRS = ("data/gso67", "runs/dev/gso67")


def env_cfg(set_name: str = "ycb"):
    if not all((REPO / "third_party" / d).is_dir() for d in ("sharpa", "mujoco_menagerie", "ycb")):
        pytest.skip("robot / object assets missing: run scripts/fetch_assets.py")
    c = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    if set_name == "gso67":
        c.contact = "stiff"  # as every run since v5
        found = [d for d in GSO_DIRS if (REPO / d / "summary.json").is_file()]
        if not found:
            pytest.skip("built GSO objects missing")
        c.objects.set, c.objects.gso_dir = "gso67", found[0]
    return plain(c)


def contact_friction(p_obj: int, mu_obj: float) -> tuple[float, float]:
    """(sliding friction, solref timeconst) of the contact between a finger-like box (priority 2, friction 1, solref
    0.012 s as a Sharpa pad) and an object box (priority `p_obj`, sliding `mu_obj`, solref 0.004 s) resting on it."""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.05, 0.05, 0.01], priority=2,
                            friction=[1.0, 0.005, 1e-4], solref=[0.012, 1.0])
    body = spec.worldbody.add_body(pos=[0, 0, 0.0199])
    body.add_freejoint()
    body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.01] * 3, priority=p_obj, condim=6,
                  friction=[mu_obj, 0.01, 0.002], solref=[0.004, 1.0])
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    assert d.ncon > 0
    return float(d.contact[0].friction[0]), float(d.contact[0].solref[0])


def test_finger_object_contact_uses_the_gso_piece_friction():
    assert contact_friction(GSO_PRIORITY, 0.5) == (0.5, 0.004)   # GSO: the piece's material friction and solref
    assert contact_friction(GSO_PRIORITY, 1.2)[0] == 1.2
    assert contact_friction(1, 0.5) == (1.0, 0.012)              # YCB (priority 1): the hand's values
    assert contact_friction(2, 0.5)[0] == 1.0                    # equal priority: element-wise maximum


def test_gso_library_and_split():
    c = env_cfg("gso67")
    lib = build_library(c.objects, REPO / c.assets)
    train, held = split_indices(c.objects, "train"), split_indices(c.objects, "heldout")
    assert len(lib) == 67 and len(train) == 50 and len(held) == 17 and not set(train) & set(held)
    for o in lib:  # body frame = centre of the scan's box: the cloud is centred, the pieces surround it
        lo, hi = o.cloud[:, :3].min(0), o.cloud[:, :3].max(0)  # a random 512 of the scan samples: near
        assert o.cloud.shape == (512, 6) and (np.abs(lo + hi) < 0.1 * (hi - lo).max()).all()
        assert 1 <= len(o.body.pieces) <= 64 and o.body.solref is None  # softness off by default
        assert (o.body.friction_range[:, 0] <= o.body.friction[:, 0]).all()
        assert (o.body.friction[:, 0] <= o.body.friction_range[:, 1]).all()


def test_slot_rows_pad_pieces_and_keep_the_built_physics():
    c = env_cfg("gso67")
    lib = build_library(c.objects, REPO / c.assets)
    few = sorted(lib, key=lambda o: len(o.body.pieces))[::22][:4]  # a 1-piece object up to a many-piece one
    m = build_scene(c, REPO / c.assets, few, slots=2)
    n = slot_geoms(m)
    assert n == 1 + max(len(o.body.pieces) for o in few)
    rows = object_rows(REPO / c.assets, few, m)
    hand = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith("hand/") and m.geom_contype[g]]
    assert {int(m.geom_priority[g]) for g in hand} == {2}
    for o, obj in enumerate(few):
        b, p = obj.body, len(obj.body.pieces)
        null = rows["geom_dataid"][o, 1 + p:]
        assert (null == m.mesh(NULL_MESH).id).all()  # padding: the null mesh, inside piece 0
        assert np.allclose(rows["geom_friction"][o, 1:1 + p], b.friction)
        assert np.isclose(rows["body_mass"][o, 0], b.mass) and np.allclose(rows["body_ipos"][o, 0], b.com, atol=1e-6)
        full = mjcf.compiled_inertia(mjcf.load(REPO / c.objects.gso_dir / obj.family / "object.xml"))
        assert np.isclose(full[0], b.mass) and np.allclose(full[1] - b.offset, b.com, atol=1e-6)
    f = world_fields(m, rows, np.array([[3, 0]]))
    assert np.array_equal(f["geom_dataid"][0, m.body_geomadr[m.body("obj0").id] + 1], rows["geom_dataid"][3, 1])


def test_ycb_scene_unchanged_by_the_gso_code():
    """The YCB slot model and its object rows hash as before the GSO code (commit 27c3e12), so v15 / v18 checkpoints
    see the same physics. A MuJoCo upgrade can change these numbers: re-check then against that commit."""
    c = env_cfg()
    h = lambda a: hashlib.sha256(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()[:16]  # noqa: E731
    lib = build_library(c.objects, REPO / c.assets)
    split = [lib[i] for i in split_indices(c.objects, "train")]
    m = build_scene(c, REPO / c.assets, split, slots=8)
    rows = object_rows(REPO / c.assets, split, m)
    got = {"clouds": h(np.stack([o.cloud for o in lib])), "geom_priority": h(m.geom_priority),
           "geom_friction": h(m.geom_friction), "geom_solref": h(m.geom_solref), "mesh_vert": h(m.mesh_vert),
           "rows.body_inertia": h(rows["body_inertia"]), "rows.geom_pos": h(rows["geom_pos"]),
           "rows.geom_friction": h(rows["geom_friction"])}
    assert got == YCB_DIGEST


YCB_DIGEST = {"clouds": "63629d469b712df2", "geom_priority": "9ac94b860fe92a3a", "geom_friction": "94a06be9f4949c16",
              "geom_solref": "4057653fb6b230cf", "mesh_vert": "44b00efee97ca45f",
              "rows.body_inertia": "7644fd4fe0d394b6", "rows.geom_pos": "bb8dd1ea009a0ac6",
              "rows.geom_friction": "45772462ca7f22cd"}
