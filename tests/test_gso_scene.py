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
        assert 1 <= len(o.body.pieces) <= 64 and len(o.body.piece_part) == len(o.body.pieces)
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


def test_gso_env_spawns_steps_and_randomises_in_material_ranges():
    """CPU env on the GSO set (heavy: run on the server): every settled state rests on the table inside its edges,
    steps stay finite, and the drawn masses / piece frictions lie in each object's own ranges."""
    import torch

    from tacfind.envs.bin_env import BinEnv
    c = OmegaConf.create(OmegaConf.to_container(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")))
    c.merge_with(OmegaConf.load(REPO / "configs" / "object_set" / "gso67.yaml"))
    c.objects.gso_dir = env_cfg("gso67").objects.gso_dir
    c.sim, c.bank_size, c.contact = "cpu", 8, "stiff"
    e = BinEnv(c, 4, history=30, device="cpu", seed=0)
    e.reset()
    for _ in range(5):
        obs, _, _, info = e.step(torch.rand(4, 28) * 2 - 1)
    assert torch.isfinite(obs["o"]).all() and not info["bad"].any()
    assert (info["height"][e.slot_valid] > -0.002).all()  # resting on (not in) the table
    r, body = e.randomizer, e.obj_body
    scale = r.mass[:, body] / r.mass0[:, body]
    assert ((scale >= r.mass_lo - 1e-5) & (scale <= r.mass_hi + 1e-5)).all()
    fr = torch.stack([torch.as_tensor(m.geom_friction[:, 0]) for m in e.sim.models]) / r.friction0[..., 0]
    fr = fr[:, r.obj_geom]
    assert ((fr >= r.fr_lo - 1e-5) & (fr <= r.fr_hi + 1e-5)).all()
    e.sim.pool.shutdown()


def test_gso_random_starts_begin_clear_of_every_object():
    """v24a's fault: with random starts and the 0.33 m lattice top, 28 % of GSO scenes held an object too tall to start
    above, and some resets put the fingers up to 63 mm inside it. With gso67's settings (lattice to 0.5 m,
    `start.skip_tall`) the bank keeps only scenes the hand can start above, and no reset begins with a hand-object
    contact (heavy: run on the server)."""
    import torch

    from tacfind.envs.bin_env import BinEnv
    c = OmegaConf.create(OmegaConf.to_container(OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")))
    c.merge_with(OmegaConf.load(REPO / "configs" / "object_set" / "gso67.yaml"))
    c.objects.gso_dir = env_cfg("gso67").objects.gso_dir
    c.sim, c.bank_size, c.contact, c.start.random, c.start.tilt_prob = "cpu", 32, "stiff", True, 0.5
    e = BinEnv(c, 16, history=30, device="cpu", seed=0)
    assert (e.bank_top + e._start_room() <= float(e.start_axes[2][-1]) + 1e-6).all()
    for _ in range(4):
        e.reset_worlds(torch.ones(e.n, dtype=torch.bool))
        g = e.sim.contacts()["geom"]  # (K, 2) geom ids of every contact in every world
        hand, obj = e.hand_geom[g], e.obj_geom[g]
        assert not ((hand[:, 0] & obj[:, 1]) | (hand[:, 1] & obj[:, 0])).any()
    e.sim.pool.shutdown()
