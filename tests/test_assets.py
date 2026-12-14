"""Light tests of the GSO asset build (`tacfind/assets/`) on synthetic shapes: modulus scale, part rules, the
two-part box's mass properties, per-point features, the MJCF writer and checker, and the committed labels file."""

import json

import numpy as np
import pytest
from omegaconf import OmegaConf

from tacfind.assets import build, mass, materials, mjcf, parts, rigidity
from tacfind.report.gso_physics import physics_files, physics_section

TABLE = materials.load()


def box(lo, hi) -> tuple[np.ndarray, np.ndarray]:
    """Vertices and outward triangles of an axis-aligned box."""
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))])


def test_rigidity_map_is_monotone_with_anchors():
    r = materials.rigidity(np.array([1e2, 1e3, 1e6, 2e11, 1e12]), 1e3, 2e11)
    assert r[0] == r[1] == 0 and r[3] == r[4] == 1 and 0 < r[2] < 1
    assert TABLE["steel"].rigidity[0] == 1 and TABLE["plush"].rigidity[0] < TABLE["foam / sponge"].rigidity[0] \
        < TABLE["soft plastic / rubber"].rigidity[0] < TABLE["hard plastic"].rigidity[0]


def test_pieces_get_material_friction_and_the_rigid_preset():
    c = materials.contact(TABLE["plush"])  # softness is set in the simulation per episode (envs/softness.py)
    assert c["solref"] == (0.004, 1.0) and c["friction"][0] == TABLE["plush"].friction[0]


def test_rule_first_match_and_colour():
    xyz = np.array([[0, 0, 0], [0.5, 0, 0], [1.0, 0, 0], [0.9, 0, 0]])
    rgb = np.array([[0, 0, 0], [250, 0, 0], [0, 0, 0], [250, 0, 0]], np.uint8)
    rule = [{"part": "end", "x": [0.8, 1.0], "luma": [0, 50]}, {"part": "red", "rgb": [255, 0, 0], "tol": 30}]
    assert parts.assign_parts(xyz, rgb, ["base", "end", "red"], rule, smooth=0).tolist() == [0, 2, 1, 2]


def two_part_box():
    """A 100 x 20 x 20 mm box, x < 50 mm light (1000 kg/m^3), x > 50 mm three times as dense, its labelled cloud."""
    v, f = box([0, 0, 0], [0.1, 0.02, 0.02])
    cloud = np.random.default_rng(0).uniform([0, 0, 0], [0.1, 0.02, 0.02], (4000, 3))
    label = (cloud[:, 0] > 0.05).astype(int)
    specs = [{"density": 1000.0, "wall": 0.002, "hollow": False}, {"density": 3000.0, "wall": 0.002, "hollow": False}]
    return v, f, cloud, label, specs


def test_two_part_box_centre_of_mass_moves_to_the_dense_part():
    v, f, cloud, label, specs = two_part_box()
    m = mass.mass_model(v, f, cloud, label, 0.0096, specs, None, 40000)
    assert m["mass"] == pytest.approx(1000 * 2e-5 + 3000 * 2e-5, rel=0.02)
    assert m["com"][0] == pytest.approx((0.025 + 3 * 0.075) / 4, abs=5e-4)   # analytic: 62.5 mm
    assert m["uniform"]["com"][0] == pytest.approx(0.05, abs=5e-4)
    m2 = mass.mass_model(v, f, cloud, label, 0.0096, specs, 0.5, 40000)        # a known total rescales the parts
    assert m2["mass"] == pytest.approx(0.5) and m2["part_mass"][1] / m2["part_mass"][0] == pytest.approx(3, rel=0.02)


def test_hollow_part_has_larger_inertia_than_solid():
    v, f, cloud, label, specs = two_part_box()
    label[:] = 0
    solid = mass.mass_model(v, f, cloud, label, 0.0096, specs[:1], 0.1, 40000)
    shell = mass.mass_model(v, f, cloud, label, 0.0096, [specs[0] | {"hollow": True}], 0.1, 40000)
    assert np.trace(shell["inertia"]) > 1.1 * np.trace(solid["inertia"])


def test_point_features_follow_the_part():
    label = np.array([0, 1, 1, 0])
    feats = build.cloud_features(label, [TABLE["steel"], TABLE["foam / sponge"]], np.array([[np.inf] * 3, [10, 3, 30]]))
    foam = float(rigidity.rigidity(10.0))  # the part's nominal K5, not the material's modulus
    assert feats["rigidity"].tolist() == pytest.approx([1, foam, foam, 1])
    assert feats["density"][1] == pytest.approx(40) and feats["friction"][0] == pytest.approx(0.6)


def test_mjcf_compiles_with_the_stated_mass_and_rests(tmp_path):
    v, f, cloud, label, specs = two_part_box()
    m = mass.mass_model(v, f, cloud, label, 0.0096, specs, 0.2, 40000)
    halves = [box([0, 0, 0], [0.05, 0.02, 0.02]), box([0.05, 0, 0], [0.1, 0.02, 0.02])]
    contacts = [materials.contact(TABLE["wood"]), materials.contact(TABLE["steel"])]
    path = tmp_path / "object.xml"
    mjcf.write_mjcf(path, "two_box", halves, np.array([0, 1]), contacts, ["light", "dense"], m["mass"], m["com"],
                    m["inertia"], visual=False)
    res = mjcf.check(path, m["mass"], m["com"], m["inertia"])
    assert res["mass_err"] < 1e-6 and res["com_err_mm"] < 1e-3 and res["inertia_err"] < 1e-4
    assert res["finite"] and res["speed"] < 0.01 and res["tilt_deg"] < 1 and res["penetration_mm"] < 2


def test_labels_file_is_consistent():
    labels = OmegaConf.to_container(OmegaConf.load(build.REPO / "configs" / "objects" / "gso67_parts.yaml"))["objects"]
    for name, spec in labels.items():
        assert spec["parts"], name
        assert all(p["material"] in TABLE for p in spec["parts"].values()), name
        assert all(r["part"] in spec["parts"] for r in spec.get("rule", [])), name
        assert not {"soft", "flags", "label"} & set(spec), name   # names and flags live only in gso67.yaml
        if "mass" in spec:
            lo, hi = spec["mass"]["range"]
            assert lo <= spec["mass"]["g"] <= hi and spec["mass"]["how"], name
    dataset = OmegaConf.load(build.REPO / "tacfind" / "envs" / "gso67.yaml").objects
    assert sorted(labels) == sorted(o.name for o in dataset)   # labels cover exactly the 67 dataset objects


def test_page_section_reads_the_summary_and_sprites(tmp_path):
    check = {"pass": True, "tilt_deg": 0.4, "penetration_mm": 0.1, "mass_err": 0.0, "inertia_err": 0.0}
    entry = {"name": "Mug", "parts": [], "mass_g": 400, "felt_mm": {"mean": 1.23, "p95": 2.5},
             "checks": {"material": check, "rigid": check}}
    (tmp_path / "summary.json").write_text(json.dumps([entry, {"name": "Bad", "error": "E"}]))
    (tmp_path / "sprites").mkdir()
    (tmp_path / "sprites" / "cloud_part.json").write_text(json.dumps(
        {"cols": 4, "rows": 1, "w": 720, "h": 200, "images": ["Mug_part.png"], "quality": 72}))
    sec = physics_section(tmp_path)
    assert [o["cell"] for o in sec["objects"]] == [0, None] and sec["objects"][0]["felt_mm"] == 1.23
    assert sec["sprites"]["part"]["src"] == "gso67/cloud_part.webp" and len(sec["scale"]) == 11
    assert list(physics_files(sec, tmp_path)) == ["gso67/cloud_part.webp"]
    assert physics_section(tmp_path / "missing") is None


def test_part_share_takes_its_fraction_of_a_known_mass():
    solid = {"wall": 0.002, "hollow": False}
    specs = [solid | {"density": 1000.0}, solid | {"density": 1000.0, "share": 0.25}, solid | {"density": 3000.0}]
    m = mass.part_masses(specs, np.array([1e-4, 1e-4, 1e-4]), np.zeros(3), 2.0)
    assert m.tolist() == pytest.approx([0.375, 0.5, 1.125])
