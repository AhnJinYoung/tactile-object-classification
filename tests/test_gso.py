"""Google Scanned Objects catalogue (tacfind.report.gso_catalogue) and its page section (gso_section): parsing of the
dataset's files, mesh facts, the hand guide and the sprite packing. Light: no network, no rendering."""

import json

from PIL import Image

from tacfind.report import gso_section
from tacfind.report.gso_catalogue import hand_fit, mesh_facts, parse_inertial, parse_metadata, read_obj

METADATA = '''model {
  file: "model.sdf"
}
name: "Vtech_Stack_Sing_Rings_636_Months"
description: "Vtech Stack & Sing Rings, 6-36 Months"
annotations {
  key: "brand"
  value: "Vtech"
}
annotations {
  key: "gtin"
  value: "03417761663004"
}
categories {
  first: "Toys"
}
'''
SDF_PLAIN = '<sdf version="1.6"><model name="m"><link name="link_0"><visual name="v"/></link></model></sdf>'
SDF_INERTIAL = '''<sdf version="1.6"><model name="m"><link name="link_0"><inertial>
  <pose>0.01 -0.02 0.03 0 0 0</pose><mass>0.25</mass>
  <inertia><ixx>1e-4</ixx><ixy>0</ixy><ixz>0</ixz><iyy>2e-4</iyy><iyz>0</iyz><izz>3e-4</izz></inertia>
</inertial></link></model></sdf>'''


def cube_obj(path, side, drop_last_face=False):
    """OBJ of an axis-aligned cube (quads with texture / normal indices, as the scans are written)."""
    v = [(x, y, z) for x in (0, side) for y in (0, side) for z in (0, side)]
    quads = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    lines = [f"v {x} {y} {z}" for x, y, z in v] + ["vt 0 0", "vn 0 0 1"]
    lines += ["f " + " ".join(f"{i}/1/1" for i in q) for q in quads[:5 if drop_last_face else 6]]
    path.write_text("\n".join(lines))
    return path


def test_metadata_fields():
    meta = parse_metadata(METADATA)
    assert meta == {"description": "Vtech Stack & Sing Rings, 6-36 Months", "categories": ["Toys"],
                    "annotations": {"brand": "Vtech", "gtin": "03417761663004"}}
    assert parse_metadata('name: "x"\n') == {"description": None, "categories": [], "annotations": {}}


def test_sdf_inertial_or_none():
    assert parse_inertial(SDF_PLAIN) is None
    got = parse_inertial(SDF_INERTIAL)
    assert got["mass_kg"] == 0.25 and got["com_m"] == [0.01, -0.02, 0.03]
    assert got["inertia"] == [1e-4, 2e-4, 3e-4, 0, 0, 0]


def test_mesh_facts_of_a_cube(tmp_path):
    facts = mesh_facts(*read_obj(cube_obj(tmp_path / "c.obj", 0.1)))
    assert facts["size_mm"] == [100.0, 100.0, 100.0] and facts["faces"] == 12 and facts["watertight"]
    assert abs(facts["volume_cm3"] - 1000) < 1e-6
    assert not mesh_facts(*read_obj(cube_obj(tmp_path / "o.obj", 0.1, drop_last_face=True)))["watertight"]


def test_hand_guide():
    assert hand_fit([90, 50, 30], 100, None) == ("yes", [])
    assert hand_fit([90, 50, 30], None, None) == ("size only", [])
    assert hand_fit([300, 100, 10], 500, "shoe") == ("no", ["soft (shoe)", "too heavy", "too long", "too thin"])


def test_section_packs_sprites_in_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(gso_section, "CHUNK", 2)
    objects = [{"name": n, "category": "Toys", "annotation_keys": ["brand"]} for n in ("a", "b", "c", "d")]
    (tmp_path / "gso.json").write_text(json.dumps({"sources": {}, "limits": {}, "soft_categories": {},
                                                   "objects": objects}))
    for i, n in enumerate("abd"):  # c has no pictures
        for v in gso_section.VIEWS:
            Image.new("RGB", (40, 30), (80 * i, 0, 0)).save(tmp_path / f"{n}_{v}.webp", lossless=True)
    (tmp_path / "types.yaml").write_text("families:\n  toys:\n    toy: {soft: false}\nobjects:\n"
                                         + "".join(f"  {n}: toy\n" for n in "abcd"))
    sec = gso_section.gso_section(tmp_path, tmp_path / "types.yaml", None)
    assert sec["types"]["picks"] == {"toy": 0} and sec["objects"][2]["family"] == "toys" and sec["dataset"] is None
    assert [o["image"] for o in sec["objects"]] == [0, 1, None, 2] and sec["annotation_keys"] == {"brand": 4}
    assert [s["src"] for s in sec["sprites"]["side"]] == ["gso/side_0.webp", "gso/side_1.webp"]
    assert sec["sprites"]["side"][1] | {"src": None} == {"src": None, "cols": 1, "rows": 1, "w": 240, "h": 180}
    files = gso_section.gso_files(sec, tmp_path)
    assert len(files) == 6 and all(p.is_file() for p in files.values())
    assert gso_section.gso_section(tmp_path / "missing") is None
