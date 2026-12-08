"""GSO object types (tacfind.report.gso_types): the committed types file gives every catalogue object exactly one type
and every type one family; the dataset pick of a type follows its rule (or the user's choice); the page's edits are
written back into the file (tacfind.report.gso_type_edits). Light: no meshes, no rendering."""

import json
import re
from pathlib import Path

import numpy as np
import pytest

from tacfind.report import gso_type_edits as gte
from tacfind.report import gso_types as gt

CATALOGUE = Path(__file__).resolve().parents[1] / "runs" / "dev" / "gso" / "gso.json"
LIMITS = {"longest_m": 0.11, "shortest_m": 0.02, "mass_kg": 0.2}


def test_types_file_is_complete_and_unique():
    labels, types = gt.load_types()
    assert all(info["family"] for info in types.values()) and 25 <= len(types) <= 60
    assert len({i["family"] for i in types.values()}) <= 12
    assert set(labels.values()) <= set(types)
    names = re.findall(r"^  (\S.*?): \S", gt.TYPES_FILE.read_text().split("\nobjects:\n")[1], re.M)
    assert len(names) == len(set(names)) == len(labels)  # no object listed twice (YAML would keep the last silently)
    assert "provenance" not in labels and "AI model" in gt.TYPES_FILE.read_text().splitlines()[1]


@pytest.mark.skipif(not CATALOGUE.is_file(), reason="GSO catalogue not fetched (runs/dev/gso/gso.json)")
def test_every_catalogue_object_has_a_type():
    labels, _ = gt.load_types()
    assert {o["name"] for o in json.loads(CATALOGUE.read_text())["objects"]} == set(labels)


def test_unknown_type_raises(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text("families:\n  toys:\n    ball: {soft: false}\nobjects:\n  A: ball\n  B: kite\n")
    with pytest.raises(ValueError, match="kite"):
        gt.load_types(path)


def test_fits_size():
    assert gt.fits_size([100, 50, 20], LIMITS) and not gt.fits_size([111, 50, 30], LIMITS)
    assert not gt.fits_size([100, 50, 19], LIMITS) and not gt.fits_size(None, LIMITS)


def test_pick_prefers_fit_then_rigid_then_closed_then_typical(tmp_path):
    objects = [{"name": n, "size_mm": s, "soft": None, "watertight": w} for n, s, w in [
        ("big_a", [200, 90, 50], True), ("big_b", [200, 90, 50], True), ("big_c", [200, 90, 50], True),
        ("small_open", [100, 60, 40], False), ("small_closed", [100, 60, 40], True), ("plush", [100, 60, 40], True),
        ("no_mesh", None, None)]]
    path = tmp_path / "t.yaml"
    path.write_text("families:\n  toys:\n    toy: {soft: false}\n    plush toy: {soft: true}\n  other:\n    lone: {soft: false}\n"
                    "objects:\n" + "".join(f"  {o['name']}: {'plush toy' if o['name'] == 'plush' else 'lone' if o['name'] == 'no_mesh' else 'toy'}\n"
                                           for o in objects))
    shapes = tmp_path / "shapes.npz"
    np.savez(shapes, names=np.array([o["name"] for o in objects[:6]]), i=np.array([0, 0, 1, 3]), j=np.array([1, 2, 2, 4]),
             chamfer_mm=np.array([1.0, 1.0, 9.0, 2.0]))
    out = gt.type_section(objects, LIMITS, shapes, path)
    assert out["picks"]["lone"] == 6 and out["picks"]["plush toy"] == 5
    assert out["picks"]["toy"] == 4  # fits by size and has a closed mesh
    assert objects[5]["soft_real"] == "plush toy" and objects[4]["fits_size"] and objects[0]["family"] == "toys"
    big = [dict(o, size_mm=[200, 90, 50]) for o in objects]
    assert gt.type_section(big, LIMITS, shapes, path)["picks"]["toy"] == 0  # none fits: the most typical (medoid)


SMALL = ("# header comment\n\nfamilies:\n  containers:\n    plant pot: {soft: false}\n  tableware:\n    plate: {soft: false}\n"
         "\nobjects:\n  \"1_Saucer\": plate\n  Saucer_B: plate\n  Pot_A: plant pot\n  Pot_B: plant pot\n")


def test_apply_page_edits_rewrites_the_types_file(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text(SMALL)
    edits = {"kind": gte.KIND, "version": 1, "moves": {"1_Saucer": "plant saucer", "Saucer_B": "plant pot", "Pot_B": None},
             "new_types": {"plant saucer": "containers"}, "picks": {"plant pot": "Saucer_B"}, "dropped": ["plate"]}
    out = gte.apply_edits(edits, path)
    assert out["moved"] == 2 and out["unplaced"] == ["Pot_B"] and out["new_types"] == ["plant saucer"]
    labels, types = gt.load_types(path)
    assert labels == {"1_Saucer": "plant saucer", "Saucer_B": "plant pot", "Pot_A": "plant pot", "Pot_B": "plant pot"}
    assert types["plant saucer"] == {"family": "containers", "soft": False}
    assert gt.load_choices(path) == ({"plant pot": "Saucer_B"}, ["plate"])
    text = path.read_text()
    assert text.startswith("# header comment\n") and '  "1_Saucer": plant saucer\n' in text
    gte.apply_edits({"kind": gte.KIND, "moves": {"Saucer_B": "plate"}}, path)  # the chosen pick moved out: pick gone
    assert gt.load_choices(path) == ({}, ["plate"])
    objects = [{"name": n, "size_mm": [100, 60, 40], "soft": None} for n in labels]
    section = gt.type_section(objects, LIMITS, tmp_path / "none.npz", path)
    assert section["dropped"] == ["plate"] and section["chosen"] == []


def test_apply_page_edits_refuses_bad_edits(tmp_path):
    path = tmp_path / "t.yaml"
    path.write_text(SMALL)
    for bad in ({"moves": {}}, {"kind": gte.KIND, "moves": {"Nope": "plate"}}, {"kind": gte.KIND, "moves": {"Pot_A": "kite"}},
                {"kind": gte.KIND, "new_types": {"kite": "toys"}, "moves": {"Pot_A": "kite"}},
                {"kind": gte.KIND, "picks": {"plate": "Pot_A"}}):
        with pytest.raises(ValueError):
            gte.apply_edits(bad, path)
    assert path.read_text() == SMALL
    gte.apply_edits({"kind": gte.KIND, "moves": {}}, path)
    assert path.read_text() == SMALL  # no edits: the file is unchanged byte for byte
