"""The TacSeek GSO dataset (tacfind/envs/gso67.yaml, read by tacfind.report.gso_dataset): 67 unique objects, all in the
GSO catalogue, equal to the 49 one-per-type picks of the types file plus the 18 objects the user added by hand; the
page data checks the definition and finds look-alike pairs. Light: no meshes, no rendering."""

import json
from pathlib import Path

import numpy as np
import pytest

from tacfind.report import gso_dataset as gd
from tacfind.report import gso_types as gt

CATALOGUE = Path(__file__).resolve().parents[1] / "runs" / "dev" / "gso" / "gso.json"
BY_HAND = {"BlackBlack_Nintendo_3DSXL", "Cole_Hardware_Hammer_Black", "Cole_Hardware_School_Bell_Solid_Brass_38",
           "Diamond_Visions_Scissors_Red", "GEARS_PUZZLES_STANDARD_gcYxhNHhKlI", "Great_Dinos_Triceratops_Toy",
           "HeavyDuty_Flashlight", "Lenovo_Yoga_2_11", "Nintendo_Mario_Action_Figure",
           "Ocedar_Snap_On_Dust_Pan_And_Brush_1_ct", "Ortho_Forward_Facing_CkAW6rL25xH", "Pony_C_Clamp_1440",
           "Remington_TStudio_Hair_Dryer", "Seagate_1TB_Backup_Plus_portable_drive_for_Mac",
           "Thomas_Friends_Wooden_Railway_Ascending_Track_Riser_Pack",
           "Thomas_Friends_Wooden_Railway_Deluxe_Track_Accessory_Pack", "Ubisoft_RockSmith_Real_Tone_Cable_Xbox_360",
           "Weston_No_22_Cajun_Jerky_Tonic_12_fl_oz_nLj64ZnGwDh"}


def test_definition_is_picks_plus_the_18():
    objects = gd.load_dataset()
    names = [o["name"] for o in objects]
    assert len(names) == len(set(names)) == 67
    picks, dropped = gt.load_choices()
    assert len(picks) == 49 and not dropped
    assert {o["name"] for o in objects if o["origin"] == "added by hand"} == BY_HAND
    by_type = {o["origin"].removeprefix("type pick: "): o["name"] for o in objects if o["origin"] != "added by hand"}
    assert by_type == picks
    assert all(o["label"] for o in objects)


@pytest.mark.skipif(not CATALOGUE.is_file(), reason="GSO catalogue not fetched (runs/dev/gso/gso.json)")
def test_every_dataset_object_is_in_the_catalogue():
    catalogue = {o["name"] for o in json.loads(CATALOGUE.read_text())["objects"]}
    assert {o["name"] for o in gd.load_dataset()} <= catalogue


def test_section_rows_and_look_alike_pairs(tmp_path):
    path = tmp_path / "set.yaml"
    path.write_text("objects:\n"
                    "  - {name: A, origin: 'type pick: box', label: Box, flags: [package], note: ''}\n"
                    "  - {name: C, origin: added by hand, label: Cup, flags: [], note: ''}\n"
                    "  - {name: B, origin: added by hand, label: Bag, flags: [soft], note: 'Fabric.'}\n")
    shapes = tmp_path / "shapes.npz"  # A-B close but sides differ by 12 mm; A-C close and alike; B-C far
    np.savez(shapes, names=np.array(["A", "B", "C", "D"]), i=np.array([0, 0, 1, 2]), j=np.array([1, 2, 2, 3]),
             chamfer_mm=np.array([1.0, 2.5, 9.0, 0.5]), gap_mm=np.array([12.0, 3.0, 1.0, 1.0]))
    page = [{"name": n} for n in "DCBA"]
    s = gd.dataset_section(page, shapes, path)
    assert [(r["name"], r["index"]) for r in s["rows"]] == [("A", 3), ("C", 1), ("B", 2)]
    assert s["pairs"] == [{"a": 0, "b": 1, "chamfer_mm": 2.5, "gap_mm": 3.0}]
    with pytest.raises(ValueError, match="not in the GSO catalogue"):
        gd.dataset_section(page[:2], shapes, path)


def test_bad_definition_raises(tmp_path):
    path = tmp_path / "set.yaml"
    path.write_text("objects:\n  - {name: A, origin: picked, label: A, flags: [], note: ''}\n")
    with pytest.raises(ValueError, match="unknown flag or origin"):
        gd.load_dataset(path)
    path.write_text("objects:\n  - {name: A, origin: added by hand, label: A, flags: [], note: ''}\n"
                    "  - {name: A, origin: added by hand, label: A, flags: [], note: ''}\n")
    with pytest.raises(ValueError, match="twice"):
        gd.load_dataset(path)
