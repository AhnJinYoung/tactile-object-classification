"""The train / zero-shot split of the GSO dataset (`tacfind/envs/gso_split.py`) is the lockfile in `gso67.yaml`."""

import yaml

from tacfind.envs.gso import DEFINITION, names
from tacfind.envs.gso_split import PAGE, draw, inputs


def block() -> dict:
    return yaml.safe_load(DEFINITION.read_text())["split"]


def test_lockfile_regenerates_from_its_seed_and_inputs():
    s, objects = block(), names()
    assert draw(objects, s["hand_size"], s["pairs"], s["n_zero_shot"], s["seed"]) == s["zero_shot"]
    assert s["train"] == [o for o in objects if o not in s["zero_shot"]]
    assert len(s["zero_shot"]) == 17 and len(s["train"]) == 50


def test_split_is_stratified_and_separates_every_look_alike_pair():
    s = block()
    zero = set(s["zero_shot"])
    assert len(s["hand_size"]) == 16 and len(zero & set(s["hand_size"])) == round(17 * 16 / 67)
    assert s["pairs"] and all((a in zero) != (b in zero) for a, b in s["pairs"])
    cartridge, sponge, drive = "Beetle_Adventure_Racing_Nintendo_64", "Big_O_Sponges_Assorted_Cellulose_12_pack", \
        "Seagate_1TB_Backup_Plus_portable_drive_for_Mac"
    assert (sponge in zero) == (drive in zero) != (cartridge in zero)  # sponge - drive (gap 12.1 mm) is no pair


def test_inputs_match_the_page_files():
    import pytest
    if not (PAGE / "gso.json").is_file() or not (PAGE / "shapes.npz").is_file():
        pytest.skip("report page GSO files missing (runs/dev/gso)")
    s = block()
    assert list(inputs(names(), PAGE)) == [s["hand_size"], s["pairs"]]
