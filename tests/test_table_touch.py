"""Pad contacts that are probably the table (tacfind/envs/table_touch.py): only heights and normals, no simulator."""

from types import SimpleNamespace

import pytest
import torch

from tacfind.envs.table_touch import TableTouch

UP, SIDE = [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]


def make(n: int = 1) -> TableTouch:
    tactile = SimpleNamespace(pad_geom=torch.arange(5))
    return TableTouch(SimpleNamespace(n=n, device="cpu", tactile=tactile, sim=SimpleNamespace(geom_xpos=None)))


def look(tt, pads: float, contacts: dict, first=False, table: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """flag, rise (5,) with every pad centre `pads` m and the contacts {pad: (height m, normal)} above the table."""
    tt.env.sim.geom_xpos = torch.full((1, 5, 3), pads + table)
    r = {"valid": torch.zeros(1, 5, dtype=torch.bool), "point_base": torch.zeros(1, 5, 3),
         "normal_base": torch.zeros(1, 5, 3)}
    for k, (z, normal) in contacts.items():
        r["valid"][0, k], r["point_base"][0, k, 2], r["normal_base"][0, k] = True, z + table, torch.tensor(normal)
    return tt(r, torch.tensor([first]))[0].split(5)


@pytest.mark.parametrize("table", [0.0, -0.5, 0.5])  # a constant height changes nothing
def test_table_top_and_side(table):
    tt = make()
    flag, rise = look(tt, 0.06, {}, first=True, table=table)
    assert (flag == 0).all() and (rise == 0).all()
    tilted = [0.6, 0.0, 0.8]  # 37 deg from vertical
    flag, rise = look(tt, 0.01, {0: (0.0, UP), 1: (0.05, UP), 2: (0.03, SIDE), 3: (0.004, SIDE), 4: (0.0, tilted)},
                      table=table)
    assert flag.tolist() == [1, 0, 0, 0, 0]  # the table; on top of a 5 cm object; its side, high and low; an edge
    assert torch.allclose(rise, torch.tensor([0.0, 2.5, 1.5, 0.2, 0.0]), atol=1e-4)
    assert look(tt, 0.2, {1: (0.10, UP)}, table=table)[1][1] == 3.0  # clamped


def test_reference_falls_and_resets():
    tt = make()
    look(tt, 0.30, {}, first=True)
    assert look(tt, 0.07, {1: (0.05, UP)})[0][1] == 1  # nothing lower known yet: could be the table
    look(tt, 0.02, {})  # a pad centre without contact lowers it too
    assert torch.allclose(tt.ref, torch.tensor([0.02]))
    flag, rise = look(tt, 0.07, {1: (0.05, UP)})
    assert flag[1] == 0 and torch.allclose(rise[1], torch.tensor(1.5), atol=1e-4)
    look(tt, 0.2, {})
    assert torch.allclose(tt.ref, torch.tensor([0.02]))  # never rises within an episode ...
    look(tt, 0.2, {}, first=True)
    assert torch.allclose(tt.ref, torch.tensor([0.2]))  # ... and starts anew with the next
