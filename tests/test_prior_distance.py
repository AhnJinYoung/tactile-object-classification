"""Distance of hand poses to the nearest human pose (diagnostics/prior_distance.py), on synthetic poses."""

import pytest
import torch

from tacfind.diagnostics.prior_distance import examples, nearest, queries, summary
from tacfind.human.hand_code import HandCode
from tacfind.human.retarget import TIPS, HandFK, hand_model


@pytest.fixture(scope="module")
def fk():
    return HandFK(hand_model()[0])


def uniform(fk: HandFK, n: int, seed: int) -> torch.Tensor:
    """(n, 22) angles within the joint limits, rad."""
    return fk.lo + torch.rand(n, 22, generator=torch.Generator().manual_seed(seed)) * (fk.hi - fk.lo)


def test_nearest_matches_brute_force(fk):
    q, ref = uniform(fk, 7, 0), uniform(fk, 40, 1)
    a, b = (fk.points(x)[0][:, list(TIPS)] for x in (q, ref))
    d = 1e3 * (a[:, None] - b[None]).norm(dim=-1)  # (7, 40, 5) mm
    r = nearest(q, ref, fk, chunk=3)
    assert torch.equal(r["index"], d.mean(-1).argmin(1))
    assert torch.allclose(r["tip"], d.mean(-1).amin(1), atol=1e-3)
    assert torch.allclose(r["finger"].mean(1), r["tip"], atol=1e-3)
    assert torch.allclose(r["rms"], (q[:, None] - ref[None]).square().mean(-1).sqrt().amin(1), atol=1e-5)


def test_poses_of_the_reference_have_distance_zero(fk):
    ref = uniform(fk, 30, 2)
    r = nearest(ref[5:9], ref, fk)
    assert r["index"].tolist() == [5, 6, 7, 8] and r["tip"].max() == 0 and r["rms"].max() == 0
    assert summary(r)["share_within_10mm"] == 1


def test_query_groups(fk):
    ref, new = uniform(fk, 30, 3), uniform(fk, 12, 4)
    code = HandCode(fk.lo, fk.hi, fk.names)
    g = queries(code, ref, new, 20, torch.Generator().manual_seed(0))
    assert {k: len(q) for k, q in g.items()} == {"normal": 20, "reach": 20, "new people": 12, "shuffled": 20, "any": 20}
    assert all(((q >= fk.lo) & (q <= fk.hi)).all() for q in g.values())
    assert (g["shuffled"][:, None] == ref[None]).any(1).all()  # every angle is one of that joint's human angles
    assert not (g["shuffled"][:, None] == ref[None]).all(-1).any()  # but no pose is a human pose


def test_examples_are_ordered_and_end_at_the_largest(fk):
    r = nearest(uniform(fk, 50, 5), uniform(fk, 30, 6), fk)
    e = [x["tip_mm"] for x in examples("normal", r)]
    assert e == sorted(e) and e[-1] == pytest.approx(float(r["tip"].max()), abs=0.01)
