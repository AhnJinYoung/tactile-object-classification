"""Grab / carried definitions (tacfind/envs/grab.py) and the carried lift reward of the collect task."""

import torch
from test_collect import fake_env, make, reading

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.grab import contact_state, opposed

# geoms: 0 table, 1-3 objects 0-2, 4-6 hand parts 0-2, 7 an arm link
OBJ = torch.tensor([-1, 0, 1, 2, -1, -1, -1, -1])
PART = torch.tensor([-1, -1, -1, -1, 0, 1, 2, -1])


def contacts(rows: list[tuple[int, int, list[float], float]]) -> dict:
    """World-0 contact list from (geom0, geom1, normal geom0 -> geom1, normal force N), plus an invalid padding row."""
    rows = rows + [(4, 3, [0.0, 0.0, 1.0], 50.0)]  # padding: must be ignored
    frame = torch.zeros(len(rows), 3, 3)
    frame[:, 0] = torch.tensor([r[2] for r in rows])
    return {"world": torch.zeros(len(rows), dtype=torch.long), "geom": torch.tensor([r[:2] for r in rows]),
            "frame": frame, "force": torch.tensor([[r[3], 0.0, 0.0] for r in rows]),
            "valid": torch.arange(len(rows)) < len(rows) - 1}


def state(rows):
    return contact_state(contacts(rows), OBJ, torch.arange(3)[None], PART, 3, 3)


HAND_ON = {0: (4, 1, [1.0, 0, 0], 2.0), 1: (4, 2, [1.0, 0, 0], 2.0), 2: (5, 3, [1.0, 0, 0], 2.0)}


def test_carried_means_the_hand_and_nothing_else():
    on_table = [(1, 0, [0, 0, -1.0], 3.0)]
    assert state(on_table + [HAND_ON[0]])[0][0].tolist() == [False, False, False]  # touched but on the table
    assert state([HAND_ON[2]])[0][0].tolist() == [False, False, True]  # in the hand only
    assert not state([HAND_ON[2], (3, 7, [1.0, 0, 0], 1.0)])[0][0, 2]  # also on an arm link
    # object 0 in the hand leans on object 1, which the hand does not touch (it rests on the table): neither carried
    assert state([HAND_ON[0], (1, 2, [1.0, 0, 0], 1.0), (2, 0, [0, 0, -1.0], 1.0)])[0][0].tolist() == [False] * 3
    # objects 0 and 1 squeezed together in the hand: both carried
    assert state([HAND_ON[0], HAND_ON[1], (1, 2, [1.0, 0, 0], 1.0)])[0][0].tolist() == [True, True, False]


def test_opposition_needs_the_angle_and_the_pads():
    _, touched, normal = state([(4, 3, [1.0, 0, 0], 2.0), (3, 5, [1.0, 0, 0], 2.0)])  # +x and -x on object 2
    assert torch.allclose(normal[0, 2, :2], torch.tensor([[2.0, 0, 0], [-2.0, 0, 0]]))
    both, one = torch.tensor([True, True, False]), torch.tensor([True, False, False])
    assert opposed(touched, normal, both, 120.0, 2)[0].tolist() == [False, False, True]
    assert opposed(touched, normal, one, 120.0, 1)[0, 2] and not opposed(touched, normal, one, 120.0, 2)[0, 2]
    _, touched, normal = state([(4, 3, [1.0, 0, 0], 2.0), (5, 3, [0, 1.0, 0], 2.0)])  # 90 deg apart
    assert not opposed(touched, normal, both, 120.0, 0).any()


class StubGrab:
    """Grab whose carried condition is given (the contact list is tested above): counts it like `Grab`."""

    mode = "pinch"

    def __init__(self, carried: torch.Tensor):
        self.carried, self.count = carried, {"carried": torch.zeros(carried.shape, dtype=torch.long)}

    def reset(self, mask):
        pass

    def __call__(self, touch, h, force):
        self.count["carried"] = torch.where(self.carried, self.count["carried"] + 1, 0)
        return {"pinch": torch.zeros_like(self.carried)}


def test_carried_lift_reward_sqrt_without_grab_delay():
    env = fake_env()
    for k, v in dict(w_lift=5.0, lift_mode="carried", lift_shape="sqrt", carried_steps=2, carried_clearance=0.003,
                     w_grab=0.0, w_sense=0.0).items():
        setattr(env.cfg.collect, k, v)
    task = make(env)
    task.grab = StubGrab(torch.tensor([[True, False, False], [False, False, False]]))  # world 0 carries slot 0
    a, no = torch.zeros(2, 28), torch.zeros(2, dtype=torch.bool)
    pay = []
    for h in (0.01, 0.01, 0.002, 0.01, 0.01, 0.04, 0.1):
        info = {"height": torch.tensor([[h, 0.0, 0.0], [h, 0.0, 0.0]]), "timeout": no}
        pay.append(round(task(reading({}), info, a, a)[2]["r/lift"][0].item(), 4))
    assert pay[0] == 0 and pay[1] == round(5 * 0.1 ** 0.5, 4)  # 2-step debounce, then 5 x sqrt(1 cm / 10 cm)
    assert pay[2] == 0  # below the 3 mm clearance (the count goes on: the object is still carried)
    assert pay[3] == pay[4] < pay[5] < pay[6] == 5.0


def test_nothing_is_carried_at_rest(cfg):
    """A real env with the v5 lift: no object counts as carried at reset or while the hand holds still."""
    cfg.task = "collect"
    for k, v in dict(w_lift=5.0, lift_mode="carried", lift_shape="sqrt", grab_mode="opposed").items():
        setattr(cfg.collect, k, v)
    env = BinEnv(cfg, 3, history=10, device="cpu", seed=0)
    env.reset()
    for _ in range(8):
        _, reward, _, info = env.step(torch.zeros(3, 28))
        assert (info["r/lift"] == 0).all() and not info["m/lifted_frac"].any() and not info["success"].any()
        assert {"m/held_pinch_frac", "m/held_carried_frac", "m/held_opposed_frac"} <= set(info)
        assert not info["m/held_carried_frac"].any()
    assert env.task.grab.count["carried"].sum() == 0 and env.task.grab.is_pad.sum() == 5
    env.sim.pool.shutdown()
