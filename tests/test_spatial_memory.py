"""Tests of the v19 spatial memory (`tacfind/envs/spatial_memory.py`) on hand-made trajectories with a stand-in env (no
simulator): cells, visited / contact / conf_max / rejected channels, reset per world, batch independence, the actor
block's layout and the bound of the exploration bonus; the options clean_map (no carry paint) and dwell (the
contact-dwell bonus and its bound), off by default."""

from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

from tacfind.envs.spatial_memory import SpatialMemory, width

CFG = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs" / "policy" / "memory.yaml").memory
ZONE = SimpleNamespace(center=[-0.625, -0.05], size=[0.45, 0.60])  # grid: x -0.90..-0.35, y -0.40..0.30 (+5 cm)


class FakeEnv:
    """The few `BinEnv` fields the memory reads; pads placed by hand."""

    def __init__(self, n: int = 3):
        self.n, self.device, self.table_z, self.max_steps = n, torch.device("cpu"), 0.0, 400
        self.cfg = SimpleNamespace(zone=ZONE, timestep=0.002, substeps=25, timeout=20.0)
        self.t, self.ep_limit = torch.zeros(n, dtype=torch.long), torch.full((n,), 400)
        self.tactile = SimpleNamespace(pad_geom=torch.arange(5))
        self.sim = SimpleNamespace(geom_xpos=torch.zeros(n, 5, 3))

    def place(self, w: int, x: float, y: float, z: float) -> None:
        """All five pads of world w at (x, y, z) +- 1 cm."""
        self.sim.geom_xpos[w] = torch.tensor([x, y, z]) + 0.01 * torch.tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0],
                                                                                 [0, -1, 0], [0, 0, 0.0]])


def obs(env: FakeEnv, valid=None, first=None) -> dict:
    """Observation with pad contacts `valid` (N, 5) at the pads' own positions."""
    valid = torch.zeros(env.n, 5, dtype=torch.bool) if valid is None else valid
    pts = torch.cat([env.sim.geom_xpos, torch.zeros(env.n, 5, 4)], -1)
    return {"pts": pts, "pts_valid": valid, "first": torch.zeros(env.n, dtype=torch.bool) if first is None else first}


def cell(mem, x, y) -> int:
    return int(mem.cell_of(torch.tensor([x, y]))[0])


def test_cells_visited_contact_and_conf_max():
    env = FakeEnv()
    mem = SpatialMemory(env, CFG)
    assert width(8) == 327 and mem.cell_of(torch.tensor([-0.899, -0.399]))[0] == 0
    assert cell(mem, -0.36, 0.29) == 63 and not mem.cell_of(torch.tensor([-0.2, 0.0]))[1]  # outside: no cell
    env.place(0, -0.6, 0.0, 0.03)   # low: searched
    env.place(1, -0.6, 0.0, 0.20)   # high: not searched
    env.place(2, -0.2, 0.0, 0.01)   # outside the grid
    valid = torch.zeros(3, 5, dtype=torch.bool)
    valid[0, 1] = True
    mem.observe(obs(env, valid))
    c = cell(mem, -0.6, 0.0)
    assert mem.visited[0].nonzero().flatten().tolist() == [c] and not mem.visited[1:].any()
    assert mem.new_cells.tolist() == [1, 0, 0]
    assert mem.contact[0].nonzero().flatten().tolist() == [cell(mem, -0.61, 0.0)] and not mem.contact[1:].any()
    mem.feel(torch.arange(3), torch.tensor([0.7, 0.9, 0.9]))
    assert mem.conf[0].max() == 0.7 and mem.conf[1:].max() == 0  # no contact: no confidence stored
    mem.feel(torch.tensor([0]), torch.tensor([0.4]))  # a lower one never lowers the max; repeats change nothing
    mem.feel(torch.tensor([0]), torch.tensor([0.7]))
    assert mem.conf[0].max() == 0.7 and (mem.conf[0] > 0).sum() == 1
    mem.observe(obs(env, valid))  # same place again: not new
    assert mem.new_cells[0] == 0


def test_rejected_after_lift_and_set_down():
    env = FakeEnv(2)
    mem = SpatialMemory(env, CFG)
    pinch = torch.zeros(2, 5, dtype=torch.bool)
    pinch[:, [0, 1]] = True
    for z in (0.05, 0.06, 0.09, 0.10):  # world 0 rises 5 cm while pinching, world 1 stays
        env.place(0, -0.5, 0.1, z)
        env.place(1, -0.7, -0.2, 0.05)
        mem.observe(obs(env, pinch))
    assert mem.carried.tolist() == [True, False]
    env.place(0, -0.5, 0.1, 0.05)
    env.place(1, -0.7, -0.2, 0.05)
    mem.observe(obs(env))  # both open the hand
    assert mem.rejected[0].nonzero().flatten().tolist() == [cell(mem, -0.5, 0.1)] and not mem.rejected[1].any()
    assert not mem.carried.any()


def test_reset_per_world_and_batch_independence():
    env = FakeEnv()
    mem = SpatialMemory(env, CFG)
    valid = torch.ones(3, 5, dtype=torch.bool)
    for w, x in enumerate((-0.8, -0.6, -0.4)):
        env.place(w, x, 0.0, 0.02)
    mem.observe(obs(env, valid))
    mem.feel(torch.arange(3), torch.tensor([0.2, 0.5, 0.8]))
    before = mem.view(torch.arange(3))
    env.place(1, -0.6, 0.25, 0.02)  # world 1 moves and feels more; worlds 0 and 2 restart their episode
    first = torch.tensor([True, False, True])
    mem.observe(obs(env, valid, first))
    mem.feel(torch.tensor([1]), torch.tensor([0.9]))
    after = mem.view(torch.arange(3))
    g2 = 64
    assert mem.visited[1].sum() == 2 and mem.conf[1].max() == 0.9
    assert mem.visited[0].sum() == 1 and mem.conf[0].max() == 0  # cleared, then this observation's visit only
    assert torch.equal(after[0, :g2], before[0, :g2]) and torch.equal(after[2, :g2], before[2, :g2])
    assert torch.equal(after[1, :g2], mem.visited[1].float()) and mem.visited[1, cell(mem, -0.6, 0.0)]


def test_view_layout_and_offset():
    env = FakeEnv(1)
    mem = SpatialMemory(env, CFG)
    env.place(0, -0.8, -0.3, 0.02)
    valid = torch.ones(1, 5, dtype=torch.bool)
    mem.observe(obs(env, valid))
    mem.feel(torch.tensor([0]), torch.tensor([0.6]))
    env.place(0, -0.4, 0.2, 0.2)
    env.t[0] = 100
    mem.observe(obs(env))
    v = mem.view(torch.tensor([0]))[0]
    assert v.shape == (327,)
    g2 = 64
    best = int(mem.conf[0].argmax())
    assert abs(v[2 * g2 + best] - 0.6) < 1e-6 and abs(v[4 * g2 + best] - 0.25) < 1e-6  # visited 5 s of 20 s ago
    assert (v[4 * g2:5 * g2] == 1).sum() == g2 - 1  # never visited: age 1
    hand_x, hand_y, best_conf, dx, dy, frac, left = v[5 * g2:].tolist()
    assert abs(best_conf - 0.6) < 1e-6 and dx < 0 and dy < 0 and abs(frac - 1 / g2) < 1e-6 and abs(left - 0.75) < 1e-6
    assert abs(hand_x - (-0.4 + 0.625) / 0.275) < 0.05 and abs(hand_y - (0.2 + 0.05) / 0.35) < 0.05


def opts(**kw):
    """The memory config with options set."""
    return OmegaConf.merge(CFG, kw)


def test_defaults_are_v19():
    """Options off by default; the trainer's reward term is then the new-cell bonus itself (v19 / v20 reproduce)."""
    assert not CFG.clean_map and not CFG.dwell
    env, envb = FakeEnv(1), FakeEnv(1)
    mem, ref = SpatialMemory(env, CFG), SpatialMemory(envb, CFG)
    no = torch.zeros(1, dtype=torch.bool)
    for x in (-0.8, -0.6, -0.4):
        env.place(0, x, 0.0, 0.02)
        envb.place(0, x, 0.0, 0.02)
        mem.observe(obs(env))
        ref.observe(obs(envb))
        terms = mem.reward(no, no)
        assert list(terms) == ["r/mem_cell"] and torch.equal(terms["r/mem_cell"], ref.bonus(no, no))


def carry(clean: bool):
    """World 0 pinches an object at (-0.5, 0.1), lifts it 4 cm, carries it to (-0.72, -0.2) at a confidence of 0.8
    and lets go there."""
    env = FakeEnv(1)
    mem = SpatialMemory(env, opts(clean_map=clean))
    pinch = torch.zeros(1, 5, dtype=torch.bool)
    pinch[:, [0, 1]] = True
    for i, z in enumerate((0.05, 0.06, 0.09)):
        env.place(0, -0.5, 0.1, z)
        mem.observe(obs(env, pinch))
        mem.feel(torch.tensor([0]), torch.tensor([0.3 if i < 2 else 0.6]))
    assert mem.carried.all()
    for x, y in ((-0.6, -0.03), (-0.72, -0.2)):  # the carry path, held at 10 cm
        env.place(0, x, y, 0.10)
        mem.observe(obs(env, pinch))
        mem.feel(torch.tensor([0]), torch.tensor([0.8]))
    env.place(0, -0.72, -0.2, 0.05)
    mem.observe(obs(env))  # the hand opens: the carry ends
    return mem, cell(mem, -0.5, 0.1), cell(mem, -0.72, -0.2), cell(mem, -0.6, -0.03)


def test_clean_map_leaves_no_carry_trail():
    """Clean: contact only where the pinch began, the carry's best confidence (0.8) and `rejected` there, nothing on
    the path or at the set-down. Default (v19): the path and the set-down are painted, `rejected` at the set-down."""
    mem, start, down, path = carry(True)
    assert mem.contact[0].nonzero().flatten().tolist() == [start]
    assert abs(float(mem.conf[0, start]) - 0.8) < 1e-6 and mem.conf[0, down] == 0 and mem.conf[0, path] == 0
    assert mem.rejected[0].nonzero().flatten().tolist() == [start] and mem.carry_conf[0] == 0
    old, start, down, path = carry(False)
    assert old.contact[0, [start, path, down]].all() and abs(float(old.conf[0, down]) - 0.8) < 1e-6
    assert old.rejected[0].nonzero().flatten().tolist() == [down]
    assert set(mem.state(slice(None))) == set(old.state(slice(None)))  # the video inset reads the same channels


def test_dwell_window_carry_and_held():
    """0.01 per step on a fresh cell for its 1.5 s window (30 steps): 40 steps on one cell pay 0.30 (world 0). None
    while carrying (world 1), none once the target was held (world 2). A rejected cell pays nothing."""
    env = FakeEnv(3)
    mem = SpatialMemory(env, opts(clean_map=True, dwell=True))
    touch, pinch, no = torch.zeros(3, 5, dtype=torch.bool), torch.zeros(3, 5, dtype=torch.bool), torch.zeros(3).bool()
    touch[0, 1] = pinch[1, [0, 1]] = pinch[2, [0, 1]] = True
    total = torch.zeros(3)
    for i in range(40):
        env.place(0, -0.6, 0.0, 0.03)
        env.place(1, -0.5, 0.1, 0.05 + 0.01 * min(i, 6))  # lifted 4 cm by step 4, then carried
        env.place(2, -0.4, -0.2, 0.03)
        mem.observe(obs(env, touch | pinch))
        terms = mem.reward(torch.tensor([False, False, i == 0]), no)
        assert list(terms) == ["r/mem_dwell"]
        total += terms["r/mem_dwell"]
    assert abs(float(total[0]) - 0.30) < 1e-5 and abs(float(total[1]) - 0.04) < 1e-5 and total[2] == 0
    env.place(1, -0.5, 0.1, 0.05)
    mem.observe(obs(env))  # world 1 lets go: its pinch cell is rejected
    env.place(1, -0.5, 0.1, 0.03)
    mem.observe(obs(env, touch.roll(1, 0)))  # world 1 touches that cell again: no pay
    assert mem.rejected[1, cell(mem, -0.5, 0.1)] and mem.reward(no, no)["r/mem_dwell"][1] == 0


def test_dwell_bonus_is_bounded():
    """Hand calculation: 30 steps x 0.01 = 0.30 per cell, 64 cells = 19.2 > dwell_cap 1.0, so an episode pays at most
    1.0 (< 5 = |wrong pick| < 10 = success); nothing on the step that ends the episode."""
    c = opts(clean_map=True, dwell=True)
    env = FakeEnv(2)
    mem = SpatialMemory(env, c)
    touch, no, total = torch.ones(2, 5, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), torch.zeros(2)
    touch[:, 0] = False  # no pinch: never a carry
    for i in range(8):
        for j in range(8):
            for _ in range(30):
                for w in range(2):
                    env.place(w, -0.9 + 0.069 * (i + 0.5), -0.40 + 0.0875 * (j + 0.5), 0.02)
                mem.observe(obs(env, touch))
                total += mem.reward(no, torch.tensor([False, i == j == 0]))["r/mem_dwell"]
    assert abs(float(total[0]) - c.dwell_cap) < 1e-5 and abs(float(total[1]) - c.dwell_cap) < 1e-5
    assert c.dwell_cap < 5.0 and c.w_dwell * round(c.dwell_window / 0.05) * 64 > c.dwell_cap


def test_bonus_is_bounded_and_stops_once_the_target_is_held():
    """Hand calculation: w_cell 0.03 x 64 cells = 1.92 > cell_cap 0.6, so an episode pays at most 0.6 (< +10 success,
    < 5 = |wrong pick|); nothing after the target was held or on the step that ends the episode."""
    env = FakeEnv(3)
    mem = SpatialMemory(env, CFG)
    no, total = torch.zeros(3, dtype=torch.bool), torch.zeros(3)
    held = torch.tensor([False, True, False])
    done = torch.tensor([False, False, True])
    for i in range(8):
        for j in range(8):
            for w in range(3):
                env.place(w, -0.9 + 0.069 * (i + 0.5), -0.40 + 0.0875 * (j + 0.5), 0.02)
            mem.observe(obs(env))
            total += mem.bonus(held if i == j == 0 else no, done if i == j == 0 else no)
    assert mem.visited[0].all() and abs(float(total[0]) - CFG.cell_cap) < 1e-5
    assert total[1] == 0  # held at the first step: never paid
    assert abs(float(total[2]) - CFG.cell_cap) < 1e-5  # the first step (episode end) unpaid, then the cap
    assert CFG.cell_cap < 10.0 and CFG.w_cell * 64 > CFG.cell_cap
