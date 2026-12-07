"""Spatial memory of the v19 actor (`policy=memory`): a G x G grid fixed to the table (base frame) that records, per
world and episode, where the hand has searched, where it felt objects, the frozen matcher's highest confidence there
and where it set a lifted object down again; plus a small exploration bonus for each newly searched cell.

Non-privileged: built only from the robot's own signals - the fingertip pad positions (forward kinematics), the pads'
contact flags and points (`obs["pts"]`, `obs["pts_valid"]`), its episode clock and the frozen matcher's confidence
(`feel`). No object pose or identity enters it. Only the bonus's switch-off reads the reward's target-held flag (a
training signal, never an actor input).

Sits in the trainer: `observe` with every stored observation (`Trainer._store_obs`; a world's first observation
clears it), `feel` with the confidence of the same observation before the actor acts (`Trainer._act`; a max, so a
repeated call changes nothing), `view` -> the actor's input block (stored per rollout step: the PPO update reads
exactly what the actor saw). Grid: the object zone plus 5 cm on each side (env `zone`) in G x G cells, cell (i, j)
with i along x, j along y; points outside it mark no cell (the hand's own position is still given, unclamped).
Own lift state: a pinch (thumb pad and another pad in contact) whose pads rose `lift_rise` above where it began is a
carry; it lasts while any pad still touches. A carry that ends without the episode ending is a set-down (or a drop):
the cell under the hand becomes `rejected`.

Options (both off by default: v19 / v20 as trained). `clean_map`: contact and conf_max are painted only while no carry
is going on, so a carried object leaves no trail; when a carry ends, its highest confidence is written to the cell
where its pinch began and that cell (not the one under the set-down) becomes `rejected`. `dwell`: the new-cell bonus is
replaced by a contact-dwell bonus - `w_dwell` per step in which a pad touches an object, not carrying, in a cell that is
not `rejected` and has been touched for less than `dwell_window` s in the episode (the matcher's 1.5 s confidence
window; a cell stands in for "an object": only the robot's own contacts and this grid are used), at most `dwell_cap`
per episode, none once the target was held.
"""

import torch
import torch.nn.functional as F

CHANNELS = ("visited", "contact", "conf_max", "rejected", "age")  # per cell, in this order
SCALARS = ("hand_x", "hand_y", "best_conf", "best_dx", "best_dy", "visited_frac", "time_left")


def width(grid: int) -> int:
    """Values of the actor's memory block for a G x G grid: 5 G^2 + 7 (327 for G = 8)."""
    return len(CHANNELS) * grid * grid + len(SCALARS)


class SpatialMemory:
    """Per-world grid memory of one episode, on the env device.

    Args:
        env: the `BinEnv` (zone, table, clock, sim, tactile pads).
        cfg: `policy.memory` (grid, visit_height m, lift_rise m, w_cell, cell_cap; options clean_map, dwell,
            w_dwell, dwell_window s, dwell_cap).
    """

    def __init__(self, env, cfg):
        n, dev, g = env.n, env.device, cfg.grid
        self.env, self.cfg, self.g, self.dt = env, cfg, g, env.cfg.timestep * env.cfg.substeps
        size = torch.tensor(env.cfg.zone.size, dtype=torch.float32, device=dev) + 0.1
        self.centre, self.half = torch.tensor(env.cfg.zone.center, dtype=torch.float32, device=dev), size / 2
        self.cell = size / g  # (2,) m
        z = lambda *s, dt=torch.bool: torch.zeros(n, *s, dtype=dt, device=dev)  # noqa: E731
        self.visited, self.contact, self.rejected = z(g * g), z(g * g), z(g * g)
        self.conf, self.last = z(g * g, dt=torch.float32), z(g * g, dt=torch.long)  # last: env step of the last visit
        self.hand = z(2, dt=torch.float32)  # mean pad xy, base frame, m
        self.touch_idx, self.touch_ok = z(5, dt=torch.long), z(5)  # cell of each pad's contact point now
        self.pinch, self.carried, self.grasp_z = z(), z(), z(dt=torch.float32)
        self.new_cells, self.paid, self.held = z(dt=torch.long), z(dt=torch.float32), z()
        self.clean, self.dwell = bool(cfg.get("clean_map", False)), bool(cfg.get("dwell", False))
        self.grasp_cell, self.grasp_ok, self.carry_conf = z(dt=torch.long), z(), z(dt=torch.float32)  # clean_map
        self.touched_steps, self.dwelling = z(g * g, dt=torch.long), z()  # dwell: contact steps per cell, paid now
        self.window = round(cfg.get("dwell_window", 1.5) / self.dt) if self.dwell else 0  # steps

    def cell_of(self, xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Flat cell index (0 outside) and inside-the-grid flag of base-frame points (..., 2)."""
        ij = ((xy - self.centre + self.half) / self.cell).floor().long()
        ok = ((ij >= 0) & (ij < self.g)).all(-1)
        return torch.where(ok, ij[..., 0] * self.g + ij[..., 1], 0), ok

    def _clear(self, mask: torch.Tensor) -> None:
        for name in ("visited", "contact", "rejected", "conf", "last", "pinch", "carried", "grasp_z", "paid", "held",
                     "grasp_ok", "carry_conf", "touched_steps"):
            v = getattr(self, name)
            setattr(self, name, torch.where(mask.view(-1, *[1] * (v.dim() - 1)), torch.zeros_like(v), v))

    def observe(self, obs: dict) -> None:
        """Update with a new observation of every world (the env holds its state). Sets `new_cells` (N,)."""
        env, g2 = self.env, self.g * self.g
        self._clear(obs["first"])
        pads = env.sim.geom_xpos[:, env.tactile.pad_geom]  # (N, 5, 3) forward kinematics, base frame
        self.hand = pads[..., :2].mean(1)
        hand_idx, hand_ok = self.cell_of(self.hand)
        here = F.one_hot(hand_idx, g2).bool() & hand_ok[:, None]  # (N, G^2)
        visit = here & (pads[..., 2].amin(1) < env.table_z + self.cfg.visit_height)[:, None]
        self.new_cells = (visit & ~self.visited).sum(1)
        self.visited |= visit
        self.last = torch.where(visit, env.t[:, None], self.last)
        valid = obs["pts_valid"]  # (N, 5) pad-object contacts only
        hand_z = pads[..., 2].mean(1)
        pinch = valid[:, 0] & valid[:, 1:].any(1)  # thumb pad and another pad
        start = pinch & ~self.pinch & ~self.carried
        self.grasp_z = torch.where(start, hand_z, self.grasp_z)
        carried = (pinch & (hand_z - self.grasp_z > self.cfg.lift_rise)) | (self.carried & valid.any(1))
        ended = self.carried & ~carried
        idx, ok = self.cell_of(obs["pts"][..., :2])
        self.touch_idx, self.touch_ok = idx, ok & valid & (~carried[:, None] if self.clean else True)
        touched = torch.zeros_like(self.touched_steps).scatter_add_(1, idx, self.touch_ok.long())  # (N, G^2)
        self.contact |= touched > 0
        if self.clean:  # a finished carry is judged where it began: its best confidence and `rejected` go there
            self.grasp_cell = torch.where(start, hand_idx, self.grasp_cell)
            self.grasp_ok = torch.where(start, hand_ok, self.grasp_ok)
            end = ended & self.grasp_ok
            self.conf = self.conf.scatter_reduce(1, self.grasp_cell[:, None], (self.carry_conf * end)[:, None], "amax")
            self.rejected |= F.one_hot(self.grasp_cell, g2).bool() & end[:, None]
            self.carry_conf = self.carry_conf * ~ended
        else:
            self.rejected |= here & ended[:, None]
        if self.dwell:  # a pad on a cell still inside its window and not rejected
            fresh = (touched > 0) & (self.touched_steps < self.window) & ~self.rejected
            self.dwelling = fresh.any(1)
            self.touched_steps += (touched > 0).long()
        self.pinch, self.carried = pinch, carried

    def feel(self, idx: torch.Tensor, conf: torch.Tensor) -> None:
        """Raise conf_max of the cells the pads of worlds `idx` (B,) touch now to the confidence (B,) in [0, 1]."""
        src = conf.float()[:, None] * self.touch_ok[idx]  # no contact: 0, which never raises a max
        self.conf[idx] = self.conf[idx].scatter_reduce(1, self.touch_idx[idx], src, "amax")
        if self.clean:  # during a carry: kept aside until it ends (`observe`)
            self.carry_conf[idx] = torch.maximum(self.carry_conf[idx], conf.float() * self.carried[idx])

    def best(self, idx) -> tuple[torch.Tensor, torch.Tensor]:
        """Highest conf_max (B,) and its flat cell (B,) of worlds `idx`."""
        return self.conf[idx].max(1)

    def view(self, idx: torch.Tensor) -> torch.Tensor:
        """The actor's memory block of worlds `idx` (B,): (B, 5 G^2 + 7), columns `CHANNELS` (each G^2, cell i * G + j)
        then `SCALARS`. age = time since the last visit / episode limit (1 = never); hand xy and the offset to the
        best cell in units of the grid's half size (0 when nothing was felt); time_left in [0, 1]."""
        env = self.env
        t, visited = env.t[idx], self.visited[idx]
        age = ((t[:, None] - self.last[idx]).float() * self.dt / env.cfg.timeout).clamp(0, 1)
        best_conf, best = self.best(idx)
        ij = torch.stack([best // self.g, best % self.g], -1).float()
        best_xy = self.centre - self.half + (ij + 0.5) * self.cell
        offset = (best_xy - self.hand[idx]) / self.half * (best_conf > 0)[:, None]
        left = ((env.ep_limit[idx] - t).float() / env.max_steps).clamp(0, 1)
        return torch.cat([visited.float(), self.contact[idx].float(), self.conf[idx], self.rejected[idx].float(),
                          torch.where(visited, age, 1.0), (self.hand[idx] - self.centre) / self.half,
                          best_conf[:, None], offset, visited.float().mean(1, keepdim=True), left[:, None]], 1)

    def bonus(self, hold_target: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Exploration bonus of the step just taken (after `observe` of its observation): `w_cell` per newly searched
        cell, at most `cell_cap` per episode, none once the target has been held in the episode or when it ended.

        Args:
            hold_target: (N,) bool, the target was carried in this step (reward-side flag). done: (N,) bool.
        Returns:
            (N,) float.
        """
        self.held |= hold_target & ~done  # a finished world's flag already belongs to its next episode
        room = (self.cfg.cell_cap - self.paid).clamp(min=0)
        pay = torch.minimum(self.cfg.w_cell * self.new_cells.float(), room) * ~(self.held | done)
        self.paid += pay
        return pay

    def dwell_bonus(self, hold_target: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Contact-dwell bonus of the step just taken (after `observe`): `w_dwell` when a pad touches a cell that is
        not rejected and still inside its `dwell_window` (never while carrying: those touches mark no cell under
        `clean_map`), at most `dwell_cap` per episode, none once the target has been held or when the episode ended.
        Bound: the cap (1.0 in `configs/experiment/find_dwell.yaml`) is below |wrong pick| 5 and the success's 10.

        Args:
            hold_target: (N,) bool, the target was carried in this step (reward-side flag). done: (N,) bool.
        Returns:
            (N,) float.
        """
        self.held |= hold_target & ~done
        room = (self.cfg.dwell_cap - self.paid).clamp(min=0)
        pay = torch.minimum(self.cfg.w_dwell * self.dwelling.float() * ~self.carried, room) * ~(self.held | done)
        self.paid += pay
        return pay

    def reward(self, hold_target: torch.Tensor, done: torch.Tensor) -> dict[str, torch.Tensor]:
        """The memory's reward term of the step: {"r/mem_dwell": ...} with `dwell`, else {"r/mem_cell": ...}."""
        if self.dwell:
            return {"r/mem_dwell": self.dwell_bonus(hold_target, done)}
        return {"r/mem_cell": self.bonus(hold_target, done)}

    def add_sums(self, s: dict, info: dict, done: torch.Tensor) -> None:
        """Add the finished episodes' memory statistics and the lifts at the best cell to the rollout sums `s` (before
        `observe` of the step's observation clears those worlds). Logged by `logger.rates` as `mem/...`."""
        add = lambda k, v: s.__setitem__(k, s.get(k, 0.0) + v)  # noqa: E731
        d, all_ = done.float(), slice(None)
        best_conf, best = self.best(all_)
        add("c/mem_n", d.sum())
        add("c/mem_visited", (self.visited.float().mean(1) * d).sum())
        add("c/mem_contact", (self.contact.sum(1) * d).sum())
        add("c/mem_rejected", (self.rejected.sum(1) * d).sum())
        add("c/mem_conf", (best_conf * d).sum())
        lift = info["f/lift_target"] | info["f/lift_distractor"]  # a carry starts in this step
        at_best = (self.touch_ok & (self.touch_idx == best[:, None])).any(1) & (best_conf > 0)
        add("c/mem_lift", lift.float().sum())
        add("c/mem_lift_best", (lift & at_best).float().sum())

    def state(self, rows) -> dict[str, torch.Tensor]:
        """Display state of worlds `rows` (slice or index tensor) for the video inset (`viz/memory_inset.py`)."""
        hand, ok = self.cell_of(self.hand[rows])
        return {"mem_visited": self.visited[rows], "mem_contact": self.contact[rows], "mem_conf": self.conf[rows],
                "mem_rejected": self.rejected[rows], "mem_hand": torch.where(ok, hand, -1)}
