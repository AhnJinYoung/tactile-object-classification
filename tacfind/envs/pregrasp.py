"""Pregrasp start states (reverse curriculum, `env.start.pregrasp`): episodes that begin with the tilted pre-pinch
hand already around an object, so "close, clamp, lift, hold" can be learnt before the search has to find it.

Built once at start-up on the env device by running the scripted explorer (`explorer.py`) with every cycle a pull
(the tilted thumb-index/middle pinch that the feasibility check clamps reliably). `capture: pre`: the state just
BEFORE it closes (hand at the planned pinch height around the aimed object, pre-pinch posture); `capture: touch`: the
first state of its close in which the thumb pad and another pad touch the aimed object (barely: the squeeze, the lift
and the hold are left to the policy). A state is kept when the hand presses into
neither the table (`max_table_depth`) nor an object (`max_object_depth`) and every object still rests on the table.
A state stores the robot joints, the slot objects' poses and which slots are filled; it belongs to its world's object
set (the slot bodies hold that set's objects). `BinEnv._reset` starts a world from a random state of its own set with
probability `p` (set by the trainer from the schedule), with Gaussian noise `noise` rad on the hand joints only (the
same noise on the arm moves the hand by ~2 cm at its 0.8 m lever: into the object or the table). The policy stays blind:
this only chooses start states.
Loose grasps (`loose.enabled`, needs `collect.grip`): the bank also keeps, once per cycle, a state in which the
explorer has just carried the aimed object to a height in `loose.height`. A share `loose.share` of the bank starts
begins there with the squeeze let go: the hand targets lead the joints by only a fraction (uniform in `loose.squeeze`,
negative = backing off) of the explorer's, without the joint noise, so the object slides or falls unless the policy
tightens and rearranges its fingers.
Grasp types (`types`, null = the tilted pinch only): every explorer cycle draws one of several grasps (pinch, whole
hand, tripod, ... each with its own hand postures, wrist tilt and goal), and a state is taken at the first step of its
close or hold at which the parts named in `need` all touch the aimed object. The hand is uncoupled while building. A
loose state then needs either a thumb squeeze or the type's parts on an object that touches nothing but the hand.
"""

import time
from collections.abc import Callable

import torch

from tacfind.envs.bin_env import plain
from tacfind.envs.clamp import part_contacts
from tacfind.envs.focus import weighted_pick
from tacfind.envs.grip import N_PARTS, part_of_geom

PARTS = ("thumb", "index", "middle", "ring", "pinky", "palm", "fingers", "thumb_pad", "finger_pad")  # names in `need`


class PregraspBank:
    """States (S, ...) on the env device sorted by object set, with per-set start / count."""

    def __init__(self, env, cfg):
        self.env, self.cfg, self.p = env, cfg, float(cfg.p_start)
        loose = getattr(cfg, "loose", None)
        self.loose = loose if loose is not None and loose.enabled else None
        types = getattr(cfg, "types", None)
        self.types = {k: g for k, g in vars(plain(types)).items() if g} if types else None  # {name: node}
        if self.types:
            assert cfg.capture == "touch" and all(set(g.need) <= set(PARTS) for g in self.types.values())
            self.need = torch.tensor([[p in g.need for p in PARTS] for g in self.types.values()], device=env.device)
            self.part = part_of_geom(env)

    def build(self, seed: int = 1, tick: Callable[[], None] = lambda: None) -> dict:
        """Collect the states (`cfg.steps` explorer steps on all worlds) and attach the bank to the env
        (`env.pregrasp`). seed: of the explorer's draws. tick: called at every step, so that a slow GPU's minutes of
        collecting do not look like a stalled run. Returns statistics for the run summary."""
        from tacfind.envs.explorer import CLOSE, HOLD, scripted
        env, cfg, t0 = self.env, self.cfg, time.time()
        ex_cfg = env.cfg.explorer
        saved = ex_cfg.p_pull, ex_cfg.pull_target
        ex_cfg.p_pull, ex_cfg.pull_target = 1.0, 0.0  # every cycle the tilted pinch, on any object
        ex = self.ex = scripted(env, seed=seed, grasps=self.types)
        ex_cfg.p_pull, ex_cfg.pull_target = saved
        coupling = env.cfg.hand.coupling, env.soft_hand
        if self.types:  # tripod and hook postures need independent fingers
            env.cfg.hand.coupling, env.soft_hand = "none", False
        keep, stats = [], {"candidates": 0, "table": 0, "object": 0, "moved": 0}
        env.pregrasp = None  # normal starts while collecting; the bank is attached at the end
        real, env.real = env.real, None  # the scripted grasp runs on the plain robot; only its lean is part of a state
        obs = env.reset()
        taken = torch.zeros(env.n, dtype=torch.bool, device=env.device)  # this cycle's state already taken
        taken_loose = torch.zeros_like(taken)
        for _ in range(cfg.steps):
            tick()
            action = ex.act(obs)
            closing = (ex.phase == CLOSE) & ex.pull
            taken &= ~((ex.phase == CLOSE) & (ex.timer == 0))
            needed = self._needed(ex) if self.types else None
            if self.types:
                cand = (closing | (ex.phase == HOLD) & ex.pull) & ~taken & needed
            elif getattr(cfg, "capture", "pre") == "touch":  # first step of the close with thumb pad + another pad on it
                rows = torch.arange(env.n, device=env.device)
                slot = env.obj_slot[rows, ex.aim].clamp(min=0)
                on = env.reading["slot_force"][rows, :, slot] > 0  # (N, 5)
                cand = closing & ~taken & on[:, 0] & on[:, 1:].any(1)
            else:  # this action starts closing: now is pre-close, the pads still open around the object
                cand = closing & (ex.timer == 0)
            taken |= cand
            if bool(cand.any()):
                ok = self._check(cand, stats)
                if bool(ok.any()):
                    keep.append(self._state(ok, ex))
            if self.loose:
                taken_loose &= ex.phase >= CLOSE  # a new cycle
                cand = self._carried(ex, needed) & ~taken_loose
                taken_loose |= cand
                ok = self._check(cand, stats, ex.aim)
                if bool(ok.any()):
                    keep.append(self._state(ok, ex, loose=True))
            obs, *_ = env.step(action)
        if env.task:
            env.task.take_counts()  # the build's episodes are not training episodes
        env.cfg.hand.coupling, env.soft_hand = coupling
        env.real = real
        if env.focus:
            env.focus.forget()
        env.pregrasp = self
        cat = {k: torch.cat([s[k] for s in keep]) for k in keep[0]} if keep else {}
        n_sets = len(env.object_sets)
        if not cat:
            self.count = torch.zeros(n_sets, dtype=torch.long, device=env.device)
            return stats | {"kept": 0, "seconds": time.time() - t0}
        if self.loose:  # loose states sorted behind all touch states, as sets n_sets .. 2 n_sets - 1
            key = cat["set"] + n_sets * cat["loose"]
            stats["kept_loose"] = int(cat["loose"].sum())
        else:
            key = cat["set"]
        order = key.argsort(stable=True)
        self.state = {k: v[order] for k, v in cat.items()}
        self.count = torch.bincount(key, minlength=n_sets * (2 if self.loose else 1))
        self.start = self.count.cumsum(0) - self.count
        per_obj = torch.bincount(self.state["aim_lib"], minlength=len(env.clouds))
        names = {i: env.split_objects[j].family for j, i in enumerate(env.lib_ids.tolist())}
        if self.loose:
            loose = torch.bincount(self.state["aim_lib"], self.state["loose"].float(), minlength=len(env.clouds))
            stats["per_object_loose"] = {names[i]: int(loose[i]) for i in names}
        if self.types:
            stats["per_object_type"] = self._per_type(names)
        if env.focus:
            env.focus.weigh()
        return stats | {"kept": len(order), "seconds": round(time.time() - t0, 1),
                        "per_object": {names[i]: int(per_obj[i]) for i in names}}

    def _per_type(self, names: dict) -> dict:
        """{type: {object: [touch states, loose states]}} of the finished bank. names: {library index: name}."""
        st, n = self.state, len(self.env.clouds)
        loose = st["loose"].long() if self.loose else torch.zeros_like(st["kind"])
        c = torch.bincount((st["kind"] * n + st["aim_lib"]) * 2 + loose, minlength=2 * n * len(self.types))
        c = c.view(-1, n, 2).tolist()
        return {t: {names[i]: c[g][i] for i in names} for g, t in enumerate(self.types)}

    def _needed(self, ex) -> torch.Tensor:
        """(N,) bool: every part in this cycle's `need` touches the aimed object."""
        env, rows = self.env, torch.arange(self.env.n, device=self.env.device)
        slot = env.obj_slot[rows, ex.aim].clamp(min=0)
        on = part_contacts(env.sim.contacts(), self.part, N_PARTS, env.tactile.obj_of_geom, env.obj_slot,
                           env.k)[0][rows, :, slot]  # (N, 6), any link
        pad = env.reading["slot_force"][rows, :, slot] > 0  # (N, 5)
        on = torch.cat([on, on[:, 1:5].any(1, True), pad[:, :1], pad[:, 1:].any(1, True)], 1)  # (N, P) as PARTS
        return (on | ~self.need[ex.kind]).all(1)

    def _carried(self, ex, needed: torch.Tensor | None = None) -> torch.Tensor:
        """(N,) bool: the explorer pulls and squeezes its aimed object at a height in `loose.height`. With grasp types
        also: the type's parts (`needed` (N,)) hold an object that touches nothing else (a hook has no squeeze)."""
        env = self.env
        rows = torch.arange(env.n, device=env.device)
        slot = env.obj_slot[rows, ex.aim].clamp(min=0)
        h, (lo, hi) = env._extent_z()[rows, slot], self.loose.height
        held = env.task.grip.g[rows, slot] > 0
        if needed is not None:
            held = held | needed & (env.task.grab.count["carried"][rows, slot] > 0)
        return ex.pull & (h >= lo) & (h <= hi) & held

    def _check(self, cand: torch.Tensor, stats: dict, carried: torch.Tensor | None = None) -> torch.Tensor:
        """(N,) bool: candidates whose hand presses into neither table nor object and whose objects rest (except the
        body `carried` (N,) of a loose start)."""
        env, cfg = self.env, self.cfg
        c = env.sim.contacts()
        g, w = c["geom"], c["world"]
        hand = env.hand_geom[g[:, 0]] ^ env.hand_geom[g[:, 1]]
        table = env.mjm.geom("table").id
        depth = (-c["dist"]).clamp(min=0) * c["valid"] * hand
        on_table = (g == table).any(1)
        deepest = lambda sel: torch.zeros(env.n, device=env.device).scatter_reduce(  # noqa: E731
            0, w, depth * sel, "amax")
        bad_table = deepest(on_table) > cfg.max_table_depth
        if env.tables:  # a high table can also meet the arm
            bad_table |= env.tables.arm_on_table(cfg.max_table_depth)
        bad_obj = deepest(~on_table) > cfg.max_object_depth
        lifted = (env._extent_z() > 0.01) & env.slot_valid  # every object still resting on the table
        lifted = (lifted if carried is None else lifted & (env.active != carried[:, None])).any(1)
        stats["candidates"] += int(cand.sum())
        stats["table"] += int((cand & bad_table).sum())
        stats["object"] += int((cand & ~bad_table & bad_obj).sum())
        stats["moved"] += int((cand & ~bad_table & ~bad_obj & lifted).sum())
        return cand & ~bad_table & ~bad_obj & ~lifted

    def _state(self, ok: torch.Tensor, ex, loose: bool = False) -> dict:
        env = self.env
        q = env.sim.qpos[:, env.qadr]
        extra = {"lead": (env.q_target - q)[ok, env.n_arm:] * loose, "loose": torch.full_like(env.world_set[ok], loose)
                 } if self.loose else {}  # hand target - angle (rad): the squeeze; a touch state starts without
        if self.types:
            extra["kind"] = ex.kind[ok]
        if env.tables:  # the state only fits the table height it was built at
            extra["table"] = env.height[ok]
            if env.tables.leans:
                extra["lean"] = env.tables.lean[ok]
        return extra | {"arm": q[ok, :env.n_arm], "hand": q[ok, env.n_arm:],
                "pose": env._obj_rows(env.sim.qpos, env.obj_qadr, 7)[ok],
                "active": env.active[ok], "valid": env.slot_valid[ok], "set": env.world_set[ok],
                "aim_lib": env.lib_of(ex.aim)[ok]}

    def pick(self, mask: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Worlds (N,) bool that start from a pregrasp state (masked, drawn with probability `p`, their set has
        states), and the state of every world (N, ...) (meaningful where chosen), hand joints with noise."""
        env, gen = self.env, self.env.gen
        row = env.world_set  # block of the bank: this world's set, touch or loose states
        if self.loose and hasattr(self, "state"):
            want = torch.rand(env.n, generator=gen, device=env.device) < self.loose.share
            alt = row + len(env.object_sets)
            row = torch.where((want & (self.count[alt] > 0)) | (self.count[row] == 0), alt, row)
        count = self.count[row]
        use = mask & (torch.rand(env.n, generator=gen, device=env.device) < self.p) & (count > 0)
        if not hasattr(self, "state"):
            return use, {}
        u = torch.rand(env.n, generator=gen, device=env.device)
        if env.focus:  # hard objects more often
            idx = weighted_pick(u, self.cum, self.start[row], count)
        else:
            idx = self.start[row] + torch.minimum((u * count).long(), (count - 1).clamp(min=0))
        idx = idx.clamp(max=len(self.state["set"]) - 1)  # worlds of a set without states: unused (`use` False)
        st = {k: v[idx] for k, v in self.state.items()}
        noise = self.cfg.noise * torch.randn(env.n, env.n_hand, generator=gen, device=env.device)
        if self.loose:
            lo, hi = self.loose.squeeze
            st["fraction"] = lo + (hi - lo) * torch.rand(env.n, 1, generator=gen, device=env.device)
            st["lead"] = st["lead"] * st["fraction"]
            noise = noise * (st["loose"] == 0)[:, None]  # fingers already press on the object: no deeper
        st["hand"] = st["hand"] + noise
        return use, st
