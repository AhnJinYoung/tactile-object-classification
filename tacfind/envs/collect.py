"""Reward and episode end of the blind data-collection task (`env.task: collect`): touch, grab and lift any object.

Sits inside `BinEnv.step` in place of the target-search reward. There is no target: every term is about whichever
object the hand is on. Per control step, with the weights of `env.collect` (sense < lift < grab):
    sense = w_sense                          if any fingertip pad touches an object (pad-object contacts only: the
                                             table and the robot itself never count, see `tactile.py`)
    grab  = w_grab                           if an object is held (`grab.py`, `grab_mode`; default pinch: the thumb
                                             pad and at least one other pad touch the same object, without a break,
                                             for `grab_time` s, and its lowest point is `held_clearance` above the
                                             table: a pinch on a resting object earns sense only)
    lift  = w_lift * min(h / lift_height, 1) h = height of the held object's lowest point above the table (the highest
                                             held object if several), m. Options: `lift_shape` sqrt pays
                                             sqrt(min(h / lift_height, 1)) (small lifts matter); `lift_mode` carried
                                             pays for a carried object (`grab.py`: touched by the hand and nothing
                                             else) for `carried_steps` steps with h > `carried_clearance`, with no
                                             grab_time delay; the success below then uses it too
plus the existing action-rate term `env.reward.action_rate` (0 by default). Options, all off by default (the terms
above are then unchanged):
    sense_budget  sense is paid only for the first `sense_budget` s of pad contact per episode
    multi / oppose  a ladder between touch and grab, the higher rung only, never with grab, each paid for at most
                  `ladder_budget` s per episode: w_multi when >= 2 pads touch one object, w_oppose when the thumb pad
                  and another pad touch one object (resting on the table or not)
    success       w_success once, at the step the lift succeeds (kept by the truncation bootstrap below)
    reach         w_reach x (1 - tanh(d / reach_scale)), d = grasp distance (`privileged.py`: thumb-finger pad
                  midpoint to the box) of the nearest object still on the table, m; 0 while any object is held (with
                  the grip terms or the stable clamp level: held or carried), so hovering next to an object never pays
                  more than holding it (privileged shaping, teacher runs); logs "m/reach_dist" (that d, at most 1 m)
    sense_mode    "novel": no per-step sense; instead w_new_point per object surface point felt for the first time in
                  the episode and w_new_object per object touched for the first time (`novelty.py`);
                  `novel_cap`: points pay only until this share of the object's points was felt; `point_speed`
                  [lo, hi] m/s: points pay x (hi - v) / (hi - lo) within [0, 1], v as for `cell_speed` below
    new_cell      w_new_cell per table cell a fingertip visits for the first time in the episode; `new_cell_free`: not
                  while an object is carried; `new_cell_search`: only until a pad first feels an object, else sweeping
                  on pays more than staying with what was found; `cell_speed` [lo, hi] m/s: x (hi - v) / (hi - lo)
                  within [0, 1], v = horizontal speed of the tcp over the step (0 in an episode's first step): with
                  lo = hi / 2 pay per cell x cells per second is largest at lo, so the hand sweeps slowly enough to
                  stop at what it feels; logs "m/sweep_speed" (mean v of the worlds that feel and carry no object)
    away          w_away (<= 0) x d / 0.25 m, d = distance of the tcp from the search space (`Novelty.away`: over the
                  zone, up to `away_height` above the table), while no pad feels an object and nothing is carried;
                  beyond `away_end` m the episode fails (terminal) and costs w_left (<= 0) once. Far from the table
                  every other term is 0, and the lift learned from near-object starts carries the empty hand up; logs
                  "m/away_dist"
    off           w_off (<= 0) in the step in which an object newly leaves the table; always counts "c/off_table"
    closed        w_closed (<= 0) x (1 - gap / open_gap) while no pad feels an object and nothing is carried, gap =
                  thumb pad to index-middle pads: a closed hand pushes what it finds away; logs "m/hand_gap"
    tempo         (`tempo.py`) a bonus for finishing early and, scaled with the training's `skill`, a smoothness term
    overforce     w_overforce (<= 0) x the force above `pad_force_limit` on each pad plus the hand-link (non-pad)
                  object contact force above `link_force_limit`, N; a pad that feels only the table counts with the
                  share `overforce_table`, which grows to 1 with `skill`; `pad_force_max`: a pad above it ends the
                  episode
    grip          (`grip.py`) the lift reward of a clamped object also scales with how firm the grip is, and a
                  potential-based term pays firming up and charges loosening or dropping the same; `grip.tight`: a
                  grip looser than that earns no lift reward, and tempo's early-finish bonus scales the same way;
                  `grip.best`: only a firmer grip than any before in the episode pays, loosening costs nothing
    posture       (`posture.py`) a small penalty for clearly odd hands: scissored fingers, a finger bent backwards,
                  pushing with the sides or backs of the fingers; `carry_only`: paid only while an object is carried
    after         (`after_touch.py`) terms about the object touched last: potentials for staying with it and for closing
                  thumb and fingers around it, and a bonus for clamping it soon after its first touch
Every mode also logs physical validity per step ("m/..."): the share of pad readings above 30 N and 50 N and of
hand-object contacts deeper than 5 mm and 10 mm; and per finished episode ("ep/...") the coverage (mean fraction of
surface points felt per touched object) and the number of objects touched. Success: a held object with
h >= lift_height for `hold_time` s; the world then resets. The reset is a truncation for PPO (bootstrapped with the
value, like the time-out), so ending an episode early by succeeding never costs the policy its per-step rewards.
Target gate (`target.enabled`, `target_gate.py`): grab-type shaping only on the target, success = the target held,
holding a distractor = a wrong pick (terminal), a per-step penalty while a distractor is carried.
"""

import torch

from tacfind.envs.after_touch import AfterTouch
from tacfind.envs.clamp import Shake, held_tight, pad_clamp, part_contacts, relaxed_clamp, tip_contacts
from tacfind.envs.grab import Grab
from tacfind.envs.grip import Grip, lift_share
from tacfind.envs.novelty import Novelty
from tacfind.envs.palmar import Palmar, Stable
from tacfind.envs.posture import Posture
from tacfind.envs.press import Press
from tacfind.envs.target_gate import TargetGate
from tacfind.envs.tempo import Tempo

TERMS = ("sense", "grab", "lift", "action_rate")


class CollectTask:
    """Per-world grab (`grab.py`) and hold counters, the reward terms and per-object success counts of the collect task.

    Args:
        env: the `BinEnv` (reads its config `collect`, `reward.action_rate`, sizes and the control period).
    """

    def __init__(self, env):
        c, dt = env.cfg.collect, env.cfg.timestep * env.cfg.substeps
        self.env, self.c, self.w_rate = env, c, env.cfg.reward.action_rate
        self.grab_steps, self.hold_steps = max(1, round(c.grab_time / dt)), max(1, round(c.hold_time / dt))
        z = lambda *s: torch.zeros(*s, dtype=torch.long, device=env.device)
        self.grab = Grab(env, self.grab_steps)  # held detection of every grab mode
        self.hold = z(env.n, env.k)  # consecutive steps lifted while held
        steps = lambda sec: None if sec is None else max(1, round(sec / dt))  # noqa: E731
        self.sense_cap = steps(getattr(c, "sense_budget", None))
        self.ladder_cap = steps(getattr(c, "ladder_budget", None))
        self.paid = {k: z(env.n) for k in ("sense", "multi", "oppose", "clamp", "thumb", "pinch", "carry", "grab")}
        cl, sh = getattr(c, "clamp", None), getattr(c, "shake", None)
        self.clamp = cl if cl is not None and cl.enabled else None  # tight grasp (clamp.py); off: old behaviour
        self.clamp_cap = steps(cl.budget) if self.clamp else None
        self.carry_cap = steps(getattr(cl, "carry_budget", None)) if self.clamp else None  # non-clamp lift budget
        self.wedge_cap = steps(getattr(cl, "wedge_timeout", None)) if self.clamp else None  # hopeless carry: end
        self.wedge = z(env.n)  # consecutive steps carrying without a clamp
        self.shake = Shake(env, sh) if sh is not None and sh.enabled else None
        gr = getattr(c, "grip", None)
        self.grip = Grip(env, gr) if gr is not None and gr.enabled else None  # firm grip (grip.py); needs the clamp
        assert not self.grip or self.clamp, "collect.grip needs collect.clamp"
        self.stable = Stable(env, cl) if self.clamp and getattr(cl, "level", "strict") == "stable" else None
        af = getattr(c, "after", None)
        self.after = AfterTouch(env, af) if af is not None and (af.w_follow or af.w_wrap or af.w_quick) else None
        po = getattr(c, "posture", None)
        self.posture = Posture(env, po) if po is not None and hasattr(env, "mjm") else None
        self.palmar = Palmar(env) if self.stable or self.posture else None  # palmar force on every object
        tm = getattr(c, "tempo", None)
        self.tempo = Tempo(env, tm) if tm is not None and (tm.w_fast or tm.w_jerk or tm.w_motion) else None
        self.skill = 0.0  # [0, 1], set per iteration by a training run (tempo.py)
        self.thumb = getattr(c, "thumb", None)  # thumb ladder and posture regulariser (all weights 0: off)
        gc = getattr(c, "grab_contact", None)  # grab primitive: closing on something rather than on air
        self.grab_contact = gc if gc is not None and gc.w else None
        self.grab_cap = steps(gc.budget) if self.grab_contact else None
        th = self.thumb
        self.thumb_cap = (steps(th.touch_budget), steps(th.pinch_budget)) if th is not None else (None, None)
        self.dt, self.touched = dt, torch.zeros(env.n, dtype=torch.bool, device=env.device)  # first-touch metric
        self.prev_grip = torch.zeros(env.n, device=env.device)  # grab primitive: grip of the previous step
        self.novel = getattr(c, "sense_mode", "per_step") == "novel"
        self.novelty = Novelty(env)
        self.cell_speed = getattr(c, "cell_speed", None)  # [lo, hi] m/s: new cells pay less when swept faster
        self.point_speed = getattr(c, "point_speed", None)  # [lo, hi] m/s: the same for new surface points
        self.tcp_xy = torch.zeros(env.n, 2, device=env.device)  # tcp after the previous step, m ...
        self.fresh = torch.ones(env.n, dtype=torch.bool, device=env.device)  # ... which an episode's first step has not
        pr = getattr(c, "press", None)
        self.press = Press(env, pr) if pr is not None and pr.w else None  # softness: slow bounded press (press.py)
        tg = getattr(c, "target", None)
        self.gate = TargetGate(env, tg) if tg is not None and tg.enabled else None  # target finding (target_gate.py)
        self.obj_episodes, self.obj_success = z(len(env.clouds)), z(len(env.clouds))  # per library object, see `count`
        if hasattr(env, "mjm"):  # hand and object geoms, for the hand-link forces and the penetration depths
            m, t = env.mjm, lambda x: torch.tensor(x, device=env.device)  # noqa: E731
            body = [m.body(int(b)).name for b in m.geom_bodyid]
            hit = t((m.geom_contype | m.geom_conaffinity) > 0)
            self.hand = t([b.startswith("hand/") for b in body]) & hit
            self.link = self.hand & ~t([m.geom(g).name.endswith("_elastomer") for g in range(m.ngeom)])
            self.obj = t([b.startswith("obj") for b in body]) & hit

    def reset(self, mask: torch.Tensor) -> None:
        """Clear the counters of the worlds in `mask` (N,) at their episode start."""
        self.grab.reset(mask)
        self.touched &= ~mask
        self.prev_grip = torch.where(mask, 0.0, self.prev_grip)
        self.wedge = torch.where(mask, 0, self.wedge)
        if self.shake:
            self.env.xfrc_shake.mul_((~mask)[:, None, None])
        self.hold = torch.where(mask[:, None], 0, self.hold)
        for k, v in self.paid.items():
            self.paid[k] = torch.where(mask, 0, v)
        self.novelty.reset(mask)
        self.fresh |= mask
        if self.grip:
            self.grip.reset(mask)
        if self.after:
            self.after.reset(mask)
        if self.stable:
            self.stable.reset(mask)
        if self.press:
            self.press.reset(mask)
        if self.gate:
            self.gate.reset(mask)

    def _budget(self, key: str, on: torch.Tensor, cap: int | None) -> torch.Tensor:
        """`on` (N,) limited to the first `cap` paid steps of the episode (no limit when cap is None)."""
        pay = on if cap is None else on & (self.paid[key] < cap)
        self.paid[key] += pay.long()
        return pay

    def __call__(self, r: dict, info: dict, action: torch.Tensor,
                 prev_action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Reward and episode end of the step just taken (before any reset).

        Args:
            r: tactile reading (`Tactile.read`). info: `BinEnv._labels` output (uses "height", "timeout").
            action, prev_action: (N, A) this and the previous action.
        Returns:
            reward (N,), done (N,) bool, and the logged fields: "r/<term>" (N,) per reward term, "sense" / "grab"
            (N,) bool, "success" (N,) bool, "wrong_pick" (N,) bool (target gate only), "lifted" (N,) long library
            index of the object that succeeded (-1 none), "slot_picked" (N, K) the object held to the end; with the
            target gate also its "ep/", "c/", "f/" fields and "slot_up".
        """
        c, env = self.c, self.env
        touch = r["slot_force"] > 0  # (N, 5, K): this pad has a valid reading and this object pushes on it
        h = info["height"]
        raw = r["force_raw"] if "force_raw" in r else r["slot_force"].sum(-1)  # unclipped pad force (N, 5), N
        modes = self.grab(touch, h, raw)
        held = modes[self.grab.mode]  # (N, K)
        up = held  # (N, K) what the lift reward and the success count
        if getattr(c, "lift_mode", "held") == "carried":
            up = (self.grab.count["carried"] >= c.carried_steps) & (h > c.carried_clearance) & env.slot_valid
        elig = self.gate.is_target() if self.gate else env.slot_valid  # (N, K) objects whose grab-type shaping pays
        cl = self.clamp
        palmar = self.palmar() if self.palmar else None
        if self.stable:
            self.stable.update(palmar)
        strict, clamp = self._clamps(r, touch, up)  # (N, K) each; `clamp` is the configured level
        q = torch.where(clamp, 1.0, cl.q_low) if cl else torch.ones_like(h)  # lift quality of each object
        firm = self.grip.update(r["slot_force"]) if self.grip else None
        tight = self.grip and getattr(self.grip.cfg, "tight", None) is not None  # a loose grip earns no lift reward
        if self.grip:  # a firm grip earns all of the lift reward, a barely clamped one `floor` of it (`tight`: nothing)
            firmness = lift_share(self.grip.g, self.grip.cfg)  # (N, K) share of the lift reward
            q = torch.where(clamp, firmness, q * firmness if tight else q)
        hold_prev = self.hold
        self.hold = torch.where(up & (h >= c.lift_height) & (clamp if cl and cl.success else True), self.hold + 1, 0)
        done_k = self.hold >= self.hold_steps
        success, wrong = self.gate.outcome(done_k) if self.gate else (done_k.any(1), torch.zeros_like(done_k[:, 0]))
        sense = touch.any(2).any(1)  # an object, not the table (pads may feel it: `tactile_table`)
        nov = self.novelty(r)
        speed, moved = self._tcp_speed() if self.cell_speed or self.point_speed else (None, None)
        per_step = 0.0 if self.novel else c.w_sense  # novel mode: pay new points / objects instead (below)
        terms = {"r/sense": per_step * self._budget("sense", sense, self.sense_cap).float(),
                 "r/grab": c.w_grab * (held & elig).any(1).float(),
                 "r/lift": self._lift(h, up & elig, clamp, q),
                 "r/action_rate": self.w_rate * (action - prev_action).square().mean(1)}
        if getattr(c, "w_multi", 0.0) or getattr(c, "w_oppose", 0.0):  # the ladder: higher rung only, never with grab
            oppose = (touch[:, 0] & touch[:, 1:].any(1) & env.slot_valid).any(1) & ~held.any(1)
            multi = ((touch.sum(1) >= 2) & env.slot_valid).any(1) & ~held.any(1) & ~oppose
            terms["r/oppose"] = c.w_oppose * self._budget("oppose", oppose, self.ladder_cap).float()
            terms["r/multi"] = c.w_multi * self._budget("multi", multi, self.ladder_cap).float()
        if self.novel:
            terms["r/new_point"] = c.w_new_point * nov["new_points"].float()
            if self.point_speed:
                terms["r/new_point"] = terms["r/new_point"] * self._slow(speed, self.point_speed)
            terms["r/new_object"] = c.w_new_object * nov["new_objects"].float()
        if getattr(c, "w_new_cell", 0.0):
            terms["r/new_cell"] = c.w_new_cell * nov["new_cells"].float()
            if getattr(c, "new_cell_free", False):
                terms["r/new_cell"] = terms["r/new_cell"] * ~up.any(1)
            if getattr(c, "new_cell_search", False):  # `touched`: before this step, so the step of the touch still pays
                terms["r/new_cell"] = terms["r/new_cell"] * ~self.touched
            if self.cell_speed:
                terms["r/new_cell"] = terms["r/new_cell"] * self._slow(speed, self.cell_speed)
        terms |= self._ladder(touch, up, clamp, elig) | self._search(r, sense)
        reach, left = {}, torch.zeros_like(sense)
        if speed is not None:
            free = moved & ~sense & ~up.any(1)
            reach["m/sweep_speed"] = ((speed * free).sum() / free.sum().clamp(min=1)).expand(env.n)
        if getattr(c, "w_away", 0.0):
            d, empty = self.novelty.away(c.away_height), ~sense & ~up.any(1)
            terms["r/away"] = c.w_away * d / 0.25 * empty
            reach["m/away_dist"], left = d, empty & (d > (c.away_end or torch.inf))
            terms["r/left"] = c.w_left * left.float()
        if getattr(c, "w_off", 0.0):
            terms["r/off"] = c.w_off * info["dropped"].float()
        if getattr(c, "w_closed", 0.0):
            gap = self._pad_gap()
            terms["r/closed"] = c.w_closed * (1 - gap / c.open_gap).clamp(min=0) * (~sense & ~up.any(1))
            reach |= {"m/hand_gap": gap}
        if self.grab_contact:  # grip > min_grip with >= 2 digits on one object, at most `budget` s per episode
            gc, env = self.grab_contact, self.env
            dig, _ = part_contacts(env.sim.contacts(), env.digit_of_geom, 5, env.tactile.obj_of_geom, env.obj_slot,
                                   env.k)
            on = (env.grab.s > gc.min_grip) & ((dig.sum(1) >= 2) & env.slot_valid).any(1)
            terms["r/grab_contact"] = gc.w * self._budget("grab", on, self.grab_cap).float()
        if self.press:
            terms["r/press"] = self.press(raw, touch, up)
        if getattr(c, "w_success", 0.0):
            terms["r/success"] = c.w_success * success.float()
        if getattr(c, "w_reach", 0.0):
            d = env.geometry.grasp_distance().amin(1)  # (N,) inf when nothing is left on the table
            free = ~(held | up if self.stable or self.grip else held).any(1)  # these: any carried object is held
            terms["r/reach"] = c.w_reach * (1 - torch.tanh(d / c.reach_scale)) * free
            reach |= {"m/reach_dist": d.clamp(max=1.0)}
        link, metrics = self._physical(r, raw)
        if getattr(c, "w_overforce", 0.0):
            table = getattr(c, "overforce_table", 1.0)  # < 1: feeling for the table must not cost more than it finds
            pay = torch.where(touch.any(2), 1.0, table + (1 - table) * self.skill)  # (N, 5)
            excess = ((raw - c.pad_force_limit).clamp(min=0) * pay).sum(1) + (link - c.link_force_limit).clamp(min=0)
            if getattr(c, "overforce_max", None):  # a broken contact reports 1e5 N and would ruin the critic
                excess = excess.clamp(max=c.overforce_max)
            terms["r/overforce"] = c.w_overforce * excess
        if self.tempo:
            more, moves = self.tempo(success, ~sense & ~up.any(1), action, prev_action, self.skill)
            if tight:  # no bonus for finishing early with a loose grip
                more["r/fast"] = more["r/fast"] * (firmness * (done_k & elig)).amax(1)
            terms, metrics = terms | more, metrics | moves
        if self.posture:
            penalty, odd = self.posture(palmar)
            metrics |= odd
            if self.posture.cfg.w:
                terms["r/posture"] = penalty * up.any(1) if getattr(self.posture.cfg, "carry_only", False) else penalty
        done = success | info["timeout"]
        terminal = (raw > c.pad_force_max).any(1) if getattr(c, "pad_force_max", None) else torch.zeros_like(done)
        wedge_end = self._wedge(up, clamp)
        terminal = terminal | wedge_end | wrong | left  # a failure: no bootstrap
        done = done | terminal
        if self.grip:
            terms["r/grip"] = self.grip.improve(terminal)
        after = {}
        if self.after:
            more, after = self.after(touch, clamp, terminal)
            terms |= more
        find = {}
        if self.gate:
            more, find = self.gate(touch, up, success, wrong, done, info["timeout"] & done & ~success & ~terminal)
            terms |= more
        lib_active = env.lib_of(env.active)
        lifted = torch.where(success, lib_active.gather(1, (done_k & elig).float().argmax(1, keepdim=True))[:, 0], -1)
        self.count(done, lib_active, lifted)
        reward = sum(terms.values())
        episode = {"ep/coverage_frac": nov["coverage"] * done, "ep/objects_touched": nov["objects"].float() * done}
        if self.carry_cap:
            episode["ep/carry_budget_used"] = self.paid["carry"].float() / self.carry_cap * done
        counts_extra = {"c/wedge_end": wedge_end.float(), "c/left_end": left.float(),
                        "c/lift_clamped_strict": (up & strict).any(1).float()}
        if "dropped" in info:
            counts_extra["c/off_table"] = info["dropped"].float()
        if getattr(env, "grab", None) is not None:  # grab primitive: grip, squeeze force of the touching digits
            f = env.grab_force
            on = f > env.grab.touch
            metrics |= {"m/grip_mean": env.grab.s, "m/digit_force_mean": (f * on).sum(1) / on.sum(1).clamp(min=1),
                        "m/digit_force_over_30n": (f > 30).float().mean(1)}
        flags = {"terminal": terminal, "sense": sense, "grab": held.any(1), "success": success, "lifted": lifted,
                 "wrong_pick": wrong, "slot_picked": done_k}
        metrics |= {f"m/held_{m}_frac": v.any(1).float() for m, v in modes.items()}  # every mode, for comparison
        metrics["m/lifted_frac"] = up.any(1).float()
        metrics |= self._thumb_metrics(r, touch)
        shake = self.shake(up, h) if self.shake else torch.zeros_like(reward)
        counts = self._counts(sense, up, clamp, hold_prev, done_k) | counts_extra
        if self.grip:
            counts |= self.grip.counts(up, firm)
        show = {"q": (q * up).amax(1), "clamp": clamp.any(1), "hold_s": self.hold.amax(1) * self.dt, "shake_n": shake}
        return reward, done, terms | episode | metrics | reach | flags | counts | show | find | after

    def _ladder(self, touch: torch.Tensor, up: torch.Tensor, clamp: torch.Tensor,
                elig: torch.Tensor | None = None) -> dict:
        """Rungs toward the clamp on objects not carried, the highest only, each within its per-episode budget:
        thumb pad on an object (`thumb.w_touch`) < thumb pad + another pad on one object (`thumb.w_pinch`) < pad
        clamp (`clamp.w_step`); plus the thumb posture regulariser `thumb.w_oppose` x max(0, d - `thumb.gap0`), d =
        distance from the thumb pad centre to the centroid of the index and middle pad centres, m. Rungs count
        only on the objects in `elig` (N, K) (the target, with the target gate; None: all)."""
        cl, th, out = self.clamp, self.thumb, {}
        free = self.env.slot_valid & ~up & (True if elig is None else elig)  # (N, K)
        rung3 = (clamp & free).any(1)
        rung2 = (touch[:, 0] & touch[:, 1:].any(1) & free).any(1) & ~rung3
        rung1 = (touch[:, 0] & free).any(1) & ~rung2 & ~rung3
        if cl and cl.w_step:  # a reachable step toward the clamp: on the table, at most `budget` s per episode
            out["r/clamp"] = cl.w_step * self._budget("clamp", rung3, self.clamp_cap).float()
        if th is not None and th.w_pinch:
            out["r/pinch"] = th.w_pinch * self._budget("pinch", rung2, self.thumb_cap[1]).float()
        if th is not None and th.w_touch:
            out["r/thumb_touch"] = th.w_touch * self._budget("thumb", rung1, self.thumb_cap[0]).float()
        if th is not None and th.w_oppose:
            out["r/thumb_pose"] = th.w_oppose * (self._pad_gap() - th.gap0).clamp(min=0)
        return out

    def _tcp_speed(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Horizontal speed of the tcp over the step just taken (N,), m/s, and where it is known (N,) bool: not in an
        episode's first step (the arm jumped to its start; speed 0). Call once per step."""
        xy = self.env.sim.site_xpos[:, self.env.tcp_site, :2].clone()
        known, v = ~self.fresh, ((xy - self.tcp_xy).norm(dim=1) / self.dt).nan_to_num(0.0, 0.0)  # broken physics: 0
        self.tcp_xy, self.fresh = xy, torch.zeros_like(self.fresh)
        return v * known, known

    @staticmethod
    def _slow(speed: torch.Tensor, band: list[float]) -> torch.Tensor:
        """Share of the pay (N,) at `speed` (N,), m/s: 1 up to band[0], 0 from band[1] m/s on, linear in between."""
        lo, hi = band
        return ((hi - speed) / (hi - lo)).clamp(0, 1)

    def _pad_gap(self) -> torch.Tensor:
        """(N,) distance from the thumb pad centre to the centroid of the index and middle pad centres, m."""
        pads = self.env.sim.geom_xpos[:, self.env.tactile.pad_geom]  # (N, 5, 3)
        return (pads[:, 0] - (pads[:, 1] + pads[:, 2]) / 2).norm(dim=-1)

    def _idle(self, r: dict) -> torch.Tensor:
        """(N,) bool: the tcp is more than 15 cm above the table and no pad reads anything."""
        env = self.env
        return (env.sim.site_xpos[:, env.tcp_site, 2] - env.table_z > 0.15) & ~r["valid"].any(1)

    def _search(self, r: dict, sense: torch.Tensor) -> dict:
        """Search protection: `w_idle` (<= 0) per idle step; `w_first_touch` once per normal-start episode (not a
        pregrasp start) at the first fingertip-pad touch of an object."""
        c, env, out = self.c, self.env, {}
        if getattr(c, "w_idle", 0.0):
            out["r/idle"] = c.w_idle * self._idle(r).float()
        if getattr(c, "w_first_touch", 0.0):
            first = sense & ~self.touched & ~env.from_pregrasp  # `touched` is updated in `_counts`
            out["r/first_touch"] = c.w_first_touch * first.float()
        return out

    def _thumb_metrics(self, r: dict, touch: torch.Tensor) -> dict:
        """Per step: thumb pad on an object, thumb + another pad on one object, and idle (tcp more than 15 cm above
        the table with no pad reading)."""
        env, valid = self.env, self.env.slot_valid
        out = {"m/thumb_touch_frac": (touch[:, 0] & valid).any(1).float(),
               "m/pinch_frac": (touch[:, 0] & touch[:, 1:].any(1) & valid).any(1).float()}
        if hasattr(env, "sim"):
            out["m/idle_frac"] = self._idle(r).float()
        return out

    def _counts(self, sense: torch.Tensor, up: torch.Tensor, clamp: torch.Tensor, hold_prev: torch.Tensor,
                done_k: torch.Tensor) -> dict:
        """Event counts per world ("c/...", summed over the rollout; ratios in `logger.rates`): first touches and their
        time (s), first touches within 5 s, lifted steps and those clamped, holds started, held to the end, lost."""
        env, first = self.env, sense & ~self.touched
        self.touched |= sense
        t = env.t.float() * self.dt
        broken = (hold_prev > 0) & (self.hold == 0) & ~done_k  # the hold condition broke before hold_time: a drop
        search = env.from_search if hasattr(env, "from_search") else torch.ones_like(first)
        out = {"c/first_touch_search": (first & search).float(), "c/first_touch_s_search": t * (first & search),
               "c/first_touch_5s_search": (first & search & (t <= 5.0)).float()}
        if getattr(env, "grab", None) is not None:  # grab attempts: the grip crossing 0.3 upward
            s = env.grab.s
            out["c/grab_attempt_search"] = ((s > 0.3) & (self.prev_grip <= 0.3) & search).float()
            self.prev_grip = s.clone()
        return out | {"c/first_touch": first.float(), "c/first_touch_s": t * first, "c/first_touch_5s": (first & (t <= 5.0))
                .float(), "c/lift_steps": up.any(1).float(), "c/lift_clamped": (up & clamp).any(1).float(),
                "c/hold_start": ((hold_prev == 0) & (self.hold == 1)).sum(1).float(),
                "c/hold_done": done_k.any(1).float(), "c/hold_drop": broken.sum(1).float(),
                "c/hold_lost": (broken & ~up).sum(1).float()}  # the object left the hand, not only the clamp rule

    def _clamps(self, r: dict, touch: torch.Tensor, up: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Strict pad clamp (tactile pads, `clamp.angle`, thumb) and the clamp of the configured `clamp.level`
        (strict | relaxed: distal segments, `clamp.relaxed_angle` | grab: held tight | stable: `palmar.py` for the
        carried objects `up`, held tight for the others), both (N, K) bool on valid slots."""
        cl, env = self.clamp, self.env
        normal = r.get("normal_base", torch.zeros(*touch.shape[:2], 3, device=up.device))
        strict = pad_clamp(touch, normal, cl.angle if cl else 120.0, cl.thumb if cl else True) & env.slot_valid
        level = getattr(cl, "level", "strict") if cl else "strict"
        if level in ("grab", "stable"):  # whole-hand grab: two of thumb / fingers / palm squeeze from opposing sides
            touch_g, normal_g = part_contacts(env.sim.contacts(), env.group_of_geom, 3, env.tactile.obj_of_geom,
                                              env.obj_slot, env.k)
            tight = held_tight(touch_g, normal_g, cl.grab_angle if level == "grab" else cl.relaxed_angle)
            return strict, (torch.where(up, self.stable.ok(), tight) if self.stable else tight) & env.slot_valid
        if level != "relaxed":
            return strict, strict
        t = env.tactile
        relaxed = relaxed_clamp(*tip_contacts(env.sim.contacts(), t.tip_of_geom, t.pad_geom, t.obj_of_geom,
                                              env.obj_slot, env.k), cl.relaxed_angle) & env.slot_valid
        return strict, relaxed

    def _lift(self, h: torch.Tensor, up: torch.Tensor, clamp: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Lift reward (N,): w_lift x shape(min(h / lift_height, 1)) x q of the best carried object; with a clamp
        config's `carry_budget`, a carry without a pad clamp (q_low) pays for at most that many s per episode."""
        c = self.c
        pay = self._shape((h / c.lift_height).clamp(0, 1)) * up  # (N, K)
        if not self.carry_cap:
            return c.w_lift * (pay * q).amax(1)
        full, low = (pay * clamp * q).amax(1), (pay * ~clamp * q).amax(1)
        low = low * self._budget("carry", (full == 0) & (low > 0), self.carry_cap)
        return c.w_lift * torch.where(full > 0, full, low)

    def _wedge(self, up: torch.Tensor, clamp: torch.Tensor) -> torch.Tensor:
        """(N,) bool: an object has been carried without any pad clamp for `wedge_timeout` s (ends the episode)."""
        if not self.wedge_cap:
            return torch.zeros(up.shape[0], dtype=torch.bool, device=up.device)
        wedged = (up & ~clamp).any(1) & ~(up & clamp).any(1)
        self.wedge = torch.where(wedged, self.wedge + 1, 0)
        return self.wedge >= self.wedge_cap

    def _shape(self, frac: torch.Tensor) -> torch.Tensor:
        """Lift reward shape of the height fraction in [0, 1] (`lift_shape`: linear | sqrt)."""
        return frac.sqrt() if getattr(self.c, "lift_shape", "linear") == "sqrt" else frac

    def _physical(self, r: dict, raw: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Hand-link (non-pad) object contact force per world (N,), N, and the per-step validity metrics ("m/...":
        share of pad readings above 30 / 50 N, share of hand-object contacts deeper than 5 / 10 mm)."""
        env, ones = self.env, torch.ones(self.env.n, device=self.env.device)
        valid = r["valid"]
        metrics = {f"m/pad_force_over_{f}n": ((raw > f) & valid).sum() / valid.sum().clamp(min=1) * ones
                   for f in (30, 50)}
        link = torch.zeros(env.n, device=env.device)
        if hasattr(self, "hand"):
            cc = env.sim.contacts()
            g = cc["geom"]
            pair = cc["valid"] & ((self.hand[g[:, 0]] & self.obj[g[:, 1]]) | (self.hand[g[:, 1]] & self.obj[g[:, 0]]))
            depth = (-cc["dist"]).clamp(min=0) * pair
            for mm in (5, 10):
                metrics[f"m/penetration_over_{mm}mm"] = (depth > mm / 1000).sum() / pair.sum().clamp(min=1) * ones
            is_link = pair & (self.link[g[:, 0]] | self.link[g[:, 1]])
            link.index_add_(0, cc["world"], cc["force"][:, 0].clamp(min=0) * is_link)
        return link, metrics

    def count(self, done: torch.Tensor, lib_active: torch.Tensor, lifted: torch.Tensor) -> None:
        """Per library object: finished episodes it was in, and those that ended with it lifted (no host sync)."""
        present = self.env.slot_valid & done[:, None]  # (N, K)
        self.obj_episodes.scatter_add_(0, lib_active.flatten(), present.flatten().long())
        self.obj_success.scatter_add_(0, lifted.clamp(min=0), (lifted >= 0).long())
        if getattr(self.env, "focus", None):  # its own sums: `take_counts` clears these at every log
            self.env.focus.count(present, lib_active, lifted)

    def take_counts(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(episodes, successes) per library object since the last call, and clear them."""
        out = self.obj_episodes.clone(), self.obj_success.clone()
        self.obj_episodes.zero_(), self.obj_success.zero_()
        return out
