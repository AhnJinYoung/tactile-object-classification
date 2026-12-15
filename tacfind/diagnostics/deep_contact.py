"""Where deep hand-object contacts and hard pad readings come from: one scene preset, one change at a time (CPU).

Not part of the training pipeline. Drives `--worlds` worlds of a preset's env for `--steps` control steps with either
the action noise of a fresh policy (`random`: i.i.d. N(0, `--std`) per joint, std 0.37 = `init_log_std` -1, clipped to
[-1, 1]), the scripted explorer (`explorer`: lowers the hand onto objects at `explorer.descend_speed`, closes,
pulls) or nothing but resets (`spawn`: every step starts new episodes in all worlds) and records every
hand-object contact: depth (m), normal force (N), hand part, object, mass, whether the object also rests on the
table or a neighbour, and whether the arm compliance acted; and lifts / successes with and without a pad touch. The two training metrics are computed
exactly as `collect.py` does (`m/penetration_over_5mm`: share of hand-object contacts deeper than 5 mm;
`m/pad_force_over_30n`: share of valid pad readings above 30 N).
    python -m tacfind.diagnostics.deep_contact --preset gso --mode random [--set k=v ...] [--patch prio=1 ...]
`--set` takes Hydra overrides; `--patch` model edits after compiling (object geoms only): prio (priority), solref
(time constant, s), solimp_width (m), condim, friction (sliding coefficient, randomisation off for it).
Writes runs/dev/deep_contact/<tag>.json and, with `--frames N`, three-view PNGs of the N deepest contacts.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from tacfind.envs.bin_env import REPO, BinEnv
from tacfind.envs.explorer import Explorer
from tacfind.proc import set_title

PRESETS = {"ycb": ["+experiment=teacher_touch_lift", "policy=blind"],   # v6
           "v12": ["+experiment=blind_pinch_lift"],                      # v10 / v12 env (YCB)
           "gso": ["+experiment=blind_touch_lift_gso"],                  # v24a
           "v24d": ["+experiment=blind_pinch_lift_gso_scratch"]}         # the corrected v24
OUT = REPO / "runs" / "dev" / "deep_contact"


def make_env(preset: str, sets: list[str], patch: dict, worlds: int, backend: str) -> BinEnv:
    """The preset's env on the CPU with Hydra overrides `sets` and the model edits `patch`."""
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", PRESETS[preset] + [f"env.sim={backend}", "device=cpu", "env.bank_size=64"] + sets)
    env = BinEnv(cfg.env, worlds, history=cfg.history, device="cpu", seed=0)
    obj = np.array([env.mjm.body(int(b)).name.startswith("obj") for b in env.mjm.geom_bodyid])
    obj &= (env.mjm.geom_contype | env.mjm.geom_conaffinity) > 0
    models = [env.mjm] + list(getattr(env.sim, "models", []))
    assert not patch or len(models) > 1, "--patch needs the CPU backend"
    for m in models:
        if "prio" in patch:
            m.geom_priority[obj] = int(patch["prio"])
        if "solref" in patch:
            m.geom_solref[obj, 0] = float(patch["solref"])
        if "solimp_width" in patch:
            m.geom_solimp[obj, 2] = float(patch["solimp_width"])
        if "condim" in patch:
            m.geom_condim[obj] = int(patch["condim"])
    if "friction" in patch:  # nominal sliding friction of every object geom; no per-reset factor
        r = env.randomizer
        r.friction0[:, torch.as_tensor(obj), 0] = float(patch["friction"])
        r.fr_lo = r.fr_hi = 1.0
    return env


class Recorder:
    """Per-contact records of hand-object contacts and the pad readings of every step."""

    def __init__(self, env: BinEnv):
        m, self.env = env.mjm, env
        names = [m.geom(g).name for g in range(m.ngeom)]
        self.part = np.array([part_of(n) if env.hand_geom[g] else "" for g, n in enumerate(names)])
        self.obj_body = env.obj_body.numpy()
        self.table = m.geom("table").id
        self.rows, self.raw, self.flags = [], [], Counter()

    def __call__(self, step: int) -> None:
        env, c = self.env, self.env.sim.contacts()
        if hasattr(env.sim, "dw"):  # MuJoCo Warp: which overflow / limit flags any world raised (host sync)
            self.flags.update(env.sim.health()["overflow_flags"])
        g, w = c["geom"].numpy(), c["world"].numpy()
        hand, obj = env.hand_geom.numpy()[g], env.obj_geom.numpy()[g]
        body = env.mjm.geom_bodyid[g]
        pair = (hand[:, 0] & obj[:, 1]) | (hand[:, 1] & obj[:, 0])
        r = env.reading
        self.raw.append(r["force_raw"][r["valid"]].numpy())
        # objects that rest on the table or lean on another object this step: (world, body) pairs
        table = (g == self.table).any(1) & obj.any(1)
        on_table = {(int(wi), int(b[o])) for wi, b, o in zip(w[table], body[table], obj[table].argmax(1))}
        both = obj.all(1)
        on_obj = {(int(wi), int(bb)) for wi, b in zip(w[both], body[both]) for bb in b}
        slot = {int(b): j for j, b in enumerate(self.obj_body)}
        lim = env.arm_limited.numpy()
        for i in np.nonzero(pair)[0]:
            h = 0 if hand[i, 0] else 1
            wi, ob = int(w[i]), int(body[i, 1 - h])
            lib = env.split_objects[int(env.world_objs[wi, slot[ob]])]
            self.rows.append((-float(c["dist"][i]), float(c["force"][i, 0]), self.part[g[i, h]], lib.family,
                              float(env.randomizer.mass[wi, ob]), (wi, ob) in on_table, (wi, ob) in on_obj,
                              bool(lim[wi]), int(env.t[wi]), step, wi))

    def summary(self) -> dict:
        """Depth / force statistics overall, by hand part, by object and by what holds the object."""
        if not self.rows:
            return {"contacts": 0}
        d, f, part, name, mass, table, nb, lim, t, step, w = (np.array(x) for x in zip(*self.rows))
        raw = np.concatenate(self.raw)
        deep = d > 0.005
        pct = lambda x, u=1e3: {f"p{p}": round(float(np.percentile(x, p)) * u, 2) for p in (50, 90, 99)}  # noqa: E731
        share = lambda sel: round(float(deep[sel].mean()), 4) if sel.any() else None  # noqa: E731
        by_obj = Counter(name[deep])
        heavy = mass > 0.5
        return {
            "contacts": int(len(d)), "pad_readings": int(len(raw)),
            "penetration_over_5mm": round(float(deep.mean()), 4), "penetration_over_10mm": round(float((d > 0.01).mean()), 4),
            "pad_force_over_30n": round(float((raw > 30).mean()), 4) if len(raw) else None,
            "pad_force_over_50n": round(float((raw > 50).mean()), 4) if len(raw) else None,
            "depth_mm": pct(d) | {"max": round(float(d.max()) * 1e3, 1)},
            "force_n_deep": pct(f[deep], 1.0) if deep.any() else None,
            "force_n_shallow": pct(f[~deep], 1.0) if (~deep).any() else None,
            "deep_share_by_part": {p: share(part == p) for p in sorted(set(part))},
            "contacts_by_part": dict(Counter(part)),
            "deep_share_first_step": share(t <= 1), "deep_share_later": share(t > 1),
            "deep_share_heavy_over_0.5kg": share(heavy), "deep_share_light": share(~heavy),
            "deep_share_on_table_only": share(table & ~nb), "deep_share_against_neighbour": share(nb),
            "deep_share_free": share(~table & ~nb), "deep_share_arm_limited": share(lim),
            "deep_contacts_top_objects": by_obj.most_common(12),
            "contacts_per_object": dict(Counter(name).most_common(12)),
            "deep_world_steps": int(len({(a, b) for a, b in zip(w[deep], step[deep])})),
            "warp_flag_steps": dict(self.flags),
        }

    def worst(self, k: int) -> list[tuple]:
        """(depth, world, step, part, object) of the k deepest contacts, one per world-step."""
        seen, out = set(), []
        for row in sorted(self.rows, key=lambda r: -r[0]):
            if (row[10], row[9]) not in seen:
                seen.add((row[10], row[9]))
                out.append((row[0], row[10], row[9], row[2], row[3]))
            if len(out) == k:
                break
        return out


def part_of(name: str) -> str:
    """Hand part of a hand geom name: pad, distal (fingertip link), finger (other phalanges), palm."""
    if name.endswith("_elastomer"):
        return "pad"
    if "_DP" in name or "distal" in name.lower():
        return "distal"
    return "finger" if any(f"_{f}_" in name for f in ("thumb", "index", "middle", "ring", "pinky")) else "palm"


def run(a) -> dict:
    """One configuration: drive, record, optionally render the deepest contacts."""
    patch = dict(kv.split("=", 1) for kv in a.patch)
    env = make_env(a.preset, a.set, patch, a.worlds, a.backend)
    torch.manual_seed(a.seed)
    rec, obs = Recorder(env), env.reset()
    ex = Explorer(env, seed=a.seed) if a.mode == "explorer" else None
    states, events = {}, Counter()
    for s in range(a.steps):
        if a.mode == "spawn":  # new episodes only: contacts in the reset state itself
            env.reset_worlds(torch.ones(env.n, dtype=torch.bool, device=env.device))
        else:
            act = ex.act(obs) if ex else (torch.randn(env.n, 28) * a.std).clamp(-1, 1)
            obs, _, _, info = env.step(act)
            lifted = info["m/lifted_frac"] > 0  # an object carried by the hand alone, above the table
            events.update({"lifted_world_steps": int(lifted.sum()), "lifted_without_pad_touch": int(
                (lifted & ~info["sense"]).sum()), "successes": int(info["success"].sum()),
                "successes_without_pad_touch": int((info["success"] & ~info["sense"]).sum())})
        n0 = len(rec.rows)
        rec(s)
        if a.frames and any(r[0] > 0.005 for r in rec.rows[n0:]):  # keep the display state of deep world-steps
            for wi in {r[10] for r in rec.rows[n0:] if r[0] > 0.005}:
                states[(wi, s)] = env.world_state(wi)
    out = rec.summary() | {"preset": a.preset, "mode": a.mode, "set": a.set, "patch": patch, "worlds": a.worlds,
                           "steps": a.steps, "backend": a.backend, "worst": rec.worst(8), "events": dict(events)}
    if getattr(env, "start_axes", None) is not None:  # start heights: the tallest objects vs the highest start
        top = env.bank_top.cpu().numpy()
        out["start"] = {"tallest_object_top_m": {f"p{p}": round(float(np.percentile(top, p)), 3) for p in (50, 90, 99)}
                        | {"max": round(float(top.max()), 3)}, "tcp_start_cap_m": round(float(env.start_axes[2][-1]), 3),
                        "tcp_above_lowest_hand_point_m": round(env.hand_below_tcp, 3),
                        "states_capped": round(float((top + env.cfg.start.clearance + env.hand_below_tcp
                                                      > float(env.start_axes[2][-1])).mean()), 3),
                        "lattice_ik_error_m": lattice_error(env)}
    if a.frames:
        render(env, states, rec.worst(a.frames), OUT / a.tag)
    if hasattr(env.sim, "pool"):
        env.sim.pool.shutdown()
    return out


def lattice_error(env: BinEnv) -> dict:
    """Largest tcp position error (m) of the start / explorer IK lattices, straight-down and tilted (CPU kinematics)."""
    import mujoco
    ex, m = Explorer(env), env.mjm
    d, q_arm = mujoco.MjData(m), env.qadr[:6].cpu().numpy()
    d.qpos[:] = env.qpos0.cpu().numpy()
    out = {}
    for k, name in enumerate(("down", "tilted")):
        err = 0.0
        for idx in np.ndindex(*ex.q_lattice.shape[1:4]):
            d.qpos[q_arm] = ex.q_lattice[(k, *idx)].cpu().numpy()
            mujoco.mj_kinematics(m, d)
            err = max(err, float(np.linalg.norm(d.site_xpos[env.tcp_site] - [ex.axes[i][idx[i]] for i in range(3)])))
        out[name] = round(err, 4)
    return out


def render(env: BinEnv, states: dict, worst: list, folder: Path) -> None:
    """Three-view PNG (overview, side, hand) of each of the deepest contacts."""
    from PIL import Image

    from tacfind.envs.render import WorldRenderer
    folder.mkdir(parents=True, exist_ok=True)
    rnd = WorldRenderer(env, ["overview", "side", "hand"])
    for k, (depth, wi, s, part, name) in enumerate(worst):
        if (wi, s) in states:
            img = rnd(wi, states[(wi, s)])
            Image.fromarray(img).save(folder / f"{k:02d}_w{wi}_s{s}_{part}_{depth * 1e3:.0f}mm_{name[:30]}.png")
    rnd.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", choices=tuple(PRESETS), default="gso")
    ap.add_argument("--mode", choices=("random", "explorer", "spawn"), default="random")
    ap.add_argument("--set", nargs="*", default=[], help="Hydra overrides, e.g. env.hand_force_cap=null")
    ap.add_argument("--patch", nargs="*", default=[], help="model edits of object geoms: prio= solref= condim= ...")
    ap.add_argument("--worlds", type=int, default=24)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--std", type=float, default=0.37)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--backend", choices=("cpu", "warp"), default="cpu")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    a.tag = a.tag or f"{a.preset}_{a.mode}"
    set_title(f"deep_contact_{a.tag}")
    torch.set_num_threads(4)
    out = run(a)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{a.tag}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
