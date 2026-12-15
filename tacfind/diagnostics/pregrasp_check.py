"""Are a preset's pregrasp start states valid? Builds the pregrasp bank (`envs/pregrasp.py`) on the CPU, starts every
world from it, holds the start targets for `--hold` s and reports per aimed object the share of valid starts.

Not part of the training pipeline. A start is valid when at reset no hand-object contact is deeper than 5 mm and no
hand-table contact deeper than 2 mm (the bank's own limits), the thumb pad and another pad touch the aimed object
(`capture: touch`), and after the hold the aimed object still rests on the table, has moved less than 2 cm and no
contact is deeper than 5 mm. Three-view PNGs (overview, side, hand) of a few starts: the lightest, the heaviest, the
largest and the smallest aimed objects.
    python -m tacfind.diagnostics.pregrasp_check [--worlds 32] [--rounds 6] [overrides ...]
Writes runs/dev/pregrasp_check/summary.json and the PNGs.
"""

import argparse
import json
from collections import defaultdict

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from tacfind.envs.bin_env import REPO, BinEnv
from tacfind.envs.pregrasp import PregraspBank
from tacfind.proc import set_title

OUT = REPO / "runs" / "dev" / "pregrasp_check"


def depths(env: BinEnv) -> tuple[np.ndarray, np.ndarray]:
    """Deepest hand-object and hand-table contact per world, m."""
    c, table = env.sim.contacts(), env.mjm.geom("table").id
    g, w = c["geom"], c["world"]
    hand = env.hand_geom[g[:, 0]] ^ env.hand_geom[g[:, 1]]
    d = (-c["dist"]).clamp(min=0) * hand * c["valid"]
    on_table = (g == table).any(1)
    deepest = lambda sel: torch.zeros(env.n).scatter_reduce(0, w, d * sel, "amax").numpy()  # noqa: E731
    return deepest(~on_table), deepest(on_table)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", default="blind_pinch_lift_gso_scratch")
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--hold", type=float, default=1.0)
    ap.add_argument("--tag", default="")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    set_title("pregrasp_check")
    global OUT
    OUT = OUT / (a.tag or a.preset)
    torch.set_num_threads(4)
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [f"+experiment={a.preset}", "env.sim=cpu", "device=cpu", "env.bank_size=64"]
                      + a.overrides)
    env = BinEnv(cfg.env, a.worlds, history=cfg.history, device="cpu", seed=0)
    bank = PregraspBank(env, cfg.env.start.pregrasp)
    stats = bank.build()
    bank.p, picked = 1.0, {}
    pick = bank.pick

    def keep(mask):  # remember the state each world starts from (its aimed object)
        use, st = pick(mask)
        picked.update(use=use.clone(), st={k: v.clone() for k, v in st.items()})
        return use, st

    bank.pick = keep
    names = {i: env.split_objects[j].family for j, i in enumerate(env.lib_ids.tolist())}
    mass = {env.split_objects[j].family: env.split_objects[j].mass for j in range(len(env.split_objects))}
    per, failed = defaultdict(lambda: [0, 0]), defaultdict(int)
    shots, rows = {}, torch.arange(env.n)
    hold = round(a.hold / (cfg.env.timestep * cfg.env.substeps))
    for r in range(a.rounds):
        env.reset_worlds(torch.ones(env.n, dtype=torch.bool))
        use, aim = picked["use"], picked["st"]["aim_lib"]
        slot = (env.lib_of(env.active) == aim[:, None]).float().argmax(1)  # slot of the aimed object
        obj_d, tab_d = depths(env)
        touch = env.reading["slot_force"][rows, :, slot] > 0  # (N, 5)
        pos0 = env.sim.xpos[rows, env.obj_body[env.active[rows, slot]]].clone()
        state0 = {i: env.world_state(i) for i in range(env.n)} if r == 0 else {}
        for _ in range(hold):  # hold the start targets: zero increments
            env.step(torch.zeros(env.n, 28))
        obj_d2, _ = depths(env)
        moved = (env.sim.xpos[rows, env.obj_body[env.active[rows, slot]]] - pos0).norm(dim=-1).numpy()
        crit = {"object_depth_at_reset": obj_d <= 0.005, "table_depth_at_reset": tab_d <= 0.002,
                "thumb_and_pad_touch": touch[:, 0].numpy() & touch[:, 1:].any(1).numpy(),
                "object_moved_under_2cm": moved < 0.02, "object_depth_after_hold": obj_d2 <= 0.005}
        ok = use.numpy() & np.logical_and.reduce(list(crit.values()))
        for k, v in crit.items():
            failed[k] += int((use.numpy() & ~v).sum())
        for i in range(env.n):
            if use[i]:
                name = names[int(aim[i])]
                per[name][0] += 1
                per[name][1] += int(ok[i])
                if i in state0:
                    shots.setdefault(name, (i, state0[i], bool(ok[i])))
    total = [sum(v[k] for v in per.values()) for k in (0, 1)]
    out = {"bank": {k: v for k, v in stats.items() if k != "per_object"}, "bank_per_object": stats.get("per_object"),
           "starts": total[0], "valid_share": round(total[1] / max(total[0], 1), 3), "failed": dict(failed),
           "per_object": {n: {"starts": v[0], "valid": round(v[1] / v[0], 2), "mass_kg": round(mass[n], 3)}
                          for n, v in sorted(per.items())}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    render(env, shots, mass)


def render(env: BinEnv, shots: dict, mass: dict) -> None:
    """Three-view PNGs of the starts of the lightest, heaviest, largest and smallest aimed objects."""
    from PIL import Image

    from tacfind.envs.render import WorldRenderer
    size = {o.family: float(np.ptp(o.cloud[:, :3], 0).max()) for o in env.split_objects}
    pick = {"lightest": min(shots, key=mass.get), "heaviest": max(shots, key=mass.get),
            "largest": max(shots, key=size.get), "smallest": min(shots, key=size.get)}
    rnd = WorldRenderer(env, ["overview", "side", "hand"])
    for tag, name in pick.items():
        i, st, ok = shots[name]
        Image.fromarray(rnd(i, st)).save(OUT / f"{tag}_{'valid' if ok else 'INVALID'}_{name[:40]}.png")
    rnd.close()


if __name__ == "__main__":
    main()
