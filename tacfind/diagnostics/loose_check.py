"""Are the loose-grasp starts (`env.start.pregrasp.loose`, envs/pregrasp.py) poor but repairable grasps? Builds a
preset's bank on the CPU and starts every world from a loose state, three ways: the hand targets kept (nothing done),
the squeeze restored (the explorer's own hand targets, reached within the per-step limit), and the hand opened (all
hand actions -1: the worst answer).

Not part of the training pipeline. Reports per response the share still carried after `--hold` s and the grip quality g
then; and, at reset, g after 3 steps (g needs contact forces), the deepest hand-object and hand-table contact, and
the squeeze. Writes multi-view PNGs (overview, side, hand, thumb-side close-up) of starts of different objects.
    python -m tacfind.diagnostics.loose_check [--worlds 32] [--rounds 4] [overrides ...]
Writes runs/dev/loose_check/summary.json and the PNGs.
"""

import argparse
import json

import numpy as np
import torch
from hydra import compose, initialize_config_dir

from tacfind.diagnostics.pregrasp_check import depths
from tacfind.envs.bin_env import REPO, BinEnv
from tacfind.envs.pregrasp import PregraspBank
from tacfind.proc import set_title

OUT = REPO / "runs" / "dev" / "loose_check"
RESPONSES = ("keep", "squeeze", "open")


def respond(env: BinEnv, how: str, full: torch.Tensor) -> torch.Tensor:
    """(N, 28) action of a response; `full` (N, 28): the joint targets of the explorer's whole squeeze, rad."""
    action = torch.zeros(env.n, 28)
    if how == "squeeze":
        action = ((full - env.q_target) / env.step_size).clamp(-1, 1)
    elif how == "open":
        action[:, 6:] = -1.0
    return action


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--preset", default="blind_firm_grip_ycb_scratch")
    ap.add_argument("--worlds", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--hold", type=float, default=1.0)
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    set_title("loose_check")
    torch.set_num_threads(4)
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [f"+experiment={a.preset}", "env.sim=cpu", "device=cpu", "env.bank_size=64",
                                 "env.start.pregrasp.loose.share=1.0", *a.overrides])
    env = BinEnv(cfg.env, a.worlds, history=cfg.history, device="cpu", seed=0)
    bank = PregraspBank(env, cfg.env.start.pregrasp)
    stats, rows = bank.build(), torch.arange(env.n)
    bank.p, picked, pick = 1.0, {}, bank.pick

    def keep(mask):  # remember the state each world starts from
        use, st = pick(mask)
        picked.update(use=use.clone(), **{k: v.clone() for k, v in st.items()})
        return use, st

    bank.pick = keep
    names = {i: env.split_objects[j].family for j, i in enumerate(env.lib_ids.tolist())}
    out, shots, start = {k: [] for k in RESPONSES}, {}, []
    for r in range(a.rounds):
        for how in RESPONSES:
            env.gen.manual_seed(1000 + r)  # the same starts for every response
            env.task.shake = None  # the grasp alone, no force pulses
            env.reset_worlds(torch.ones(env.n, dtype=torch.bool))
            loose, aim = env.from_loose.clone(), picked["aim_lib"]
            slot = (env.lib_of(env.active) == aim[:, None]).float().argmax(1)
            obj_d, tab_d = depths(env)
            full = env.q_target.clone()  # the explorer's lead = the kept lead / the drawn fraction
            full[:, 6:] = picked["hand"] + picked["lead"] / picked["fraction"]
            state = {i: env.world_state(i) for i in range(env.n)} if how == "keep" and r == 0 else {}
            for t in range(round(a.hold / (cfg.env.timestep * cfg.env.substeps))):
                env.step(respond(env, how, full))
                if t == 2:
                    g3, digits = env.task.grip.g[rows, slot].clone(), env.last["c/grip_digits"].clone()
            carried = env._extent_z()[rows, slot] > cfg.env.collect.carried_clearance
            for i in loose.nonzero()[:, 0].tolist():
                out[how].append((float(carried[i]), float(env.task.grip.g[i, slot[i]])))
                if how == "keep":
                    start.append((obj_d[i], tab_d[i], float(g3[i]), float(digits[i]), float(picked["fraction"][i])))
                    if i in state:
                        shots.setdefault(names[int(aim[i])], (i, state[i]))
    s = np.array(start)
    summary = {"bank": stats, "starts": len(s),
               "object_depth_mm_p50_p95_max": (1000 * np.percentile(s[:, 0], [50, 95, 100])).round(2).tolist(),
               "table_depth_mm_max": round(1000 * float(s[:, 1].max()), 2),
               "g_after_3_steps_p10_p50_p90": np.percentile(s[:, 2], [10, 50, 90]).round(3).tolist(),
               "after_hold": {k: {"carried": round(float(np.mean([x[0] for x in v])), 3),
                                  "g_median": round(float(np.median([x[1] for x in v])), 3)} for k, v in out.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    render(env, shots)


def render(env: BinEnv, shots: dict) -> None:
    """PNGs (overview, side, hand, close-up from the thumb's side) of three objects' loose starts."""
    from PIL import Image

    from tacfind.envs.render import WorldRenderer
    rnd = WorldRenderer(env, ["overview", "side", "hand", "grasp"], "showcase_views")
    for name in sorted(shots)[::max(1, len(shots) // 3)][:3]:
        i, st = shots[name]
        Image.fromarray(rnd(i, st)).save(OUT / f"loose_{name}.png")
    rnd.close()


if __name__ == "__main__":
    main()
