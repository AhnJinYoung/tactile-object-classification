"""Evaluate a trained run (or the scripted explorer) on the train or zero-shot ("test") objects.

    python scripts/evaluate.py --run runs/20261201-120000_E001_baseline --split test --episodes 200
    python scripts/evaluate.py --actor explorer --split test n_envs=64            # no checkpoint needed
    python scripts/evaluate.py --run <run> --split train --showcase <dir> --clutter 3 n_envs=160 device=cpu env.sim=cpu

Writes a new run directory runs/<timestamp>_eval_<source>_<split>_<actor>/ (summary.json, metrics.jsonl with one
row of stage "eval", videos/eval_<actor>.mp4). Trailing key=value arguments override the config. --showcase <dir>
instead films and scores every object of the split alone on the table (`tacfind/viz/showcase.py`; collect task):
n_envs worlds are split evenly over the objects, each world runs ceil(attempts / (n_envs / objects)) episodes.
--trace <dir> plays the first episode of n_envs standard scenes and writes a typical target lift and distractor lift
with every intermediate of the perception networks (`tacfind/viz/trace.py`), for the report page.
--find-eval <dir> evaluates a target-finding run (`tacfind/train/find_eval.py`): every world plays its first
--find-episodes episodes (mean action) and --find-sampled episodes (sampled actions) with the target on the table and
without it (`env.target_absent`), into <dir>/eval_<split>.json with typical clips (--clips <scene>_<outcome>=<count>):
    python scripts/evaluate.py --run <v15 run> --split train --find-eval <dir> --clips absent_pick=3,absent_none=3,\
present_target=2,present_none=1 n_envs=128 device=cpu env.sim=cpu
--refilm with --find-eval <dir> films the clips listed in <dir>/eval_<split>.json again (same episodes, current
layout; replays only the first --keep episodes per world; give the evaluation's n_envs, device and env.sim).
--failures <dir> replays the --find-eval mean-action rollouts (same seed and episodes) with per-episode records for the
failure analysis (`tacfind/train/find_failures.py`) into <dir>/failures_<split>.npz; with --failure-clips it films the
episodes listed in <dir>/clip_select_<split>.json instead (`tacfind/viz/failure_clips.py`). Given together with
--find-eval, the records come from the evaluation's own mean-action rollouts (no replay).
--probe <dir> trains linear and k-NN heads on frozen features of contact steps (sampled actions of the run's actor;
`tacfind/train/probe_features.py`) on both splits; --probe-with adds runs whose matchers read the same windows:
    python scripts/evaluate.py --run <v14 run> --probe <dir> --probe-with <v13 run> n_envs=2048
--confusability <dir> writes the shape, shape-code and touch data of the confusability analysis of a find run
(`tacfind/diagnostics/confusability.py`; mean actions; --samples, --probe-stride, --cap, --confuse-iters); the
analysis itself runs on those files: python -m tacfind.diagnostics.confuse_report <dir> <failures dir>
--memory-probe <dir> plays --find-episodes mean-action episodes per world with the target on the table and the
failure records with the search / grid-memory trace (`tacfind/diagnostics/memory_trace.py`), the memory actor's input
block optionally ablated (--ablate zero | reset | time_left | cells), into <dir>/<ablation>/failures_<split>.npz.
--pick-gate <dir> replays --find-episodes mean-action episodes per world for every --gate-taus value with a pick gate on
the confidence (`tacfind/diagnostics/pick_gate.py`; tau 0 = ungated, with the per-carry confidence statistics).
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering; must precede the mujoco import

from pathlib import Path  # noqa: E402

from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from tacfind.control.latent_hand import use_run_code  # noqa: E402
from tacfind.proc import set_title  # noqa: E402
from tacfind.train.evaluate import evaluate  # noqa: E402
from tacfind.train.logger import RunLogger  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="trained run directory (required for --actor policy)")
    ap.add_argument("--ckpt", default="last", help="checkpoint name in <run>/ckpt/ (a stage name or last)")
    ap.add_argument("--actor", choices=["policy", "explorer"], default="policy")
    ap.add_argument("--split", choices=["train", "test"], default="test", help="test = zero-shot library objects")
    ap.add_argument("--episodes", type=int, default=100, help="finished episodes to collect")
    ap.add_argument("--stochastic", action="store_true", help="sample policy actions instead of the mean")
    ap.add_argument("--showcase", type=Path, help="output directory of the per-object showcase (needs --run)")
    ap.add_argument("--objects", nargs="+", help="showcase: these split objects only (default: the whole split)")
    ap.add_argument("--attempts", type=int, default=20, help="showcase: scored attempts per object")
    ap.add_argument("--keep", type=int, default=3, help="showcase / find-eval: first episodes per world filmed")
    ap.add_argument("--clutter", type=int, default=0, help="showcase: cluttered scenes (5-8 objects) to film")
    ap.add_argument("--clutter-s", type=float, default=18.0, help="showcase: length of a cluttered scene, s")
    ap.add_argument("--stride", type=int, default=2, help="showcase: control steps per video frame")
    ap.add_argument("--fail-clips-below", type=float, default=0.0,
                    help="showcase: also film a failed attempt of objects with a success rate below this")
    ap.add_argument("--clutter-fail", type=int, default=0,
                    help="showcase: film this many failed episodes of the standard 3-8-object scenes")
    ap.add_argument("--trace", type=Path, help="output directory of the perception trace of one target lift and one "
                    "distractor lift (needs --run; `tacfind/viz/trace.py`; n_envs = worlds scanned)")
    ap.add_argument("--find-eval", type=Path, help="output directory of the target-finding evaluation (needs --run)")
    ap.add_argument("--find-episodes", type=int, default=32, help="find-eval: mean-action episodes per world")
    ap.add_argument("--find-sampled", type=int, default=8, help="find-eval: sampled-action episodes per world")
    ap.add_argument("--film", type=int, default=24, help="find-eval: worlds whose first --keep episodes may be filmed")
    ap.add_argument("--clips", default="", help="find-eval: clips to film, comma-separated "
                    "<present|absent>_<target|other|none|fail|pick>=<count>")
    ap.add_argument("--failures", type=Path, help="output directory of the failure records (needs --run)")
    ap.add_argument("--failure-clips", action="store_true", help="failures: film the chosen failure episodes")
    ap.add_argument("--refilm", action="store_true", help="find-eval: only film the listed clips again")
    ap.add_argument("--probe", type=Path, help="output directory of the frozen-feature probe (needs --run)")
    ap.add_argument("--probe-with", type=Path, nargs="*", default=[],
                    help="probe: further run directories with the same frozen touch encoder and actor")
    ap.add_argument("--confusability", type=Path, help="output directory of the confusability data (needs --run)")
    ap.add_argument("--pick-gate", type=Path, help="output directory of the pick-gate evaluation (needs --run)")
    ap.add_argument("--gate-taus", default="off", help="pick gate: comma-separated thresholds (off = no gate)")
    ap.add_argument("--gate-stat", choices=["now", "mean", "margin"], default="now", help="pick gate: statistic")
    ap.add_argument("--gate-scene", action="store_true", help="pick gate: record the matcher's confidence for every "
                    "split object per carry (needed by --gate-stat margin)")
    ap.add_argument("--memory-probe", type=Path, help="output directory of the search / memory trace (needs --run)")
    ap.add_argument("--ablate", default="none", help="memory probe: none | zero | reset | time_left | cells")
    ap.add_argument("--confuse-iters", type=int, default=150, help="confusability: most rollouts of T steps")
    ap.add_argument("--samples", type=int, default=300_000, help="probe / confusability: contact steps to collect")
    ap.add_argument("--probe-stride", type=int, default=4, help="probe / confusability: steps between collected steps")
    ap.add_argument("--cap", type=int, default=12_000, help="probe / confusability: most collected steps per object")
    ap.add_argument("overrides", nargs="*", help="config overrides key=value, e.g. n_envs=256 viz_steps=300")
    args = ap.parse_args()
    if args.run is None and (args.actor == "policy" or args.showcase or args.trace or args.probe or args.find_eval
                             or args.failures or args.confusability or args.pick_gate or args.memory_probe):
        ap.error("--actor policy needs --run")
    if args.run:
        cfg = OmegaConf.merge(OmegaConf.load(args.run / "config.yaml"), OmegaConf.from_dotlist(args.overrides))
        cfg.init_from, source = str(args.run / "ckpt" / f"{args.ckpt}.pt"), args.run.name.split("_", 1)[-1]
        use_run_code(cfg, args.run)
        cfg.init_only = None  # the run's own weights, as trained: none of the init-time transforms of a new run
        for k in ("from_blind", "reset_log_std", "floor_log_std"):
            if k in cfg.policy:
                cfg.policy[k] = None
    else:
        with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
            cfg = compose("config", args.overrides)
        source = "untrained"
    if args.trace:
        from tacfind.viz.trace import trace
        set_title(f"trace_{source}")
        args.trace.mkdir(parents=True, exist_ok=True)
        trace(cfg, args.trace, "heldout" if args.split == "test" else "train", f"{source} {args.ckpt} (mean action)",
              cfg.n_envs)
        return
    if args.find_eval:
        from tacfind.train.find_eval import find_eval
        set_title(f"find_eval_{source}")
        if args.refilm:
            from tacfind.train.find_eval import refilm
            refilm(cfg, args.find_eval, "heldout" if args.split == "test" else "train", f"{source} {args.ckpt}",
                   args.film, args.keep)
            return
        clips = {k: int(v) for k, v in (c.split("=") for c in args.clips.split(",") if c)}
        find_eval(cfg, args.find_eval, "heldout" if args.split == "test" else "train", f"{source} {args.ckpt}",
                  args.find_episodes, args.find_sampled, args.film, args.keep, clips, failures=args.failures)
        return
    if args.failures:
        from tacfind.train.find_failures import failure_records
        set_title(f"failures_{source}")
        if args.failure_clips:
            from tacfind.viz.failure_clips import failure_clips
            failure_clips(cfg, args.failures, "heldout" if args.split == "test" else "train", f"{source} {args.ckpt}")
            return
        failure_records(cfg, args.failures, "heldout" if args.split == "test" else "train", args.find_episodes)
        return
    if args.memory_probe:
        from tacfind.diagnostics.memory_trace import memory_probe
        set_title(f"memprobe_{source}")
        memory_probe(cfg, args.memory_probe, "heldout" if args.split == "test" else "train", args.find_episodes,
                     args.ablate)
        return
    if args.pick_gate:
        from tacfind.diagnostics.pick_gate import gate_eval
        set_title(f"gate_{source}")
        gate_eval(cfg, args.pick_gate, "heldout" if args.split == "test" else "train",
                  [None if t == "off" else float(t) for t in args.gate_taus.split(",")], args.gate_stat,
                  args.find_episodes, args.gate_scene or args.gate_stat == "margin")
        return
    if args.confusability:
        from tacfind.diagnostics.confusability import run
        set_title(f"confuse_{source}")
        run(cfg, args.confusability, "heldout" if args.split == "test" else "train", cfg.n_envs, args.samples,
            args.probe_stride, args.cap, args.confuse_iters)
        return
    if args.probe:
        from tacfind.train.probe_features import run_probe
        set_title(f"probe_{source}")
        run_probe(cfg, args.probe_with, args.probe, cfg.n_envs, args.samples, args.probe_stride, args.cap,
                  " + ".join([args.run.name, *(r.name for r in args.probe_with)]) + f" ({args.ckpt}, sampled actions)")
        return
    if args.showcase:
        from tacfind.viz.showcase import showcase
        set_title(f"showcase_{source}")
        showcase(cfg, args.showcase, "heldout" if args.split == "test" else "train", args.objects, args.attempts,
                 args.keep, args.clutter, args.clutter_s, args.stride, f"{source} {args.ckpt} (mean action)",
                 fail_below=args.fail_clips_below, clutter_fail=args.clutter_fail)
        return
    cfg.name = f"eval_{source}_{args.split}_{args.actor}"
    cfg.wandb.enabled = False
    set_title(cfg.name)
    meta = {"kind": "eval", "source_run": args.run.name if args.run else None, "ckpt": args.ckpt if args.run else None,
            "split": args.split, "actor": args.actor, "overrides": args.overrides}
    logger = RunLogger(cfg, meta)
    try:
        tr = Trainer(cfg, logger, split="heldout" if args.split == "test" else "train")
        rec = evaluate(tr, args.actor, args.episodes, perception=args.run is not None,
                       deterministic=not args.stochastic)
        logger.close("done")
    except BaseException:
        logger.close("failed")
        raise
    print({k: v for k, v in rec.items() if v is not None})
    print(f"run directory: {logger.dir}")


if __name__ == "__main__":
    main()
