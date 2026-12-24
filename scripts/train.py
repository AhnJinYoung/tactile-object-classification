"""Training entry point (Hydra): one run = configs/config.yaml + overrides -> runs/<timestamp>_<name>/.

    python scripts/train.py +experiment=E001_baseline
    python scripts/train.py -m history=10,30,60          # sequential sweep in this process (use launch.py on GPUs)
    python scripts/train.py +experiment=collector gpus=[0,1,2,3]   # one run, data-parallel over 4 GPUs (dist.py)
"""

import os
import signal
import sys
import traceback

os.environ.setdefault("MUJOCO_GL", "egl")  # headless rendering of the videos; must precede the mujoco import

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

from tacfind.proc import proc_title, set_title  # noqa: E402
from tacfind.train import dist  # noqa: E402
from tacfind.train.checkpoint import load_resume  # noqa: E402
from tacfind.train.logger import RunLogger  # noqa: E402
from tacfind.train.trainer import Trainer  # noqa: E402


def train(cfg: DictConfig, choices: dict | None = None, overrides: list[str] | None = None) -> RunLogger | None:
    """Run every selected stage of `cfg`; the run directory's summary ends "done" or "failed".

    Args:
        cfg: root config. choices: selected option of every config group. overrides: command-line overrides.
    Returns:
        the run's logger (its `dir` is the run directory); None on data-parallel workers other than rank 0.
    """
    set_title(proc_title(cfg))
    rank, _ = dist.rank_world()
    r = load_resume(cfg.resume, "cpu") if cfg.resume else None
    meta = {"kind": "train", "choices": choices or {}, "overrides": overrides or [], "gpus": list(cfg.gpus or [])}
    logger = RunLogger(cfg, meta, r and r["env_steps"], r and r["time"]) if rank == 0 else None
    trainer = None
    try:
        trainer = Trainer(cfg, logger, training=True)
        trainer.run()
        if logger:
            logger.close("done")
    except dist.Stopped as stop:
        if logger:
            logger.close("paused")
        print(stop, flush=True)
    except BaseException:
        traceback.print_exc()  # before any cleanup: a cleanup that blocks must not hide the cause
        sys.stdout.flush(), sys.stderr.flush()
        if logger:
            logger.close("failed")
        if dist.rank_world()[1] > 1:  # leaving the group would wait for the others forever: exit, the launcher
            os._exit(1)  # stops them
        raise
    finally:
        if trainer is not None:
            trainer.close()  # live viewer, cpu backend threads (a sweep runs several jobs in one process)
    if logger:
        print(f"run directory: {logger.dir}")
    return logger


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    if cfg.gpus and len(cfg.gpus) > 1 and "RANK" not in os.environ:  # the launcher of a data-parallel run
        set_title(proc_title(cfg))
        sys.exit(dist.spawn(sys.argv, list(cfg.gpus), cfg.worker_caps))
    signal.signal(signal.SIGINT, dist.request_stop)  # pause cleanly: finish the iteration, save latest.pt
    signal.signal(signal.SIGTERM, dist.request_stop)
    hc = HydraConfig.get()
    choices = {k: v for k, v in hc.runtime.choices.items() if not k.startswith("hydra")}
    train(cfg, {"experiment": None} | choices, list(hc.overrides.task))


if __name__ == "__main__":
    main()
