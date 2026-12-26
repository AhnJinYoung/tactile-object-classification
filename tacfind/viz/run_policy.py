"""The newest checkpoint of a run as the driver of the desktop viewer (`scripts/view.py --run`, `window.py`).

Builds the run's env with a few worlds through `showcase.build` and answers `obs -> actions` with the policy's mean
action. The policy's inputs (history window, touch code, matcher and spatial memory where the run has them) come from
the trainer's own `_store_obs` / `_act_all`, one step at a time. While a training writes checkpoints into the run
directory, the weights are reloaded between two steps.
"""

import pickle
import time
from pathlib import Path

import torch
from omegaconf import DictConfig, OmegaConf

from tacfind.control.latent_hand import use_run_code
from tacfind.train.trainer import load_checkpoint
from tacfind.viz.showcase import build

# plain search episodes and no training extras; the caller's overrides come after these
VIEW = ("env.start.pregrasp.enabled=false", "heldout_probe.every=0", "rollout_steps=1", "init_from=null",
        "init_only=null")


def run_config(run: Path, overrides: list[str]) -> DictConfig:
    """The run's resolved config (the newest config_resume<k>.yaml, else config.yaml) for viewing, + `overrides`."""
    resumed = sorted(run.glob("config_resume*.yaml"), key=lambda p: int(p.stem.removeprefix("config_resume")))
    cfg = OmegaConf.load(resumed[-1] if resumed else run / "config.yaml")
    use_run_code(cfg, run)
    return OmegaConf.merge(cfg, OmegaConf.from_dotlist([*VIEW, *overrides]))


def newest_weights(run: Path) -> Path:
    """The checkpoint written last: ckpt/latest.pt or ckpt/last.pt."""
    found = [p for p in (run / "ckpt" / "latest.pt", run / "ckpt" / "last.pt") if p.is_file()]
    if not found:
        raise FileNotFoundError(f"no checkpoint yet: {run / 'ckpt'} holds neither latest.pt nor last.pt")
    return max(found, key=lambda p: p.stat().st_mtime_ns)


class RunPolicy:
    """Env, model and observation history of a run, driven one step at a time.

    Args:
        run: run directory. cfg: its config (`run_config`). split: "train" | "heldout" objects. worlds: N.
        period: seconds between two looks for a newer checkpoint.
    """

    def __init__(self, run: Path, cfg: DictConfig, split: str, worlds: int, period: float = 30.0):
        self.run, self.period = run, period
        self.stamp, self.label = None, ""  # (file name, mtime) and description of the loaded checkpoint
        self.episodes = self.successes = 0  # finished episodes of all worlds
        self.counted = None  # `env.last` (one dict per step) already in the counts
        newest_weights(run)  # fail before the slow env build
        self.trainer = build(cfg, split, worlds, {})
        self.trainer.deterministic = True
        self.env = self.trainer.env
        self.load()

    def load(self) -> bool:
        """Load the newest weights unless they are the loaded ones; returns whether they were new."""
        path = newest_weights(self.run)
        stamp = (path.name, path.stat().st_mtime_ns)
        self.next_check = time.monotonic() + self.period
        if stamp == self.stamp:
            return False
        state, tr = load_checkpoint(path, self.trainer.dev), self.trainer
        tr.model.load_state_dict(state["model"])
        tr.model.eval()
        with torch.no_grad():  # target codes of the library: only a policy that looks for a target needs them
            self.code = tr.model.encode_target(tr.clouds) if tr.find or not tr.model.blind else None
        self.stamp = stamp
        self.label = f"{path.name}: iteration {state['iter']}, {state['env_steps'] / 1e6:.1f} M env steps"
        print(f"[view] loaded {self.label}", flush=True)
        return True

    def refresh(self) -> None:
        """Every `period` seconds: `load`. A checkpoint that cannot be read (being written) is tried again later."""
        if time.monotonic() < self.next_check:
            return
        try:
            self.load()
        except (OSError, EOFError, RuntimeError, pickle.UnpicklingError) as err:
            print(f"[view] checkpoint not loaded, next try in {self.period:.0f} s: {str(err)[:200]}", flush=True)

    def status(self) -> list[tuple[str, str]]:
        """Rows (name, text) for the window: run, loaded checkpoint, successes so far."""
        return [("run", self.run.resolve().name), ("checkpoint", self.label),
                ("successes", f"{self.successes} of {self.episodes} episodes")]

    @torch.no_grad()
    def act(self, obs: dict) -> torch.Tensor:
        """Mean actions (N, act_dim) for the observation of `BinEnv.step` / `reset`; call once per step, in order. A world
        whose obs["first"] is set starts with an empty history."""
        self.refresh()
        tr, last = self.trainer, self.env.last
        if last and last is not self.counted:  # the step that led to this observation; broken physics: no episode
            self.episodes += int((last["done"] & ~last["bad"]).sum())
            self.successes += int((last["success"] & ~last["bad"]).sum())
            self.counted = last
        tr._store_obs(tr.T + tr.H - 1, obs, None)
        tr.buf.advance()  # that observation is now step 0
        out = tr._act_all(0, self.code)
        return out.get("env_action", out["action"])
