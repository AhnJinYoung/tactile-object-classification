"""Zero-shot probe: perception metrics on worlds of zero-shot objects, measured during a perception stage.

A second, smaller `BinEnv` on the zero-shot split runs beside the training worlds on the same device. Every `every`
iterations the trainer lends it its collect / window / loss code (by swapping in the probe's env, rollout storage and
library for the duration of `run`): the stage's actor drives the zero-shot worlds for `iters` rollouts, then every
window of the last rollout is scored without gradients against the zero-shot library (retrieval among the scene's
objects and among all zero-shot objects, confidence loss and AUROC, data coverage). Nothing is trained on it.
In a target-finding PPO stage (`trainer.find`) the probe instead reports the task's rates over its `iters` rollouts
(`logger.rates`: success, wrong pick, timeout, pick precision, confidence at the events, scene statistics, spatial
memory) as `heldout/...`.
"""

from contextlib import contextmanager

import torch
from omegaconf import DictConfig

from tacfind.envs.bin_env import BinEnv
from tacfind.envs.explorer import scripted
from tacfind.train.logger import rates
from tacfind.train.rollout import Rollout
from tacfind.train.stages import Stage
from tacfind.train.viz import DATA_OBJECT, HELDOUT_OBJECT

SWAPPED = ("env", "N", "buf", "obs", "clouds", "lib_pos", "explorer", "ep_ret", "ep_len", "contact_steps", "clip",
           "live", "augment", "memory", "noise")  # trainer state that belongs to one set of worlds


class HeldoutProbe:
    """Zero-shot-object worlds and their scoring.

    Args:
        tr: the trainer (its config, device, model and history length). cfg: `heldout_probe` (every, n_envs, iters).
    """

    def __init__(self, tr, cfg: DictConfig):
        self.every, self.iters = cfg.every, cfg.iters
        seed = tr.cfg.seed + 7919 * (tr.rank + 1)  # streams apart from every training worker's
        env = BinEnv(tr.cfg.env, cfg.n_envs, tr.H, str(tr.dev), seed, "heldout")
        lib_pos = torch.full((len(env.clouds),), -1, dtype=torch.long, device=tr.dev)
        lib_pos[env.lib_ids] = torch.arange(len(env.lib_ids), device=tr.dev)
        zeros = lambda dt=torch.float32: torch.zeros(cfg.n_envs, dtype=dt, device=tr.dev)  # noqa: E731
        self.state = dict(env=env, N=cfg.n_envs, buf=Rollout(cfg.n_envs, tr.T, tr.H, len(env.clouds), tr.dev),
                          obs=env.reset(), clouds=env.clouds[env.lib_ids], lib_pos=lib_pos, explorer=scripted(env, seed),
                          ep_ret=zeros(), ep_len=zeros(), contact_steps=zeros(torch.long), clip=None, live=None,
                          augment=False, memory=tr.new_memory(env), noise=tr.new_noise(cfg.n_envs))
        with self.lent(tr):
            tr._store_obs(tr.T + tr.H - 1, tr.obs, None)  # the "next" slot, as in the trainer

    @contextmanager
    def lent(self, tr):
        """Swap the probe's worlds into the trainer for the duration of the block (and keep their new state)."""
        mine = {k: getattr(tr, k) for k in SWAPPED}
        for k in SWAPPED:
            setattr(tr, k, self.state[k])
        try:
            yield
        finally:
            self.state = {k: getattr(tr, k) for k in SWAPPED}
            for k, v in mine.items():
                setattr(tr, k, v)

    @torch.no_grad()
    def run(self, tr, stage: Stage, it: int) -> dict:
        """Roll out `iters` iterations with the stage's actor, score the last one's windows.

        Returns:
            `heldout/...` scalars (device tensors) and `heldout_obj/<name>` shares of touched windows.
        """
        self.state["env"].free_share = tr.env.free_share  # the same hand freedom as in training (soft coupling)
        if not tr.perceives(stage):
            return self.task_rates(tr, stage, it)
        score = Stage("heldout", stage.actor, 0, [], {"contrastive": 1.0, "confidence": 1.0}, 0.0, 1, stage.batch_size)
        recompute, tr.recompute = tr.recompute, (False, False)
        with self.lent(tr):
            for _ in range(self.iters):
                sums = tr.collect(score, it)
            tr.model.eval()
            terms = {}
            samples = torch.arange(tr.T * tr.N, device=tr.dev)
            for mb in samples.split(stage.batch_size):
                for k, v in tr.losses(score, mb // tr.N, mb % tr.N, None, None)[1].items():
                    terms.setdefault(k, []).append(v.float())
        tr.recompute = recompute
        out = {"contact_frac": sums["contact"] / sums["steps"]}
        out |= {k: torch.stack(v).nanmean() for k, v in terms.items()}
        return {(f"{HELDOUT_OBJECT}{k[len(DATA_OBJECT):]}" if k.startswith(DATA_OBJECT) else
                 f"heldout/{k.replace('/', '_')}"): v for k, v in out.items()}

    @torch.no_grad()
    def task_rates(self, tr, stage: Stage, it: int) -> dict:
        """The stage's actor on the zero-shot worlds for `iters` rollouts (no loss, no learning); their summed episode
        and event counts as rates: `heldout/<rollout or conf name>` scalars (device tensors)."""
        act = Stage("heldout", stage.actor, 0, [], {}, 0.0, 1, stage.batch_size)
        with self.lent(tr):
            sums = [tr.collect(act, it) for _ in range(self.iters)]
        total = {k: sum(s[k] for s in sums) for k in sums[0]}
        prefix = {"rollout": "", "conf": "conf_", "reward": "reward_", "rel": "rel_", "mem": "mem_"}
        return {f"heldout/{prefix[k.split('/')[0]]}{k.split('/', 1)[1]}": v for k, v in rates(total).items()
                if k.split("/")[0] in prefix}
