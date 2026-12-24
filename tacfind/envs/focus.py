"""More practice on the hard objects (`env.objects.focus`, off by default): weighted draws of the start scenes.

Training objects that are rarely lifted get a weight w = clip(median rate / rate, 1, `max`), rate = lifts per finished
episode the object was in (counted by `CollectTask.count`, exponential mean over iterations with factor `decay`, all
workers together); an object seen in fewer than `min_episodes` such (decayed) episodes keeps w = 1. A settled scene is
drawn with the mean w of its objects, a pregrasp state (`pregrasp.py`) with the w of its aimed object, always within
the world's own object set. A share `few` of the scene bank also holds only `few_n` objects (`BinEnv._n_objects`):
among several objects the policy takes the easiest.
Only a `BinEnv` built with `focus=True` uses it: the training worlds of `scripts/train.py`. Evaluations, the zero-shot
probe and the diagnostics draw uniformly whatever the config says. The counts are not saved: a resumed run starts
from w = 1 and has its weights back after some iterations.
"""

import torch

from tacfind.train import dist


def weighted_pick(u: torch.Tensor, cum: torch.Tensor, start: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Weighted draw inside one block of a sorted table per world (no loop over blocks).

    Args:
        u: (N,) uniform in [0, 1). cum: (M,) cumulative sum of the entries' weights (> 0), float64.
        start, count: (N,) first entry and size of each world's block (count 0: some valid index, not to be used).
    Returns:
        (N,) long entry index, inside the block with probability weight / the block's total weight.
    """
    last = (start + count - 1).clamp(0, len(cum) - 1)
    lo = torch.where(start > 0, cum[(start - 1).clamp(min=0)], 0.0)
    idx = torch.searchsorted(cum, lo + u.double() * (cum[last] - lo), right=True)
    return torch.minimum(torch.maximum(idx, start), last)


class Focus:
    """Lift statistics and draw weights per library object.

    Args:
        env: the `BinEnv` (its scene bank is indexed by `attach` once built). cfg: `objects.focus`.
    """

    def __init__(self, env, cfg):
        self.env, self.cfg = env, cfg
        z = lambda: torch.zeros(len(env.clouds), device=env.device)  # noqa: E731
        self.new_episodes, self.new_lifts = z(), z()  # since the last update, this worker
        self.episodes, self.lifts = z(), z()  # exponential sums, all workers
        self.w = torch.ones(len(env.clouds), device=env.device)

    def attach(self) -> None:
        """Index the env's finished scene bank: the library object in every slot of every scene."""
        env = self.env
        scene_set = torch.repeat_interleave(torch.arange(len(env.bank_count), device=env.device), env.bank_count)
        sets = torch.as_tensor(env.object_sets, device=env.device)
        self.scene_lib = env.lib_ids[sets[scene_set].gather(1, env.bank_active)]  # (M, K)
        self.weigh()

    def count(self, present: torch.Tensor, lib_active: torch.Tensor, lifted: torch.Tensor) -> None:
        """Finished episodes of this step, as `CollectTask.count`: present (N, K) bool, lib_active (N, K), lifted (N,)
        library index or -1."""
        self.new_episodes.scatter_add_(0, lib_active.flatten(), present.flatten().float())
        self.new_lifts.scatter_add_(0, lifted.clamp(min=0), (lifted >= 0).float())

    def update(self, workers: int = 1) -> None:
        """Once per iteration: fold in the new counts of all workers and renew the weights (no host sync)."""
        for total, new in ((self.episodes, self.new_episodes), (self.lifts, self.new_lifts)):
            total.mul_(self.cfg.decay).add_(dist.all_sum(new, workers))
            new.zero_()
        known = self.episodes >= self.cfg.min_episodes
        rate = torch.where(known, self.lifts / self.episodes.clamp(min=1e-6), torch.nan)
        w = (rate.nanmedian() / rate.clamp(min=1e-6)).clamp(1.0, self.cfg.max)
        self.w = torch.where(known, w, 1.0)
        self.weigh()

    def forget(self) -> None:
        """Drop the counts since the last update (episodes that were not training)."""
        self.new_episodes.zero_(), self.new_lifts.zero_()

    def weigh(self) -> None:
        """Cumulative weights of the scene bank and, when there is one, of the pregrasp bank."""
        env, valid = self.env, self.env.bank_valid
        self.scene_cum = ((self.w[self.scene_lib] * valid).sum(1) / valid.sum(1)).double().cumsum(0)
        if env.pregrasp is not None and hasattr(env.pregrasp, "state"):
            env.pregrasp.cum = self.w[env.pregrasp.state["aim_lib"]].double().cumsum(0)

    def metrics(self, per_object: bool) -> dict[str, torch.Tensor]:
        """Logged scalars: largest weight, mean objects per current scene, and the weight per training object."""
        env = self.env
        out = {"focus/w_max": self.w.max(), "focus/scene_objects": env.slot_valid.sum(1).float().mean()}
        if per_object:
            out |= {f"focus/{env.split_objects[j].family}": self.w[i] for j, i in enumerate(env.lib_ids.tolist())}
        return out
