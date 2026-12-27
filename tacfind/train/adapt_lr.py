"""Learning rate that follows the KL of the PPO updates (`ppo.lr_adapt`), used by `Trainer.update`.

At a fixed rate the 8 M policies became more sensitive during training, until a single step exceeded `ppo.max_kl` and
nearly every update was undone (v35, v37). As in rsl_rl the rate falls when the KL is large and rises when it is small,
but once per update, not per minibatch.
"""

LR_MIN = 1e-5  # as in rsl_rl


def adapt_lr(lr: float, factor: float, lr_max: float, cut_short: bool, kl: float, target_kl: float) -> float:
    """The learning rate of the next update.

    Args:
        lr: rate of this update. factor: step of the change (> 1). lr_max: the stage's rate, never exceeded.
        cut_short: `target_kl` stopped the epochs before the last one, or `max_kl` halted the update.
        kl: mean KL of the last epoch (read only after a complete update). target_kl: `ppo.target_kl`.
    """
    if cut_short:
        lr /= factor
    elif kl < target_kl / 2:
        lr *= factor
    return min(max(lr, LR_MIN), lr_max)
