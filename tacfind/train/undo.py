"""One-step undo of an optimiser, used by `Trainer.update` with `ppo.max_kl`.

A minibatch with an extreme value target can move the policy far in a single step. Stopping the update there is not
enough: the bad step stays, every later update starts from it, takes one more step and stops again, and the policy drifts
away (v37 at 425 M steps). So the step is taken back, together with the optimiser's running averages.
"""

import torch


class Undo:
    """Keeps the parameters and the optimiser state from before the latest step."""

    def __init__(self, params: list[torch.nn.Parameter], opt: torch.optim.Optimizer):
        self.params, self.opt, self.saved = params, opt, None

    def keep(self) -> None:
        """Store the current state; call it right before `opt.step()`."""
        self.saved = [(p.detach().clone(), {k: v.clone() if torch.is_tensor(v) else v
                                            for k, v in self.opt.state.get(p, {}).items()}) for p in self.params]

    def restore(self) -> None:
        """Take the latest step back (nothing happens before the first `keep`)."""
        for p, (data, state) in zip(self.params, self.saved or []):
            p.data.copy_(data)
            if state:
                self.opt.state[p] = state
            else:
                self.opt.state.pop(p, None)
        self.saved = None
