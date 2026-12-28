"""The trainer's Adam: one group for everything, or (`ppo.critic_lr`) the critic apart from the rest.

In v38 and v39 the value loss (squared returns, gradient norm 500 to 1000) also trained the touch encoder that the actor
reads, against a policy gradient of about 1. At equal learning rate two thirds of the change of the policy came from the
value loss and gained nothing, and `ppo.lr_adapt` answered it by lowering the one rate to its floor, the critic's too.
"""

import torch

from tacfind.networks.model import TacFind


def make_optimizer(model: TacFind, params: list[torch.nn.Parameter], lr: float, critic_lr: float | None,
                   state: dict | None = None, adaptive: bool = False) -> torch.optim.Adam:
    """Adam over `params`; group 0 holds what the policy loss trains (its rate may adapt), group 1 the critic.

    Args:
        model: its `policy.critic_apart` is set here. params: the stage's trainable parameters.
        lr: the stage's rate, the upper limit of an adaptive one. critic_lr: the critic's fixed rate; None: one group.
        state: a resumed run's optimiser state; None: fresh. adaptive: `ppo.lr_adapt` is on.
    Returns:
        the optimiser. A state saved with the other number of groups gives only its learning rate: its running averages
        belong to gradients of another size, and steps scaled with them would be up to 1000 times too large.
    """
    critic = {id(p) for p in model.policy.critic.parameters()} if critic_lr else set()
    groups = [{"params": [p for p in params if id(p) not in critic]}, {"params": [p for p in params if id(p) in critic]}]
    assert not critic_lr or hasattr(model.policy, "critic_apart"), "ppo.critic_lr needs the plain actor-critic"
    model.policy.critic_apart = bool(critic_lr and groups[1]["params"])
    opt = torch.optim.Adam(groups if model.policy.critic_apart else params, lr=lr)
    if state is not None:
        if len(state["param_groups"]) == len(opt.param_groups):
            opt.load_state_dict(state)  # with its learning rate, which `ppo.lr_adapt` may have lowered
        else:
            print("the critic's learning rate was switched on or off: Adam starts with fresh running averages", flush=True)
            opt.param_groups[0]["lr"] = state["param_groups"][0]["lr"]
        if adaptive:  # the stage's lr stays the upper limit, also when the resume lowers it
            opt.param_groups[0]["lr"] = min(opt.param_groups[0]["lr"], lr)
    if model.policy.critic_apart:
        opt.param_groups[1]["lr"] = critic_lr  # the config's, also after a resume
    return opt
