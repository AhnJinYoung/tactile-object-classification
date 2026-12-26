"""Tensor sizes the environment promises to the networks.

This is the only thing `tacfind.networks` needs to know about `tacfind.envs`, so the two never import each other.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvSpec:
    """Sizes of one environment step.

    Attributes:
        obs_dim: size D_o of the per-step observation o_t (proprioception + tactile, normalised).
        act_dim: action size (28 = 6 arm + 22 hand joint-target increments; `env.hand.mode: code`: 38 = 6 arm + 10 hand
            code + 22 joint corrections, control/latent_hand.py).
        priv_dim: size of the privileged simulator state that only the critic sees (0 = none).
        actor_priv_dim: size of the privileged object input the actor also sees (teacher policy, `env.actor_priv`;
            0 = none).
        mem_k: touch-memory events per world (structured policy, `env.memory`; 0 = no memory). mem_dim: values per
            event. grid_shape: (channels, H, W) of the swept / contact cell grid.
        n_tips: number of fingertip tactile sensors (5 on a Sharpa Wave).
        pt_dim: features of one fingertip contact point as the environment emits it: position in the robot base
            frame (3, m), outward normal of the touched surface (3, unit), contact force magnitude (1, N). The
            windowed tactile point cloud given to the matcher appends an age channel, so its points have pt_dim + 1.
    """

    obs_dim: int
    act_dim: int = 28
    priv_dim: int = 0
    actor_priv_dim: int = 0
    mem_k: int = 0
    mem_dim: int = 0
    grid_shape: tuple = ()
    n_tips: int = 5
    pt_dim: int = 7
