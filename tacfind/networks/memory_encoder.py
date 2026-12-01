"""Touch-memory encoder of the structured policy: a PointNet-style set encoder over the K stored contact events plus a
small CNN over the swept / contact / hand cell grid (`envs/memory.py`).

Why not the Point Transformer of the matcher: its neighbour search and vector attention over K = 128 events for 4096
worlds at every control step (and 16k samples per minibatch) would cost more than the physics; a shared per-event MLP
with max and mean pooling is order-invariant, linear in K and enough to say "where did I feel something".
"""

import torch
from torch import Tensor, nn

from tacfind.networks import masked_mean, mlp


class MemoryEncoder(nn.Module):
    """Events (B, K, D) + grid (B, C, H, W) -> one feature vector (B, out_dim).

    Args:
        event_dim: D values per event. grid_ch: C grid channels. width: per-event feature width. grid_width: grid
            feature width.
    """

    def __init__(self, event_dim: int, grid_ch: int, width: int = 128, grid_width: int = 64):
        super().__init__()
        self.event = mlp(event_dim, 64, width)
        self.grid = nn.Sequential(nn.Conv2d(grid_ch, 16, 3, padding=1), nn.GELU(),
                                  nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
                                  nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(32 * 12, grid_width))
        self.out_dim = 2 * width + grid_width

    def forward(self, events: Tensor, valid: Tensor, grid: Tensor) -> Tensor:
        """Args: events (B, K, D), valid (B, K) bool, grid (B, C, H, W). Returns: (B, out_dim); an empty memory
        gives zero set features."""
        f = self.event(events.float())  # (B, K, W)
        peak = f.masked_fill(~valid[..., None], -torch.inf).amax(1)
        peak = torch.where(valid.any(1, keepdim=True), peak, 0.0)
        return torch.cat([peak, masked_mean(f, valid), self.grid(grid.float())], -1)
