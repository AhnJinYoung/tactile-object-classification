"""Target encoder: the target object's point cloud -> target tokens + a global embedding z_target.

The tokens are the queries of the matcher's cross-attention; z_target is the object's contrastive embedding. The
trainer encodes the whole object library once and gathers rows per sample (`TargetCode.__getitem__`). With
`in_extra` = 1 every point also carries its part's rigidity r in [0, 1] (softness experiment): its input weights start
at zero, so the encoder starts as the shape-only one, and a shape-only checkpoint loads with a zero column.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from tacfind.networks import mlp
from tacfind.networks.point_transformer import PointTransformerBlock, TransitionDown


@dataclass
class TargetCode:
    """Encoded target object.

    Attributes:
        tokens: (B, M, dim) token features.
        pos: (B, M, 3) token positions, object frame centred on the cloud centroid, m.
        z: (B, dim) global embedding (contrastive embedding of the object).
    """

    tokens: Tensor
    pos: Tensor
    z: Tensor

    def __getitem__(self, idx) -> "TargetCode":
        return TargetCode(self.tokens[idx], self.pos[idx], self.z[idx])


class TargetEncoder(nn.Module):
    """Point embedding -> per stage: transition-down + `depth` Point Transformer blocks -> max-pool -> linear."""

    def __init__(self, dim: int, depth: int, stages: Sequence[int] = (128, 64), k: int = 16, pos_scale: float = 0.1,
                 groups: int | None = None, rel_dim: int | None = None, in_extra: int = 0):
        """Args:
            dim: token width.
            depth: Point Transformer blocks per stage.
            stages: points kept by each transition-down; the last entry is M, the number of target tokens.
            k: kNN neighbourhood size.
            pos_scale: length (m) that maps to one unit of the network's coordinates.
            groups, rel_dim: grouped vector attention (see `VectorAttention`).
            in_extra: per-point channels after xyz and normal (1: rigidity), zero-initialised input weights.
        """
        super().__init__()
        self.pos_scale = pos_scale
        self.in_extra = in_extra
        self.embed = mlp(6 + in_extra, dim, dim)
        with torch.no_grad():
            self.embed[0].weight[:, 6:] = 0.0
        self.down = nn.ModuleList(TransitionDown(dim, m, k) for m in stages)
        self.blocks = nn.ModuleList(
            nn.ModuleList(PointTransformerBlock(dim, k, groups, rel_dim) for _ in range(depth)) for _ in stages)
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, dim)

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        """A checkpoint with fewer input channels (shape-only) loads with zero weights for the extra ones."""
        key = f"{prefix}embed.0.weight"
        w = state.get(key)
        if w is not None and w.shape[1] < 6 + self.in_extra:
            state[key] = torch.cat([w, w.new_zeros(w.shape[0], 6 + self.in_extra - w.shape[1])], 1)
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    def forward(self, cloud: Tensor) -> TargetCode:
        """Args: cloud (B, N, 6 + in_extra) = [xyz in the object frame (m), unit outward normal, extra channels (the
        part's rigidity)]. Returns: TargetCode."""
        xyz = cloud[..., :3]
        pos = (xyz - xyz.mean(1, keepdim=True)) / self.pos_scale  # centred: invariant to where the frame origin is
        x = self.embed(torch.cat([pos, cloud[..., 3:6 + self.in_extra]], -1))
        for down, blocks in zip(self.down, self.blocks):
            x, pos = down(x, pos)
            for block in blocks:
                x = block(x, pos)
        x = self.norm(x)
        return TargetCode(x, pos * self.pos_scale, self.head(x.max(1).values))
