"""The YCB scale comparison (v29-v34, the runner's first queue item): the large chain (v29 -> v30 -> v31) and the base
chain (v32 -> v33 -> v34) differ only in network sizes, and each chain's weights hand over collector -> perception ->
find the way the trainer loads them (`Trainer._init_weights`), the find policy acting exactly as the blind collector.
"""

from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from tacfind.networks.model import TacFind
from tacfind.report.configs import compose_preset
from tacfind.spec import EnvSpec
from tacfind.train.trainer import Trainer

torch.set_num_threads(4)
CHAINS = {"large": ["blind_pinch_lift_ycb_scratch_large", "perception_latent_ycb_large", "find_perception_ycb_large"],
          "base": ["blind_pinch_lift_ycb_scratch", "perception_latent_ycb", "find_perception_ycb"]}
SPEC = EnvSpec(obs_dim=192, priv_dim=80)  # the bin env's D_o and the critic's privileged state (8 slots x 10)
SIZES = ("dim", "depth", "attn_groups", "attn_rel_dim", "policy_hidden", "touch_encoder.", "target_encoder.",
         "matcher.", "policy.dim", "policy.hidden")
OWN = ("name", "version", "description", "init_from")  # each run's own labels and its (placeholder) start weights


def flat(tree: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in tree.items():
        out |= flat(v, f"{prefix}{k}.") if isinstance(v, dict) and v else {f"{prefix}{k}": v}
    return out


def cfg_of(preset: str):
    return OmegaConf.create(compose_preset(preset)[0])


@pytest.mark.parametrize("step", range(3))
def test_chains_differ_only_in_network_size(step):
    large, base = (flat(compose_preset(CHAINS[c][step])[0]) for c in ("large", "base"))
    diff = {k for k in large.keys() | base.keys() if large.get(k) != base.get(k)}
    assert diff and all(k.startswith(SIZES) or k in OWN for k in diff), sorted(diff)
    assert large["dim"] == 256 and base["dim"] == 128 and large["policy_hidden"] == [512, 512, 256]


def trained(module: torch.nn.Module) -> None:
    """Move every weight away from its initial value (a stand-in for training)."""
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.05 * torch.randn_like(p))


def load(cfg, state: dict) -> TacFind:
    """A model of `cfg` given `state` as its `init_from` weights, loaded exactly as the trainer does."""
    model = TacFind(cfg, SPEC)
    Trainer._init_weights(SimpleNamespace(cfg=cfg, model=model), state, cfg.get("init_only"))
    return model


def inputs(B: int = 3, H: int = 30) -> dict:
    pts = torch.randn(B, 5 * H, 8) * 0.03
    return dict(obs_hist=torch.randn(B, H, SPEC.obs_dim), hist_mask=torch.ones(B, H, dtype=torch.bool),
                touch_pts=pts, touch_mask=torch.rand(B, 5 * H) < 0.3, cloud=torch.randn(B, 512, 6) * 0.04)


def same(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    sa, sb = a.state_dict(), b.state_dict()
    return sa.keys() == sb.keys() and all(torch.equal(sa[k], sb[k]) for k in sa)


@pytest.mark.parametrize("chain", CHAINS)
def test_chain_hands_over_and_find_starts_as_the_collector(chain):
    cfgs = [cfg_of(p) for p in CHAINS[chain]]
    torch.manual_seed(0)
    collector = TacFind(cfgs[0], SPEC)
    trained(collector)
    perception = load(cfgs[1], collector.state_dict())
    assert same(perception.touch_encoder, collector.touch_encoder) and same(perception.policy, collector.policy)
    for module in (perception.target_encoder, perception.matcher):
        trained(module)
    find = load(cfgs[2], perception.state_dict())
    for name in ("touch_encoder", "target_encoder", "matcher"):
        assert same(getattr(find, name), getattr(perception, name)), name
    x, priv = inputs(), torch.randn(3, SPEC.priv_dim)
    with torch.no_grad():
        d0, v0, _ = perception(**x, priv=priv)  # blind: z_diff and the confidence are hidden from the policy
        d1, v1, p = find(**x, priv=priv)
    assert p.z_diff.abs().sum() > 0 and p.conf.std() > 0  # the find policy really reads non-zero matcher outputs
    assert torch.allclose(d0.mean, d1.mean, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
    floor = cfgs[2].policy.floor_log_std  # v15's noise floor (raises only small action noise)
    assert torch.allclose(d1.stddev, d0.stddev.clamp(min=torch.tensor(floor).exp()))
