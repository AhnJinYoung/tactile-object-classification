"""Light tests of the softness experiment's network side: the target encoder's rigidity channel
(`tacfind/networks/target_encoder.py`)."""

import torch

from tacfind.networks.target_encoder import TargetEncoder


def test_rigidity_channel_starts_as_the_shape_only_encoder():
    torch.manual_seed(0)
    base = TargetEncoder(dim=32, depth=1, stages=(32, 8), k=8).eval()
    rig = TargetEncoder(dim=32, depth=1, stages=(32, 8), k=8, in_extra=1).eval()
    rig.load_state_dict(base.state_dict())  # a shape-only checkpoint: the rigidity column loads as zeros
    assert (rig.embed[0].weight[:, 6:] == 0).all()
    cloud = torch.randn(2, 64, 6) * 0.05
    with_rig = torch.cat([cloud, torch.rand(2, 64, 1)], -1)
    a, b = base(cloud), rig(with_rig)
    assert torch.allclose(a.z, b.z, atol=1e-6) and torch.allclose(a.tokens, b.tokens, atol=1e-6)


def test_widened_model_starts_as_the_checkpoint():
    """hand_tau appended to o_t, the matcher's own touch encoder and the rigidity channel: at load, the widened model
    acts and perceives exactly as the shape-only, torque-free checkpoint it starts from."""
    from omegaconf import OmegaConf

    from tacfind.networks.model import TacFind
    from tacfind.spec import EnvSpec
    from tacfind.train.soft_target import widen_obs
    from tests.test_networks import make_cfg, make_inputs
    torch.manual_seed(0)
    base_cfg = make_cfg(matcher="latent")
    base = TacFind(base_cfg, EnvSpec(obs_dim=24)).eval()
    cfg = OmegaConf.merge(base_cfg, {"perception_touch": "own", "rig_probe": True, "target_encoder": {"in_extra": 1}})
    wide = TacFind(cfg, EnvSpec(obs_dim=24 + 22)).eval()
    missing = wide.load_state_dict(widen_obs(base.state_dict(), wide), strict=False).missing_keys
    assert missing == ["rig_probe.weight", "rig_probe.bias"]  # the probe starts fresh
    x = make_inputs(3, 10)
    tau = torch.randn(3, 10, 22)
    rig = torch.rand(3, x["cloud"].shape[1], 1)
    with torch.no_grad():
        d0, v0, p0 = base(**x)
        d1, v1, p1 = wide(**(x | {"obs_hist": torch.cat([x["obs_hist"], tau], -1),
                                  "cloud": torch.cat([x["cloud"], rig], -1)}))
    assert torch.allclose(d0.mean, d1.mean, atol=1e-5) and torch.allclose(v0, v1, atol=1e-5)
    assert torch.allclose(p0.z_touch, p1.z_touch, atol=1e-5) and torch.allclose(p0.conf_logit, p1.conf_logit, atol=1e-5)
    assert torch.allclose(p1.z_match, p1.z_touch, atol=1e-5) and wide.rig_probe(p1.z_match).shape == (3, 1)
