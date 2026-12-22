"""Physics-gap options of the randomiser and the object rows (`randomize.py`, `object_sets.py`): off by default and
then bit-identical to the plain randomisation; on, they shift the centre of mass along the longest extent, draw one
friction per hull, or give the exact or a thin-shell inertia. The realistic physics preset (`configs/physics`): the
range form of the centre-of-mass shift and the opt-in catalogue mass fix; the default stays as trained."""

from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from tacfind.envs import ycb
from tacfind.envs.bin_env import BinEnv
from tacfind.envs.object_sets import object_rows

REPO = Path(__file__).resolve().parents[1]

N = 3
FIELDS = ("body_mass", "body_inertia", "body_ipos", "geom_friction")


def _fields(env) -> dict[str, np.ndarray]:
    return {f: np.stack([getattr(m, f).copy() for m in env.sim.models]) for f in FIELDS}


def _reference(r, gen) -> dict[str, torch.Tensor]:
    """The randomisation before the physics-gap options, drawn from `gen` (same order of draws)."""
    env, c, k = r.env, r.cfg, len(r.env.obj_body)
    u = lambda *s: torch.rand(env.n, *s, generator=gen)  # noqa: E731
    body = env.obj_body
    scale = c.mass_scale[0] + (c.mass_scale[1] - c.mass_scale[0]) * u(k)
    mass, inertia, ipos = (x.clone() for x in (r.mass0, r.inertia0, r.ipos0))
    mass[:, body] = r.mass0[:, body] * scale
    inertia[:, body] = r.inertia0[:, body] * scale[..., None]
    ipos[:, body] = r.ipos0[:, body] + (u(k, 3) * 2 - 1) * c.com_offset
    fr = c.friction_scale[0] + (c.friction_scale[1] - c.friction_scale[0]) * u(k)
    friction = r.friction0.clone()
    friction[:, r.obj_geom, 0] *= fr[:, r.geom_obj[r.obj_geom]]
    return {"body_mass": mass, "body_inertia": inertia, "body_ipos": ipos, "geom_friction": friction}


def test_default_is_the_plain_randomisation(cfg):
    env = BinEnv(cfg, N, history=30, device="cpu", seed=0)
    gen = torch.Generator().set_state(env.gen.get_state())
    env.randomizer.apply(torch.ones(N, dtype=torch.bool))
    ref, got = _reference(env.randomizer, gen), _fields(env)
    for f in FIELDS:
        assert np.array_equal(got[f], ref[f].double().numpy()), f
    torch.rand(N, generator=gen)  # the threshold draw
    assert torch.equal(gen.get_state(), env.gen.get_state())  # no extra draws from the scene generator
    env.sim.pool.shutdown()


def test_hand_friction_reaches_the_finger_contacts(cfg):
    """One friction per world on every hand geom, inside the range; the objects' friction is drawn as before."""
    env = BinEnv(cfg, N, history=30, device="cpu", seed=0)
    env.randomizer.cfg.hand_friction = [0.6, 1.0]
    gen = torch.Generator().set_state(env.gen.get_state())
    env.randomizer.apply(torch.ones(N, dtype=torch.bool))
    got, ref, hand = _fields(env)["geom_friction"], _reference(env.randomizer, gen)["geom_friction"], env.hand_geom.numpy()
    mu = got[:, hand, 0]
    assert (mu == mu[:, :1]).all() and len(set(mu[:, 0])) == N and mu.min() >= 0.6 and mu.max() <= 1.0
    assert np.array_equal(got[:, ~hand], ref[:, ~hand].double().numpy())
    env.sim.pool.shutdown()


def test_axis_shift_and_per_part_friction(cfg):
    cfg.randomize.com_axis_shift, cfg.randomize.friction_per_part = 0.2, True
    env = BinEnv(cfg, N, history=30, device="cpu", seed=0)
    env.reset()
    b, r, body = _fields(env), env.randomizer, env.obj_body.numpy()
    length = r.long_axis.norm(dim=-1).double().numpy()  # (N, K) m
    unit = (r.long_axis / r.long_axis.norm(dim=-1, keepdim=True)).double().numpy()
    along = np.abs(((b["body_ipos"][:, body] - r.ipos0[:, body].double().numpy()) * unit).sum(-1))
    assert (np.abs(along - 0.2 * length) <= cfg.randomize.com_offset + 1e-6).all()
    hulls = [g for g in range(env.mjm.ngeom) if env.mjm.geom_bodyid[g] == body[0] and env.mjm.geom_contype[g]]
    f = b["geom_friction"][0, hulls, 0] / r.friction0[0, hulls, 0].double().numpy()
    assert len(set(np.round(f, 6))) == len(hulls) > 1  # one factor per hull
    env.sim.pool.shutdown()


def test_shell_inertia_same_mass_larger_inertia(cfg):
    envs = {}
    for kind in ("shell", "legacy"):
        cfg.objects.inertia = kind
        envs[kind] = BinEnv(cfg, 1, history=30, device="cpu", seed=0)
        envs[kind].sim.pool.shutdown()
    shell, solid, obj = envs["shell"].fields, envs["legacy"].fields, envs["legacy"].obj_body.numpy()
    assert np.allclose(shell["body_mass"], solid["body_mass"])
    tr = lambda f: f["body_inertia"][0].sum(-1)  # noqa: E731  trace, invariant to the principal-axis order
    assert (tr(shell)[obj] > tr(solid)[obj]).mean() >= 0.8  # a shell of the same mass turns harder
    for f in ("geom_pos", "geom_quat", "geom_dataid"):
        assert np.array_equal(shell[f], solid[f])


def test_exact_inertia_is_the_uniform_solid(cfg):
    """The exact rows put the centre of mass at the uniform solid's (the YCB files' origin), legacy does not."""
    cfg.objects.inertia = "exact"
    env = BinEnv(cfg, 1, history=30, device="cpu", seed=0)
    env.sim.pool.shutdown()
    names = [o.family for o in env.split_objects]
    rows = {k: object_rows(env.root, env.split_objects, env.mjm, k) for k in ("legacy", "exact")}
    h = names.index("hammer")
    assert np.abs(rows["exact"]["body_ipos"][h]).max() < 1e-3 < np.abs(rows["legacy"]["body_ipos"][h]).max()
    assert np.allclose(rows["exact"]["body_mass"], rows["legacy"]["body_mass"])


def test_default_physics_is_as_trained():
    """bin.yaml keeps the physics every earlier run trained with; the preset changes only the object physics."""
    env = OmegaConf.load(REPO / "configs" / "env" / "bin.yaml")
    assert env.objects.inertia == "legacy" and not env.objects.mass_fix
    r = env.randomize
    assert (list(r.mass_scale), list(r.friction_scale), r.com_offset, r.com_axis_shift, r.friction_per_part) == (
        [0.85, 1.15], [0.8, 1.2], 0.004, 0.0, False)
    real = OmegaConf.load(REPO / "configs" / "physics" / "realistic.yaml")
    assert set(real) == {"objects", "randomize"} and real.objects.inertia == "exact" and real.objects.mass_fix
    assert list(real.randomize.com_axis_shift) == [-0.25, 0.25]


def test_axis_shift_range(cfg):
    """Range form: the centre of mass moves along the longest axis by a fraction drawn in [-0.25, 0.25] per object
    and reset (plus the +-4 mm jitter), with both signs and varying sizes."""
    cfg.randomize.com_axis_shift = [-0.25, 0.25]
    env = BinEnv(cfg, N, history=30, device="cpu", seed=0)
    frac = []
    for _ in range(2):
        env.reset()
        b, r, body = _fields(env), env.randomizer, env.obj_body.numpy()
        length = r.long_axis.norm(dim=-1).double().numpy()  # (N, K) m
        unit = (r.long_axis / r.long_axis.norm(dim=-1, keepdim=True)).double().numpy()
        along = ((b["body_ipos"][:, body] - r.ipos0[:, body].double().numpy()) * unit).sum(-1)
        assert (np.abs(along) <= 0.25 * length + cfg.randomize.com_offset + 1e-6).all()
        frac.append(along / length)
    frac = np.stack(frac)
    assert (frac > 0.05).any() and (frac < -0.05).any() and np.unique(np.round(np.abs(frac), 2)).size > 4
    env.sim.pool.shutdown()


def test_mass_fix(cfg):
    """`objects.mass_fix`: the four contradicted catalogue masses (five objects) replaced in the library and in the
    simulated bodies; off, the listed masses. Both in one process: the library and row caches keep them apart."""
    masses = {}
    for fix in (True, False):
        cfg.objects.mass_fix = fix
        env = BinEnv(cfg, 1, history=30, device="cpu", seed=0)
        env.sim.pool.shutdown()
        rows = object_rows(env.root, env.split_objects, env.mjm, "legacy")["body_mass"][:, 0]
        masses[fix] = {o.family: (o.mass, float(rows[i])) for i, o in enumerate(env.split_objects)}
    fixed = [n for n in masses[True] if n in ycb.MASS_FIX]
    assert sorted(fixed) == sorted(n for n in ycb.MASS_FIX if ycb.OBJECTS[n][2] == "train")
    for name in masses[True]:
        want = ycb.MASS_FIX.get(name, ycb.OBJECTS[name][0])
        assert np.allclose(masses[True][name], want) and np.allclose(masses[False][name], ycb.OBJECTS[name][0])
