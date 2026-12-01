"""Showcase (tacfind/viz/showcase.py): a one-object scene for a named object and two steps of a randomly initialised
privileged policy on the CPU reference backend, with the recorder's outcomes and display states."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from tacfind.viz.showcase import Recorder, build, play  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


def test_single_object_scene_and_policy_steps():
    if not (REPO / "third_party" / "ycb").is_dir():
        pytest.skip("object assets missing: run scripts/fetch_assets.py")
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", ["+experiment=teacher_touch_lift", "device=cpu", "env.sim=cpu", "env.bank_size=4",
                                 "rollout_steps=2", "wandb.enabled=false"])
    tr = build(cfg, "train", 2, {"env.objects.sets": [["banana"]], "env.n_active": [1, 1]})
    env = tr.env
    names = {int(i): o.family for i, o in zip(env.lib_ids.tolist(), env.split_objects)}
    assert env.slot_valid.sum(1).tolist() == [1, 1] and int(env.t.max()) == 0  # no staggered start
    assert {names[int(i)] for i in env.lib_of(env.active)[env.slot_valid]} == {"banana"}
    rec = Recorder(env, keep=1, stride=1)
    play(tr, rec, deterministic=True, steps=2)
    rec.close()
    assert len(rec.frames) == 2 and rec.frames[-1]["qpos"].shape == (2, env.mjm.nq)
    assert torch.isfinite(rec.force).all() and (rec.depth >= 0).all() and rec.ep.tolist() == [0, 0]
    assert env.step != rec  # unwrapped
    tr.close()
