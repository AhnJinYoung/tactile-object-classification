"""Showcase (tacfind/viz/showcase.py): a one-object scene for a named object, two steps of a randomly initialised
policy on the CPU reference backend (v5 privileged teacher; v10 blind claw with clamp, shake and pregrasp off), the
recorder's outcomes and display states, and one rendered frame with every showcase view."""

import os

os.environ.setdefault("MUJOCO_GL", "egl")

from pathlib import Path  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

from tacfind.viz.showcase import Clips, Recorder, build, play  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
torch.set_num_threads(4)


@pytest.mark.parametrize("preset", ["teacher_touch_lift", "blind_pinch_lift"])
def test_single_object_scene_and_policy_steps(preset, tmp_path):
    if not (REPO / "third_party" / "ycb").is_dir():
        pytest.skip("object assets missing: run scripts/fetch_assets.py")
    with initialize_config_dir(str(REPO / "configs"), version_base="1.3"):
        cfg = compose("config", [f"+experiment={preset}", "device=cpu", "env.sim=cpu", "env.bank_size=4",
                                 "rollout_steps=2", "wandb.enabled=false", "init_from=null"]
                      + ["env.start.pregrasp.enabled=false"] * (preset == "blind_pinch_lift"))
    tr = build(cfg, "train", 2, {"env.objects.sets": [["banana"]], "env.n_active": [1, 1]})
    env = tr.env
    names = {int(i): o.family for i, o in zip(env.lib_ids.tolist(), env.split_objects)}
    assert env.slot_valid.sum(1).tolist() == [1, 1] and int(env.t.max()) == 0  # no staggered start
    assert {names[int(i)] for i in env.lib_of(env.active)[env.slot_valid]} == {"banana"}
    rec = Recorder(env, keep=1, stride=1)
    play(tr, rec, deterministic=True, steps=2)
    rec.close()
    assert len(rec.frames) == 2 and rec.frames[-1]["qpos"].shape == (2, env.mjm.nq)
    assert torch.isfinite(rec.acc["force"]).all() and (rec.acc["depth"] >= 0).all() and rec.ep.tolist() == [0, 0]
    assert env.step != rec  # unwrapped
    clips = Clips(tr, stride=1)
    images, meta = clips(rec.frames, 0, range(1), lambda e: "test", tmp_path / "c.mp4")
    w, h = env.cfg.render.view_size
    assert clips.views == ["overview", "side", "hand", "grasp"] and images[0].shape[1] == 4 * w
    assert clips.tile(images, meta).shape[:2] == (images[0].shape[0], w) and (tmp_path / "c.mp4").stat().st_size
    clips.close()
    tr.close()


def test_failure_types_and_table():
    from tacfind.viz.showcase_table import FAILURES, failure_md, failure_type
    base = {"first_touch_s": 1.0, "clamp_s": 0.5, "carry_s": 0.5, "hold_s": 1.0, "hold_drops": 0, "timeout": False}
    cases = [({"first_touch_s": None}, 0), ({"clamp_s": 0.0, "carry_s": 0.0}, 1), ({"clamp_s": 0.0}, 2),
             ({"hold_s": 0.0}, 3), ({"hold_drops": 1}, 4), ({"timeout": True}, 5), ({}, 6)]
    for change, k in cases:
        assert failure_type(base | change) == FAILURES[k]
    md = failure_md([{"split": "train", "failure_types": {FAILURES[0]: 3}}, {"split": "heldout", "failure_types": {}}])
    assert f"| {FAILURES[0]} | 3 | 0 |" in md
