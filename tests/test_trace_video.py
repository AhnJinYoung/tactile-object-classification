"""Trace explainer videos (tacfind/viz/trace_video*.py) on a tiny synthetic trace: the recognition layout's ranking
and tally, and both layouts composed into an mp4 of title card + one frame per step."""

import json

import imageio.v2 as imageio
import numpy as np
import pytest

from tacfind.viz import trace_video_recognition as rec
from tacfind.viz.trace_export import quantize
from tacfind.viz.trace_video import TITLE_S, compose, load_episode

S, LIB = 4, ["apple", "golf_ball", "tomato_soup_can", "pear", "dice", "mug"]
CTX = {"run": "v0", "actor": "v12_test", "scores": {k: 0.5 for k in ("scene", "sceneHeld", "chance", "library",
                                                                    "libraryHeld", "auroc", "aurocHeld")}}


def synthetic(folder, key="train_target"):
    """A 4-step episode in a scene of 3 of the 6 library objects: nothing touched, the golf ball (best guesses pear
    among the library, tomato soup can among the scene: both wrong), then the tomato soup can twice (right)."""
    rng = np.random.default_rng(0)
    sim_lib = np.array([[0.1, 0.2, 0.3, 0.4, 0.0, -0.1], [0.1, 0.2, 0.3, 0.5, 0.0, -0.1],
                        [0.1, 0.2, 0.6, 0.5, 0.0, -0.2], [0.1, 0.2, 0.7, 0.4, 0.0, -0.2]], np.float32)
    objects = ["golf_ball", "tomato_soup_can", "apple"]
    ep = {"key": key, "split": "train", "kind": "target", "steps": S, "dt": 0.05, "fps": 20, "history": 3,
          "views": ["overview", "side"], "clip": f"{key}.mp4", "objects": objects, "target": "tomato_soup_can",
          "lifted": "tomato_soup_can", "first_contact_s": 0.1, "selection": {"n": 1, "median": 0.3},
          "b_hat": [0.0, 0.05, 0.4, 0.6], "b": [0.0, 0.0, 0.3, 0.5],
          "touched": [None, "golf_ball", "tomato_soup_can", "tomato_soup_can"],
          "top1": [None, "tomato_soup_can", "tomato_soup_can", "tomato_soup_can"],
          "library": LIB, "top1_lib": [None, "pear", "tomato_soup_can", "tomato_soup_can"],
          "sim": sim_lib[:, [1, 2, 0]].round(3).tolist(), "pads": ["thumb", "index", "middle", "ring", "pinky"],
          "pad_valid": [[0] * 5, [1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [1, 1, 1, 0, 0]],
          "pad_force": [[0] * 5, [2.0, 0, 0, 0, 0], [3.0, 1.0, 0, 0, 0], [4.0, 2.0, 1.0, 0, 0]],
          "q": {"z_touch": quantize(rng.normal(size=(S, 16))), "tokens": quantize(rng.normal(size=(S, 8, 16))),
                "attn": quantize(np.full((S, 5, 8), 1 / 8)), "contrib": quantize(rng.normal(size=(S, 5))),
                "z_diff": quantize(rng.normal(size=(S, 16))), "sim_lib": quantize(sim_lib)},
          "cloud": {"xyz": rng.integers(-30, 30, (40, 3)).tolist(), "token": rng.integers(0, 5, 40).tolist(),
                    "centres": rng.integers(-30, 30, (5, 3)).tolist()}}
    (folder / f"{key}.json").write_text(json.dumps(ep))
    imageio.mimwrite(folder / f"{key}.mp4", [np.full((30, 160, 3), 40 * i, np.uint8) for i in range(S)], fps=20,
                     macro_block_size=1)


def test_recognition_ranking_and_tally(tmp_path):
    synthetic(tmp_path)
    ep = rec.prepare(load_episode(tmp_path, "train_target"))
    assert [ep["library"][j] for j in ep["order"][1][:2]] == ["pear", "tomato_soup_can"]
    assert ep["library"][ep["order"][3][0]] == "tomato_soup_can"
    assert ep["sim_lib"][3][2] == pytest.approx(0.7)  # scene objects keep their exact cosine
    assert ep["tally"][-1].tolist() == [3, 2, 2]  # scored steps, right among the scene, right among the library
    assert rec.frame(ep, "A", 0, CTX).shape == (rec.H, rec.W, 3)


@pytest.mark.parametrize("layout,size", [("recognition", (1280, 720)), ("pipeline", (1920, 1080))])
def test_compose_plays_title_and_every_step(tmp_path, layout, size):
    synthetic(tmp_path)
    out = tmp_path / "out" / f"{layout}.mp4"
    info = compose(tmp_path, out, layout, CTX)
    assert info["scenarios"] == ["A"] and info["frames"] == round(TITLE_S * 20) + S
    frames = imageio.mimread(out, memtest=False)
    assert len(frames) == info["frames"] and frames[-1].shape[:2] == size[::-1]
