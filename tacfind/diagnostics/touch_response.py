"""What the hand does when it finds something: search episodes of one checkpoint, without video, on the CPU or a GPU.

Written for v37, which touches objects while searching but rarely grips them. Around the first pad-object touch of an
episode: is a pad still on the object, how fast does the hand move, how far apart are thumb and fingers. For the whole
search: how often a contact with an object or with the table alone begins, the hand speed before and after it, and how
well a linear classifier separates the two kinds of contact (0.5 = guessing, 1 = always) from the touch code and from the
last hidden layer of the policy, i.e. from what the policy has made of all its inputs.
The report reads the json (`tacfind/report/story_diag.py`).

    python -m tacfind.diagnostics.touch_response <run dir> <iteration> <out.json> [worlds]
"""

import json
import sys
from pathlib import Path

import torch

from tacfind.train.trainer import load_checkpoint
from tacfind.viz.run_policy import RunPolicy, run_config

DT, STEPS, AFTER = 0.05, 200, 80  # s per control step; steps per episode looked at; steps after the touch
TABLE_N = 0.2  # N: a pad force above this without an object is a contact with the table


def roll(p: RunPolicy, steps: int) -> dict[str, torch.Tensor]:
    """Sampled actions from search starts, (T, N, ...): object / table contact, hand speed, pad gap, alive, the touch
    code and the policy's last hidden layer."""
    env, box, out = p.env, {}, {k: [] for k in ("object", "table", "pos", "gap", "code", "hidden", "alive")}
    policy = p.trainer.model.policy
    policy.norm.register_forward_hook(lambda _m, _i, o: box.__setitem__("code", o.detach().clone()))
    policy.actor[-1].register_forward_hook(lambda _m, i, _o: box.__setitem__("hidden", i[0].detach().clone()))
    p.trainer.deterministic, obs, alive = False, env.reset(), torch.ones(env.n, dtype=bool, device=env.device)
    for _ in range(steps):
        r, pads = env.reading, env.sim.geom_xpos[:, env.tactile.pad_geom]
        on = (r["slot_force"] > 0).flatten(1).any(1)
        row = {"object": on, "table": (r["force_raw"].amax(1) > TABLE_N) & ~on, "alive": alive,
               "pos": env.sim.site_xpos[:, env.tcp_site, :2], "gap": (pads[:, 0] - pads[:, 1:3].mean(1)).norm(dim=1)}
        action = p.act(obs)
        for k, v in (row | box).items():
            out[k].append(v.clone().cpu())
        obs, _, done, _ = env.step(action)
        alive = alive & ~done
    out = {k: torch.stack(v) for k, v in out.items()}
    pos = out.pop("pos")
    out["speed"] = torch.cat([(pos[1:] - pos[:-1]).norm(dim=2) / DT, torch.zeros(1, pos.shape[1])])  # during step t
    return out


def around_first_touch(d: dict[str, torch.Tensor]) -> dict:
    """Means over the episodes that touch an object, per time from 1 s before to 4 s after the first touch."""
    on = d["object"] & d["alive"]
    first = [(t, w) for w, t in enumerate(on.float().argmax(0).tolist()) if on[t, w] and t >= 20]
    times = range(-20, AFTER + 1, 2)

    def mean(x: torch.Tensor, k: int) -> float | None:
        v = [x[t + k, w].float() for t, w in first if t + k < len(x) - 1 and d["alive"][t + k + 1, w]]
        return torch.stack(v).mean().item() if v else None

    return {"episodes": len(first), "seconds": [round(k * DT, 2) for k in times],
            "touching": [mean(on, k) for k in times], "speed_m_s": [mean(d["speed"], k) for k in times],
            "gap_m": [mean(d["gap"], k) for k in times]}


def contacts(d: dict[str, torch.Tensor]) -> dict:
    """Per kind of contact: how often it begins (after no contact at all), hand speed 0.3 s before and after, m/s."""
    free, out = ~d["object"] & ~d["table"], {}
    for kind in ("object", "table"):
        on = torch.zeros_like(free)
        on[1:] = d[kind][1:] & free[:-1] & d["alive"][1:]
        at = [(t, w) for t, w in on.nonzero().tolist()]
        window = lambda lo, hi: [d["speed"][t + k, w] for t, w in at for k in range(lo, hi)  # noqa: E731
                                 if 0 <= t + k < len(free) - 1 and d["alive"][t + k + 1, w]]
        speed = [torch.stack(v).mean().item() if (v := window(*w)) else None for w in ((-6, 0), (1, 7))]
        out[kind] = {"begins": len(at), "speed_before": speed[0], "speed_after": speed[1]}
    return out


def separation(d: dict[str, torch.Tensor], features: str) -> dict:
    """Area under the ROC curve of a linear classifier "object, not table" on d[`features`], on unseen worlds."""
    n = d["object"].shape[1]
    use = (d["object"] | d["table"]) & d["alive"]
    train = use & (torch.arange(n) % 2 == 0)
    x, y = d[features][train].float(), d["object"][train].float()
    mean, std = x.mean(0), x.std(0) + 1e-4
    lin = torch.nn.Linear(x.shape[1], 1)
    opt = torch.optim.Adam(lin.parameters(), 1e-2, weight_decay=1e-3)
    weight = (1 - y).sum() / y.sum().clamp(min=1)
    for _ in range(400):
        opt.zero_grad()
        out = lin((x - mean) / std)[:, 0]
        torch.nn.functional.binary_cross_entropy_with_logits(out, y, pos_weight=weight).backward()
        opt.step()
    test = use & ~train
    score, label = lin((d[features][test].float() - mean) / std)[:, 0].detach(), d["object"][test]
    auc = (score[label][:, None] > score[~label][None]).float().mean().item()
    return {"auc": auc, "object_steps": int(label.sum()), "table_steps": int((~label).sum())}


def main(run: Path, iteration: int, out: Path, worlds: int = 96) -> None:
    """Roll out `ckpt/collector_<iteration>.pt` of `run` and write the measurements to `out`."""
    torch.manual_seed(0)
    cfg = run_config(run, ["env.sim=cpu", "env.n_threads=3", "env.bank_size=96", "env.stagger_start=false", "seed=23"])
    p = RunPolicy(run, cfg, "train", worlds, period=1e9)
    state = load_checkpoint(run / "ckpt" / f"collector_{iteration:06d}.pt", p.trainer.dev)
    p.trainer.model.load_state_dict(state["model"])
    d = roll(p, STEPS)
    res = {"version": cfg.version, "env_steps": state["env_steps"], "worlds": worlds, "seconds": STEPS * DT,
           "first_touch": around_first_touch(d), "contacts": contacts(d),
           "separation": {k: separation(d, k) for k in ("code", "hidden")}}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(out.name, res["contacts"], res["separation"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3]), *map(int, sys.argv[4:]))
