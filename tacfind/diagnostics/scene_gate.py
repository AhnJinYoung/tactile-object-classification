"""Scene-relative pick statistics (numpy, CPU; `confuse_report.py`): what knowing the clouds of other objects buys
with the frozen networks. Input: the pick-gate records with `--gate-scene` (`pick_gate.py`), where every carry holds
b_k, the matcher's confidence for the held touch with split object k's cloud as the target, and cos(e_touch, z_k).

Candidate sets for a carry with target t: "scene" = the objects on the table plus t (in an absent scene t is not on
the table, so a correct matcher puts some table object above t); "catalogue" = every split object. Statistics of t:
b_t, the margin b_t - max over the other candidates, the softmax posterior of t over the candidates' logits at a
temperature, and whether t is the candidates' argmax (by b and by the cosine). Gate statistics are mapped into
[0, 1] for `gate_report.sweep`: margin -> (margin + 1) / 2 (tau 0.5 = margin 0); argmax -> 1 or 0.
"""

import numpy as np

from tacfind.diagnostics import gate_report as gr

TEMPS = (0.5, 1.0, 2.0)


def carry_stats(rec: dict, cond: str, lib_pos: np.ndarray) -> dict[str, np.ndarray]:
    """Per carry of one condition: every scene-relative statistic (see the module docstring), (n_carries,) each."""
    ep, c = rec[cond]["ep"], rec[cond]["carry"]
    key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep["world"], ep["ep"]))}
    row = np.array([key[(int(w), int(e))] for w, e in zip(c["world"], c["ep"])])
    t = lib_pos[ep["target"][row]]
    scene = np.where(ep["scene"][row] >= 0, lib_pos[ep["scene"][row].clip(0)], -1)
    n, n_lib = len(row), c["b_all"].shape[1]
    cand = np.zeros((n, n_lib), bool)
    cand[np.repeat(np.arange(n), scene.shape[1])[scene.ravel() >= 0], scene.ravel()[scene.ravel() >= 0]] = True
    cand[np.arange(n), t] = True
    out = {}
    for name, m in (("scene", cand), ("catalogue", np.ones_like(cand))):
        b, cos = np.where(m, c["b_all"], -np.inf), np.where(m, c["cos_all"], -np.inf)
        bt = c["b_all"][np.arange(n), t]
        others = b.copy()
        others[np.arange(n), t] = -np.inf
        out[f"{name}_margin"] = (bt - np.where(np.isinf(others.max(1)), 0, others.max(1)) + 1) / 2
        out[f"{name}_argmax"] = (b.argmax(1) == t).astype(float)
        out[f"{name}_cos_argmax"] = (cos.argmax(1) == t).astype(float)
        logit = np.log(np.clip(c["b_all"], 1e-6, 1 - 1e-6) / np.clip(1 - c["b_all"], 1e-6, 1))
        for temp in TEMPS:
            z = np.where(m, logit / temp, -np.inf)
            z -= z.max(1, keepdims=True)
            p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            out[f"{name}_post_T{temp:g}"] = p[np.arange(n), t]
    out["b_t"] = c["b_all"][np.arange(n), t]
    return out


def pick_values(rec: dict, cond: str, stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """(episodes,) every statistic at each episode's pick (its accepted carry), NaN without a pick."""
    ep, c = rec[cond]["ep"], rec[cond]["carry"]
    key = {(int(w), int(e)): i for i, (w, e) in enumerate(zip(ep["world"], ep["ep"]))}
    acc = np.flatnonzero(c["accepted"])
    rows = np.array([key[(int(c["world"][i]), int(c["ep"][i]))] for i in acc], dtype=int)
    out = {}
    for k, v in stats.items():
        x = np.full(len(ep["outcome"]), np.nan)
        x[rows] = v[acc]
        out[k] = x
    return out


def scene_analysis(rec: dict, lib_pos: np.ndarray, look_p: np.ndarray, look_a: np.ndarray) -> dict:
    """AUROC (target kept vs distractor kept) and gate operating points of every statistic, on all scenes and on the
    scenes with a look-alike (look_p, look_a: (episodes,) bool per condition)."""
    st = {cond: carry_stats(rec, cond, lib_pos) for cond in ("present", "absent")}
    picks = {cond: pick_values(rec, cond, st[cond]) for cond in st}
    conf = {cond: gr.pick_stat(rec, cond, "conf_end") for cond in st}
    o_p = rec["present"]["ep"]["outcome"]
    kept_t = (o_p == 0)
    out = {}
    for k in ["conf_end", *st["present"]]:
        s_p = conf["present"] if k == "conf_end" else picks["present"][k]
        s_a = conf["absent"] if k == "conf_end" else picks["absent"][k]
        neg = np.concatenate([s_p[o_p == 1], s_a[rec["absent"]["ep"]["outcome"] == 1]])
        row = {"auroc_kept": gr.auroc(np.concatenate([s_p[kept_t], neg]),
                                      np.arange(kept_t.sum() + len(neg)) < kept_t.sum())}
        for tag, wp, wa in (("all", None, None), ("lookalike", look_p.astype(float), look_a.astype(float))):
            c = gr.sweep(rec, k, wp, wa, s_p, s_a)
            row[tag] = {m: gr.operating_points(c[m]) for m in c}
            row[tag]["at_half"] = {m: {kk: float(v[50]) for kk, v in c[m].items()} for m in c}  # tau 0.5
        out[k] = row
    return out
