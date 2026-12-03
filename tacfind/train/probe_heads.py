"""Probe heads on frozen features: a linear (multinomial logistic regression) head and a cosine k-NN head, with the
split by world and the metrics they are scored by.

Used by the frozen-representation probe (`probe_features.py`, `scripts/evaluate.py --probe`) after the features of
contact steps have been collected; nothing here trains a network of the pipeline. Pure tensor code on one device:
features are standardised with the probe-train statistics, the linear head is fitted full-batch by L-BFGS with an L2
weight decay chosen on a validation slice of the probe-train worlds, the k-NN head votes with the cosine similarities
of the k most similar probe-train samples.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from tacfind.train.metrics import CONTACT_BINS

WD_GRID = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)  # L2 weight decay candidates of the linear head
KS = (1, 5, 20)  # k-NN neighbour counts; the last one is the reported head


def split_by_world(world: Tensor, test_frac: float, seed: int) -> Tensor:
    """(B,) bool test mask: a random `test_frac` of the distinct worlds, all their samples (no world on both sides).

    Args:
        world: (B,) long world index of each sample. test_frac: share of worlds held out. seed: permutation seed.
    """
    ids = world.unique()
    g = torch.Generator().manual_seed(seed)
    test_ids = ids[torch.randperm(len(ids), generator=g)[:round(test_frac * len(ids))].to(ids.device)]
    return torch.isin(world, test_ids)


def standardize(train: Tensor, *others: Tensor) -> list[Tensor]:
    """Features minus the train mean, over the train standard deviation (floored); returns [train, *others]."""
    mean, std = train.mean(0), train.std(0).clamp(min=1e-6)
    return [(x - mean) / std for x in (train, *others)]


def fit_linear(x: Tensor, y: Tensor, n_cls: int, wd: float, iters: int = 300) -> Tensor:
    """Multinomial logistic regression, full batch, L-BFGS.

    Args:
        x: (B, D) standardised features. y: (B,) long class. n_cls: classes. wd: L2 weight on the weights (not the
            bias), added to the mean cross-entropy. iters: L-BFGS iterations.
    Returns:
        (D + 1, n_cls) weights, the last row the bias (`linear_scores`).
    """
    xb = torch.cat([x, torch.ones_like(x[:, :1])], 1)
    w = torch.zeros(x.shape[1] + 1, n_cls, device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([w], lr=1.0, max_iter=iters, history_size=20, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-7, tolerance_change=1e-10)

    def closure() -> Tensor:
        opt.zero_grad()
        loss = F.cross_entropy(xb @ w, y) + wd * w[:-1].square().sum()
        loss.backward()
        return loss

    with torch.enable_grad():
        opt.step(closure)
    return w.detach()


def linear_scores(w: Tensor, x: Tensor) -> Tensor:
    """(B, n_cls) logits of the linear head `w` on standardised features x (B, D)."""
    return x @ w[:-1] + w[-1]


def knn_scores(x_train: Tensor, y_train: Tensor, x: Tensor, n_cls: int, ks: tuple[int, ...] = KS,
               chunk: int = 2048) -> dict[int, Tensor]:
    """Cosine k-NN votes: each of the k most similar train samples adds its similarity (floored at 0) to its class.

    Args:
        x_train: (B_tr, D), y_train: (B_tr,) long. x: (B, D) query features. n_cls: classes. ks: neighbour counts.
    Returns:
        {k: (B, n_cls) vote of the k nearest}; a tiny share of the top-1 similarity breaks ties towards the nearest.
    """
    a, kmax = F.normalize(x_train, dim=-1), max(ks)
    out = {k: [] for k in ks}
    for q in F.normalize(x, dim=-1).split(chunk):
        sim, idx = (q @ a.T).topk(kmax, 1)  # (b, kmax) most similar first
        onehot = F.one_hot(y_train[idx], n_cls).float()  # (b, kmax, n_cls)
        vote = (sim.clamp(min=0) + 1e-6)[..., None] * onehot
        for k in ks:
            out[k].append(vote[:, :k].sum(1) + 1e-3 * vote[:, 0])
    return {k: torch.cat(v) for k, v in out.items()}


def auroc(score: Tensor, positive: Tensor) -> float:
    """Area under the ROC curve from ranks (ties get their mean rank); NaN without positives or negatives.

    Args:
        score: (B,) scores. positive: (B,) bool labels.
    """
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if not n_pos or not n_neg:
        return float("nan")
    s, order = score.double().sort()
    _, inv, counts = s.unique_consecutive(return_inverse=True, return_counts=True)
    first = torch.cumsum(counts, 0) - counts + 1  # rank of each tie group's first element
    rank = torch.empty_like(s)
    rank[order] = (first + (counts - 1) / 2).double()[inv]  # mean rank of the tie group
    return float((rank[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def class_metrics(scores: Tensor, y: Tensor, n_cls: int, top: int, ctime: Tensor | None = None,
                  confusion: bool = False) -> dict:
    """Top-1, top-`top`, balanced accuracy, per-class accuracy and (optionally) the confusion matrix and top-1 by
    contact-time bin of one head on one test set.

    Args:
        scores: (B, n_cls) class scores. y: (B,) long true class. top: k of the top-k accuracy.
        ctime: (B,) contact time of the episode so far, s (`CONTACT_BINS`). confusion: also return the matrix.
    Returns:
        dict of floats / lists: top1, top<k>, balanced, per_class (NaN = class absent), by_ctime {bin: top1 | NaN},
        confusion (n_cls, n_cls) counts, rows = true class, columns = predicted.
    """
    pred = scores.argmax(1)
    hit = pred == y
    conf = torch.zeros(n_cls * n_cls, device=y.device).index_add_(0, y * n_cls + pred, hit.new_ones(len(y)).float())
    conf = conf.view(n_cls, n_cls)
    per = conf.diagonal() / conf.sum(1)  # NaN for an absent class
    out = {"top1": hit.float().mean().item(), f"top{top}": (scores.topk(top, 1).indices == y[:, None]).any(1)
           .float().mean().item(), "balanced": per.nanmean().item(), "per_class": per.tolist()}
    if ctime is not None:
        out["by_ctime"] = {f"{lo:g}-{hi:g}s".replace("-infs", "s+"): hit[(ctime >= lo) & (ctime < hi)].float().mean()
                           .item() for lo, hi in CONTACT_BINS}
    if confusion:
        out["confusion"] = conf.long().tolist()
    return out


def choose_wd(x: Tensor, y: Tensor, world: Tensor, n_cls: int, seed: int, val_frac: float = 0.2) -> tuple[float, dict]:
    """Weight decay of the linear head with the best validation score on a world-split slice of the probe-train set
    (top-1 accuracy; AUROC when n_cls = 2). Returns (chosen value, {value: validation score})."""
    val = split_by_world(world, val_frac, seed + 1)
    xt, xv = standardize(x[~val], x[val])
    score = {}
    for wd in WD_GRID:
        s = linear_scores(fit_linear(xt, y[~val], n_cls, wd), xv)
        hit = (s.argmax(1) == y[val]).float().mean().item()
        score[wd] = auroc(s[:, 1] - s[:, 0], y[val] == 1) if n_cls == 2 else hit
    return max(score, key=lambda k: score[k]), score


def probe(x: Tensor, y: Tensor, world: Tensor, test: Tensor, n_cls: int, seed: int, ctime: Tensor | None = None,
          confusion: bool = False) -> dict:
    """Linear and k-NN heads of one feature on one task, trained on the probe-train worlds, scored on the test worlds.

    Args:
        x: (B, D) features. y: (B,) long class (n_cls = 2: binary, 1 = positive). world: (B,) long. test: (B,) bool
            from `split_by_world`. ctime: (B,) s, for top-1 by contact time. confusion: keep confusion matrices.
    Returns:
        {"linear": metrics | {"auroc"}, "wd", "wd_val", "knn": {"k<k>": metrics | {"auroc"}}}; multi-class metrics
        from `class_metrics` with top-5 (top-3 below 20 classes).
    """
    x = x.float()
    wd, wd_val = choose_wd(x[~test], y[~test], world[~test], n_cls, seed)
    xt, xs = standardize(x[~test], x[test])
    lin = linear_scores(fit_linear(xt, y[~test], n_cls, wd), xs)
    knn = knn_scores(xt, y[~test], xs, n_cls)
    yt, top = y[test], 5 if n_cls >= 20 else 3
    ct = ctime[test] if ctime is not None else None
    if n_cls == 2:
        score = lambda s: {"auroc": auroc(s[:, 1] - s[:, 0], yt == 1)}  # noqa: E731
    else:
        score = lambda s: class_metrics(s, yt, n_cls, top, ct, confusion)  # noqa: E731
    return {"linear": score(lin), "wd": wd, "wd_val": {f"{k:g}": v for k, v in wd_val.items()},
            "knn": {f"k{k}": score(s) for k, s in knn.items()}}
