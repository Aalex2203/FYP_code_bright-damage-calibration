"""numpy/scipy helpers for finetune.py (no torch, so they can be unit-tested anywhere)."""
import json, os
import numpy as np
from scipy.optimize import minimize_scalar

EXCLUDED_EVENTS = {"myanmar-hurricane", "mexico-hurricane", "ukraine-conflict"}
NC = 4
EPS = 1e-6


def event_of(image_id):
    return image_id.rsplit("_", 1)[0]


def read_list(path):
    """Image IDs from a BRIGHT split file (one per line), with any file suffix removed."""
    ids = set()
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            s = os.path.basename(s)
            for suf in ("_pre_disaster.tif", "_post_disaster.tif", "_building_damage.tif", ".tif", ".png"):
                if s.endswith(suf):
                    s = s[: -len(suf)]
            ids.add(s)
    return ids


def make_split(ids, target, val_list_path):
    """Leave-one-event-out split that follows BRIGHT's zero-shot protocol.

    BRIGHT's zero-shot training script trains on the source events' train_set + test_set images
    and uses their val_set images only for checkpoint selection. So:
      source images listed in standard_ML/val_set.txt -> val (never trained on by the released checkpoint)
      all other source images                         -> train
    The target event and unavailable events never appear in either list."""
    bright_val = read_list(val_list_path)
    train, val, events = [], [], set()
    for i in sorted(ids):
        e = event_of(i)
        if e == target or e in EXCLUDED_EVENTS:
            continue
        events.add(e)
        (val if i in bright_val else train).append(i)
    if not val:
        raise ValueError(f"No source image IDs matched {val_list_path}; check the ID format in the file.")
    return train, val, sorted(events)


def crop_coords(mask, size, rng, mode):
    """Return (y0, x0) of a size x size crop. mode: 'random' | 'damage' (50% random, 25% on a
    damaged pixel, 25% on a destroyed pixel). Image is assumed >= size (pad before calling)."""
    h, w = mask.shape
    target_cls = None
    if mode == "damage":
        r = rng.random_sample()
        target_cls = 2 if 0.5 <= r < 0.75 else (3 if r >= 0.75 else None)
    if target_cls is not None:
        loc = np.argwhere(mask == target_cls)
        if len(loc):
            y, x = loc[rng.randint(len(loc))]
            y0 = rng.randint(max(0, y - size + 1), min(y, h - size) + 1)
            x0 = rng.randint(max(0, x - size + 1), min(x, w - size) + 1)
            return int(y0), int(x0)
    return int(rng.randint(0, h - size + 1)), int(rng.randint(0, w - size + 1))


def stratified_sample(label, rng, cap=(10000, 20000, 20000, 20000), scale=1.0):
    """Pick pixels per class (cap per class per image). Returns flat idx and weights
    (= n_class / n_kept), so weighted statistics are unbiased for the full image."""
    lab = label.ravel()
    idx_all, w_all = [], []
    for c in range(NC):
        idx = np.flatnonzero(lab == c)
        if len(idx) == 0:
            continue
        k = min(len(idx), max(1, int(cap[c] * scale)))
        sel = idx if k == len(idx) else rng.choice(idx, k, replace=False)
        idx_all.append(sel)
        w_all.append(np.full(len(sel), len(idx) / len(sel), np.float32))
    if not idx_all:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    return np.concatenate(idx_all), np.concatenate(w_all)


def fit_scale(probs, labels, weights, eps=EPS):
    """Temperature scaling on log-probs: p' = softmax(s * log p). Returns s (s<1 = softer)."""
    lp = np.log(np.clip(probs.astype(np.float64), eps, 1.0))
    y = labels.astype(np.int64)
    w = weights.astype(np.float64)

    def nll(log_s):
        z = np.exp(log_s) * lp
        z = z - z.max(1, keepdims=True)
        lse = np.log(np.exp(z).sum(1))
        return float((w * (lse - z[np.arange(len(y)), y])).sum() / w.sum())

    r = minimize_scalar(nll, bounds=(-3, 3), method="bounded")
    return float(np.exp(r.x))


def apply_scale(probs, s, eps=EPS, chunk=2_000_000):
    out = np.empty(probs.shape, np.float32)
    for a in range(0, len(probs), chunk):
        z = s * np.log(np.clip(probs[a:a + chunk].astype(np.float32), eps, 1.0))
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        out[a:a + chunk] = p / p.sum(1, keepdims=True)
    return out


def ece_top(probs, labels, weights, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == labels).astype(np.float64)
    w = weights.astype(np.float64)
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot = w.sum()
    e = 0.0
    for k in range(n_bins):
        m = b == k
        if w[m].sum() > 0:
            e += w[m].sum() / tot * abs((w[m] * acc[m]).sum() / w[m].sum() - (w[m] * conf[m]).sum() / w[m].sum())
    return float(e)


def nll_brier(probs, labels, weights, eps=EPS, chunk=2_000_000):
    nll = br = wt = 0.0
    for a in range(0, len(labels), chunk):
        p = probs[a:a + chunk].astype(np.float32)
        y = labels[a:a + chunk].astype(np.int64)
        w = weights[a:a + chunk].astype(np.float64)
        pt = np.clip(p[np.arange(len(y)), y].astype(np.float64), eps, 1)
        oh = np.zeros_like(p); oh[np.arange(len(y)), y] = 1
        nll += float((w * -np.log(pt)).sum())
        br += float((w * ((p - oh) ** 2).sum(1)).sum())
        wt += float(w.sum())
    return nll / wt, br / wt


def iou_from_conf(cm):
    """cm[true, pred] over classes 0..3. Returns per-class IoU, mIoU(4), fg mIoU(1..3)."""
    cm = cm.astype(np.float64)
    iou = np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1) - np.diag(cm), 1)
    return iou, float(iou.mean()), float(iou[1:].mean())
