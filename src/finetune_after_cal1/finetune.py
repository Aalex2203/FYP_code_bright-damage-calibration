"""
finetune.py - zero-shot-preserving fine-tuning for one target event (leave-one-event-out).

The released zero-shot checkpoint for <event> (trained WITHOUT 1 held out <event>) is fine-tuned on the
OTHER available events only. The target event's images/labels are used ONLY for the final
evaluation: never for training, early stopping, or fitting the temperature.

  python finetune.py --event hawaii-wildfire --variant damage \
      --data /content/BRIGHT_view --bright /content/bda_benchmark \
      --ckpt-dir /content/ckpts --out /content/drive/MyDrive/FYP_bright/results/finetune

variants:  zeroshot (no training, same evaluation code = reference)
           control  (uniform crops, plain CE)
           damage   (damage-aware crops + weighted sampler + weighted CE + Dice)
           focal    (as damage, but CE replaced by class-weighted focal loss, gamma=2)

Source split follows BRIGHT's zero-shot protocol: source images listed in BRIGHT's
standard_ML/val_set.txt are held out (the released checkpoint never trained on them); all other
source images are used for fine-tuning. Temperature (scale s on log-probs) is fitted on those
held-out source images, then applied to the target.
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, RandomSampler

import ft_utils as U

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
CLASS_W = [1.0, 2.0, 9.0, 8.0]
IGN = 255


# data
class Paths:
    def __init__(self, root):
        root = Path(root)
        self.pre, self.post = root / "pre-event", root / "post-event"
        self.mask = root / "target" / "target"
        if not self.mask.exists():
            self.mask = root / "target"

    def files(self, i):
        return (self.pre / f"{i}_pre_disaster.tif", self.post / f"{i}_post_disaster.tif",
                self.mask / f"{i}_building_damage.tif")

    def list_ids(self):
        ids = []
        for f in sorted(self.pre.glob("*_pre_disaster.tif")):
            i = f.name[: -len("_pre_disaster.tif")]
            if all(p.exists() for p in self.files(i)):
                ids.append(i)
        return ids


def load_raw(paths, i):
    fp, fo, fm = paths.files(i)
    with Image.open(fp) as im: pre = np.array(im, np.float32)[:, :, :3]
    with Image.open(fo) as im: post = np.array(im, np.float32)
    with Image.open(fm) as im: mask = np.array(im, np.int64)
    if post.ndim == 3: post = post[:, :, 0]
    post = np.repeat(post[:, :, None], 3, 2)
    assert pre.shape[:2] == post.shape[:2] == mask.shape, i
    return pre, post, mask


def to_tensor(pre, post):
    x = np.concatenate([(pre - MEAN) / STD, (post - MEAN) / STD], 2).transpose(2, 0, 1)
    return torch.from_numpy(np.ascontiguousarray(x)).float()


class TrainSet(Dataset):
    """Each item loads ONE image and returns K crops (amortises the slow tif reads)."""
    def __init__(self, paths, ids, crop, k, mode):
        self.p, self.ids, self.crop, self.k, self.mode = paths, ids, crop, k, mode

    def __len__(self): return len(self.ids)

    def __getitem__(self, n):
        pre, post, mask = load_raw(self.p, self.ids[n])
        c = self.crop
        h, w = mask.shape
        if h < c or w < c:   # pad
            H, W = max(h, c), max(w, c)
            pre = np.pad(pre, ((0, H - h), (0, W - w), (0, 0)))
            post = np.pad(post, ((0, H - h), (0, W - w), (0, 0)))
            mask = np.pad(mask, ((0, H - h), (0, W - w)), constant_values=IGN)
        xs, ys = [], []
        for _ in range(self.k):
            y0, x0 = U.crop_coords(mask, c, np.random, self.mode)
            a, b, m = (pre[y0:y0 + c, x0:x0 + c], post[y0:y0 + c, x0:x0 + c], mask[y0:y0 + c, x0:x0 + c])
            if np.random.rand() < .5: a, b, m = a[:, ::-1], b[:, ::-1], m[:, ::-1]
            if np.random.rand() < .5: a, b, m = a[::-1], b[::-1], m[::-1]
            r = np.random.randint(4)
            if r: a, b, m = np.rot90(a, r), np.rot90(b, r), np.rot90(m, r)
            xs.append(to_tensor(a, b)); ys.append(torch.from_numpy(np.ascontiguousarray(m)).long())
        return torch.stack(xs), torch.stack(ys)


def image_weights(paths, ids, cache):
    """sampler weight per image (damage variants): 5 if it has destroyed, 3 if damaged, else 1."""
    if cache.exists():
        d = json.loads(cache.read_text())
        if all(i in d for i in ids): return [d[i] for i in ids]
    d = {}
    for i in ids:
        with Image.open(paths.files(i)[2]) as im: m = np.array(im)
        d[i] = 5.0 if (m == 3).any() else (3.0 if (m == 2).any() else 1.0)
    cache.write_text(json.dumps(d))
    return [d[i] for i in ids]


def worker_init(_):
    np.random.seed(torch.initial_seed() % 2 ** 32)


# model / loss
def load_model(bright_root, ckpt_path, device):
    sys.path.insert(0, str(bright_root))
    from model.UNet import UNet
    model = UNet(in_channels=6, num_classes=4)
    ck = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ck, dict):
        for k in ("model_state_dict", "state_dict", "model"):
            if k in ck and isinstance(ck[k], dict): ck = ck[k]; break
    ck = {k[7:] if k.startswith("module.") else k: v for k, v in ck.items()}
    model.load_state_dict(ck, strict=True)
    return model.to(device)


def fwd(model, x):
    o = model(x)
    return o[0] if isinstance(o, (list, tuple)) else o


class Loss(nn.Module):
    def __init__(self, kind, device):
        super().__init__()
        self.kind = kind
        self.w = torch.tensor(CLASS_W, device=device)

    def forward(self, logits, y):
        valid = y != IGN
        if self.kind == "control":
            return F.cross_entropy(logits, y, ignore_index=IGN)
        if self.kind == "damage":
            main = F.cross_entropy(logits, y, weight=self.w, ignore_index=IGN)
        else:  # focal, gamma 2, class-weighted
            ce = F.cross_entropy(logits, y, ignore_index=IGN, reduction="none")
            pt = torch.exp(-ce)
            wt = self.w[y.clamp(max=3)] * valid
            main = (wt * (1 - pt) ** 2 * ce).sum() / wt.sum().clamp(min=1)
        p = logits.float().softmax(1)
        oh = F.one_hot(y.clamp(max=3), 4).permute(0, 3, 1, 2).float()
        v = valid.unsqueeze(1).float()
        inter = (p * oh * v).sum((0, 2, 3)); den = ((p + oh) * v).sum((0, 2, 3))
        dice = 1 - (2 * inter + 1) / (den + 1)
        return main + dice[1:].mean()


# inference
@torch.no_grad()
def evaluate(model, paths, ids, device, collect=False, seed=0, max_px=20e6):
    model.eval()
    rng = np.random.RandomState(seed)
    scale = min(1.0, max_px / (len(ids) * 70000.0))   # thin samples only for very large events
    cm = np.zeros(16, np.int64)
    P, L, W, I = [], [], [], []
    for n, i in enumerate(ids):
        pre, post, mask = load_raw(paths, i)
        x = to_tensor(pre, post).unsqueeze(0).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            lg = fwd(model, x)
        pr = lg.float().softmax(1)[0].cpu().numpy()          # 4,H,W
        valid = mask != IGN
        cm += np.bincount((mask[valid] * 4 + pr.argmax(0)[valid]), minlength=16)
        if collect:
            lab = np.where(valid, mask, IGN)
            idx, w = U.stratified_sample(lab, rng, scale=scale)   # classes 0..3 only; 255 never sampled
            P.append(pr.reshape(4, -1)[:, idx].T.astype(np.float16))
            L.append(lab.ravel()[idx].astype(np.int8)); W.append(w); I.append(np.full(len(idx), n, np.int32))
    cm = cm.reshape(4, 4)
    out = {"cm": cm}
    if collect:
        out.update(probs=np.concatenate(P), labels=np.concatenate(L), weights=np.concatenate(W),
                   image=np.concatenate(I))
    return out


def summarise(res):
    iou, miou4, fg = U.iou_from_conf(res["cm"])
    return {"iou": [float(v) for v in iou], "mIoU4": miou4, "fg_mIoU": fg}


def prob_metrics(probs, labels, weights):
    y = labels.astype(np.int64)
    nll, brier = U.nll_brier(probs, y, weights)
    return {"ECE": U.ece_top(probs, y, weights), "NLL": nll, "Brier": brier}


# main
def find_ckpt(a):
    if a.ckpt_file: return a.ckpt_file
    try:
        sys.path.insert(0, os.getcwd())
        from run_event import get_checkpoint     # existing helper (downloads from Zenodo if needed)
        return get_checkpoint(a.event, a.ckpt_dir)
    except Exception as e:
        raise SystemExit(f"Could not locate checkpoint ({e}). Pass --ckpt-file <path>.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--event", required=True)
    ap.add_argument("--variant", choices=["zeroshot", "control", "damage", "focal"], required=True)
    ap.add_argument("--data", default="/content/BRIGHT_view")
    ap.add_argument("--bright", default="/content/bda_benchmark")
    ap.add_argument("--ckpt-dir", default="/content/ckpts")
    ap.add_argument("--ckpt-file", default=None)
    ap.add_argument("--out", default="/content/results/finetune")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--bs", type=int, default=8, help="crops per step")
    ap.add_argument("--k", type=int, default=4, help="crops per loaded image")
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--split-dir", default=None,
                    help="BRIGHT standard_ML split folder (default: <bright>/dataset/splitname/standard_ML)")
    ap.add_argument("--val-max", type=int, default=60, help="max held-out images used for early stopping")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap images per set")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--select", choices=["last", "best"], default="last",
                    help="last = fixed iteration budget (default); best = early stop on held-out source val")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out) / a.event / a.variant; out.mkdir(parents=True, exist_ok=True)
    paths = Paths(a.data)
    all_ids = paths.list_ids()
    tgt_ids = [i for i in all_ids if U.event_of(i) == a.event]
    split_dir = Path(a.split_dir or Path(a.bright) / "dataset" / "splitname" / "standard_ML")
    val_list = split_dir / "val_set.txt"
    if not val_list.exists():
        raise SystemExit(f"BRIGHT split file not found: {val_list}. Pass --split-dir <folder with val_set.txt>.")
    train_ids, val_ids, src_events = U.make_split(all_ids, a.event, val_list)  # same split for all variants
    print(f"  BRIGHT val list: {len(val_ids)} source images held out, {len(train_ids)} for fine-tuning")
    assert tgt_ids, f"no images for {a.event}"
    assert not any(U.event_of(i) == a.event for i in train_ids + val_ids)
    rs = np.random.RandomState(1)
    val_use = list(rs.permutation(val_ids)[: a.val_max])
    if a.limit:
        train_ids, val_use, tgt_ids = train_ids[: a.limit], val_use[: a.limit], tgt_ids[: a.limit]
    (Path(a.out) / a.event / "split.json").write_text(json.dumps(
        {"target": a.event, "source_events": src_events, "split_file": str(val_list),
         "train": train_ids, "val": val_ids,
         "val_used": val_use}, indent=1))
    print(f"[{a.event}/{a.variant}] source events={len(src_events)} train={len(train_ids)} "
          f"val={len(val_ids)} (used {len(val_use)}) target={len(tgt_ids)} device={dev}")

    ckpt = find_ckpt(a); print("checkpoint:", ckpt)
    model = load_model(a.bright, ckpt, dev)

    hist, best_state, best = [], None, -1
    if a.variant != "zeroshot":
        mode = "random" if a.variant == "control" else "damage"
        ds = TrainSet(paths, train_ids, a.crop, a.k, mode)
        nimg = max(1, a.bs // a.k)
        if a.variant == "control":
            sampler = RandomSampler(ds, replacement=True, num_samples=a.iters * nimg + 10 * nimg)
        else:
            wts = image_weights(paths, train_ids, Path(a.out) / a.event / "image_weights.json")
            sampler = WeightedRandomSampler(wts, num_samples=a.iters * nimg + 10 * nimg, replacement=True)
        dl = DataLoader(ds, batch_size=nimg, sampler=sampler, num_workers=a.workers,
                        worker_init_fn=worker_init, persistent_workers=a.workers > 0)
        loss_fn = Loss(a.variant, dev)
        opt = torch.optim.Adam(model.parameters(), lr=a.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.iters)
        scaler = torch.amp.GradScaler('cuda', enabled=dev.type == "cuda")

        def val_step(it, loss):
            nonlocal best, best_state
            r = summarise(evaluate(model, paths, val_use, dev))
            hist.append({"iter": it, "train_loss": loss, "val_fg_mIoU": r["fg_mIoU"], "val_mIoU4": r["mIoU4"]})
            print(f"  iter {it:5d} loss {loss:.4f} val fgmIoU {r['fg_mIoU']:.4f} mIoU4 {r['mIoU4']:.4f}", flush=True)
            if r["fg_mIoU"] > best:
                best = r["fg_mIoU"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save({"model_state_dict": best_state, "iter": it, "val_fg_mIoU": best,
                            "variant": a.variant, "event": a.event}, out / "best.pth")
            model.train()

        val_step(0, float("nan"))               # iteration 0 = released checkpoint (so 'no change' is allowed)
        model.train(); it, t0, run = 0, time.time(), []
        for xb, yb in dl:
            x = xb.flatten(0, 1).to(dev, non_blocking=True); y = yb.flatten(0, 1).to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                lg = fwd(model, x)
            loss = loss_fn(lg.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            it += 1; run.append(loss.item())
            if it == 20: print(f"  speed: {20 / (time.time() - t0):.2f} it/s -> {a.iters / (20 / (time.time() - t0)) / 60:.1f} min for {a.iters} its (+eval)", flush=True)
            if it % a.eval_every == 0 or it == a.iters:
                val_step(it, float(np.mean(run))); run = []
            if it >= a.iters: break
        if a.select == "best":
            model.load_state_dict(best_state)
        else:
            torch.save({"model_state_dict": model.state_dict(), "iter": it}, out / "last.pth")
        with open(out / "training_history.csv", "w") as f:
            f.write("iter,train_loss,val_fg_mIoU,val_mIoU4\n")
            for h in hist: f.write(f"{h['iter']},{h['train_loss']},{h['val_fg_mIoU']},{h['val_mIoU4']}\n")
        print(f"  selection={a.select}; best val fg mIoU {best:.4f} at iter {max(hist, key=lambda h: h['val_fg_mIoU'])['iter']}")

    # temperature from held-out SOURCE images (never the target)
    v = evaluate(model, paths, val_use, dev, collect=True, seed=1)
    s = U.fit_scale(v["probs"], v["labels"], v["weights"])
    print(f"  fitted scale s={s:.3f} (conventional T={1 / s:.2f}) on {len(val_use)} held-out source images")

    # target evaluation (only here is the target used)
    t = evaluate(model, paths, tgt_ids, dev, collect=True, seed=2)
    p_raw = t["probs"]
    p_ts = U.apply_scale(p_raw, s)
    res = {"event": a.event, "variant": a.variant, "checkpoint": str(ckpt), "args": vars(a),
           "scale_s": s, "n_target_images": len(tgt_ids), "n_train": len(train_ids), "n_val": len(val_use),
           "target": summarise(t),
           "raw": prob_metrics(p_raw, t["labels"], t["weights"]),
           "ts_source_fit": prob_metrics(p_ts, t["labels"], t["weights"]),
           "history": hist}
    (out / f"{a.event}_metrics.json").write_text(json.dumps(res, indent=1))
    for tag, p in (("", p_raw), ("_ts", p_ts)):
        np.savez_compressed(out / f"{a.event}{tag}_samples.npz", probs=p.astype(np.float16), labels=t["labels"],
                            weights=t["weights"], image=t["image"], image_ids=np.array(tgt_ids))
    print(json.dumps({k: res[k] for k in ("target", "raw", "ts_source_fit")}, indent=1))


if __name__ == "__main__":
    main()
