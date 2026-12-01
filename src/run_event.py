"""Run a released BRIGHT zero-shot U-Net checkpoint on one held-out event and save
everything the calibration analysis needs.

Outputs per event (in OUT_DIR):
  <event>_metrics.json   exact IoU / F1 per class over ALL valid pixels, plus confusion matrix
  <event>_samples.npz    stratified pixel samples: probs, labels, weights, image index
                         (weights make weighted estimates match full-pixel statistics)
  <event>_conf_per_image.npy   (n_images, 4, 4) confusion matrices, for image-level bootstrap

Code for loading data / the U-Net is BRIGHT's (Chen et al., 2025); this script is original.
"""
import os, sys, json, glob, time, argparse
import numpy as np

NUM_CLASSES = 4
IGNORE = 255
CLASS_NAMES = ["background", "intact", "damaged", "destroyed"]


# ----------------------------------------------------------------- pure numpy helpers
def confusion(label, pred, k=NUM_CLASSES):
    """k x k matrix, rows = true class, cols = predicted class; ignores label==255."""
    m = (label >= 0) & (label < k)
    return np.bincount(k * label[m].astype(np.int64) + pred[m].astype(np.int64),
                       minlength=k * k).reshape(k, k)


def metrics_from_confusion(cm):
    cm = cm.astype(np.float64)
    tp = np.diag(cm)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    iou = tp / np.maximum(tp + fp + fn, 1)
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    return {"iou": iou.tolist(), "f1": f1.tolist(),
            "mIoU_all": float(iou.mean()), "mIoU_fg": float(iou[1:].mean()),
            "mF1_all": float(f1.mean()), "mF1_fg": float(f1[1:].mean()),
            "pixel_acc": float(tp.sum() / max(cm.sum(), 1))}


def stratified_sample(label, probs, per_class, rng):
    """Sample up to `per_class` valid pixels from each true class.
    label: (H*W,) ints (255 = ignore); probs: (H*W, K) float.
    Returns probs_s, labels_s, weights_s where weight = (#valid pixels of that class) /
    (#sampled of that class), so sum of weights per class = true pixel count."""
    P, L, W = [], [], []
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(label == c)
        n = idx.size
        if n == 0:
            continue
        take = idx if n <= per_class else rng.choice(idx, per_class, replace=False)
        P.append(probs[take]); L.append(np.full(take.size, c, np.int8))
        W.append(np.full(take.size, n / take.size, np.float32))
    if not P:
        return (np.zeros((0, NUM_CLASSES), np.float16), np.zeros(0, np.int8), np.zeros(0, np.float32))
    return np.concatenate(P).astype(np.float16), np.concatenate(L), np.concatenate(W)


# ----------------------------------------------------------------- checkpoint handling
def find_zenodo_url(event_key, record="15349462"):
    """Look up the zero-shot U-Net checkpoint file for an event on Zenodo."""
    import requests
    files = requests.get(f"https://zenodo.org/api/records/{record}", timeout=60).json()["files"]
    cands = [f for f in files
             if "unet" in f["key"].lower() and "zeroshot" in f["key"].lower().replace("_", "").replace("-", "")
             and "cross" in f["key"].lower() and event_key.lower() in f["key"].lower()]
    if len(cands) != 1:
        raise RuntimeError(f"expected 1 checkpoint for '{event_key}', found {[c['key'] for c in cands]}")
    f = cands[0]
    return f["key"], f["links"]["self"], f.get("size")


def get_checkpoint(event, ckpt_dir):
    os.makedirs(ckpt_dir, exist_ok=True)
    key, url, size = find_zenodo_url(event.split("-")[0].split("_")[0] if event != "la_palma-volcano" else "la_palma")
    path = os.path.join(ckpt_dir, key)
    if not (os.path.exists(path) and size and os.path.getsize(path) == size):
        print("downloading", key, f"({size/1e6:.0f} MB)" if size else "")
        os.system(f"wget -q -O '{path}' '{url}'")
    return path


def load_model(path, device):
    import torch
    sys.path.insert(0, "/content/bda_benchmark")
    from model.UNet import UNet
    model = UNet(in_channels=6, num_classes=NUM_CLASSES).to(device)
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict):
        for k in ("model", "state_dict", "model_state_dict"):
            if k in ck and isinstance(ck[k], dict):
                ck = ck[k]; break
    ck = {k.replace("module.", "", 1): v for k, v in ck.items()}
    model.load_state_dict(ck, strict=True)
    return model.eval()


# ----------------------------------------------------------------- main loop
def run_event(event, data_root, ckpt_dir, out_dir, per_class=2000, batch_size=2, seed=0, limit=None):
    import torch
    from torch.utils.data import DataLoader
    sys.path.insert(0, "/content/bda_benchmark")
    from dataset.make_data_loader import MultimodalDamageAssessmentDatset

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(out_dir, exist_ok=True)
    ids = sorted(os.path.basename(f)[:-len("_post_disaster.tif")]
                 for f in glob.glob(f"{data_root}/post-event/{event}_*_post_disaster.tif"))
    if limit: ids = ids[:limit]
    assert ids, f"no images found for {event}"
    print(f"{event}: {len(ids)} images")

    ckpt = get_checkpoint(event, ckpt_dir)
    model = load_model(ckpt, device)
    ds = MultimodalDamageAssessmentDatset(data_root, ids, 1024, None, "test")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=2)

    rng = np.random.default_rng(seed)
    total = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    per_img, P, L, Wt, II, names = [], [], [], [], [], []
    t0, n_done = time.time(), 0
    with torch.no_grad():
        for pre, post, _loc, clf, idx in dl:
            x = torch.cat([pre, post], dim=1).float().to(device)
            probs = torch.softmax(model(x), dim=1).permute(0, 2, 3, 1).cpu().numpy()  # B,H,W,K
            lab = clf.numpy().astype(np.int64)
            for b in range(lab.shape[0]):
                l, p = lab[b].reshape(-1), probs[b].reshape(-1, NUM_CLASSES)
                cm = confusion(l, p.argmax(1))
                total += cm; per_img.append(cm)
                ps, ls, ws = stratified_sample(l, p, per_class, rng)
                P.append(ps); L.append(ls); Wt.append(ws)
                II.append(np.full(ls.size, len(names), np.int32)); names.append(idx[b])
            n_done += lab.shape[0]
            if n_done % 50 < batch_size:
                print(f"  {n_done}/{len(ids)}  {time.time()-t0:.0f}s")

    res = metrics_from_confusion(total)
    res.update(event=event, n_images=len(ids), checkpoint=os.path.basename(ckpt),
               confusion=total.tolist(), class_names=CLASS_NAMES,
               true_pixel_counts=total.sum(1).tolist())
    json.dump(res, open(f"{out_dir}/{event}_metrics.json", "w"), indent=1)
    np.save(f"{out_dir}/{event}_conf_per_image.npy", np.stack(per_img))
    np.savez_compressed(f"{out_dir}/{event}_samples.npz", probs=np.concatenate(P), labels=np.concatenate(L),
                        weights=np.concatenate(Wt), image=np.concatenate(II), image_ids=np.array(names))
    print(f"{event}: IoU per class {np.round(res['iou'],3)}  fg-mIoU {res['mIoU_fg']:.3f}  ({time.time()-t0:.0f}s)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("events", nargs="+")
    ap.add_argument("--data", default="/content/BRIGHT_view")
    ap.add_argument("--ckpt", default="/content/ckpts")
    ap.add_argument("--out", default="/content/results")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    for e in a.events:
        run_event(e, a.data, a.ckpt, a.out, limit=a.limit)
