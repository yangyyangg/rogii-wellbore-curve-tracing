"""Train a U-Net that marks annotated-curve pixels (1 channel) and embeds them by curve identity (E channels).

Segmentation loss (BCE + Dice) is counted only where labels are meaningful: inside the evaluation zone, plus any
labelled pixel (a curve may leave its track). Outside the zone curves exist but are unlabelled, so they are ignored.
The embedding head is trained with a discriminative loss on the instance ids of the masks (value k = curve k-1).

Usage: python train.py --parts b01 b02 ... --out runs/r34 [--steps 20000]
"""
import argparse, os, time, zlib

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

import pandas as pd

from common import DATA, available_wells, image_path, is_odd_format, test_path, mask_path, read_image, read_mask, zone_mask, zones_of


class Crops(IterableDataset):
    """Endless stream of (image, instance-id, weight) crops; each worker loads one well at a time and cuts K crops."""

    def __init__(s, wells, zones, size, per_well, seed):
        s.wells, s.zones, s.size, s.K, s.seed = wells, zones, size, per_well, seed

    def __iter__(s):
        wi = get_worker_info(); wid_ = wi.id if wi else 0
        rng = np.random.default_rng(s.seed * 1000 + wid_ + int(time.time()) % 1000)
        C = s.size
        while True:
            r = s.wells.iloc[rng.integers(len(s.wells))]
            try:
                X = read_image(image_path(r["id"], r["part"])); M = read_mask(mask_path(r["id"], r["part"]))
            except Exception:
                continue
            H, W = M.shape; Z = s.zones.get(r["id"], [])
            if H < 64 or W < 64:
                continue
            rows = np.flatnonzero(M[:, ::4].any(1))                          # rows that carry a label
            if len(rows) == 0:
                continue
            for _ in range(s.K):
                u = rng.random()
                if u < 0.7:                                                  # centred near a labelled pixel
                    y = int(rows[rng.integers(len(rows))]); xs = np.flatnonzero(M[y])
                    if len(xs) == 0:
                        continue
                    x = int(xs[rng.integers(len(xs))])
                    y0, x0 = y - int(rng.integers(32, C - 32)), x - int(rng.integers(32, C - 32))
                elif u < 0.9 and Z:                                          # anywhere inside a zone rectangle
                    z = Z[rng.integers(len(Z))]
                    y0 = int(rng.uniform(z[1], max(z[1] + 1, z[3] - C))); x0 = int(rng.uniform(z[0] - C / 2, z[2] - C / 2))
                else:                                                        # anywhere in the labelled depth range
                    y0, x0 = int(rng.integers(rows[0], max(rows[0] + 1, rows[-1] - C))), int(rng.integers(0, max(1, W - C)))
                y0, x0 = max(0, min(y0, H - C)), max(0, min(x0, W - C))
                h, w = min(C, H - y0), min(C, W - x0)
                xi = np.full((C, C, 3), 255, np.uint8); xi[:h, :w] = X[y0:y0 + h, x0:x0 + w]
                u = rng.random()                                             # look like the grey / 1-bit scans
                if u < 0.25:
                    g = xi.mean(2)
                    if u < 0.15:
                        g = np.where(g < rng.uniform(140, 230), 0, 255)
                    xi = np.repeat(g.astype(np.uint8)[..., None], 3, 2)
                mi = np.zeros((C, C), np.int16); mi[:h, :w] = M[y0:y0 + h, x0:x0 + w]
                wt = np.zeros((C, C), np.uint8); wt[:h, :w] = zone_mask(Z, y0, x0, h, w) | (mi[:h, :w] > 0)
                if rng.random() < 0.5:
                    xi, mi, wt = xi[:, ::-1], mi[:, ::-1], wt[:, ::-1]
                if rng.random() < 0.5:
                    xi, mi, wt = xi[::-1], mi[::-1], wt[::-1]
                yield (torch.from_numpy(np.ascontiguousarray(xi)), torch.from_numpy(np.ascontiguousarray(mi)),
                       torch.from_numpy(np.ascontiguousarray(wt)))
            del X, M


def colour_aug(x):
    """Per-crop brightness/contrast/channel gains; keeps relative colours (an identity cue) intact."""
    n = len(x); dev = x.device
    gain = 0.8 + 0.4 * torch.rand(n, 1, 1, 1, device=dev); ch = 0.9 + 0.2 * torch.rand(n, 3, 1, 1, device=dev)
    bias = 0.1 * (torch.rand(n, 1, 1, 1, device=dev) - 0.5)
    return ((x - 0.5) * gain * ch + 0.5 + bias).clamp(0, 1)


def disc_loss(emb, inst, dv=0.5, dd=1.5):
    """Discriminative loss (De Brabandere et al. 2017) per crop: pull pixels to their curve mean, push means apart."""
    B, E = emb.shape[:2]; pull = push = emb.new_zeros(()); n = 0
    for b in range(B):
        lab = inst[b].reshape(-1); m = lab > 0
        if m.sum() < 10:
            continue
        e = emb[b].reshape(E, -1)[:, m].t(); ids, lab = torch.unique(lab[m], return_inverse=True)
        K = len(ids)
        mu = torch.zeros(K, E, device=e.device, dtype=e.dtype).index_add_(0, lab, e) / torch.bincount(lab, minlength=K)[:, None]
        d = (e - mu[lab]).norm(dim=1)
        pull = pull + (torch.zeros(K, device=e.device).index_add_(0, lab, F.relu(d - dv) ** 2) / torch.bincount(lab, minlength=K)).mean()
        if K > 1:
            dm = torch.cdist(mu, mu); off = ~torch.eye(K, dtype=bool, device=e.device)
            push = push + (F.relu(2 * dd - dm[off]) ** 2).mean()
        n += 1
    return (pull + push) / max(n, 1)


def seg_loss(logit, y, w):
    p = torch.sigmoid(logit)
    bce = (F.binary_cross_entropy_with_logits(logit, y, pos_weight=torch.tensor(4.0, device=y.device), reduction="none") * w).sum() / w.sum().clamp(min=1)
    inter = (p * y * w).sum((1, 2)); dice = 1 - (2 * inter + 1) / ((p * w).sum((1, 2)) + (y * w).sum((1, 2)) + 1)
    return bce + dice.mean()


def build(encoder, E, weights="imagenet"):
    return smp.Unet(encoder, encoder_weights=weights, in_channels=3, classes=1 + E)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=[f"b{k:02d}" for k in range(1, 12)])
    ap.add_argument("--val_part", default="b12"); ap.add_argument("--out", default="runs/r34")
    ap.add_argument("--encoder", default="resnet34"); ap.add_argument("--emb", type=int, default=8)
    ap.add_argument("--size", type=int, default=512); ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=5); ap.add_argument("--per_well", type=int, default=16)
    ap.add_argument("--emb_w", type=float, default=0.5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=500); ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="", help="start from these weights (not a resume)")
    ap.add_argument("--odd_rep", type=int, default=1, help="repeat 1-bit and palette wells this many times")
    a = ap.parse_args()
    torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    tr = available_wells(a.parts); va = available_wells([a.val_part])
    if a.odd_rep != 1:
        odd = tr.apply(lambda r: is_odd_format(image_path(r["id"], r["part"])), axis=1)
        if a.odd_rep == 0:                                       # repeat so the odd share of crops matches the test set
            ids = pd.read_csv(f"{DATA}/tools/sample_submission.csv", dtype={"id": str})["id"]
            share = np.mean([is_odd_format(test_path(i)) for i in ids]); n_odd = int(odd.sum())
            a.odd_rep = max(1, round(share * (len(tr) - n_odd) / ((1 - share) * n_odd)))
            print(f"test odd-format share {share:.3f} -> odd_rep {a.odd_rep}", flush=True)
        tr = pd.concat([tr] + [tr[odd]] * (a.odd_rep - 1), ignore_index=True)
        print(f"odd-format wells {int(odd.sum())} repeated x{a.odd_rep}", flush=True)
    print(f"train wells {len(tr)} ({tr['part'].value_counts().sort_index().to_dict()}), val wells {len(va)}", flush=True)
    zones = zones_of(sorted(set(tr["part"])) + [a.val_part])
    dl = DataLoader(Crops(tr, zones, a.size, a.per_well, a.seed), batch_size=a.bs, num_workers=a.workers,
                    persistent_workers=True, prefetch_factor=4)
    vdl = DataLoader(Crops(va, zones, a.size, 4, 12345), batch_size=a.bs, num_workers=1)
    vbatches = [b for _, b in zip(range(25), vdl)]                       # a fixed validation set of crops
    dev = "cuda"; net = build(a.encoder, a.emb).to(dev).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    scaler = torch.amp.GradScaler()

    def step(batch, train):
        x, inst, w = batch
        x = x.to(dev, non_blocking=True).permute(0, 3, 1, 2).float().div_(255).contiguous(memory_format=torch.channels_last)
        inst = inst.to(dev).long(); w = w.to(dev).float(); y = (inst > 0).float()
        if train:
            x = colour_aug(x)
        with torch.autocast("cuda", dtype=torch.float16):
            out = net((x - 0.5) / 0.25)
        out = out.float(); ls = seg_loss(out[:, 0], y, w); le = disc_loss(out[:, 1:], inst) if a.emb else out.new_zeros(())
        return ls, le

    start = 1; ck_path = os.path.join(a.out, "model.pt")
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location=dev); net.load_state_dict(ck["state"])
        if "opt" in ck:
            opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"]); start = ck["step"] + 1
        print(f"resumed from step {start - 1}", flush=True)
    elif a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev)["state"]); print("init from", a.init, flush=True)
    t0 = time.time(); it = iter(dl); hist = []
    for s in range(start, a.steps + 1):
        net.train(); ls, le = step(next(it), True); loss = ls + a.emb_w * le
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0); scaler.step(opt); scaler.update(); sched.step()
        hist.append((ls.item(), le.item()))
        if s % a.log_every == 0 or s == a.steps:
            net.eval()
            with torch.no_grad():
                v = np.mean([[t.item() for t in step(b, False)] for b in vbatches], 0)
            h = np.mean(hist, 0); hist = []
            print(f"step {s}/{a.steps}  train seg {h[0]:.4f} emb {h[1]:.4f} | val seg {v[0]:.4f} emb {v[1]:.4f} | {time.time() - t0:.0f}s", flush=True)
            torch.save({"state": net.state_dict(), "encoder": a.encoder, "emb": a.emb, "opt": opt.state_dict(),
                        "sched": sched.state_dict(), "scaler": scaler.state_dict(), "step": s}, ck_path + ".tmp")
            os.replace(ck_path + ".tmp", ck_path)


if __name__ == "__main__":
    main()
