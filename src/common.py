"""Shared I/O helpers: paths, scans, instance masks, zones."""
import json
import os

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
TRAIN = os.path.join(DATA, "train")


def image_path(wid, part):
    return os.path.join(TRAIN, f"train_images_{part}", f"{wid}.tif")


def mask_path(wid, part):
    return os.path.join(TRAIN, f"train_masks_{part}", f"{wid}.png")


def test_path(wid):
    for d in ("test_images_01", "test_images_02"):
        p = os.path.join(DATA, "test", d, f"{wid}.tif")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(wid)


def read_image(path):
    """(H, W, 3) uint8 RGB. The scans are RGB, RGBA, palette (colour-indexed), 8-bit grey or 1-bit black and white."""
    with tifffile.TiffFile(path) as t:
        pg = t.pages[0]; a = pg.asarray(); ph = pg.photometric
        if a.dtype == bool:
            a = a.astype(np.uint8) * 255
        if ph == tifffile.PHOTOMETRIC.PALETTE:                 # colormap (3, 2**bits) uint16 -> RGB
            a = (pg.colormap[:, a] >> 8).astype(np.uint8).transpose(1, 2, 0)
        elif ph == tifffile.PHOTOMETRIC.MINISWHITE:
            a = 255 - a
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    return np.ascontiguousarray(a[..., :3])


def is_odd_format(path):
    """True for 1-bit black-and-white and palette scans (rare in train, ~38% of test)."""
    try:
        with tifffile.TiffFile(path) as t:
            pg = t.pages[0]
            return bool(pg.dtype == bool or pg.photometric == tifffile.PHOTOMETRIC.PALETTE)
    except Exception:
        return False


def read_mask(path):
    """(H, W) instance map: 0 = background, k = annotated curve k-1 (a later curve overwrites an earlier one)."""
    return np.asarray(Image.open(path))


def available_wells(parts):
    """(id, part) of training wells whose scan and mask are both on disk."""
    man = pd.read_csv(os.path.join(TRAIN, "train_manifest.csv"), dtype=str)
    man = man[man["part"].isin(parts)]
    ok = [os.path.exists(image_path(i, p)) and os.path.exists(mask_path(i, p)) for i, p in zip(man["id"], man["part"])]
    return man[ok].reset_index(drop=True)


def zones_of(parts):
    """{id: [[x0, y0, x1, y1], ...]} from the curve CSVs, cached as JSON (the CSVs are 400 MB each)."""
    out = {}
    for p in parts:
        cache = os.path.join(TRAIN, f"zones_{p}.json")
        if not os.path.exists(cache):
            z = pd.read_csv(os.path.join(TRAIN, f"train_curves_{p}.csv"), dtype={"id": str}, usecols=["id", "zone"])
            with open(cache, "w") as f:
                json.dump({i: json.loads(s) for i, s in zip(z["id"], z["zone"])}, f)
        with open(cache) as f:
            out.update(json.load(f))
    return out


def zone_mask(zones, y0, x0, h, w):
    """Boolean (h, w) map of the evaluation zone for the crop starting at (y0, x0)."""
    m = np.zeros((h, w), bool)
    for x_a, y_a, x_b, y_b in zones:
        ya, yb = max(int(np.floor(y_a)) - y0, 0), min(int(np.ceil(y_b)) - y0, h)
        xa, xb = max(int(np.floor(x_a)) - x0, 0), min(int(np.ceil(x_b)) - x0, w)
        if ya < yb and xa < xb:
            m[ya:yb, xa:xb] = True
    return m
