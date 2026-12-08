"""Parallel, resumable download of the public ROGII curve-tracing datasets, file by file.

Layout:  <data>/train/train_curves_bNN.csv, <data>/train/train_{images,masks}_bNN/<id>.{tif,png}
         <data>/test/test_images_0K/<id>.tif
Order:   curve CSVs, b12 (validation), test images, then the other training batches.
Existing non-empty files are skipped, so the script can be re-run after an interruption.

Usage:   python download.py <data_dir> [batches ...]      (default: b12 then b01..b11)
"""
import os, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

TRAIN, TEST = "asimandia/rogii-wellbore-train", "asimandia/rogii-wellbore-test"
data = sys.argv[1]
batches = sys.argv[2:] or ["b12"] + [f"b{k:02d}" for k in range(1, 12)]
api = KaggleApi(); api.authenticate()


def fetch(ds, name, base):
    """Download one dataset file to <base>/<name>; the API creates <base>/<dirname> itself and may zip the file."""
    dest = os.path.join(base, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return "skip"
    err = ""
    for attempt in range(5):
        try:
            api.dataset_download_file(ds, name, path=base, quiet=True)
            for z in (dest + ".zip", os.path.join(base, os.path.basename(name) + ".zip")):
                if os.path.exists(z):
                    with zipfile.ZipFile(z) as f:
                        f.extractall(os.path.dirname(dest))
                    os.remove(z)
            loose = os.path.join(base, os.path.basename(name))           # some API versions drop the folder
            if not os.path.exists(dest) and os.path.exists(loose):
                os.makedirs(os.path.dirname(dest), exist_ok=True); os.replace(loose, dest)
            if os.path.exists(dest) and os.path.getsize(dest) > 0:
                return "ok"
            err = "missing after download"
        except Exception as e:                                           # network hiccup or 404: retry, then report
            err = repr(e)[:150]
            if "404" in err:
                break
        time.sleep(3 * (attempt + 1))
    return f"FAIL {err}"


def test_job(wid):
    for d in ("test_images_01", "test_images_02"):                       # the folder of a test id is not listed: try both
        if os.path.exists(os.path.join(data, "test", d, f"{wid}.tif")):
            return "skip"
    for d in ("test_images_01", "test_images_02"):
        s = fetch(TEST, f"{d}/{wid}.tif", os.path.join(data, "test"))
        if not s.startswith("FAIL"):
            return s
    return s


man = pd.read_csv(os.path.join(data, "train", "train_manifest.csv"), dtype=str)
sample = pd.read_csv(os.path.join(data, "tools", "sample_submission.csv"), dtype={"id": str})
tr = os.path.join(data, "train")
jobs = [(f"train_curves_{b}.csv", lambda n=f"train_curves_{b}.csv": fetch(TRAIN, n, tr)) for b in batches]
for b in batches:
    ids = man.loc[man["part"] == b, "id"].tolist()
    for i in ids:
        jobs.append((f"{b}/{i}.png", lambda n=f"train_masks_{b}/{i}.png": fetch(TRAIN, n, tr)))
        jobs.append((f"{b}/{i}.tif", lambda n=f"train_images_{b}/{i}.tif": fetch(TRAIN, n, tr)))
    if b == "b12":
        jobs += [(f"test/{i}", lambda i=i: test_job(i)) for i in sample["id"]]

t0, done, fails = time.time(), 0, 0
with ThreadPoolExecutor(8) as ex:
    futs = {ex.submit(fn): name for name, fn in jobs}
    for f in as_completed(futs):
        s = f.result(); done += 1
        if s.startswith("FAIL"):
            fails += 1; print(futs[f], s, flush=True)
        if done % 250 == 0:
            print(f"{done}/{len(jobs)} files, {fails} failed, {time.time() - t0:.0f}s", flush=True)
print(f"finished {done} files, {fails} failed, {time.time() - t0:.0f}s", flush=True)
