"""Extract the downloaded dataset archives into data/train and data/test, skipping files already present.
Member names are checked so that nothing is written outside the target folder.
Usage: python extract.py <archive.zip> <target_dir> [prefix ...]    (prefixes limit what is extracted)"""
import os, sys, zipfile

zp, target = sys.argv[1], os.path.abspath(sys.argv[2]); prefixes = tuple(sys.argv[3:])
n = skipped = 0
with zipfile.ZipFile(zp) as z:
    for info in z.infolist():
        name = info.filename
        if info.is_dir() or (prefixes and not name.startswith(prefixes)):
            continue
        dest = os.path.abspath(os.path.join(target, name))
        if not dest.startswith(target + os.sep):
            print("refusing", name); continue
        if os.path.exists(dest) and os.path.getsize(dest) == info.file_size:
            skipped += 1; continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with z.open(info) as src, open(dest + ".part", "wb") as out:
            while True:
                b = src.read(1 << 22)
                if not b: break
                out.write(b)
        os.replace(dest + ".part", dest); n += 1
        if n % 500 == 0: print(f"{n} extracted", flush=True)
print(f"extracted {n}, already present {skipped}")
