import glob, os, sys, tifffile, random
out = []
for p in sorted(glob.glob(sys.argv[1])):
    with tifffile.TiffFile(p) as t:
        pg = t.pages[0]
        if pg.dtype == bool or pg.photometric == tifffile.PHOTOMETRIC.PALETTE: out.append(os.path.basename(p)[:-4])
random.Random(0).shuffle(out); print("\n".join(out[:int(sys.argv[2])]))
