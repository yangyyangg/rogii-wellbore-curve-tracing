import glob, sys, collections, tifffile
c = collections.Counter(); ex = {}
for p in glob.glob(sys.argv[1]):
    with tifffile.TiffFile(p) as t:
        pg = t.pages[0]; k = (str(pg.dtype), pg.samplesperpixel, pg.bitspersample, str(pg.photometric))
    c[k] += 1; ex.setdefault(k, p)
for k, v in c.most_common(): print(v, k, ex[k])
