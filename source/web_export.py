"""Pack the bouquet for the web: keep what can be seen, in 16 bytes a point."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine import HERE, bake, norm, smooth, srgb_to_lin, tone

OUT = sys.argv[1]
COUNT = int(float(sys.argv[2])) if len(sys.argv) > 2 else 340000
rng = np.random.default_rng(1)
d = dict(np.load(os.path.join(HERE, "bouquet.npz")))
n = len(d["P"])

# how often is each point visible, from anywhere a viewer can stand?
i = np.arange(110) + 0.5
y = np.linspace(-0.35, 0.985, 110)
a = i * np.pi * (3 - np.sqrt(5))
r = np.sqrt(1 - y * y)
D = np.stack([r * np.cos(a), y, r * np.sin(a)], 1).astype(np.float32)
seen = bake(d["P"], d["N"], D, np.zeros((110, 3), np.float32), np.ones(110, np.float32), 0.0052)[2]
w = np.where(seen > 0.018, (seen + 0.05) ** 0.7, 0)
lo, hi = 0.0, 50.0
for _ in range(60):
    c = (lo + hi) / 2
    lo, hi = (c, hi) if np.minimum(1, c * w).sum() < COUNT else (lo, c)
p = np.minimum(1, c * w)
# walk the points along a space-filling curve and step evenly, so no gaps open up
cell = np.round((d["P"] + 2.4) / 4.8 * 4095).astype(np.uint64)
code = np.zeros(n, np.uint64)
for bit in range(12):
    for axis in range(3):
        code |= ((cell[:, axis] >> np.uint64(bit)) & np.uint64(1)) << np.uint64(3 * bit + axis)
walk = np.argsort(code, kind="stable")
walk = walk[p[walk] > 0]
steps = np.floor(np.cumsum(p[walk].astype(np.float64)))
keep = rng.permutation(walk[np.diff(steps, prepend=0) > 0])
radius = np.clip(0.0029 / np.sqrt(p[keep]), 0.0058, 0.0150)
print("seen", round((seen > 0.018).mean(), 3), "kept", len(keep), "radius", np.quantile(radius, [0, .1, .5, .9, 1]).round(4))


def octa(v):
    v = v / np.abs(v).sum(1, keepdims=True)
    xy = v[:, :2].copy()
    low = v[:, 2] < 0
    flip = (1 - np.abs(v[:, 1::-1])) * np.where(v[:, :2] >= 0, 1, -1)
    xy[low] = flip[low]
    return np.clip(np.round(xy * 127), -127, 127).astype(np.int8)


REC = np.dtype([("p", "<i2", 3), ("n", "i1", 2), ("f", "u1", 3), ("b", "u1", 3), ("m", "u1", 2)])


def pack(P, N, F, B, m0, m1, scale):
    out = np.zeros(len(P), REC)
    out["p"] = np.round(P / scale * 32767)
    out["n"] = octa(N)
    out["f"] = np.round(np.clip(F, 0, 1) * 255)
    out["b"] = np.round(np.clip(B, 0, 1) * 255)
    out["m"][:, 0], out["m"][:, 1] = m0, m1
    return out


body = pack(d["P"][keep], d["N"][keep], tone(d["F"][keep]), tone(d["B"][keep]),
            np.round(d["DL"][keep] / 3 * 255), np.round(radius / 0.016 * 255), 2.4)
body.tofile(os.path.join(OUT, "bouquet.bin"))

# butterflies, one loose blossom, and her name
parts, counts = [], []
to_srgb = lambda c: np.clip(c, 0, 1) ** (1 / 2.2)
for j, k in ((0, 2600), (1, 2000), (2, 500)):
    q = rng.permutation(len(d["fly_p%d" % j]))[:k]
    col = to_srgb(d["fly_c%d" % j][q])
    parts.append(pack(d["fly_p%d" % j][q], d["fly_n%d" % j][q], col, col, 0, 0, 0.3))
    counts.append(k)
q = rng.permutation(len(d["blo_p0"]))[:2600]
col = to_srgb(d["blo_c0"][q])
parts.append(pack(d["blo_p0"][q], d["blo_n0"][q], col, col, 0, 0, 0.3))
counts.append(2600)
font = ImageFont.truetype("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrechorus-mediumitalic.otf", 900)
x0, y0, x1, y1 = font.getbbox("Shephali")
im = Image.new("L", (x1 - x0 + 20, y1 - y0 + 20))
ImageDraw.Draw(im).text((10 - x0, 10 - y0), "Shephali", font=font, fill=255)
m = np.asarray(im) > 127
ys, xs = np.nonzero(m)
k = 15000
q = rng.integers(0, len(xs), k)
half = m.shape[1] / 2
tall = (ys[q] - ys.min()) / np.ptp(ys)
name = np.zeros(k, np.dtype([("p", "<i2", 2), ("m", "u1", 2)]))
name["p"][:, 0] = np.round((xs[q] + rng.random(k) - half) / half * 32000)
name["p"][:, 1] = np.round(-(ys[q] + rng.random(k) - m.shape[0] / 2) / half * 32000)
name["m"][:, 0] = np.round(255 * smooth(0.42, 0.86, tall + rng.normal(0, 0.05, k)))
name["m"][:, 1] = rng.integers(0, 256, k)
last = xs > xs.max() - 0.07 * m.shape[1]
print("name aspect", round(m.shape[0] / m.shape[1], 4), "perch", round((xs[last].mean() - half) / half, 3),
      round(-(ys[last].min() - m.shape[0] / 2) / half, 3))
with open(os.path.join(OUT, "extras.bin"), "wb") as fh:
    np.array(counts + [k], "<u4").tofile(fh)
    np.zeros(3, "<u4").tofile(fh)
    for part in parts:
        part.tofile(fh)
    name.tofile(fh)
print({f: os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT)})
