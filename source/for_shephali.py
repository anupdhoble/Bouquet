"""A bouquet for Shephali, grown from points of light."""
import numpy as np

from engine import render

TAU = 2 * np.pi
POINTS = 1.25e5         # for every unit of petal
rng = np.random.default_rng(12)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def arch(s, skew=1.0, power=1.0):
    return np.abs(np.sin(np.pi * s**skew)) ** power


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return np.asarray(a) * (1 - t) + np.asarray(b) * t


def scatter(n):
    """Seeds spread evenly, with no visible grid."""
    i = np.arange(int(n)) + rng.random()
    return (i * 0.7548776662) % 1, (i * 0.5698402910) % 1


def grow(shape, paint, size=1.0, gloss=0.1, rich=1.0):
    """Cover a curved surface with points."""
    def patch(u, v, e=1e-4):
        p = shape(u, v)
        du = shape(u + e, v) - p
        dv = shape(u, v + e) - p
        n = np.cross(dv, du) / e**2
        return p, n, np.linalg.norm(n, axis=1) + 1e-9

    peak = np.quantile(patch(*scatter(6000))[2], 0.985)
    u, v = scatter(POINTS * rich * size**2 * peak)
    p, n, area = patch(u, v)
    k = rng.random(len(u)) * peak < area
    n = n[k] / area[k, None]
    shine = np.full(k.sum(), gloss)
    return size * p[k], n, paint(u[k], v[k]), shine


def turn(part, a):
    """Spin a petal around the heart of its flower."""
    c, s = np.cos(a), np.sin(a)
    spin = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    return part[0] @ spin, part[1] @ spin, *part[2:]


def petal(lean, width, cup, frill=0, twist=0, tip=None):
    """Bend a flat blade along a curve, then ruffle it."""
    s = np.linspace(0, 1.01, 600)
    out = np.cumsum(np.sin(lean(s))) * s[1]
    up = np.cumsum(np.cos(lean(s))) * s[1]
    wave = rng.uniform(0, TAU, 2)

    def shape(u, v):
        x = 2 * v - 1
        u = u * tip(x) if tip else u
        side = x * width(u)
        lift = cup(u) * width(u) * x**2 + twist * side
        ruffle = np.sin(10 * u + wave[(x > 0) * 1])
        lift += frill * x**2 * smooth(0.1, 0.5, u) * ruffle
        r = np.interp(u, s, out) - lift * np.cos(lean(u))
        z = np.interp(u, s, up) + lift * np.sin(lean(u))
        return np.stack([side, r, z], axis=1)
    return shape


def bead(at, size, squash=(1, 1, 1)):
    def shape(u, v):
        a, b = np.pi * u, TAU * v
        ball = [np.sin(a) * np.cos(b), np.sin(a) * np.sin(b)]
        ball = np.stack([*ball, np.cos(a)], axis=1)
        return at + size * np.asarray(squash) * ball
    return shape


def thread(path, thick):
    """A fine stalk that follows a curve."""
    def shape(u, v):
        r, z = path(u)
        x, y = np.cos(TAU * v), np.sin(TAU * v)
        return np.stack([thick * x, r + thick * y, z], axis=1)
    return shape


def flat(*rgb):
    return lambda u, v: np.tile(rgb, (len(u), 1))


def lily(size):
    """Six petals, flung open and curling back."""
    pale, pink = (1.0, 0.86, 0.91), (0.96, 0.45, 0.63)
    deep, wine = (0.84, 0.09, 0.36), (0.42, 0.01, 0.13)
    parts = []
    for k in range(6):
        wide = (0.175, 0.25)[k % 2]
        curl = rng.uniform(1.55, 1.85)
        width = lambda s: wide * arch(s, 0.82, 0.72) + 0.016
        blade = petal(
            lean=lambda s: 0.42 + curl * s**1.15,
            width=width, cup=lambda s: 0.62 - 1.05 * s,
            frill=0.034)
        dots = rng.random((44, 2)) * [0.46, 1] + [0.12, 0]
        big = rng.uniform(0.007, 0.014, 44)

        def paint(u, v):
            x = np.abs(2 * v - 1)
            rim = smooth(0.55, 1, x + 0.25 * u**6)
            rgb = mix(pink, pale, rim)
            heat = smooth(0.75, 0, x) * arch(u, 0.75)
            rgb = mix(rgb, deep, 0.9 * heat)
            du = u[:, None] - dots[:, 0]
            dv = v[:, None] - dots[:, 1]
            dv = dv * 2 * width(u)[:, None]
            near = (np.hypot(du, dv) - big).min(axis=1)
            rgb = mix(rgb, wine, smooth(0.004, -0.004, near))
            throat = smooth(0.2, 0.05, u)
            return mix(rgb, (0.72, 0.86, 0.42), throat)

        blade = grow(blade, paint, size)
        parts.append(turn(blade, k * TAU / 6))
        reach = rng.uniform(0.27, 0.33)
        path = lambda u: (0.03 + reach * u**1.6, 0.66 * u)
        stalk = thread(path, 0.0085)
        stalk = grow(stalk, flat(0.80, 0.90, 0.62), size)
        rust = bead((0, 0.03 + reach, 0.665), 0.023, (3, 1, 1))
        rust = grow(rust, flat(0.60, 0.20, 0.05), size)
        spin = (k + 0.5 + rng.uniform(-0.12, 0.12)) * TAU / 6
        parts += [turn(stalk, spin), turn(rust, spin)]
    path = lambda u: (0.05 * u**2, 0.80 * u)
    stalk = thread(path, 0.013)
    parts.append(grow(stalk, flat(0.78, 0.88, 0.60), size))
    crown = bead((0, 0.05, 0.80), 0.032, (1, 1, 0.6))
    parts.append(grow(crown, flat(0.58, 0.20, 0.40), size))
    return parts


def rose(size):
    """One long spiral of overlapping petals."""
    cream, peach = (1.0, 0.90, 0.82), (1.0, 0.69, 0.55)

    def shape(u, v):
        t = TAU * (8.5 * v - 1)
        tilt = np.pi / 2 * np.exp(-t / (8 * np.pi))
        edge = (1 - (3.6 * t % TAU) / np.pi) ** 2
        lip = 1 - 0.5 * (1.25 * edge - 0.25) ** 2
        y = 1.957 * u**2 * (1.277 * u - 1) ** 2 * np.sin(tilt)
        r = lip * (u * np.sin(tilt) + y * np.cos(tilt))
        z = lip * (u * np.cos(tilt) - y * np.sin(tilt))
        return np.stack([r * np.sin(t), r * np.cos(t), z], 1)

    def paint(u, v):
        rgb = mix(cream, peach, smooth(0.25, 0.95, v))
        rgb = mix(rgb, (0.98, 0.50, 0.42), 0.5 * smooth(1, 0, u))
        return mix(rgb, (1.0, 0.84, 0.80), smooth(0.86, 1, u))
    return [grow(shape, paint, size)]


def shephali(size):
    """Her namesake: a white pinwheel with a saffron heart."""
    white, saffron = (1.0, 0.985, 0.95), (1.0, 0.42, 0.04)
    parts, count = [], rng.choice([6, 6, 7])
    for k in range(count):
        blade = petal(
            lean=lambda s: 1.12 + 0.75 * s,
            width=lambda s: 0.10 + 0.30 * smooth(0, 0.8, s),
            cup=lambda s: 0.25 - 0.4 * s, twist=0.42,
            tip=lambda x: 1 - 0.17 * x**4
            - 0.15 * np.exp(-(((x - 0.2) / 0.2) ** 2)))

        def paint(u, v):
            vein = 0.10 * np.cos(9 * (2 * v - 1)) ** 8 * arch(u)
            rgb = mix(white, (0.95, 0.88, 0.84), vein)
            return mix(rgb, saffron, smooth(0.30, 0.13, u))
        parts.append(turn(
            grow(blade, paint, size, rich=2), k * TAU / count))
    heart = bead((0, 0, 0.05), 0.15, (1, 1, 0.55))
    heart = grow(heart, flat(0.98, 0.33, 0.02), size, rich=2)
    parts.append(heart)
    tube = thread(lambda u: (0 * u, -0.8 * u), 0.075)
    parts.append(grow(tube, flat(1.0, 0.45, 0.08), size))
    return parts


def leaf(size):
    blade = petal(
        lean=lambda s: 0.55 + 1.1 * s,
        width=lambda s: 0.17 * arch(s, 0.8, 0.8) + 0.008,
        cup=lambda s: 0.8 - 0.5 * s, frill=0.02)

    def paint(u, v):
        x = np.abs(2 * v - 1)
        ribs = 0.35 * np.cos(38 * (u - 0.35 * x)) ** 10
        rgb = mix((0.13, 0.31, 0.15), (0.30, 0.50, 0.25), ribs)
        midrib = smooth(0.09, 0.03, x)
        return mix(rgb, (0.50, 0.68, 0.38), midrib)
    return [grow(blade, paint, size, gloss=0.35)]


def wrap(low, high, rim, folds, ink, light):
    """Pleated paper, tied narrow and flaring to a rim."""
    wave = rng.uniform(0, TAU, 3)

    def shape(u, v):
        a = TAU * u
        fold = 2 * np.abs((folds * u + wave[0]) % 1 - 0.5) - 0.5
        r = low + (rim - low) * v**0.82 + 0.11 * v * fold
        r = r + 0.13 * smooth(0.72, 1, v)
        y = -1.36 + (high + 1.36) * v - 0.16 * v**3 * np.cos(a)
        y = y + 0.045 * v**6 * np.sin(7 * a + wave[1])
        y = y - 0.05 * smooth(0.8, 1, v) * (1 - 2 * fold)
        return np.stack([r * np.sin(a), y, r * np.cos(a)], 1)

    def paint(u, v):
        fold = 2 * np.abs((folds * u + wave[0]) % 1 - 0.5)
        return mix(ink, light, 0.55 * fold + 0.45 * v**2)
    return [grow(shape, paint, rich=0.75)]


def ribbon(path, width):
    """Satin, folded along any path in space."""
    satin, glow = (0.93, 0.36, 0.05), (1.0, 0.62, 0.18)

    def shape(u, v):
        x, y, z = path(u)
        w = width(u) * (v - 0.5)
        return np.stack([x, y + w, z + 0.12 * w], axis=1)
    paint = lambda u, v: mix(satin, glow, arch(v, 1, 2) * 0.6)
    return grow(shape, paint, gloss=0.75)


def bow():
    """Two loops, two tails, one knot, in shephali orange."""
    parts = []
    for side in (-1, 1):
        for size, drop in ((0.50, 0.05), (0.36, 0.20)):
            loop = lambda u: (
                side * size * arch(u, 1, 0.9),
                drop * arch(u) - 1.30 + 0.05 * np.sin(TAU * u),
                0.30 + 0.17 * np.sin(TAU * u) + 0.06 * arch(u))
            parts.append(ribbon(
                loop, lambda u: 0.07 + 0.17 * arch(u, 1, 0.8)))
        tail = lambda u: (
            side * (0.03 + 0.3 * u**0.8 + 0.03 * np.sin(7 * u)),
            -1.30 - 0.62 * u,
            0.31 + 0.34 * u**0.8 + 0.03 * np.sin(6 * u + side))
        parts.append(ribbon(tail, lambda u: 0.07 + 0.08 * u))
    knot = bead((0, -1.30, 0.31), 0.075, (1, 1.05, 0.8))
    parts.append(grow(knot, flat(0.96, 0.42, 0.08), gloss=0.7))
    return parts


def butterfly():
    """Half a butterfly. The engine mirrors it and flaps."""
    fore = [(0, .02), (.2, .62), (.62, .98), (.98, .92),
            (.94, .55), (.70, .22), (.36, .02), (0, -.02)]
    hind = [(0, 0), (.36, .04), (.72, -.02), (.78, -.38),
            (.56, -.72), (.30, -.70), (.10, -.36), (0, -.05)]
    parts = []
    for outline in (fore, hind):
        ring = np.array(outline)
        knots = np.linspace(0, 1, len(ring))

        def shape(u, v):
            r = np.sqrt(u)
            x = r * np.interp(v, knots, ring[:, 0])
            y = r * np.interp(v, knots, ring[:, 1])
            return np.stack([x, y, 0.05 * r * arch(v, 1, 1)], 1)

        def paint(u, v):
            r = np.sqrt(u)
            rgb = mix((0.05, 0.22, 0.75), (0.30, 0.78, 1.0), r)
            ribs = np.cos(24 * np.pi * v) ** 16
            rgb = mix(rgb, (0.02, 0.06, 0.25), 0.55 * ribs * r)
            rgb = mix(rgb, (.05, .09, .26), smooth(.80, .88, r))
            spot = smooth(.6, .9, np.cos(28 * np.pi * v))
            spot = spot * smooth(.06, .03, np.abs(r - 0.925))
            return mix(rgb, (0.95, 0.98, 1.0), spot)
        parts.append(grow(shape, paint, 0.2, 0.3, rich=4))
    body = bead((0, 0.05, 0), 0.36, (0.10, 1, 0.12))
    parts.append(grow(body, flat(0.07, 0.06, 0.10), 0.2, rich=4))
    return parts


def dome(tilt, spin, lift=1.0):
    """Where a flower sits, and which way it looks."""
    a, b = np.radians(tilt), np.radians(spin)
    look = np.array([np.sin(a) * np.sin(b), np.cos(a),
                     np.sin(a) * np.cos(b)])
    return look * [0.74, 0.50, 0.74] * lift, look


def gaps(taken, count):
    """Find the emptiest places left between the flowers."""
    spots = np.array([dome(*s)[1] for s in taken])
    for _ in range(count):
        tilt = np.degrees(np.arccos(rng.uniform(0.05, 1, 900)))
        spin = rng.uniform(-125, 125, 900)
        look = np.array([dome(*s)[1] for s in zip(tilt, spin)])
        far = np.linalg.norm(look[:, None] - spots, axis=2)
        best = far.min(axis=1).argmax()
        spots = np.vstack([spots, look[best]])
        yield tilt[best], spin[best]


LILIES = [(56, -34), (62, 30), (18, 8), (70, -98), (68, 96),
          (55, 180), (76, 142), (74, -146)]
ROSES = [(88, -3), (96, -33), (96, 30), (38, -80), (42, 72),
         (86, -66), (86, 64), (30, 130), (34, -150), (84, 116),
         (84, -122), (86, 180)]


def bouquet():
    """Arrange everything, flower by flower."""
    items = []
    for tilt, spin in LILIES:
        items.append((lily(0.70), *dome(tilt, spin), 0.70))
    for tilt, spin in ROSES:
        items.append((rose(0.27), *dome(tilt, spin, 1.05), 0.27))
    for tilt, spin in gaps(LILIES + ROSES, 24):
        items.append((shephali(0.13), *dome(tilt, spin, 1.3), 0.13))
    for spin in np.arange(12, 372, 24):
        items.append((leaf(0.62), *dome(80, spin, 0.95), 0.62))
    paper = wrap(0.17, 0.02, 0.98, 24,
                 (.86, .42, .56), (.98, .72, .80))
    tissue = wrap(0.15, 0.13, 0.90, 17,
                  (.98, .85, .83), (1.0, .96, .94))
    return items, paper + tissue, bow(), butterfly()


if __name__ == "__main__":
    render(bouquet(), to="Shephali")
