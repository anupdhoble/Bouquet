"""Point renderer: light the bouquet once, then fly a camera through it."""
import os
import subprocess
import sys

import cv2
import numpy as np
from numba import njit

W, H, FPS, SS = 1080, 1920, 30, 2
HERE = os.path.dirname(os.path.abspath(__file__))
FOCAL = 2400.0
CX, CY = 540.0, 640.0


def srgb_to_lin(c):
    c = np.asarray(c, np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def norm(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


# ---------------------------------------------------------------- lighting
def cone(center, spread, n, rng):
    d = norm(center) + rng.normal(0, spread, (n, 3))
    return norm(d)


def lights():
    rng = np.random.default_rng(3)
    D, C, K = [], [], []

    def add(dirs, color, power, key=0):
        D.append(dirs)
        C.append(np.tile(np.array(color) * power / len(dirs), (len(dirs), 1)))
        K.append(np.full(len(dirs), key))

    add(cone((-0.55, 0.80, 0.62), 0.10, 28, rng), (1.0, 0.95, 0.88), 2.5, 1)
    add(cone((0.85, 0.30, -0.45), 0.16, 14, rng), (0.80, 0.86, 1.0), 1.1)
    add(cone((0.25, 0.15, 1.0), 0.22, 18, rng), (1.0, 0.92, 0.93), 0.80)
    i = np.arange(110) + 0.5
    y = 1 - 2 * i / 110
    a = i * np.pi * (3 - np.sqrt(5))
    r = np.sqrt(1 - y * y)
    sky = np.stack([r * np.cos(a), y, r * np.sin(a)], 1)
    glow = 0.35 + 0.65 * (y * 0.5 + 0.5)[:, None]
    D.append(sky)
    C.append(np.array([[0.92, 0.95, 1.0]]) * glow * 3.4 / 110)
    K.append(np.zeros(110))
    return [np.concatenate(x).astype(np.float32) for x in (D, C, K)]


@njit(fastmath=True, cache=True)
def bake(P, N, D, C, K, cell):
    n = len(P)
    size = int(4.4 / cell)
    front = np.zeros((n, 3), np.float32)
    back = np.zeros((n, 3), np.float32)
    keyf = np.zeros(n, np.float32)
    grid = np.empty((size, size), np.float32)
    half = 2.2
    nk = 0.0
    for k in range(len(D)):
        nk += K[k]
    for k in range(len(D)):
        dx, dy, dz = D[k, 0], D[k, 1], D[k, 2]
        if abs(dy) < 0.9:
            ax, ay, az = dz, 0.0, -dx
        else:
            ax, ay, az = 0.0, -dz, dy
        m = (ax * ax + ay * ay + az * az) ** 0.5
        ax, ay, az = ax / m, ay / m, az / m
        bx, by, bz = dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax
        grid[:] = -1e9
        for i in range(n):
            u = int((P[i, 0] * ax + P[i, 1] * ay + P[i, 2] * az + half) / cell)
            v = int((P[i, 0] * bx + P[i, 1] * by + P[i, 2] * bz + half) / cell)
            if 0 <= u < size and 0 <= v < size:
                h = P[i, 0] * dx + P[i, 1] * dy + P[i, 2] * dz
                if h > grid[u, v]:
                    grid[u, v] = h
        for i in range(n):
            u = int((P[i, 0] * ax + P[i, 1] * ay + P[i, 2] * az + half) / cell)
            v = int((P[i, 0] * bx + P[i, 1] * by + P[i, 2] * bz + half) / cell)
            if 0 <= u < size and 0 <= v < size:
                h = P[i, 0] * dx + P[i, 1] * dy + P[i, 2] * dz
                c = N[i, 0] * dx + N[i, 1] * dy + N[i, 2] * dz
                a = abs(c)
                slope = min(4.0, (1 - a * a) ** 0.5 / (a + 0.05))
                if h > grid[u, v] - 0.007 - cell * slope:
                    if c > 0:
                        for j in range(3):
                            front[i, j] += c * C[k, j]
                    else:
                        for j in range(3):
                            back[i, j] -= c * C[k, j]
                    keyf[i] += K[k] / nk
    return front, back, keyf


# ---------------------------------------------------------------- drawing
@njit(fastmath=True, cache=True)
def splat(X, Y, Z, R, C, zbuf, img, w, h):
    for i in range(len(X)):
        r = R[i]
        if r <= 0:
            continue
        x, y, z = X[i], Y[i], Z[i]
        if x < -r or y < -r or x >= w + r or y >= h + r:
            continue
        x0, x1 = max(0, int(x - r)), min(w - 1, int(x + r))
        y0, y1 = max(0, int(y - r)), min(h - 1, int(y + r))
        r2 = r * r
        for yy in range(y0, y1 + 1):
            dy = yy + 0.5 - y
            for xx in range(x0, x1 + 1):
                dx = xx + 0.5 - x
                if dx * dx + dy * dy <= r2 and z < zbuf[yy, xx]:
                    zbuf[yy, xx] = z
                    img[yy, xx, 0] = C[i, 0]
                    img[yy, xx, 1] = C[i, 1]
                    img[yy, xx, 2] = C[i, 2]


@njit(fastmath=True, cache=True)
def ease_back(x, s):
    x = min(1.0, max(0.0, x)) - 1.0
    return 1.0 + (s + 1.0) * x * x * x + s * x * x


@njit(fastmath=True, cache=True)
def draw_scene(P, N, F, B, KEY, GL, RAD, A, DL, SEED, GRP, t, M, eye, focal, cx, cy,
               sun, zbuf, img, w, h, ss):
    """Animate, project, shade and splat every point of the bouquet."""
    n = len(P)
    forming = t < 4.2
    for i in range(n):
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        size = 1.0
        lit = 1.0
        s = SEED[i]
        if forming:
            e = (t - DL[i]) / 1.25
            if s < 0.04 and e < 1.0:
                # stardust: a slow galaxy that gathers into flowers
                h1, h2 = (i * 0.7548776662466927) % 1.0, (i * 0.5698402909980532) % 1.0
                h3 = min(1.0, max(0.0, (RAD[i] / 0.0031 - 0.8) / 0.4))
                rr = 0.06 + 2.5 * h1 ** 1.25
                arm = (2 * h2) % 1.0 * 2 - 1
                ang = (3.1416 if h2 < 0.5 else 0.0) + 1.25 * arm * abs(arm) + 1.9 * np.log(rr + 0.25)
                ang += 1.0 * t / (0.35 + rr)
                thick = 0.60 * np.exp(-1.6 * rr) + 0.05
                sy = -0.42 + thick * (2 * h3 - 1)
                g = min(1.0, max(0.0, e * 0.8 + 0.2))
                g = g * g * g * (g * (6 * g - 15) + 10)
                turn = 2.2 * (1 - g) * g
                qx = rr * np.cos(ang) * (1 - g) + px * g
                qz = rr * np.sin(ang) * (1 - g) + pz * g
                c, d = np.cos(turn), np.sin(turn)
                px, pz = c * qx + d * qz, c * qz - d * qx
                py = sy * (1 - g) + py * g
                lit = 1.0 + (1.0 - g) * (2.2 * np.exp(-1.5 * rr) - 0.1)
                size = 1.0 + 0.25 * (1.0 - g)
            elif e <= 0.0:
                continue
            elif e < 1.0:
                fly = s < 0.10
                g = 1.0 - (1.0 - e) ** 3
                if not fly and e < 0.45:
                    continue
                b = ease_back((e - 0.15) / 0.85, 1.3)
                b = 0.12 + 0.88 * b
                qx = A[i, 0] + (px - A[i, 0]) * b
                qy = A[i, 1] + (py - A[i, 1]) * b
                qz = A[i, 2] + (pz - A[i, 2]) * b
                if fly:
                    k = s * 10.0
                    ang = 6.2832 * ((k * 97.0) % 1.0)
                    rr = 0.05 + 0.30 * ((k * 57.0) % 1.0)
                    sx, sy, sz = rr * np.cos(ang), -1.36 + 0.4 * ((k * 31.0) % 1.0), rr * np.sin(ang)
                    qx = sx + (qx - sx) * g
                    qy = sy + (qy - sy) * g
                    qz = sz + (qz - sz) * g
                    turn = (1.0 - g) * (1.6 + 1.8 * ((k * 13.0) % 1.0))
                    puff = 1.0 + 0.9 * (1.0 - g) * g * ((k * 71.0) % 1.0)
                    c, d = np.cos(turn), np.sin(turn)
                    qx, qz = (c * qx + d * qz) * puff, (c * qz - d * qx) * puff
                    lit = 1.0 + 1.2 * (1.0 - g)
                else:
                    size = min(1.0, (e - 0.45) / 0.4)
                    jit = (1.0 - g) * 0.25
                    qx += jit * (((s * 977.0) % 1.0) - 0.5)
                    qy += jit * (((s * 613.0) % 1.0) - 0.5)
                    qz += jit * (((s * 389.0) % 1.0) - 0.5)
                px, py, pz = qx, qy, qz
        # a breath of wind: stronger toward the top, in step within a flower
        lean = 0.010 * (A[i, 1] + 1.4)
        ph = 1.1 * t + 2.3 * A[i, 0] + 1.7 * A[i, 2]
        px += lean * np.sin(ph)
        pz += lean * 0.7 * np.cos(0.8 * ph + 1.0)
        dx, dy, dz = px - eye[0], py - eye[1], pz - eye[2]
        z = M[2, 0] * dx + M[2, 1] * dy + M[2, 2] * dz
        if z < 0.15:
            continue
        x = M[0, 0] * dx + M[0, 1] * dy + M[0, 2] * dz
        y = M[1, 0] * dx + M[1, 1] * dy + M[1, 2] * dz
        inv = focal / z * ss
        sx = cx * ss + x * inv
        sy = cy * ss - y * inv
        r = max(0.62 * ss * 0.5, RAD[i] * size * inv)
        if sx < -r or sy < -r or sx >= w + r or sy >= h + r:
            continue
        # which side of the petal faces us
        dl = (dx * dx + dy * dy + dz * dz) ** 0.5
        nv = -(N[i, 0] * dx + N[i, 1] * dy + N[i, 2] * dz) / dl
        f = min(1.0, max(0.0, nv / 0.24 + 0.5))
        cr = F[i, 0] * f + B[i, 0] * (1 - f)
        cg = F[i, 1] * f + B[i, 1] * (1 - f)
        cb = F[i, 2] * f + B[i, 2] * (1 - f)
        if GL[i] > 0:
            hx, hy, hz = sun[0] - dx / dl, sun[1] - dy / dl, sun[2] - dz / dl
            hl = (hx * hx + hy * hy + hz * hz) ** 0.5
            sp = abs(N[i, 0] * hx + N[i, 1] * hy + N[i, 2] * hz) / hl
            sp = sp ** 28 * GL[i] * KEY[i] * 1.3
            cr += sp
            cg += sp * 0.95
            cb += sp * 0.88
        # petals glow softly at grazing angles
        rim = (1 - abs(nv)) ** 3 * 0.10
        cr *= 1 + rim
        cg *= 1 + rim
        cb *= 1 + rim
        if s > 0.992:                       # a few points glint
            tw = np.sin(2.1 * t + s * 9000.0)
            if tw > 0:
                lit += 1.6 * tw ** 12
        cr, cg, cb = cr * lit, cg * lit, cb * lit
        x0, x1 = max(0, int(sx - r)), min(w - 1, int(sx + r))
        y0, y1 = max(0, int(sy - r)), min(h - 1, int(sy + r))
        r2 = r * r
        for yy in range(y0, y1 + 1):
            ddy = yy + 0.5 - sy
            for xx in range(x0, x1 + 1):
                ddx = xx + 0.5 - sx
                if ddx * ddx + ddy * ddy <= r2 and z < zbuf[yy, xx]:
                    zbuf[yy, xx] = z
                    img[yy, xx, 0] = cr
                    img[yy, xx, 1] = cg
                    img[yy, xx, 2] = cb


@njit(fastmath=True, cache=True)
def resolve(img, out, rows, ss):
    k = 1.0 / (ss * ss)
    for y in range(rows):
        for x in range(out.shape[1]):
            r = g = b = 0.0
            for j in range(ss):
                for i in range(ss):
                    r += img[y * ss + j, x * ss + i, 0]
                    g += img[y * ss + j, x * ss + i, 1]
                    b += img[y * ss + j, x * ss + i, 2]
            out[y, x, 0] = r * k
            out[y, x, 1] = g * k
            out[y, x, 2] = b * k


def curve(x):
    return (x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14)


def tone(x, exposure=0.40):
    """Filmic curve that keeps pinks pink, then sRGB."""
    x = np.maximum(x, 0) * exposure
    peak = x.max(-1, keepdims=True) + 1e-6
    keep = x * (curve(peak) / peak)
    x = 0.65 * keep + 0.35 * curve(x)
    return np.clip(x, 0, 1) ** (1 / 2.2)


# ---------------------------------------------------------------- bouquet
def frame_for(look, spin):
    z = norm(np.asarray(look) + [0, 0.12, 0])
    x = norm(np.cross([0.0, 1.0, 0.02], z))
    y = np.cross(z, x)
    c, s = np.cos(spin), np.sin(spin)
    return np.stack([c * x + s * y, -s * x + c * y, z])


def prepare(flowers, cache=None):
    """Place every part, assign birth times, and bake the light."""
    if cache and os.path.exists(cache):
        return dict(np.load(cache))
    items, paper, ribbon, fly = flowers
    rng = np.random.default_rng(5)
    P, N, C, G, A, D, Q = [], [], [], [], [], [], []

    def add(part, anchor, delay, group):
        p, n, c, g = part
        P.append(p), N.append(n), C.append(c), G.append(g)
        A.append(np.broadcast_to(anchor, p.shape))
        D.append(np.broadcast_to(delay, len(p)))
        Q.append(np.full(len(p), group))

    for k, (parts, at, look, size) in enumerate(items):
        spin = rng.uniform(0, 2 * np.pi)
        if len(parts) == 1 and size > 0.5:      # leaves arch outward and down
            spin = np.pi + rng.uniform(-0.5, 0.5)
        R = frame_for(look, spin)
        count = sum(len(p[0]) for p in parts)
        kind = {True: 0, False: 1}[size > 0.2]
        birth = 0.75 + 0.55 * rng.random() if kind == 0 else 1.55 + 0.75 * rng.random()
        base = np.asarray(at) - np.asarray(look) * (0.30 * size)
        for p, n, c, g in parts:
            q = base + p @ R
            far = np.linalg.norm(p, axis=1) / size
            add((q, n @ R, c, g), base, birth + 0.28 * far + 0.12 * rng.random(len(p)), kind)
    for p, n, c, g in paper:
        rise = (p[:, 1] + 1.36) / 1.4
        spine = np.stack([p[:, 0] * 0.15, p[:, 1], p[:, 2] * 0.15], 1)
        add((p, n, c, g), spine, 0.05 + 0.95 * rise + 0.2 * rng.random(len(p)), 2)
    # the paper below the tie
    for p, n, c, g in paper:
        k = p[:, 1] < -0.92
        q = p[k].copy()
        drop = -1.36 - (q[:, 1] + 1.36) * 0.85
        m = n[k].copy()
        q[:, 1] = drop
        m[:, 1] *= -1
        add((q, m, c[k], g[k]), q * [0.15, 1, 0.15], 0.35 + 0.3 * rng.random(k.sum()), 2)
    for p, n, c, g in ribbon:
        add((p, n, c, g), np.array([0, -1.30, 0.3]), 1.35 + 0.35 * rng.random(len(p)), 3)

    P, N, C, G, A, D = [np.concatenate([np.asarray(y, np.float32) for y in x]) for x in (P, N, C, G, A, D)]
    Q = np.concatenate(Q)
    n = len(P)
    order = rng.permutation(n)
    P, N, C, G, A, D, Q = [x[order] for x in (P, N, C, G, A, D, Q)]
    P, N, G, A, D = [np.ascontiguousarray(x, np.float32) for x in (P, N, G, A, D)]
    alb = srgb_to_lin(np.clip(C, 0, 1)) * rng.uniform(0.80, 1.14, (n, 1)).astype(np.float32)
    front, back, key = bake(P, N, *lights(), 0.0042)
    thin = np.where(Q == 2, 0.30, np.where(Q == 3, 0.12, 0.52)).astype(np.float32)[:, None]
    deep = alb ** 1.25
    F = alb * front + deep * thin * back
    B = alb * back + deep * thin * front
    out = dict(
        P=P, N=N, F=F.astype(np.float32), B=B.astype(np.float32), KEY=key, GL=G,
        RAD=(0.0031 * rng.uniform(0.8, 1.2, n)).astype(np.float32),
        A=A, DL=D, SEED=rng.random(n).astype(np.float32), GRP=Q.astype(np.int8))
    for j, name in enumerate(("fore", "hind", "body")):
        p, m, c, g = fly[j]
        out["fly_p%d" % j] = p.astype(np.float32)
        out["fly_n%d" % j] = m.astype(np.float32)
        out["fly_c%d" % j] = srgb_to_lin(np.clip(c, 0, 1)).astype(np.float32)
    small = [i for i in items if i[3] < 0.2][:3]        # loose blossoms, for later
    for j, (parts, *_) in enumerate(small):
        out["blo_p%d" % j] = np.concatenate([p[0] for p in parts]).astype(np.float32)
        out["blo_n%d" % j] = np.concatenate([p[1] for p in parts]).astype(np.float32)
        c = np.concatenate([p[2] for p in parts])
        out["blo_c%d" % j] = srgb_to_lin(np.clip(c, 0, 1)).astype(np.float32)
    if cache:
        np.savez(cache, **out)
    return out


SUN = norm((-0.55, 0.80, 0.62)).astype(np.float32)


class Stage:
    def __init__(self, data):
        self.d = data
        self.z = np.empty((H * SS, W * SS), np.float32)
        self.img = np.empty((H * SS, W * SS, 3), np.float32)
        self.out = np.zeros((H, W, 3), np.float32)

    def clear(self):
        self.z[:] = 1e9
        self.img[:] = 0

    def scene(self, t, eye, target, focal=FOCAL, cx=CX, cy=CY, rows=1300):
        f = norm(np.subtract(target, eye))
        r = norm(np.cross(f, (0, 1, 0)))
        u = np.cross(r, f)
        self.M = np.stack([r, u, f]).astype(np.float32)
        self.eye = np.asarray(eye, np.float32)
        self.view = (focal, cx, cy)
        d = self.d
        draw_scene(d["P"], d["N"], d["F"], d["B"], d["KEY"], d["GL"], d["RAD"], d["A"], d["DL"],
                   d["SEED"], d["GRP"], np.float32(t), self.M, self.eye, focal, cx, cy, SUN,
                   self.z, self.img, W * SS, rows * SS, SS)

    def to_cam(self, P):
        return (P - self.eye) @ self.M.T

    def to_world(self, sx, sy, depth):
        """The point that lands on screen at (sx, sy), this far away."""
        focal, cx, cy = self.view
        return self.eye + np.array([(sx - cx) / focal * depth, (cy - sy) / focal * depth, depth]) @ self.M

    def points(self, q, C, rad):
        """Loose points in camera space: butterflies, falling blossoms."""
        focal, cx, cy = self.view
        inv = focal / np.maximum(q[:, 2], 0.2) * SS
        splat((cx * SS + q[:, 0] * inv).astype(np.float32), (cy * SS - q[:, 1] * inv).astype(np.float32),
              q[:, 2].astype(np.float32), np.maximum(0.7, rad * inv).astype(np.float32),
              C.astype(np.float32), self.z, self.img, W * SS, H * SS)

    def dots(self, X, Y, depth, R, C):
        """Points placed straight on the screen, at one depth."""
        splat((X * SS).astype(np.float32), (Y * SS).astype(np.float32),
              np.full(len(X), depth, np.float32), (R * SS).astype(np.float32),
              C.astype(np.float32), self.z, self.img, W * SS, H * SS)

    def resolve(self):
        resolve(self.img, self.out, H, SS)
        return self.out


def orbit(az, el, dist, target):
    a, e = np.radians(az), np.radians(el)
    return np.array(target) + dist * np.array([np.cos(e) * np.sin(a), np.sin(e), np.cos(e) * np.cos(a)])


def render(flowers, to):
    """Shoot the film. See film.py for the timeline."""
    prepare(flowers, os.path.join(HERE, "bouquet.npz"))
    from film import shoot
    shoot(to)
