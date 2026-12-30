"""The film: camera, code panel, butterflies, falling blossoms, her name."""
import os
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import PythonLexer
from pygments.token import Token
from scipy.interpolate import PchipInterpolator

from engine import FPS, H, HERE, SUN, W, Stage, norm, orbit, smooth, srgb_to_lin, tone

DUR = 18.0
START = 0.25
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
SCRIPT = "/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrechorus-mediumitalic.otf"
ITALIC = "/usr/share/fonts/truetype/google-fonts/Lora-Italic-Variable.ttf"
TOP, ROW, ROWS = 1306, 33, 17          # code panel: first row, row height, rows
BREAK = 12.75                          # the code comes apart
NAME_Y = 1420                          # middle of her name

CAMERA = np.array([
    #  t     az   el  dist     target            centre y
    [0.0,   -96,  36, 6.6,   0.00, -0.42, 0.00,  620],
    [3.3,   -26,  22, 6.3,   0.00, -0.32, 0.00,  612],
    [5.9,   -20,  33, 2.75, -0.20,  0.36, 0.38,  620],
    [8.5,    20,  37, 2.45,  0.22,  0.34, 0.42,  620],
    [9.9,    24,  30, 3.10,  0.16,  0.22, 0.32,  620],
    [12.4,    6,  21, 6.40,  0.00, -0.32, 0.00,  612],
    [18.0,  -14,  20, 6.30,  0.00, -0.32, 0.00,  606]])
FLY_1 = np.array([
    [1.6, 1.9, 1.5, 0.9], [3.3, .74, .72, .40], [5.0, .52, .86, .40], [7.0, .22, .80, .62],
    [9.0, .50, .84, .55], [11.0, .82, .84, .30], [18.0, .72, .84, .35]])
FLY_2 = np.array([
    [2.4, -2.0, -.7, 1.0], [4.3, -.95, -.2, .90], [6.3, -.52, .60, .92], [8.0, -.10, .74, .90],
    [10.0, -.75, .50, .90], [12.4, -1.0, -.45, .95], [18.0, -1.0, -.5, 1.0]])


def track(keys):
    f = PchipInterpolator(keys[:, 0], keys[:, 1:], extrapolate=False)
    return lambda t: f(np.clip(t, keys[0, 0], keys[-1, 0]))


camera, fly_1, fly_2 = track(CAMERA), track(FLY_1), track(FLY_2)


# ------------------------------------------------------------- code panel
INK = {
    Token: "#cfc6d2", Token.Comment: "#7d7386", Token.Keyword: "#ff7db4",
    Token.Name.Function: "#ffdc9c", Token.Name.Builtin: "#8fd0e8", Token.Name.Namespace: "#cfc6d2",
    Token.Literal.Number: "#ff9f45", Token.Literal.String: "#b9dc8b",
    Token.Literal.String.Doc: "#93a67d", Token.Operator: "#a99bb0", Token.Punctuation: "#a99bb0"}


def code_strip(path):
    src = open(path).read()
    font = ImageFont.truetype(MONO, 23)
    step = font.getlength("m")
    strip = Image.new("RGB", (W, ROW * (src.count("\n") + 1)))
    pen = ImageDraw.Draw(strip)
    x, y = 0, 0
    for i in range(src.count("\n")):
        pen.text((52 + step * (3 - len(str(i + 1))), i * ROW + 2), str(i + 1), font=font, fill="#554c5c")
    for kind, text in lex(src, PythonLexer(stripnl=False)):
        while kind not in INK:
            kind = kind.parent
        for k, run in enumerate(text.split("\n")):
            if k:
                x, y = 0, y + 1
            if run.strip():
                pen.text((52 + step * (5 + x), y * ROW + 2), run, font=font, fill=INK[kind])
            x += len(run)
    return np.asarray(strip).astype(np.float32) / 255, src.split("\n")


def scroll_track(lines):
    at = lambda s: next(i for i, x in enumerate(lines) if x.startswith(s))
    lily, sheph, fly = at("def lily"), at("def shephali"), at("def butterfly")
    end = len(lines) - ROWS + 4            # her name is on the last line
    keys = np.array([
        [0.0, 0], [0.7, 2], [2.4, 24], [3.4, 34], [4.1, lily], [6.7, lily + 22], [7.3, sheph],
        [9.5, sheph + 11], [10.1, fly], [11.2, fly + 14], [12.1, end], [18.0, end]], float)
    return track(keys)


def panel(strip, top):
    """A window onto the code, to a fraction of a pixel."""
    y = max(0.0, top * ROW)
    i, f = int(y), y - int(y)
    view = strip[i:i + ROWS * ROW + 1]
    if len(view) < ROWS * ROW + 1:
        view = np.vstack([view, np.zeros((ROWS * ROW + 1 - len(view), W, 3), np.float32)])
    view = view[:-1] * (1 - f) + view[1:] * f
    first = 26 * (1 - smooth(0, 1, top))
    fade = np.minimum(1, np.minimum((np.arange(ROWS * ROW) + first) / 26, (ROWS * ROW - np.arange(ROWS * ROW)) / 90))
    return view * fade[:, None, None].astype(np.float32)


# --------------------------------------------------------------- her name
class Name:
    """The code's own pixels fly together and spell it."""

    def __init__(self, text, start):
        rng = np.random.default_rng(8)
        n = 34000
        big = ImageFont.truetype(SCRIPT, 1000)
        size = int(1000 * 850 / big.getlength(text))
        font = ImageFont.truetype(SCRIPT, size)
        mask = Image.new("L", (W, 600))
        ImageDraw.Draw(mask).text((W / 2, 300), text, font=font, fill=255, anchor="mm")
        m = np.asarray(mask).astype(np.float32) / 255
        ys, xs = np.nonzero(m > 0.5)
        mid = (ys.min() + ys.max()) / 2
        pick = rng.integers(0, len(xs), n)
        self.x1 = xs[pick] + rng.random(n)
        self.y1 = ys[pick] + rng.random(n) - mid + NAME_Y
        last = xs > xs.max() - 60
        self.perch = (float(xs[last].mean()) + 16, float(ys[last].min() - mid + NAME_Y))
        tall = (self.y1 - self.y1.min()) / np.ptp(self.y1)
        white, saffron = np.array([1.0, 0.97, 0.92]), np.array([1.0, 0.50, 0.10])
        blend = smooth(0.42, 0.86, tall + rng.normal(0, 0.05, n))[:, None]
        self.c1 = srgb_to_lin(white * (1 - blend) + saffron * blend) * 2.9 * rng.uniform(0.55, 1.25, (n, 1))
        # where each point starts: a lit pixel of code
        glow = start.max(-1)
        ys, xs = np.nonzero(glow > 0.28)
        pick = rng.integers(0, len(xs), n)
        x0, y0, c0 = xs[pick] + 0.5, ys[pick] + 0.5, start[ys[pick], xs[pick]]
        order = np.argsort(x0 + rng.normal(0, 130, n))
        goal = np.argsort(self.x1 + rng.normal(0, 60, n))
        self.x1, self.y1, self.c1 = self.x1[goal], self.y1[goal], self.c1[goal]
        self.x0, self.y0 = x0[order], y0[order]
        self.c0 = srgb_to_lin(c0[order]) * 2.2
        self.late = 0.75 * (self.y0 - self.y0.min()) / np.ptp(self.y0) * 0.6 + 0.45 * rng.random(n)
        self.bend = rng.normal(0, 1, (n, 2)) * [120, 70] + [0, 60]
        self.size = rng.uniform(1.0, 1.75, n)
        self.seed = rng.random(n)

    def draw(self, stage, t):
        s = np.clip((t - BREAK - self.late) / 1.25, 0, 1)
        s = s * s * s * (s * (6 * s - 15) + 10)
        hump = 4 * s * (1 - s)
        x = self.x0 + (self.x1 - self.x0) * s + self.bend[:, 0] * hump * 0.6
        y = self.y0 + (self.y1 - self.y0) * s + self.bend[:, 1] * hump * 0.6
        x += 26 * hump * np.sin(5 * s + 6.28 * self.seed)
        y += 26 * hump * np.cos(5 * s + 6.28 * self.seed)
        live = s >= 1
        x += live * 0.7 * np.sin(2.2 * t + 40 * self.seed)
        y += live * 0.7 * np.cos(1.9 * t + 70 * self.seed)
        c = self.c0 * (1 - s[:, None]) + self.c1 * s[:, None]
        spark = np.maximum(0, np.sin(2.6 * t + 900 * self.seed)) ** 40 * (self.seed > 0.7)
        c = c * (1 + 1.8 * spark + 0.5 * hump)[:, None]
        r = 0.75 + (self.size - 0.75) * s
        stage.dots(x, y, 3.6, r, c)


# ------------------------------------------------------------ small lives
def butterfly(stage, d, t, at, heading, size, rest, phase):
    beat = 0.30 + 0.88 * np.sin(2 * np.pi * 5.3 * t + phase)
    calm = 0.80 + 0.42 * np.sin(2 * np.pi * 0.55 * t + phase)
    fold = beat * (1 - rest) + calm * rest
    seen = norm(stage.eye - at)
    up = np.array([0, 1.0, 0])
    head = norm(heading * (1 - 0.8 * rest) + up * 0.85)
    back = norm(seen * 0.9 + up * 0.55)
    back = norm(back - head * (back @ head))
    side = np.cross(head, back)
    axes = np.stack([side, head, back])
    c, s = np.cos(fold), np.sin(fold)
    for j in range(3):
        p, n, col = d["fly_p%d" % j], d["fly_n%d" % j], d["fly_c%d" % j]
        for wing in ((-1, 1) if j < 2 else (0,)):
            if wing:
                turn = np.array([[wing * c, 0, s], [0, 1, 0], [-wing * s, 0, c]])
            else:
                turn = np.eye(3)
            q, m = p @ turn, n @ turn
            shade = 0.95 + 2.3 * np.abs(m @ (axes @ SUN))[:, None]
            stage.points(stage.to_cam(at + size * q @ axes), col * shade, 0.0019 * size)


class Fall:
    """Shephali let go at dawn and carpet the ground."""

    def __init__(self):
        rng = np.random.default_rng(21)
        rows = []
        for k in range(9):                     # past the camera, either side
            x = [rng.uniform(25, 175), rng.uniform(905, 1055)][k % 2]
            rows.append([11.7 + 0.30 * k, x, -90, rng.uniform(3.9, 4.8), rng.uniform(.62, .80), 0])
        for k in range(6):                     # out of the bouquet itself
            rows.append([12.3 + 0.30 * k, 300 + 480 * (k * 0.618 % 1), 700, 5.1, .66, 1])
        for k in range(9):                     # far behind
            rows.append([11.9 + 0.45 * k, 90 + 900 * (k * 0.618 % 1), -60, rng.uniform(7.7, 9), 1.1, 2])
        self.rows = rows
        n = len(rows)
        self.phase = rng.uniform(0, 6.28, (n, 3))
        self.spin = rng.choice([-1, 1], n) * rng.uniform(1.5, 2.8, n)
        self.speed = rng.uniform(1.05, 1.28, n)
        self.ground = 1700 + 135 * ((np.arange(n) * 0.383 + 0.2) % 1)

    def draw(self, stage, d, t):
        focal, cx, cy = stage.view
        sun = stage.M @ SUN
        for k, (t0, sx, sy, z, size, kind) in enumerate(self.rows):
            age = t - t0
            if age <= 0:
                continue
            ph = self.phase[k]
            pace = self.speed[k] * focal / z * (1.25 if kind == 2 else 1)
            fall = pace * (age - 0.35 * (1 - np.exp(-age / 0.35)))
            stop = (self.ground[k] - sy) if kind < 2 else 9e9
            land = 0.0
            if fall > stop:
                land = smooth(0, 0.5, (fall - stop) / pace)
                age -= (fall - stop) / pace * 0.9
                fall = stop
            yy = sy + fall
            if yy > H + 90:
                continue
            xx = sx + 34 * np.sin(1.9 * age + ph[0]) - 34 * np.sin(ph[0])
            size = size * smooth(0, 0.35, t - t0) if kind == 1 else size
            # they dim as they drift behind her name
            dim = 1 - 0.80 * smooth(1180, 1290, yy) * (1 - smooth(1560, 1660, yy))
            if kind == 2:
                dim = 0.62 * (1 - smooth(1100, 1300, yy))
            if dim < 0.01:
                continue
            a = self.spin[k] * age + ph[1]
            b = (0.75 + 0.35 * np.sin(1.4 * age + ph[2])) * (1 - land) + 1.02 * land
            ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
            turn = np.array([[ca, sa, 0], [-sa, ca, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cb, -sb], [0, -sb, -cb]])
            j = k % 3
            p, n = d["blo_p%d" % j] @ turn * size, d["blo_n%d" % j] @ turn
            glow = n @ sun
            face = np.sign(-(n[:, 2]))
            glow = np.where(glow * face > 0, 0.9 + 2.2 * np.abs(glow), 0.8 + 0.7 * np.abs(glow)) * dim
            at = [(xx - cx) / focal * z, (cy - yy) / focal * z, z]
            stage.points(p + at, d["blo_c%d" % j] * glow[:, None], 0.0031 * size)


# --------------------------------------------------------------- the film
class Film:
    def __init__(self, name="Shephali"):
        self.d = dict(np.load(os.path.join(HERE, "bouquet.npz")))
        self.stage = Stage(self.d)
        self.strip, lines = code_strip(os.path.join(HERE, "for_shephali.py"))
        self.scroll = scroll_track(lines)
        self.label = self.words("for_shephali.py", ImageFont.truetype(MONO, 25), "#efe6ee", (56, 1266), "lm")
        dot = Image.new("RGB", (W, H))
        ImageDraw.Draw(dot).ellipse((300, 1260, 311, 1271), fill="#ff9f45")
        self.label = np.maximum(self.label, np.asarray(dot).astype(np.float32) / 255)
        lora = ImageFont.truetype(ITALIC, 38)
        self.line = self.words("the flower that opens at dusk", lora, "#e9d9d2", (W / 2, 1590), "mm")
        self.name = Name(name, self.overlay(BREAK))
        self.fall = Fall()

    @staticmethod
    def words(text, font, fill, at, anchor):
        im = Image.new("RGB", (W, H))
        ImageDraw.Draw(im).text(at, text, font=font, fill=fill, anchor=anchor)
        return np.asarray(im).astype(np.float32) / 255

    def overlay(self, t):
        page = self.label.copy()
        page[TOP:TOP + ROWS * ROW] += panel(self.strip, float(self.scroll(t)[0]))
        return page

    def frame(self, t):
        st, d = self.stage, self.d
        az, el, dist, *target, cy = camera(t)
        st.clear()
        st.scene(t + START, orbit(az, el, dist, target), target, cy=cy, rows=1300 if t < BREAK else 1420)
        here = lambda f, t: f(t) + [0.03 * np.sin(2.7 * t), 0.05 * np.sin(3.9 * t + 1), 0.03 * np.cos(2.2 * t)]
        if t > 1.6:
            p = here(fly_1, t)
            butterfly(st, d, t, p, norm(here(fly_1, t + 0.1) - p + 1e-6), 0.78, 0.0, 0.0)
        if t > 2.4:
            land = smooth(12.9, 14.7, t)
            perch = st.to_world(self.name.perch[0], self.name.perch[1] - 46, 3.3)
            arc = np.array([0, 0.22, 0.1]) * 4 * land * (1 - land)
            p = here(fly_2, t) * (1 - land) + perch * land + arc
            head = norm(here(fly_2, t + 0.1) - here(fly_2, t) + 1e-6) * (1 - land) + st.M[0] * 0.5 * land
            butterfly(st, d, t, p, head, 0.70 - 0.33 * land, smooth(14.4, 14.9, t), 1.7)
        if t > 11.6:
            self.fall.draw(st, d, t)
        if t > BREAK:
            self.name.draw(st, t)
        light = st.resolve()
        # the panel hides the picture until the code comes apart
        hide = np.clip((np.arange(H) - 1185) / 55, 0, 1) * (1 - smooth(BREAK - 0.5, BREAK, t))
        light = light * (1 - hide[:, None, None]).astype(np.float32)
        small = cv2.resize(light, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
        haze = cv2.GaussianBlur(small, (0, 0), 9) * 0.04 + cv2.GaussianBlur(np.maximum(small - 1.5, 0), (0, 0), 3.2) * 0.28
        light = light + cv2.resize(haze, (W, H), interpolation=cv2.INTER_LINEAR)
        out = tone(light)
        ink = 1 - smooth(BREAK, BREAK + 0.22, t)
        if ink > 0:
            page = self.overlay(t) * ink
            out = np.maximum(out, page)
        if t > 14.5:
            out = np.maximum(out, self.line * smooth(14.5, 15.4, t))
        return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)


def encode(film, a, b, path):
    """One part of the film, straight into the encoder."""
    tmp = path.replace(".mp4", ".part.mp4")
    pipe = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-maxrate", "14M",
         "-bufsize", "22M", "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709",
         "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", tmp], stdin=subprocess.PIPE)
    for i in range(a, b):
        pipe.stdin.write(film.frame(i / FPS).tobytes())
        print(i, flush=True)
    pipe.stdin.close()
    if pipe.wait() == 0:
        os.replace(tmp, path)


def shoot(to):
    encode(Film(to), 0, int(DUR * FPS), os.path.join(HERE, "film.mp4"))


if __name__ == "__main__":
    film = Film()
    if sys.argv[1] == "still":
        for t in sys.argv[2:]:
            cv2.imwrite(os.path.join(HERE, f"s_{float(t):05.2f}.png"), film.frame(float(t))[:, :, ::-1])
    else:
        encode(film, int(sys.argv[2]), int(sys.argv[3]), sys.argv[4])
