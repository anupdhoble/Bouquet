"""A small original piece: felt piano, warm pad, a little stardust."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

SR = 44100
rng = np.random.default_rng(4)
NOTES = {n: i for i, n in enumerate(["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"])}


def hz(name):
    return 440 * 2 ** ((NOTES[name[:-1]] + 12 * (int(name[-1]) + 1) - 69) / 12)


def lowpass(x, f, order=2):
    return sosfilt(butter(order, f, fs=SR, output="sos"), x, axis=0)


def piano(name, vel, ring=4.5):
    f = hz(name)
    t = np.arange(int(ring * SR)) / SR
    y = np.zeros_like(t)
    life = 2.6 * (220 / f) ** 0.45
    for k in range(1, 10):
        fk = f * k * np.sqrt(1 + 0.00035 * k * k)
        if fk > 9000:
            break
        amp = k ** -(2.35 - 0.7 * vel) * (0.55 if k == 7 else 1)
        for cents, w in ((-1.3, 0.5), (1.1, 0.5)):
            y += w * amp * np.sin(2 * np.pi * fk * 2 ** (cents / 1200) * t + rng.uniform(0, 6.28)) \
                * (0.75 * np.exp(-t * (0.9 + 0.55 * k) / life * 2.2) + 0.25 * np.exp(-t * 0.8 / life))
    y *= 1 - np.exp(-t / 0.006)
    felt = lowpass(rng.normal(0, 1, len(t)) * np.exp(-t / 0.018), 420) * 0.55
    y = y + felt * vel
    y *= np.clip((ring - t) / 0.8, 0, 1)
    pan = 0.5 + 0.28 * np.clip(np.log2(f / 330) / 2.2, -1, 1)
    return np.stack([y * np.cos(pan * np.pi / 2), y * np.sin(pan * np.pi / 2)], 1) * vel ** 1.3


def pad(names, dur, level):
    n = int((dur + 2.4) * SR)
    t = np.arange(n) / SR
    out = np.zeros((n, 2))
    for name in names:
        f = hz(name)
        for side in (0, 1):
            for d in (-5, 0.8, 5.5):
                p = 2 * np.pi * f * 2 ** ((d + side * 1.7) / 1200) * t + rng.uniform(0, 6.28)
                out[:, side] += np.sin(p) + 0.28 * np.sin(2 * p) + 0.10 * np.sin(3 * p)
    env = np.clip(t / 1.5, 0, 1) ** 1.5 * np.clip((dur + 2.4 - t) / 2.4, 0, 1) ** 1.5
    return lowpass(out, 1300) * env[:, None] * level / len(names)


def dust(dur, count, level, rise=True):
    """Tiny glass bells, scattered like points of light."""
    n = int((dur + 2) * SR)
    out = np.zeros((n, 2))
    scale = ["D6", "E6", "F#6", "A6", "B6", "D7", "E7", "F#7", "A7"]
    for i in range(count):
        at = dur * (i + rng.random()) / count
        f = hz(scale[int(np.clip(rng.normal(9 * (at / dur if rise else 0.5), 2), 0, 8))])
        t = np.arange(int(1.4 * SR)) / SR
        y = (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.76 * f * t) * np.exp(-t * 9)) * np.exp(-t * 4.2)
        y *= (1 - np.exp(-t / 0.002)) * rng.uniform(0.3, 1)
        p, a = rng.random(), int(at * SR)
        out[a:a + len(t), 0] += y * np.cos(p * np.pi / 2)
        out[a:a + len(t), 1] += y * np.sin(p * np.pi / 2)
    return out * level


def room(x, seconds=3.0, wet=0.30):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    ir = rng.normal(0, 1, (n, 2)) * np.exp(-t * 6.9 / seconds)[:, None]
    ir = lowpass(ir, 3600)
    ir[:int(0.012 * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    tail = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in (0, 1)], 1)
    out = np.zeros_like(tail)
    out[:len(x)] = x
    return out * (1 - 0.35 * wet) + tail * wet


BEAT = 0.4
D9 = ["D3", "A3", "D4", "E4", "F#4", "A4", "F#4", "E4"]
BM = ["B2", "F#3", "B3", "D4", "F#4", "A4", "F#4", "D4"]
GM = ["G2", "D3", "B3", "D4", "F#4", "B4", "F#4", "D4"]
AS = ["A2", "E3", "A3", "D4", "E4", "A4", "E4", "C#4"]
BASS = {id(D9): "D2", id(BM): "B1", id(GM): "G1", id(AS): "A1"}
PADS = {id(D9): ["D3", "A3", "F#4"], id(BM): ["B2", "F#3", "D4"], id(GM): ["G2", "D3", "B3"], id(AS): ["A2", "E3", "C#4"]}


def score(bars, tune, seconds):
    x = np.zeros((int((seconds + 8) * SR), 2))

    def put(y, at):
        a = int(at * SR)
        x[a:a + len(y)] += y[:len(x) - a]

    for b, chord in enumerate(bars):
        t0 = b * 8 * BEAT
        put(piano(BASS[id(chord)], 0.62, 5), t0)
        put(pad(PADS[id(chord)], 8 * BEAT, 0.055), max(0, t0 - 0.2))
        for i, n in enumerate(chord):
            put(piano(n, 0.40 + 0.10 * (i == 0) + 0.05 * rng.random()), t0 + i * BEAT + 0.012 * rng.random())
    for at, n, v in tune:
        put(piano(n, v, 5), at * BEAT)
    return x, put


def master(x, peak=0.80):
    x = sosfilt(butter(2, 38, "highpass", fs=SR, output="sos"), x, axis=0)
    x = np.tanh(x / np.abs(x).max() * 0.8)
    return x / np.abs(x).max() * peak


def film():
    tune = [(8, "F#5", .62), (11, "E5", .5), (12, "D5", .56), (16, "B4", .58), (18, "D5", .55), (20, "F#5", .66),
            (22, "A5", .60), (24, "E5", .66), (27, "D5", .5), (28, "E5", .55), (30, "C#5", .52),
            (32, "D5", .74), (32, "A4", .5), (32, "F#4", .5), (34, "F#5", .60), (36, "A5", .72), (36, "D6", .62), (40, "D5", .5), (40, "F#5", .48)]
    x, put = score([D9, BM, GM, AS, D9], tune, 18)
    put(piano("D2", .55, 6), 16.0)
    put(piano("A3", .42, 6), 16.0)
    put(dust(3.0, 26, 0.028), 0.05)
    put(dust(2.3, 30, 0.036), 12.7)
    put(dust(3.0, 9, 0.016, False), 15.2)
    y = master(room(x))[:18 * SR]
    y *= np.clip((18 - np.arange(len(y)) / SR) / 1.6, 0, 1)[:, None] ** 1.3
    wavfile.write("film.wav", SR, (y * 32767).astype(np.int16))


def loop():
    """Eight bars that fold into themselves, for the web page."""
    L = 8 * 8 * BEAT
    tune = [(8, "F#5", .60), (11, "E5", .48), (12, "D5", .54), (16, "B4", .56), (18, "D5", .53), (20, "F#5", .62),
            (24, "E5", .62), (28, "E5", .5), (30, "C#5", .5), (32, "D5", .64), (35, "E5", .5), (36, "F#5", .58),
            (40, "A5", .62), (43, "F#5", .5), (44, "E5", .52), (48, "D5", .58), (50, "B4", .5), (52, "D5", .54), (56, "E5", .6), (60, "A4", .5)]
    x, put = score([D9, BM, GM, AS, D9, BM, GM, AS], tune, L)
    y = room(x)
    n = int(L * SR)
    ring = np.zeros((n, 2))
    for a in range(0, len(y), n):
        part = y[a:a + n]
        ring[:len(part)] += part
    ring = master(ring, 0.7)
    wavfile.write("loop.wav", SR, (np.vstack([ring, ring[:int(1.5 * SR)]]) * 32767).astype(np.int16))


film()
loop()
