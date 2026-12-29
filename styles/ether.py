"""Ether: the year as glowing gas seen through folded glass.

The gas is the light (see gas.py): growth is how far it has burst, profit its heat, customers how much there is, cost of sales the dust.
The glass is in the way (see glass.py): one sheet a quarter, folded harder the more that quarter changed.
"""
import numpy as np

from paint import soft
from styles.gas import cloud, develop
from styles.glass import at, sheet, spectrum

PAD = 0.22


def through(img, x, y):
    """The gas at any point, smoothly."""
    M = len(img)
    fx, fy = (np.clip((c + PAD) / (1 + 2 * PAD) * M - 0.5, 0, M - 1.01) for c in (x, y))
    i, j = fx.astype(np.int32), fy.astype(np.int32)
    s, t = (fx - i)[..., None], (fy - j)[..., None]
    k = j * M + i
    g = img.reshape(-1, 3)
    return (g[k] * (1 - s) + g[k + 1] * s) * (1 - t) + (g[k + M] * (1 - s) + g[k + M + 1] * s) * t


def folds(d, rng):
    """One sheet of glass a quarter."""
    change = np.abs(np.log2(np.maximum(d["power"], 0.3))) / 1.6
    wild = np.clip(0.22 + 0.42 * change, 0.1, 0.62)
    lean = rng.uniform(0, np.pi)
    return wild, [sheet(rng, w, lean + rng.normal(0, 0.15 + 0.4 * w)) for w in wild]


def see(d, glass, W, lit, shades=27, when=1.0):
    wild, sheets = glass
    lit = soft(lit, 0.0028 * len(lit))  # so the glass has no grain to stretch into lines
    loss = np.clip(-np.average(d["net"], weights=d["power"]) * 1.6, 0, 1)
    drift = 0.16 * (1 - when) * np.stack([np.cos(np.arange(4) * 2.4), np.sin(np.arange(4) * 2.4)], -1)
    y, x = (np.mgrid[:W, :W].astype(np.float32) + 0.5) / W
    img = np.zeros((W, W, 3), np.float32)
    for tilt, tint in zip(*spectrum(shades)):
        px, py = x, y
        for q in range(3, -1, -1):  # the newest quarter is nearest
            gx, gy = at(sheets[q], px + np.float32(drift[q, 0]), py + np.float32(drift[q, 1]))
            far = (0.006 + 0.024 * wild[q]) * (1 - 0.5 * loss) * (1 + 0.42 * tilt)
            steep = np.sqrt(1 + 0.12 * (gx ** 2 + gy ** 2))
            px, py = px + far * gx / steep, py + far * gy / steep
        img += through(lit, px, py) * tint.astype(np.float32)
    # Some of the gas is on this side of the glass, unbent and out of focus.
    near = through(soft(lit, 0.012 * len(lit)), x, y)
    haze = 0.24 - 0.18 * min(loss * 3, 1)  # little is left to drift in front after a loss
    return develop(((1.10 - haze) * img + haze * near).astype(np.float32))


def draw(d, brand, seed, W, quick=False):
    # Gas has no hard edges, so it is worked out smaller; the glass, which has, is worked out in full.
    M, steps = (300, 64) if quick else (min(W, 620), 100 if W < 600 else 130)
    lit = cloud(d, brand, np.random.default_rng(seed), int(M * (1 + 2 * PAD)), steps, PAD)
    return see(d, folds(d, np.random.default_rng(seed + [1])), W, lit, 15 if quick else 27)


def film(d, brand, seed, W):
    """A function that draws any moment of the year, from 0 to 1. A good year bursts outward; a loss drains away to one thread."""
    glass = folds(d, np.random.default_rng(seed + [1]))
    M = int(min(W, 430) * (1 + 2 * PAD))
    light = lambda when, gain=None: cloud(d, brand, np.random.default_rng(seed), M, 64, PAD, when, gain)
    gain = None
    if np.average(d["net"], weights=d["power"]) > -0.03:  # hold the exposure of the finished picture, so a burst really is a burst
        gain = float(np.clip(1.05 / np.percentile(light(1.0, 1.0).max(-1), 90), 0.05, 4))
    return lambda when: see(d, glass, W, light(when, gain), 13, when)
