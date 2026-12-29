"""Folded glass that bends light and splits it into its colors."""
import numpy as np

N = 1100  # the sheets are smooth, so they can be kept small; they cover -0.5 to 1.5


def waves(rng, x, y, scale, count=14):
    """Smooth, never repeating."""
    out = 0
    for _ in range(count):
        a, f = rng.uniform(0, 2 * np.pi), scale * rng.uniform(0.5, 1.5)
        out = out + np.sin(2 * np.pi * f * (x * np.cos(a) + y * np.sin(a)) + rng.uniform(0, 2 * np.pi))
    return (out / np.sqrt(count / 2)).astype(np.float32)


def sheet(rng, wild, lean):
    """The slopes of one quarter's glass: long pleats that wander, tighter and more turbulent the wilder the quarter."""
    y, x = (np.mgrid[:N, :N].astype(np.float32) + 0.5) / N * 2 - 0.5
    bend = 0.09 + 0.09 * wild
    u = x + bend * waves(rng, x, y, 0.9) + 0.016 * wild * waves(rng, x, y, 2.0)
    v = y + bend * waves(rng, x, y, 0.9) + 0.016 * wild * waves(rng, x, y, 2.0)
    across = u * np.cos(lean) + v * np.sin(lean)
    many = 0.8 + 1.0 * wild
    fold = np.sin(2 * np.pi * many * across + 1.3 * waves(rng, x, y, 0.6))
    h = 0.62 * fold / many + 0.22 * waves(rng, u, v, 0.7)
    gy, gx = np.gradient(h, 2 / N)
    return gx.astype(np.float32), gy.astype(np.float32)


def at(grids, x, y):
    fx, fy = np.clip((x + 0.5) / 2 * N - 0.5, 0, N - 1.01), np.clip((y + 0.5) / 2 * N - 0.5, 0, N - 1.01)
    i, j = fx.astype(np.int32), fy.astype(np.int32)
    s, t = fx - i, fy - j
    k = j * N + i
    return [((g[k] * (1 - s) + g[k + 1] * s) * (1 - t) + (g[k + N] * (1 - s) + g[k + N + 1] * s) * t)
            for g in (g.ravel() for g in grids)]


def spectrum(n):
    """Bend and color for n shades of light that add up to white."""
    t = np.linspace(0, 1, n)
    rgb = np.stack([np.exp(-((t - c) / 0.20) ** 2) for c in (0.12, 0.5, 0.88)], -1)
    return t * 2 - 1, rgb / rgb.sum(0)
