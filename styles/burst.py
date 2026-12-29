"""Burst: a crowd of flying marks, each quarter one surge of the same crowd.

how many marks: 16,000 if a company kept its customers level, more or fewer as they come or go
growth: longer, broader and faster   profit: lighter   cost of sales: dark marks
a level quarter mills about, and a loss makes part of the crowd blow away and fade
They blow right if it gained customers over the year, left if it lost them.

Which way each surge turns is not data; it is seeded by the numbers.
"""
import numpy as np

from paint import Paint, heat, noise, shades


def brush(paint, S, rng, at, heading, curl, long, wide, ink, strands, rough=0.10, body=0.002):
    """One mark that bends with the crowd. A big one is a brush of many hairs."""
    f = np.linspace(-0.35, 1, 5 if strands == 1 else 14)
    turned = heading + np.clip(curl * long, -1.1, 1.1) * f
    step = np.diff(f, prepend=f[0]) * long
    path = at[:, None] + np.cumsum([np.cos(turned) * step, np.sin(turned) * step], 1)
    sides = np.array([-np.sin(turned), np.cos(turned)])
    taper = np.sin(np.pi * np.linspace(0.04, 0.98, len(f)) ** 0.7) ** 0.7
    base = 0.6 * paint.under(*at)
    for k, o in enumerate(np.linspace(-1, 1, strands) * (strands > 1)):
        if strands == 1:
            color, cut, half = ink, slice(None), wide / 2
        else:  # hairs start and lift at their own moments
            color = np.clip(ink * rng.normal(1, rough) + rng.normal(0, 50 * rough), 0, 255)
            cut, half = slice(rng.integers(0, 4), len(f) - rng.integers(0, 5)), 1.5 * wide / strands
        mid = path + sides * o * taper ** 0.4 * wide / 2
        edge = sides * taper * half
        ring = lambda w: [tuple(v) for v in (np.concatenate([(mid + w * edge)[:, cut], (mid - w * edge)[:, cut][:, ::-1]], 1) * S).T]
        paint.color.polygon(ring(1), tuple(int(v) for v in color))
        if strands == 1:  # a fleck is a bead, highest along its middle
            for w, tall in ((1, 0.45), (0.66, 0.8), (0.33, 1)):
                paint.body.polygon(ring(w), float(base + body * tall))
        else:  # a brush leaves furrows, and a ridge along each side
            paint.body.polygon(ring(1), float(base + body * (0.7 + 0.3 * np.sin(k * 2.4) + 0.4 * abs(o) ** 8)))


def backdrop(paint, S, rng, brand, level, home):
    """Air for the crowd to move through: one slow current of broad, faint strokes, lightest around the crowd."""
    haze, drift = noise(rng, (300, 300), 40, 40), noise(rng, (300, 300), 60, 60)
    toward = rng.uniform(-0.5, 0.5)
    for x, y in rng.uniform(-0.1, 1.1, (2200, 2)):
        i, j = (np.clip([y, x], 0, 0.999) * 300).astype(int)
        shade = level + 0.08 * haze[i, j] + 0.13 * np.exp(-((x - home[0]) ** 2 + (y - home[1]) ** 2) / 0.10) + rng.normal(0, 0.012)
        ink = brand * min(shade, 1) + (1 - brand) * max(shade - 1, 0)
        heading = toward + 0.7 * drift[i, j] + rng.normal(0, 0.05)
        brush(paint, S, rng, np.array([x, y]), heading, rng.normal(0, 0.6), rng.uniform(0.22, 0.50), rng.uniform(0.03, 0.08), ink * 255, 14, 0.025, 0.0007)


def draw(d, brand, seed, W):
    S, rng = W * 2, np.random.default_rng(seed)
    tones = shades(brand)
    good = np.clip(d["power"].mean() - 1 + 2 * d["net"].mean(), -1, 1)
    level = 0.61 + 0.16 * good  # the ground is the brand's own color, dimmer in a bad year
    paint = Paint(S, tuple(int(v * 255) for v in brand * level))
    fields = [noise(rng, (300, 300), s, s) for s in (34, 12)]
    flow = [np.gradient(f) for f in fields]
    patch = noise(rng, (300, 300), 20, 20)
    # Lay out the four surges first: each runs along a curve and starts partway along the one before.
    at, head, turn, paths = np.zeros(2), rng.uniform(0, 2 * np.pi), rng.choice([-1, 1]), []
    along = np.linspace(0, 1, 200)
    for p in d["power"]:
        up = np.clip((p - 1) / 1.5, 0, 1)
        angle = head + turn * rng.uniform(0.9, 1.9) * along
        spine = at[:, None] + np.cumsum([np.cos(angle), np.sin(angle)], 1) * (0.16 + 0.80 * up) / 200
        paths.append((angle, spine))
        at = spine[:, int(60 + 60 * (1 - up))]
        head = angle[100] + turn * rng.uniform(1.2, 2.4)
        turn = turn * rng.choice([-1, 1])
    middle = np.average([spine.mean(1) for _, spine in paths], 0, d["power"])
    home = np.array([rng.uniform(0.44, 0.56), rng.uniform(0.44, 0.56)])
    backdrop(paint, S, np.random.default_rng(d["seed"]), brand, level, home)
    wind = np.random.default_rng([d["seed"], 1])
    right = d["customers"] > 1 or (d["customers"] == 1 and wind.random() < 0.5)
    away, veer = (0 if right else np.pi) + wind.uniform(-0.9, 0.9), wind.choice([-0.9, 0.9])
    for q, (angle, spine) in enumerate(paths):
        spine = spine + (home - middle)[:, None]
        p, net = d["power"][q], d["net"][q]
        lift, sink = max(p - 1, 0), max(-net, 0) + max(1 - p, 0)
        up = min(lift / 1.5, 1)
        n = int(16000 * d["customers"] * p / d["power"].sum())
        broad = 0.075 + 0.13 * up  # and widens as it goes
        k = (rng.beta(1.1, 1.3, n) * 199).astype(int)
        s, across = along[k], rng.normal(0, 1, n)
        ragged = 1 + 0.45 * noise(rng, (200, 60), 9, 5)[k, np.clip(across * 12 + 30, 0, 59).astype(int)]
        normal = np.array([-np.sin(angle[k]), np.cos(angle[k])])
        pos = spine[:, k] + normal * across * broad * (0.45 + 0.9 * s) * np.clip(ragged, 0.2, 2)
        leave = (rng.random(n) < min(sink * 0.6, 0.9)) * rng.exponential(0.42, n)
        way = away + veer * leave + 0.13 * wind.normal(size=n)  # one wind per company carries them all
        gone = np.array([np.cos(way), np.sin(way)])
        pos = pos + gone * leave * 1.1
        out = (np.array([np.cos(angle[k]), np.sin(angle[k])]) + normal * across * 0.30) * (0.12 + 1.3 * up) * (leave == 0)
        out = out + gone * 0.5 * (leave > 0)
        for _ in range(10):
            i, j = (np.clip(pos[::-1], 0, 0.999) * 300).astype(int)
            drift = sum(w * np.array([g[0][i, j], -g[1][i, j]]) for w, g in zip((1.4, 0.35), flow))
            pos = pos + 0.05 * drift
        v = out + drift * 2.2
        v /= np.hypot(*v) + 1e-6
        # Mostly flecks, some strokes, a few great sweeps.
        # They gather: some parts of the crowd are broad and calm, others fine and frantic.
        i, j = (np.clip(pos[::-1], 0, 0.999) * 300).astype(int)
        size = 0.42 * (1 + rng.pareto(1.45, n)) * np.exp(0.75 * patch[i, j])
        size = np.clip(size, 0.3, 5 + 9 * up) * np.exp(-0.9 * leave)
        long = (0.011 + 0.032 * up * (0.4 + s)) * size ** 0.85 * rng.uniform(0.7, 1.3, n)
        t = np.where(leave > 0, 0.18 + 0.30 * rng.random(n), 0.45 + 0.6 * max(net, 0) + 0.12 * up - 0.10 * np.abs(across) + rng.normal(0, 0.15, n))
        dark = rng.random(n) < 0.5 * (1 - d["margin"][q])
        c = np.clip(heat(tones, np.where(dark, 0.02, t)) * 255, 0, 255)
        c = (brand * level * 255 + (c - brand * level * 255) * np.exp(-1.8 * leave)[:, None]).astype(int)
        wide = rng.uniform(0.0020, 0.0042, n) * (1 + 0.7 * up) * size ** 0.95
        curl = (angle[-1] - angle[0]) / (0.16 + 0.80 * up)  # marks bend with the surge that carries them
        for i in np.argsort(-size * rng.lognormal(0, 1.7, n)):  # sweeps mostly underneath, but not always
            brush(paint, S, rng, pos[:, i], np.arctan2(v[1, i], v[0, i]), curl, long[i], wide[i], c[i],
                  1 if size[i] < 2.2 else int(4 + 4 * size[i]), body=0.0016 * min(size[i], 3) ** 0.5 * np.exp(-1.8 * leave[i]))
    return paint.finish(W)
