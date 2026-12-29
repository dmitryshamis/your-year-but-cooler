"""The year as glowing gas: four fronts still traveling outward from one event, with dark dust drifting before them.

Nothing is lit; the gas makes its own light, and its color is its heat.
growth: how far a quarter's front has traveled, and how torn it is; the first quarter left earliest
profit: heat. A loss takes the gas away, cools the rest, and leaves one bright thread.
        Hot gas leans to ice, cooling gas to ember, and the brand's color lies between
customers: how much gas there is
cost of sales: the dark dust that hides part of the light
"""
import numpy as np

from paint import soft

T = 96


def field(rng, slope):
    """A block of smooth noise that joins up with itself."""
    f = [np.fft.fftfreq(T) * T] * 2 + [np.fft.rfftfreq(T) * T]
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(*f, indexing="ij")))
    k[0, 0, 0] = 1
    a = np.fft.irfftn(np.fft.rfftn(rng.standard_normal((T, T, T))) * k ** -slope * (k < T / 3.2), s=(T,) * 3, axes=(0, 1, 2))
    return ((a - a.mean()) / a.std()).astype(np.float32).ravel()


def look(g, x, y, z):
    x, y, z = x * T, y * T, z * T
    i, j, k = (np.floor(c).astype(np.int32) for c in (x, y, z))
    s, t, u = x - i, y - j, z - k
    s, t = s * s * (3 - 2 * s), t * t * (3 - 2 * t)
    i0, i1, j0, j1, k0, k1 = i % T, (i + 1) % T, j % T * T, (j + 1) % T * T, k % T * T * T, (k + 1) % T * T * T
    a = (g[k0 + j0 + i0] * (1 - s) + g[k0 + j0 + i1] * s) * (1 - t) + (g[k0 + j1 + i0] * (1 - s) + g[k0 + j1 + i1] * s) * t
    b = (g[k1 + j0 + i0] * (1 - s) + g[k1 + j0 + i1] * s) * (1 - t) + (g[k1 + j1 + i0] * (1 - s) + g[k1 + j1 + i1] * s) * t
    return a * (1 - u) + b * u


A = np.array([[0.4122, 0.5363, 0.0515], [0.2119, 0.6807, 0.1074], [0.0883, 0.2817, 0.6300]])
B = np.array([[0.2105, 0.7936, -0.0041], [1.9780, -2.4286, 0.4506], [0.0259, 0.7828, -0.8087]])


def lch(rgb):
    L, a, b = B @ np.cbrt(A @ np.clip(rgb, 0, 1) ** 2.2)
    return L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def light(L, C, h):
    h = np.radians(h)
    return np.clip(np.linalg.inv(A) @ (np.linalg.inv(B) @ [L, C * np.cos(h), C * np.sin(h)]) ** 3, 0.001, None)


def toward(h, goal, most, other):
    gap = (goal - h + 180) % 360 - 180
    if abs(gap) < 28:
        gap = (other - h + 180) % 360 - 180
    return h + np.clip(gap, -most, most)


def heats(brand):
    """Ember, brand, ice: the brand's color as it would look cooler and hotter."""
    L, C, h = lch(brand)
    rich = max(C, 0.10)
    if C > 0.04 and (h < 75 or h > 345):  # hot red runs to gold, never to pink
        return np.array([light(0.42, rich * 0.85, h - 14), light(max(L, 0.52), C, h), light(0.86, min(rich, 0.13), min(h % 345 + 48, 88))])
    if C > 0.04 and 235 < h <= 345:  # blue and purple slide to pink easily, so they stay near home
        return np.array([light(0.45, rich * 0.9, h + 12), light(max(L, 0.50), C, h), light(0.82, min(rich, 0.13), h - 34)])
    ember = light(0.55, rich * 0.95, toward(h if C > 0.04 else 90, 30, 62, 350))
    ice = light(0.84, min(rich, 0.13), toward(h if C > 0.04 else 200, 225, 75, 190))
    return np.array([ember, light(max(L, 0.52), C, h), ice])


def cloud(d, brand, rng, W, steps=100, pad=0.0, when=1.0, gain=None):
    """The light itself, before any eye adjusts to it. pad: how far past the picture's edge to go.

    when: how much of the year has played out, 0 to 1. At 1 it is the finished picture.
    gain: a fixed exposure, for film; otherwise it is measured.
    """
    up = np.clip(np.log2(np.maximum(d["power"], 0.3)) / 1.6, -0.8, 1.2)
    profit = float(np.average(d["net"], weights=d["power"]))
    loss = np.clip((-profit - 0.03) * 1.6, 0, 1) ** 0.5
    s = np.clip((when - 0.08) / 0.72, 0, 1)
    lost = loss * s * s * (3 - 2 * s)  # the light drains away as the year goes on
    back = 0.45 * (1 - when)
    big, mid, fine = field(rng, 3.2), field(rng, 2.6), field(rng, 2.0)
    colors = heats(brand)
    a = rng.uniform(0, 2 * np.pi)
    cx, cy = 0.5 + 0.30 * np.cos(a), 0.5 + 0.30 * np.sin(a)
    # Every front keeps going at the speed it left with.
    age = np.array([1.0, 0.76, 0.52, 0.28])
    reach = (age * (0.62 + 0.42 * up) + 0.05) * (1 - (0.98 if loss == 0 else 0.25) * (1 - when) ** (3.2 if loss == 0 else 2.4))
    # A good year starts as a spark in the dark, and its light reaches everything else as it grows.
    spark = 1.0 if loss else 0.16 + 0.84 * min(when / 0.45, 1) ** 1.5
    dawn = 1.0 if loss else 0.05 + 0.95 * min(when / 0.7, 1) ** 1.2
    flash = 1.0 if loss else 1 + 2.5 * np.exp(-((when - 0.10) / 0.05) ** 2)
    hot = np.clip(0.40 + 0.35 * d["net"], 0.12, 0.62) * (1 - 0.35 * lost)
    much = np.clip(d["customers"], 0.5, 3) ** 0.4 * (1 - 0.35 * lost)
    y, x = (np.mgrid[:W, :W].astype(np.float32) + 0.5) / W * (1 + 2 * pad) - pad
    stretch, lean = rng.uniform(0.60, 0.85), rng.uniform(0, np.pi)
    img, clear = np.zeros((W, W, 3), np.float32), np.ones((W, W), np.float32)
    o = rng.random(12)
    fate = np.random.default_rng(rng.integers(2 ** 32))  # settled now, so the picture is the same at every size
    torn = 0.10 + 0.05 * np.clip(up.mean(), -0.5, 1)
    for z in (np.arange(steps, dtype=np.float32) + 0.5) / steps - 0.5:  # front to back
        z = z + (rng.random((W, W), np.float32) - 0.5) / steps * 0.8
        wx, wy = look(big, x * .45 + o[0], y * .45 + o[1], z * .45 + back), look(big, x * .45 + o[2], y * .45 + o[3], z * .45 + .5 + back)
        fx, fy = x + torn * wx, y + torn * wy
        m = look(mid, fx * .55 + o[4], fy * .55 + o[5], z * .55 + back)
        f = look(fine, fx * .8 + o[6] + 0.03 * m, fy * .8 + o[7], z * .8 + 0.03 * wx + back)
        n = look(big, x * 1.1 + o[2] + 0.10 * m, y * 1.1 + o[5], z * 1.1 + 0.10 * wx + back)
        fx, fy = fx + 0.030 * m + 0.007 * f, fy + 0.030 * n - 0.007 * f  # torn again, smaller
        thread = np.exp(-np.abs(n + 0.4 * f) * 3.2) + 0.7 * np.exp(-np.abs(m - 0.5 + 0.3 * f) * 4.5)
        dx, dy = fx - cx, fy - cy
        p, s = dx * np.cos(lean) + dy * np.sin(lean), dy * np.cos(lean) - dx * np.sin(lean)
        r = np.sqrt(p ** 2 + (s / stretch) ** 2 + (z * 1.1) ** 2) * (1 + 0.17 * m + 0.10 * n) + 0.030 * m + 0.034 * n + 0.006 * f
        for q in range(4):
            out = r - reach[q]
            wide = 0.007 + 0.006 * q / 3
            front = np.exp(-np.maximum(out, 0) / (0.35 * wide)) * (np.exp(np.minimum(out, 0) / wide) + 0.20 * thread * np.exp(np.minimum(out, 0) / (12 * wide)))
            some = np.clip(0.55 + 0.75 * look(mid, fx * .7 + o[8] + q * .23, fy * .7 + o[9], z * .7 + back), 0, 2) ** 1.6 * (0.30 + 1.5 * thread)
            some *= np.clip(0.50 + 0.85 * (np.cos(a + q * 2.1) * wx + np.sin(a + q * 2.1) * wy), 0.04, 1.3)
            glow = front * some * much * (0.95 if q < 2 else 0.95 - 0.85 * lost) * (0.60 + 0.9 * max(d["net"][q], 0))
            heat = np.clip(hot[q] + 0.20 * n - 0.10 * m + 0.55 * np.clip(-out * 5, 0, 1) * max(hot[q] - 0.3, 0), 0, 1) * 2
            glow *= clear * (26 / steps)
            cool, warmest = glow * np.maximum(1 - heat, 0), glow * np.maximum(heat - 1, 0)
            for w, c in ((cool, colors[0]), (glow - cool - warmest, colors[1]), (warmest, colors[2])):
                for k in range(3):
                    img[..., k] += w * np.float32(c[k])
        # what was there before the year began, and is still in the way
        old = np.clip(0.35 + 0.6 * wy + 0.4 * n, 0, 2) * (0.25 + thread) * 0.42 / steps * dawn
        warm = np.clip(0.55 + 0.4 * m, 0, 1)[..., None]
        img += (clear * old)[..., None] * (colors[1] * warm + colors[0] * (1 - warm))
        core = np.exp(-r / (0.07 * spark)) * flash * (0.25 + 9 * max(profit, 0)) * 2.4 / steps
        img += (clear * core)[..., None] * (0.9 * colors[2] + 0.5 * colors[1] + 0.08)
        dust = np.clip(look(mid, fx * .6 + o[10], fy * .6 + o[11], z * .6 + .3 + back) + 0.35 * f - 0.80 + 1.2 * (1 - d["margin"].mean()), 0, 2)
        clear = clear * np.exp(-dust * (z < 0.15) * 9 / steps)
    img += 0.055 * dawn * colors[1] * (0.5 + 0.5 * clear)[..., None]
    # Let the eye adjust, but not so far that a hard year looks like a good one.
    if loss > 0.3:
        img = np.minimum(img, np.percentile(img.max(-1), 99.5))
    img = img * (gain or np.clip((1.05 - 0.95 * lost) / np.percentile(img.max(-1), 90), 0.05, 4))
    if loss > 0.3:
        flicker = 1 + 0.45 * (1 - when) ** 0.5 * (np.sin(41 * when) * np.sin(67 * when + 1) + 0.5 * np.sin(113 * when))
        img = img + lost ** 2 * flicker * last_thread(d, colors, fate, x, y, (big, mid, fine), o, back)
    return img


def last_thread(d, colors, rng, x, y, noise, o, back):
    """What still burns after a loss: right of center if customers grew, left if they fell."""
    big, mid, fine = noise
    sx, sy = 0.64 if d["customers"] >= 1 else 0.36, rng.uniform(0.42, 0.66)
    turn = rng.uniform(0.35, 1.0) * (1 if d["customers"] >= 1 else -1)  # it falls toward its own side
    wx, wy = look(big, x * .5 + o[3], y * .5 + o[0], 0 * x + .2 + back), look(big, x * .5 + o[1], y * .5 + o[4], 0 * x + .7 + back)
    m, f = look(mid, x * .7 + o[5], y * .7 + o[2], 0 * x + .4 + 2 * back), look(fine, x + o[7], y + o[6], 0 * x + .1 + 2 * back)
    dx, dy = x - sx + 0.09 * wx + 0.016 * m, y - sy + 0.09 * wy + 0.016 * m
    along, off = dx * np.cos(turn) + dy * np.sin(turn), dy * np.cos(turn) - dx * np.sin(turn) + 0.002 * f
    behind, ahead = np.minimum(off, 0), np.maximum(off, 0)
    edge = np.exp(-ahead / 0.003)
    wire = 5.5 * edge * np.exp(behind / 0.005)
    glow = edge * (0.55 * np.exp(behind / 0.035) * np.clip(1 + 0.5 * f + 0.4 * m, 0.1, 3) + 0.16 * np.exp(behind / 0.13))
    color = wire[..., None] * (colors[2] * 0.7 + colors[1] * 0.5) + glow[..., None] * colors[1]  # white hot only at the wire
    return color * ((np.exp(-(along / 0.24) ** 2) + 0.06 * np.exp(-(along / 0.6) ** 2)) * np.clip(1 + 0.35 * m, 0.3, 2))[..., None]


def develop(img):
    W = len(img)
    img = img + sum(w * soft(np.minimum(img, 5), s * W) for w, s in ((0.14, 0.006), (0.14, 0.04)))
    top = img.max(-1, keepdims=True)
    out = img / (top + 1e-6) * (1 - np.exp(-1.3 * top))
    red = np.clip(1 - img[..., 1:].max(-1) / (img[..., 0] + 1e-6), 0, 1)
    blue = np.clip(1 - img[..., :2].max(-1) / (img[..., 2] + 1e-6), 0, 1)
    burn = 0.9 * (top / (top + 2.6)) ** 2 * np.stack([1 - 0.7 * blue, 1 - 0.25 * red, 1 - 0.85 * red], -1)  # red brightens through gold, blue through ice
    out = out + (1 - out) * burn
    return np.clip(out, 0, 1) ** (1 / 2.2)
