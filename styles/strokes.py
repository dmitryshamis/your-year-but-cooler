"""Strokes: one continuous line, four brushstrokes, one per quarter.

size of the stroke: sales against the same quarter a year earlier
light: net profit   dark: loss   black edge: cost of sales   paint running dry: net loss
climbing or falling: growth and profit climb, losses fall
where it starts: last year. From the left and higher up after a profit, from the right and lower down after a loss
how wide it swings: customers gained or lost over the year

Brush texture and small wobbles are not data; they are seeded by the numbers.
"""
import numpy as np
from PIL import Image

from paint import Paint, heat, noise, shades

STEPS = 160


def stroke(paint, S, rng, tones, start, angle, bend, reach, wide, tone, black, speed, dry):
    t = np.linspace(0, 1, STEPS)
    heading = angle + bend * (t - 0.3)
    path = start + np.cumsum(np.c_[np.cos(heading), np.sin(heading)], 0) * reach / STEPS
    side = np.c_[-np.sin(heading), np.cos(heading)]
    n = int(80 + 3600 * wide)
    o = np.linspace(-0.5, 0.5, n)
    press = 0.80 + 0.20 * np.sin(np.pi * np.clip(t * 1.05 + 0.10, 0, 1))
    lane = 0.6 * noise(rng, (n,), n * 0.05) + 0.4 * noise(rng, (n,), 2)
    # Paint runs out along the stroke, sooner in some hairs than others.
    grain = 0.65 * noise(rng, (n, STEPS), 1.2, 22) + 0.45 * noise(rng, (n, STEPS), n * 0.02, 12)
    load_left = 1.75 - (1.3 + 0.8 * speed) * t[None] ** 1.6 + 0.55 * lane[:, None] - 0.7 * np.abs(2 * o[:, None]) ** 5
    load_left = load_left - dry * (0.35 + 1.5 * t[None]) - 0.9 * dry * np.abs(lane[:, None])
    # Each hair lifts off the canvas at its own moment, so the stroke ends ragged.
    lifts = 0.90 + 0.13 * lane + 0.05 * rng.normal(size=n) - 0.10 * np.abs(2 * o) ** 3
    lifts = np.where(lifts > 0.92, 1 - 0.08 * np.exp(-(lifts - 0.92) / 0.08), lifts)  # and never all at once
    wet = (load_left + 0.75 * grain > 0) & (t[None] < lifts[:, None])
    first = np.abs(rng.normal(5, 3, n) + 6 * lane).astype(int)
    # Hairs wander, and gather into clumps as the paint thins.
    loose = np.random.default_rng([n, STEPS])
    first = np.clip(first + 2 + 3.5 * noise(loose, (n,), n * 0.012) + 9 * np.abs(2 * o) ** 4, 0, 60).astype(int)
    cuts = np.sort(loose.choice(np.arange(1, n), n // 13, replace=False))
    clump = np.searchsorted(cuts, np.arange(n), side="right")
    middle = (np.bincount(clump, o) / np.bincount(clump))[clump]
    thin = np.clip(0.75 - 0.75 * load_left, 0, 0.6)
    sway = 0.55 * noise(loose, (n, STEPS), n * 0.03, 26) + 0.45 * noise(loose, (cuts.size + 1, STEPS), 0.6, 11)[clump]
    across = o[:, None] + (middle - o)[:, None] * thin + (0.0009 * sway + 0.0003 * noise(loose, (n, STEPS), 0.5, 7)) / wide
    edge = black * (1 + 0.5 * lane) + rng.normal(0, 0.03, n) * (black > 0)  # share of the hairs carrying black, along one side
    # The brush plows furrows and pushes paint out to its sides and into a lip where it lifts.
    below = np.asarray(paint.relief.resize((40, 40), Image.BOX).resize((1200, 1200), Image.BICUBIC))
    furrow = 0.62 + 0.14 * lane + 0.13 * noise(np.random.default_rng(n), (n,), n * 0.006) + 0.05 * noise(np.random.default_rng(n + 1), (n,), 1.5) + 0.45 * np.abs(2 * o) ** 14
    body = 0.0048 * furrow[:, None] * np.clip(0.30 + 0.55 * load_left, 0.12, 1.3)
    body = body * (1 + 0.3 * np.exp(-((lifts[:, None] - t) / 0.06) ** 2))
    for b in rng.permutation(n):
        dark = (o[b] + 0.5) < edge[b]
        c = heat(tones, np.array(0.04 + 0.03 * lane[b] if dark else tone + 0.10 * lane[b] + rng.normal(0, 0.025)))
        ink = tuple(int(v) for v in np.clip(c, 0, 1) * 255)
        pts = (path + side * (across[b] * wide * press)[:, None]) * S
        on = np.flatnonzero(np.diff(np.r_[False, wet[b] & (np.arange(STEPS) >= first[b]), False].astype(int)))
        for i, j in zip(on[::2], on[1::2]):
            if j - i > 2:
                fat = S * rng.uniform(0.0008, 0.0024)
                k = np.arange(i, j)
                point = np.clip(np.minimum(0.12 + 0.22 * (k - i), 0.04 + 0.11 * (j - 1 - k)), 0, 1)  # hairs come to a point
                half = side[i:j] * (point * fat / 2)[:, None]
                left, right = pts[i:j] + half, pts[i:j] - half
                paint.color.polygon([tuple(v) for v in np.r_[left, right[::-1]]], ink)
                x, y = np.clip(pts[i:j] / S * 1200, 0, 1199).astype(int).T
                tall = 0.5 * below[y, x] + body[b, i:j] * point ** 0.15
                fine = np.arange(0, j - i - 0.99, 1 / 3)  # small steps, so the height never jumps
                left, right, tall = (np.array([np.interp(fine, k - i, c) for c in np.atleast_2d(a.T)]).T for a in (left, right, tall))
                for m in range(len(fine) - 1):
                    paint.body.polygon([tuple(v) for v in (left[m], left[m + 1], right[m + 1], right[m])], float(tall[m, 0]))


def line(d, rng):
    swing = 0.62 + 0.18 * np.tanh(1.5 * np.log(d["customers"]))
    marks, tips, lanes, at = [], [], [], np.zeros(2)
    for q, (p, net, margin) in enumerate(zip(d["power"], d["net"], d["margin"])):
        up, drop, loss = np.clip((p - 1) / 1.5, 0, 1), max(1 - p, 0), max(-net, 0)
        fall = min(drop + 0.7 * loss, 1.3) if loss else 0
        tone, black, dry = 0.36 + 0.85 * max(net, 0) - 0.30 * min(drop + loss, 1), 0.32 * (1 - margin) * (loss == 0), min(loss, 1.5) / 1.5
        rise, wide = 0.24 * up + 0.25 * max(net, 0) - 0.42 * np.tanh(1.4 * fall), 0.115 * p ** 0.85
        way = -1 if rise < 0 else 1  # the numbers choose up or down; the wobble only changes how steeply
        rise = way * max(way * (rise + rng.normal(0, 0.03)), 0.17)  # even a level quarter needs room to turn
        angle = -rise if q % 2 == 0 else np.pi + rise
        bend = rng.choice([-1, 1]) * rng.uniform(0.04, 0.16)
        heading = angle + bend * (np.linspace(0, 1, STEPS) - 0.3)
        step = np.array([np.cos(heading).mean(), np.sin(heading).mean()]) * swing * 0.93
        # A turnaround heads back over an earlier stroke, so it makes a hairpin and runs alongside instead.
        middle = at[1] + step[1] / 2
        room = lambda y: min((abs(y - lane) / (wide + w) * 2 for lane, w in lanes), default=1)
        if room(middle) < 0.45:
            beside = [lane + side * 0.85 * (wide + w) / 2 for lane, w in lanes for side in (-1, 1)]
            y = min((y for y in beside if room(y) > 0.8), key=lambda y: abs(y - middle), default=middle)
            at, middle = at + [0, y - middle], y
        lanes.append((middle, wide))
        marks.append([at, angle, bend, swing, wide, tone, black, up, dry])
        tips += [at, at + step]
        at = at + step
    ends = np.array(tips)
    if d["last_year"] < 0:  # the mirror image
        ends[:, 0] *= -1
        for m, end in zip(marks, ends[::2]):
            m[:3] = end, np.pi - m[1], -m[2]
    spot = 0.5 - 0.5 * np.tanh(d["last_year"] / 0.12)  # 0 is high and left, 1 is low and right
    first, last = marks[0][4] / 2 + 0.04, marks[-1][4] / 2 + 0.03
    climbs = ends[-1, 1] < ends[0, 1]
    top, foot = (last, first) if climbs else (first, last)
    low = np.array([0.07, top]) - ends.min(0)
    high = np.array([0.93, 1 - foot]) - ends.max(0)
    move = low + (high - low) * spot
    if high[1] < low[1]:  # too tall to fit: the first quarter stays in view
        move[1] = (high if climbs else low)[1]
    for m in marks:
        m[0] = m[0] + move
    return marks


def draw(d, brand, seed, W):
    S, rng = W * 2, np.random.default_rng(seed)
    paint = Paint(S, (247, 244, 235))
    tones = shades(brand)
    tones[0] *= 0.5
    for m in line(d, rng):
        stroke(paint, S, rng, tones, *m)
    return paint.finish(W)
