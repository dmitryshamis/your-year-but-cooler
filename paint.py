"""Paint with a body. Every mark lays down color and thickness together, and the finished picture is lit from the upper left.

Heights are fractions of the picture's width: 0.003 is about 3 mm of paint on a canvas one meter wide.
"""
import numpy as np
from PIL import Image, ImageDraw


def noise(rng, shape, *sigma):
    """Smooth, seamless noise with mean 0 and spread 1."""
    f = np.fft.fftn(rng.standard_normal(shape))
    for axis, s in enumerate(sigma):
        k = np.fft.fftfreq(shape[axis]).reshape([-1 if a == axis else 1 for a in range(len(shape))])
        f = f * np.exp(-2 * (np.pi * k * s) ** 2)
    n = np.fft.ifftn(f).real
    return (n - n.mean()) / n.std()


def shades(brand):
    """Deep, brand, hot and white-hot versions of the brand color."""
    cool = brand.argmax() == 2  # yellow light turns blue paint gray
    light, white = ([0.35, 0.95, 1], [0.93, 1, 1]) if cool else ([1, 0.95, 0.35], [1, 1, 0.90])
    color = min(np.ptp(brand) / max(brand.max(), 0.01) / 0.4, 1)  # a gray brand stays gray in the light
    light, white = (color * np.array(v) + (1 - color) for v in (light, white))
    hot = np.clip(brand * 0.55 + light * 0.55, 0, 1)
    return np.array([brand * 0.16, brand * 0.55, brand, hot, white])


def heat(colors, t):
    t = np.clip(t, 0, 1) * (len(colors) - 1)
    i = np.minimum(t.astype(int), len(colors) - 2)
    return colors[i] + (colors[i + 1] - colors[i]) * (t - i)[..., None]


def soft(a, s):
    """Blur a picture by s pixels, in one color or several."""
    pad = int(np.ceil(3 * s))
    k = np.exp(-0.5 * (np.arange(-pad, pad + 1) / s) ** 2)
    for axis in (0, 1):
        wide = np.moveaxis(np.pad(a, [(pad, pad) if i == axis else (0, 0) for i in range(a.ndim)], mode="edge"), axis, 0)
        a = np.moveaxis(sum(w * wide[i:len(wide) - 2 * pad + i] for i, w in enumerate((k / k.sum()).astype(np.float32))), 0, axis)
    return a


class Paint:
    def __init__(self, S, ground):
        self.S = S
        self.img = Image.new("RGB", (S, S), ground)
        self.relief = Image.new("F", (S, S), 0)
        self.color, self.body = ImageDraw.Draw(self.img), ImageDraw.Draw(self.relief)

    def under(self, x, y):
        """How thick the paint already is here."""
        return self.relief.getpixel(tuple(int(np.clip(v * self.S, 0, self.S - 1)) for v in (x, y)))

    def finish(self, W):
        color = np.asarray(self.img.resize((W, W), Image.LANCZOS), np.float32) / 255
        tall = np.asarray(self.relief.resize((W, W), Image.BOX), np.float32)
        rng = np.random.default_rng(0)  # the same canvas for everyone
        lumps = Image.fromarray(noise(rng, (600, 600), 5, 5).astype(np.float32)).resize((W, W), Image.BICUBIC)
        tall = tall * (1 + 0.07 * np.asarray(lumps))
        y, x = np.mgrid[:W, :W].astype(np.float32) / W * np.pi * 330
        x, y = x + 0.5 * np.asarray(lumps), y + 0.5 * np.asarray(lumps).T  # no thread is quite straight
        over = np.sin(x) * np.sin(y) > 0
        weave = np.where(over, np.abs(np.sin(x)), np.abs(np.sin(y))) ** 0.5
        tall = tall + 0.00022 * weave * np.exp(-tall / 0.0006)  # until paint fills it
        tall = 0.55 * soft(tall, 0.0004 * W) + 0.45 * soft(tall, 0.0011 * W)
        dy, dx = np.gradient(tall * W)
        slope = np.sqrt(1 + dx ** 2 + dy ** 2)
        facing = (0.45 * dx + 0.60 * dy + 0.66) / slope / 0.66  # 1 where the paint is flat
        shine = np.clip((0.25 * dx + 0.33 * dy + 0.91) / slope, 0, 1) ** 28 - 0.91 ** 28
        # Thick paint throws a soft shadow down and to the right.
        away = int(0.0022 * W)
        shadow = np.clip(np.roll(soft(tall, 0.0012 * W), (away, away), (0, 1)) - tall, 0, 0.003) / 0.003
        light = 0.60 * np.clip(facing - 1, -0.8, 0.5) - 0.35 * shadow
        # Shaded paint turns deeper and richer, not gray.
        lit = color ** (1 + 1.6 * np.clip(-light, 0, 1))[..., None] * (1 + light * np.where(light < 0, 0.45, 0.6))[..., None]
        return lit + 0.34 * np.clip(shine, 0, 1)[..., None] * (1 - lit)
