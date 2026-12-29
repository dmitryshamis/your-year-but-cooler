"""Turn a company's year into art.

    python art.py my-numbers.csv --color 76B900                    all three styles
    python art.py my-numbers.csv --color 76B900 --style ether --film

Works on files on this computer and sends nothing anywhere.
"""
import argparse
import os
import shutil
import subprocess
import tempfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from styles import burst, ether, strokes
from year import color, read

STYLES = {"strokes": strokes, "burst": burst, "ether": ether}


def picture(img):
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


def load(text, code, end):
    brand, tint = color(code)
    d = read(text, end)
    return d, brand, [d["seed"], tint]


def still(text, code, style, width, end=None, quick=False):
    more = {"quick": quick} if style == "ether" else {}  # the others are quick anyway
    return picture(STYLES[style].draw(*load(text, code, end), width, **more))


def start(text, code, width, end):
    global moment
    moment = ether.film(*load(text, code, end), width)


def frame(folder, job):
    n, when = job
    picture(moment(when)).save(f"{folder}/{n:04d}.png")


def film(text, code, width, end, name, seconds=10, fps=12):
    if not shutil.which("ffmpeg"):
        raise ValueError("Films need ffmpeg, a free program: https://ffmpeg.org")
    with tempfile.TemporaryDirectory() as folder:
        with Pool(max((os.cpu_count() or 2) - 1, 1), start, (text, code, width, end)) as pool:
            for n, _ in enumerate(pool.imap_unordered(partial(frame, folder), enumerate(np.linspace(0, 1, seconds * fps))), 1):
                print(f"\r  frame {n} of {seconds * fps}", end="", flush=True)
        print()
        look = "minterpolate=fps=30:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1:scd=none,tpad=stop_mode=clone:stop_duration=2,scale=1080:1080:flags=lanczos,noise=alls=2:allf=t,format=yuv420p"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{folder}/%04d.png", "-vf", look,
                        "-c:v", "libx264", "-crf", "17", "-movflags", "+faststart", name], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("numbers", help="a CSV file; start from template.csv")
    p.add_argument("--color", required=True, help="the brand color, such as 76B900")
    p.add_argument("--style", choices=[*STYLES, "all"], default="all")
    p.add_argument("--end", help="which year, if the file holds more than one: its last quarter_end, or its year in a file of yearly totals")
    p.add_argument("--width", type=int, default=1600, help="in pixels (default 1600)")
    p.add_argument("--film", action="store_true", help="also make a 12-second Ether film (slow)")
    a = p.parse_args()
    if not 100 <= a.width <= 12000:
        p.error("--width should be between 100 and 12000")
    if a.film and a.style not in ("ether", "all"):
        p.error("only Ether has a film so far")
    try:
        text = Path(a.numbers).read_text(encoding="utf-8")
        name = Path(a.numbers).stem + (f"-{a.end}" if a.end else "")
        for style in STYLES if a.style == "all" else [a.style]:
            still(text, a.color, style, a.width, a.end).save(f"{name}-{style}.png")
            print(f"{name}-{style}.png")
        if a.film:
            film(text, a.color, min(a.width, 720), a.end, f"{name}-ether.mp4")
            print(f"{name}-ether.mp4")
    except (ValueError, OSError) as problem:
        p.exit(1, f"{problem}\n")


if __name__ == "__main__":
    main()
