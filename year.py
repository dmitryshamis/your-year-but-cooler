"""Read a company's numbers and turn them into the few things every style listens to.

Everything is a ratio against the same quarter a year earlier, on one scale for every company. Currency and size drop out.
"""
import csv
import io
import re
import zlib

import numpy as np

COLUMNS = {"revenue": "sales", "gross_profit": "gross profit", "net_income": "net profit", "customers": "customers"}


def place(column, i):
    return f"{COLUMNS[column]} for {'last' if i < 4 else 'this'} year, Q{i % 4 + 1}"


def number(text, what):
    text = re.sub(r"[\s$€£¥]", "", text or "")
    if re.fullmatch(r"\(.+\)", text):  # accountants write losses in brackets
        text = "-" + text[1:-1]
    try:
        if re.search(r",(?!.*,)(?!\d{3}(\D|$))", text):  # a decimal comma, as in 1,5, would read as 15
            raise ValueError
        text = text.replace(",", "")
        value = float(text) if text else None
    except ValueError:
        value = np.nan
    if value is not None and not np.isfinite(value):
        raise ValueError(f"I can't read {what} as a number.")
    return value


def read(text, end=None):
    """Eight quarters from a CSV, oldest first: last year, then the year to draw. `end` picks a year from a longer file."""
    rows = [r for r in csv.DictReader(io.StringIO(text.lstrip("\ufeff")), skipinitialspace=True) if any((v or "").strip() for v in r.values() if isinstance(v, str))]
    if not rows or not {"revenue", "net_income"} <= set(rows[0]):
        raise ValueError("The file needs a first row naming its columns, with at least revenue and net_income.")
    last = len(rows) - 1
    if end:
        ends = [(r.get("quarter_end") or "").strip() for r in rows]
        if end not in ends:
            raise ValueError(f"No quarter ends on {end}. This file has: {', '.join(ends)}.")
        last = ends.index(end)
    if last < 7:
        raise ValueError("I need eight quarters in a row: the year to draw, and the year before it to compare with.")
    rows = rows[last - 7:last + 1]
    table = {k: [number(r.get(k), place(k, i)) for i, r in enumerate(rows)] for k in COLUMNS}
    for k in ("revenue", "net_income"):
        if None in table[k]:
            raise ValueError(f"I'm missing {place(k, table[k].index(None))}.")
    return year(**table)


def year(revenue, gross_profit, net_income, customers):
    if min(revenue) <= 0:
        raise ValueError("Every quarter needs revenue above zero, because growth is measured from it.")
    if any(c is not None and c < 0 for c in customers):
        raise ValueError("Customers can't be below zero.")
    # A blank gross profit counts as half of revenue: neither a dark year nor a bright one.
    gross_profit = [r / 2 if g is None else g for r, g in zip(revenue, gross_profit)]
    rev, gross, net = (np.array(v, float) for v in (revenue, gross_profit, net_income))
    then, now = customers[3], customers[7]
    return {"power": np.clip(rev[4:] / rev[:4], 0.1, 5),  # beyond this, bigger no longer shows
            "margin": np.clip(gross / rev, 0, 1)[4:], "net": np.clip(net / rev, -1.5, 1)[4:],
            "last_year": net[:4].sum() / rev[:4].sum(),
            "customers": float(np.clip(now / then, 0.2, 6)) if then and now is not None else 1.0,
            "seed": zlib.crc32(repr((rev.tolist(), net.tolist())).encode())}


def color(code):
    if not re.fullmatch(r"#?[0-9a-fA-F]{6}", code):
        raise ValueError(f"{code} is not a color code. It should look like 76B900.")
    return np.array(list(bytes.fromhex(code.lstrip("#")))) / 255, int(code.lstrip("#"), 16)
