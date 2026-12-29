"""Run with: python -m unittest"""
import unittest
from pathlib import Path

import numpy as np

from art import STYLES, still
from styles import strokes
from year import color, number, read, year

TEMPLATE = Path(__file__).with_name("template.csv").read_text()
GOOD = dict(revenue=[100] * 4 + [150] * 4, gross_profit=[50] * 8, net_income=[10] * 8, customers=[None, None, None, 10, None, None, None, 20])


class Numbers(unittest.TestCase):
    def test_size_of_the_company_does_not_matter(self):
        a = year(**GOOD)
        b = year(**{k: [v and v * 1000 for v in GOOD[k]] for k in GOOD})
        for k in ("power", "margin", "net", "last_year", "customers"):
            np.testing.assert_allclose(a[k], b[k])

    def test_blanks_brackets_and_currency(self):
        rows = "\ufeffquarter_end,revenue,gross_profit,net_income,customers\n" + '2025,"$1,000",,(50),\n' * 8 + ",,,,\n"
        d = read(rows)
        np.testing.assert_allclose(d["net"], -0.05)
        np.testing.assert_allclose(d["margin"], 0.5)
        self.assertEqual(d["customers"], 1)
        np.testing.assert_allclose(read("revenue, net_income\n" + "100, 5\n" * 8)["net"], 0.05)

    def test_commas_only_group_thousands(self):
        self.assertEqual([number(t, "sales") for t in ("1,234", "12,34,567", "(1,234,567.5)")], [1234, 1234567, -1234567.5])
        for text in ("1,5", "1.234,56", "1,50", "1,5000"):
            with self.assertRaisesRegex(ValueError, "can't read"):
                number(text, "sales")

    def test_losing_every_customer_shows(self):
        self.assertEqual(year(**{**GOOD, "customers": [100] * 7 + [0]})["customers"], 0.2)

    def test_yearly_totals(self):
        totals = read("year,revenue,net_income,customers\n2023,1,1,1\n2024,400,-40,10\n2025,600,60,20\n")
        quarters = year(**{**GOOD, "net_income": [-10] * 4 + [15] * 4, "gross_profit": [None] * 8})
        for k in ("power", "margin", "net", "last_year", "customers"):
            np.testing.assert_allclose(totals[k], quarters[k])
        with self.assertRaisesRegex(ValueError, "two years"):
            read("year,revenue,net_income\n2025,600,60\n")
        with self.assertRaisesRegex(ValueError, "missing sales for this year\\."):
            read("year,revenue,net_income\n2024,400,1\n2025,,60\n")
        d = read("year,quarter,revenue,net_income\n" + "".join(f"{2024 + i // 4},{i % 4 + 1},{100 + i},5\n" for i in range(8)))
        self.assertGreater(np.ptp(d["net"]), 0)  # a year column alone doesn't make them yearly

    def test_wild_growth_is_held(self):
        d = year(**{**GOOD, "revenue": [1] * 4 + [900] * 4, "customers": [1] * 7 + [500]})
        self.assertEqual(d["power"].max(), 5)
        self.assertEqual(d["customers"], 6)

    def test_problems_are_explained(self):
        for bad, words in (({"revenue": [0] * 8}, "above zero"), ({"customers": [-1] * 8}, "below zero")):
            with self.assertRaisesRegex(ValueError, words):
                year(**{**GOOD, **bad})
        for text, words in ((TEMPLATE.replace("190", "lots"), "can't read"), (TEMPLATE.replace("190", ""), "missing"),
                            ("\n".join(TEMPLATE.splitlines()[:5]), "eight quarters"), ("a,b\n1,2", "naming its columns"), ("", "naming its columns")):
            with self.assertRaisesRegex(ValueError, words):
                read(text)
        with self.assertRaisesRegex(ValueError, "No quarter ends"):
            read(TEMPLATE, "1999-01-01")
        with self.assertRaisesRegex(ValueError, "color code"):
            color("green")


class Pictures(unittest.TestCase):
    def test_strokes_climb_in_a_good_year_and_never_hide(self):
        turning = {**GOOD, "revenue": [100] * 8, "net_income": [10] * 4 + [-10, 10, -10, 10]}
        for seed in range(50):
            good, turns = (strokes.line(year(**n), np.random.default_rng(seed)) for n in (GOOD, turning))
            self.assertTrue(all(np.sin(m[1]) < 0 for m in good))
            heights = sorted(m[0][1] + np.sin(m[1]) * m[3] / 2 for m in turns)
            self.assertGreater(min(np.diff(heights)), turns[0][4] / 2)

    def test_same_numbers_same_picture(self):
        for style in STYLES:
            a, b = (np.asarray(still(TEMPLATE, "7A4FE0", style, 120)) for _ in range(2))
            self.assertEqual(a.shape, (120, 120, 3))
            self.assertTrue((a == b).all(), style)
            self.assertGreater(a.std(), 5, style)

    def test_extremes_still_draw(self):
        for revenue, net in (([1] * 4 + [900] * 4, [900] * 8), ([900] * 4 + [1] * 4, [-9000] * 8)):
            text = "revenue,net_income,customers\n" + "\n".join(f"{r},{n},{c}" for r, n, c in zip(revenue, net, [1] * 7 + [500]))
            for style in STYLES:
                self.assertGreater(np.asarray(still(text, "000000", style, 120)).std(), 0, style)
