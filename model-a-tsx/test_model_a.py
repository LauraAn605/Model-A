"""Regression checks for the historical December 29 forecast."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import model_a as model


class TestModelA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = model.run()
        cls.rows = {r["ticker"]: r for r in cls.result["forecasts"]}

    def test_original_decision(self):
        self.assertEqual(self.result["training_samples"], 600)
        self.assertEqual(self.result["simulated_pick"], "CASH")
        self.assertEqual(
            list(self.rows),
            ["AMZN", "MSFT", "AAPL", "GOOG", "ORAC", "NVDA", "TSLA", "AMD"],
        )
        self.assertLess(max(r["net_return"] for r in self.rows.values()), 0)
        self.assertAlmostEqual(self.rows["AMZN"]["close_return"], 0.0000278, places=7)

    def test_intraday(self):
        nvda = self.rows["NVDA"]
        self.assertAlmostEqual(
            nvda["targets"]["1.0"]["probability"], 0.5277561, places=6
        )
        self.assertAlmostEqual(nvda["expected_high_return"], 0.015846, places=6)
        self.assertAlmostEqual(
            self.rows["AMD"]["expected_low_return"], -0.0181712, places=6
        )

    def test_walk_forward(self):
        stats = self.result["backtest"]
        self.assertEqual(
            (stats["days"], stats["predictions"], stats["direction_correct"]),
            (60, 480, 226),
        )
        self.assertEqual((stats["trades"], stats["profitable"]), (31, 14))
        self.assertAlmostEqual(stats["pnl_cad_fixed_1000"], -138.0349973, places=6)
        self.assertAlmostEqual(stats["close_mae_pp"], 1.856485588, places=7)

    def test_future_bars_excluded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "extended.csv"
            path.write_text(
                model.SAMPLE.read_text() + "2026-12-29,NVDA,1,1000,1,950,1\n"
            )
            self.assertEqual(
                model.run(path, news=model.historical_example()), self.result
            )

    def test_cent_rounding(self):
        self.assertAlmostEqual(12.38 * (1 + model.threshold(12.38, 1.0)), 12.51)

    def test_incomplete_session_rejected(self):
        with self.assertRaises(ValueError):
            model.run(cutoff="2026-12-25")

    def test_x12_window_and_forecasts(self):
        bars = model.read_history(model.SAMPLE, "2026-12-24")
        for ticker, row in self.rows.items():
            last = bars[ticker][-20:]
            self.assertAlmostEqual(
                row["X12_distance"], max(b[2] for b in last) / last[-1][4] - 1
            )
        nvda = self.rows["NVDA"]
        self.assertAlmostEqual(nvda["X12_high_return"], 0.0160640362)
        self.assertNotEqual(nvda["X12_close_return"], nvda["close_return"])
        self.assertNotEqual(
            nvda["targets"]["1.0"]["X12_probability"],
            nvda["targets"]["1.0"]["probability"],
        )
        self.assertAlmostEqual(
            self.result["X12_backtest"]["pnl_cad_fixed_1000"], -151.76211739
        )
        self.assertEqual(self.result["X12_backtest"]["predictions"], 480)

    def test_x13_material_checked_and_unknown(self):
        review = model.historical_example()
        review["checked"].append("GOOG")
        review["events"] *= 2
        news = model.review_news("2026-12-24", review, model.WIDE)
        self.assertEqual(news["NVDA"]["flag"], 1)
        self.assertEqual(len(news["AMD"]["events"]), 1)
        self.assertEqual(news["GOOG"]["flag"], 0)
        self.assertIsNone(news["TSLA"]["flag"])

    def test_x13_pretrade_cutoff(self):
        for timestamp in ["2026-12-24T13:00", "2026-12-25T17:01", "2026-12-29T09:31"]:
            review = model.historical_example()
            review["events"][0]["published_et"] = timestamp
            with self.assertRaises(ValueError):
                model.review_news("2026-12-24", review, model.WIDE)
        review = model.historical_example()
        review["reviewed_through_et"] = "2026-12-29T09:30"
        with self.assertRaises(ValueError):
            model.review_news("2026-12-24", review, model.WIDE)

    def test_x13_no_assumed_weight(self):
        empty = model.run(news=[])
        self.assertIsNone(self.rows["AMD"]["X13_weight"])
        self.assertEqual(self.rows["AMD"]["X13_flag"], 1)
        self.assertEqual(empty["X12_backtest"], self.result["X12_backtest"])
        for row in empty["forecasts"]:
            self.assertIsNone(row["X13_flag"])
            original = self.rows[row["ticker"]]
            for key in (
                "close_return",
                "X12_close_return",
                "targets",
                "X12_upper_return",
            ):
                self.assertEqual(row[key], original[key])

    def test_default_report(self):
        import contextlib
        import io
        from unittest.mock import patch

        output = io.StringIO()
        with patch("sys.argv", ["model_a.py"]), contextlib.redirect_stdout(output):
            model.legacy_main()
        for label in [
            "X1-X11",
            "X12 |",
            "X13 |",
            "NVDA 1 material update",
            "TSLA NA",
            "priced_in",
            "question",
            "X1-X12",
        ]:
            self.assertIn(label, output.getvalue())
