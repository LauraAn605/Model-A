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
            self.assertEqual(model.run(path), self.result)

    def test_cent_rounding(self):
        self.assertAlmostEqual(12.38 * (1 + model.threshold(12.38, 1.0)), 12.51)

    def test_incomplete_session_rejected(self):
        with self.assertRaises(ValueError):
            model.run(cutoff="2026-12-25")
