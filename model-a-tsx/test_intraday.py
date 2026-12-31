import unittest

import numpy as np

import intraday as m


class IntradayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = m.run()
        cls.b = m.load(m.DATA, cls.r["as_of"])

    def test_watchlist(self):
        self.assertEqual(self.r["watchlist"], m.CORE + ["PLTR", "MU", "AVGO", "TSLA"])
        self.assertEqual(self.r["screen"]["PLTR"]["hits"], 45)

    def test_screen_uses_past_only(self):
        cutoff = "2026-12-01"
        short = {s: [r for r in rows if r[0] < cutoff] for s, rows in self.b.items()}
        self.assertEqual(m.screen(short), m.screen(self.b, cutoff))

    def test_short_history(self):
        a = self.r["forecasts"]["ANTH"]
        self.assertEqual(a["training_rows"], 7)
        self.assertEqual(set(a["X1-X12"]["fit_by_target"].values()), {"shared"})
        self.assertIsNone(a["X1-X12"]["forecast"]["p90"])

    def test_target_and_fallback(self):
        r = np.zeros(16)
        r[15] = 12.38
        r[12] = -0.02
        r[13] = 0.01
        self.assertAlmostEqual(m.exit_return(r), 0.98 * 0.999 - 1)
        r[13] = 0.012
        self.assertAlmostEqual(m.exit_return(r), 12.51 / 12.38 * 0.999 - 1)

    def test_equations(self):
        data = m.panels(self.b)
        for s, info in self.r["forecasts"].items():
            for n in (11, 12):
                out = info[f"X1-X{n}"]
                f = out["individual_formula"]
                z = np.clip((data[s]["next"][:n] - f["mean"]) / f["scale"], -3, 3)
                h, l, c = np.array(f["weights"]) @ z + f["intercept"]
                for k, v in zip(("high", "low", "close"), (max(0, h), min(0, l), c)):
                    self.assertAlmostEqual(out["individual"][k], v)

    def test_selection_and_backtest(self):
        self.assertEqual(
            self.r["forecasts"]["NVDA"]["X1-X12"]["fit_by_target"]["high"], "individual"
        )
        self.assertEqual(
            self.r["forecasts"]["NVDA"]["X1-X12"]["fit_by_target"]["touch"], "shared"
        )
        self.assertEqual(self.r["paper"]["X1-X12"]["net_per_1000_cad"]["1%"], -361.23)

    def test_risk_gate(self):
        self.assertTrue(m.assess(0.8, 0.25, -0.01)["eligible"])
        self.assertFalse(m.assess(0.8, 0.251, -0.01)["eligible"])
        self.assertFalse(m.assess(0.8, 0.01, -0.05)["eligible"])
        self.assertFalse(m.assess(0.8, 0.01, None)["eligible"])
        self.assertFalse(m.assess(0.5, 0.01, -0.009)["eligible"])

    def test_risk_accounting(self):
        for key, expected in [("X1-X11", 1), ("X1-X12", 3)]:
            paper = self.r["paper"][key]
            r = paper["risk_filter"]
            self.assertEqual(r["baseline"]["net_cad"], paper["net_per_1000_cad"]["1%"])
            self.assertEqual(r["trades"], expected)
            self.assertEqual(r["trades"] + r["cash_days"], 60)
            self.assertEqual(r["next"]["action"], "CASH")
            for day, t in zip(r["ledger"], paper["trades"]):
                self.assertEqual(day["candidate"], t[1])
                self.assertEqual(
                    day["filtered_return"], t[4] if day["eligible"] else 0.0
                )

    def test_same_day_labels_excluded(self):
        panel = m.panels(self.b)["NVDA"]
        train = np.array(list(panel.values())[:-2])
        test = np.array(list(panel.values())[-2])[None, :]
        before = m.risk_fit(train, test, 12)
        test[:, 12:] = 123.0
        self.assertEqual(m.risk_fit(train, test, 12), before)

    def test_no_observed_misses(self):
        train = np.zeros((30, 16))
        train[:, 15] = 100
        train[:, 13] = 0.02
        self.assertIsNone(m.risk_fit(train, train[:1], 11)[0][1])
