import unittest

import numpy as np

import profit
import timed


class ProfitTests(unittest.TestCase):
    def test_payoff_replay(self):
        result = profit.run()
        self.assertEqual(result["selected_target_pct"], 2)
        self.assertFalse(result["passes_cost_stress"])
        self.assertEqual(result["paper_action"], "CASH")
        y = result["results"][2]["annual"]["2026"]
        self.assertEqual(
            (y["net_cad"], y["extra_10bp_cad"], y["trades"]), (75.22, -0.78, 76)
        )

    def test_decision_ignores_labels(self):
        train = np.ones((10, 13))
        row = np.ones((1, 16))
        before = profit.decide(train, row, ["AMD"], ["AMD"])
        row[:, 12:] = -100
        self.assertEqual(before, profit.decide(train, row, ["AMD"], ["AMD"]))
        self.assertEqual(profit.decide(-train, row, ["AMD"], ["AMD"]), (None, None))

    def test_same_bar_stop_first_and_gap(self):
        rows = {"10:05": (10.0, 10.5, 9.0, 10.0, 500)}
        self.assertEqual(timed.trade(rows, 10.0, 2)["reason"], "stop")
        rows = {
            "10:05": (10.0, 10.0, 10.0, 10.0, 500),
            "10:10": (9.0, 9.0, 8.0, 9.0, 500),
        }
        self.assertAlmostEqual(timed.trade(rows, 10.0, 2)["sell"], 8.99)

    def test_december_not_used_to_select(self):
        rows = [{"date": "2026-11-01", "net": 1.0, "reason": "target"}] * 15
        best, _ = timed.select(
            {
                "a": rows,
                "b": [dict(r, net=-1.0) for r in rows]
                + [dict(rows[0], date="2026-12-01", net=999.0)],
            }
        )
        self.assertEqual(best, "a")
