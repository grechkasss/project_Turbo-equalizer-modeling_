"""Проверки статистической кампании."""

import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ber_bler_snr import campaign, plot_results


class CampaignTests(unittest.TestCase):
    def test_error_counts(self):
        # В двух кадрах соответственно 1 и 3 ошибочных бита; вторая итерация без ошибок.
        rng = np.random.default_rng(np.random.SeedSequence([42, 0, 0]))
        responses = []
        for n_errors in (1, 3):
            info = rng.integers(0, 2, 6)
            rng.integers(2**32)  # seed перемежителя
            rng.integers(2**32)  # seed канала
            rng.integers(2**32)  # seed шума
            incorrect = info.copy()
            incorrect[:n_errors] ^= 1
            responses.append([{"decoded_bits": incorrect}, {"decoded_bits": info}])
        with patch("ber_bler_snr.turbo_decode", side_effect=responses):
            rows = next(campaign("conv", "awgn", "mmse", [2], 6, 2, 2, 42))
        self.assertEqual(rows[0]["bit_errors"], 4)
        self.assertEqual(rows[0]["block_errors"], 2)
        self.assertAlmostEqual(rows[0]["ber"], 4 / 12)
        self.assertEqual(rows[0]["bler"], 1)
        self.assertEqual(rows[1]["ber"], 0)
        self.assertEqual(rows[1]["bler"], 0)

    def test_both_codes_all_channels(self):
        batches = list(campaign("both", "all", "compare", [4, 8], 12, 2, 2, 42))
        self.assertEqual(len(batches), 4)
        for rows in batches:
            self.assertEqual(len({r["channel"] for r in rows}), 8)
            self.assertEqual(len(rows), 34)
            for row in rows:
                self.assertEqual(row["frames"], 2)
                self.assertEqual(row["total_bits"], 24)
                self.assertEqual(row["ber"], row["bit_errors"] / 24)
                self.assertEqual(row["bler"], row["block_errors"] / 2)
                self.assertLessEqual(row["block_errors"], row["bit_errors"])
                if row["channel"] in ("TDL-A", "TDL-B", "TDL-D"):
                    self.assertNotEqual(row["method"], "map")

    def test_reproducibility_and_plots(self):
        args = ("conv", "Proakis C", "compare", [0, 8], 12, 2, 2, 42)
        rows = [r for batch in campaign(*args) for r in batch]
        again = [r for batch in campaign(*args) for r in batch]
        for a, b in zip(rows, again):
            self.assertEqual({k: v for k, v in a.items() if not k.startswith("seconds")},
                             {k: v for k, v in b.items() if not k.startswith("seconds")})
        with tempfile.TemporaryDirectory() as output, warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            paths = plot_results(rows, output, 2)
            self.assertEqual(len(paths), 2)
            self.assertTrue(all(Path(path).stat().st_size > 0 for path in paths))
            self.assertEqual(plt.rcParams["font.size"], 14)


if __name__ == "__main__":
    unittest.main()
