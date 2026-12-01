"""Проверки адаптированных эквалайзеров команды."""

import unittest
from itertools import product
import numpy as np
from scipy.special import logsumexp

from equalizers import (bcjr_equalizer, mmse_siso_equalizer, mmse_sic_equalizer,
                        map_equalize, mmse_equalize, turbo_decode)
from equalizers.common import channel_matrix
from exit_analysis.equalizer_exit import measure_equalizer_exit_curve
from main import build_transmitter, run_experiments
from modulation.bpsk import bpsk_modulate


class TeamTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_map_enumeration(self):
        for n, memory in ((1, 3), (6, 0), (6, 3)):
            h = self.rng.normal(size=(n+memory, memory+1)) + 1j*self.rng.normal(size=(n+memory, memory+1))
            y = self.rng.normal(size=n+memory) + 1j*self.rng.normal(size=n+memory)
            a = self.rng.normal(size=n)
            x = 2*np.array(list(product([0, 1], repeat=n)))-1
            H = channel_matrix(h, n).toarray()
            w = -np.sum(abs(y[:, None]-H@x.T)**2, axis=0)/0.8+x@a/2
            expected = np.array([logsumexp(w[x[:, k]==1])-logsumexp(w[x[:, k]==-1]) for k in range(n)])
            ext, app = bcjr_equalizer(y, h, 0.4, a)
            np.testing.assert_allclose(app, expected, atol=1e-10)
            np.testing.assert_allclose(ext, map_equalize(y, h, 0.4, a)[0], atol=1e-10)

    def test_local_mmse_direct(self):
        n, memory = 10, 3
        h = self.rng.normal(size=(n+memory, memory+1)) + 1j*self.rng.normal(size=(n+memory, memory+1))
        y = self.rng.normal(size=n+memory) + 1j*self.rng.normal(size=n+memory)
        a = self.rng.normal(size=n)
        H = channel_matrix(h, n).toarray()
        for left, right, method in ((0, memory, mmse_siso_equalizer),
                                    (2*memory+2, memory+2, mmse_sic_equalizer)):
            expected = []
            for k in range(n):
                rows = np.arange(max(0, k-left), min(y.size, k+right+1))
                M = np.vstack((H[rows].real, H[rows].imag))
                obs = np.r_[y[rows].real, y[rows].imag]
                m = np.tanh(a/2)
                v = 1-m*m
                m[k] = v[k] = 0
                C = (M*v)@M.T + 0.4*np.eye(obs.size)
                expected.append(2*M[:, k] @ np.linalg.solve(C, obs-M@m))
            ext, app = method(y, h, 0.4, a)
            np.testing.assert_allclose(ext, expected, atol=1e-10)
            np.testing.assert_allclose(app, ext+a)
        ext, _ = mmse_sic_equalizer(y, h, 0.4, a, N1=n+memory, N2=n+memory)
        np.testing.assert_allclose(ext, mmse_equalize(y, h, 0.4, a)[0], atol=1e-10)

    def test_own_prior_and_awgn(self):
        y = self.rng.normal(size=12) + 1j*self.rng.normal(size=12)
        a = self.rng.normal(size=12)
        h = np.array([0.6+0.9j])
        for method in (bcjr_equalizer, mmse_siso_equalizer, mmse_sic_equalizer):
            ext, app = method(y, h, 0.5, a)
            np.testing.assert_allclose(ext, 2*(np.conj(h[0])*y).real/0.5, atol=1e-10)
            np.testing.assert_allclose(app, ext+a)
            a1 = a.copy(); a1[5] += 12
            taps = np.array([0.4, 0.8, 0.4])
            e1, _ = method(y, taps, 0.5, a[:10])
            e2, _ = method(y, taps, 0.5, a1[:10])
            self.assertAlmostEqual(e1[5], e2[5], places=9)

    def test_turbo_and_exit(self):
        bits = self.rng.integers(0, 2, 60)
        h = np.array([0.407, 0.815, 0.407])
        for code in ("conv", "ldpc"):
            _, interleaved, interleaver, data = build_transmitter(bits, code, 42)
            y = np.convolve(bpsk_modulate(interleaved), h)
            for method in ("map_team", "mmse_local", "mmse_window"):
                history = turbo_decode(y, h, 0.01, interleaver, data, code, method, 3, bits.size)
                np.testing.assert_array_equal(history[-1]["decoded_bits"], bits)
                np.testing.assert_array_equal(history[1]["equalizer_prior"], history[0]["decoder_ext"])
                _, ie = measure_equalizer_exit_curve(interleaved, y, h, 0.1, method, [0, 0.5])
                self.assertTrue(np.all(np.isfinite(ie)))

    def test_all_channels(self):
        results, *_ = run_experiments("conv", "all", "compare_team", 8, 24, 42, 2)
        self.assertEqual(len(results), 42)
        self.assertTrue(all(np.all(np.isfinite(r["ber"])) for r in results))


if __name__ == "__main__":
    unittest.main()
