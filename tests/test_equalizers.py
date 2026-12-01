import unittest
from itertools import product

import numpy as np
from scipy.special import logsumexp

from channels.channel import apply_tdl_channel
from channels.tdl_profiles import TDL_PROFILES
from equalizers import map_equalize, mmse_equalize, turbo_decode
from equalizers.common import channel_matrix
from equalizers.turbo import select_equalizer
from exit_analysis.equalizer_exit import measure_equalizer_exit_curve, iteration_trajectory
from main import build_transmitter, run_experiments
from modulation.bpsk import bpsk_modulate


class EqualizerTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)

    def test_map_against_enumeration(self):
        for n, memory in ((1, 3), (6, 0), (6, 3)):
            h = self.rng.normal(size=(n+memory, memory+1)) + 1j*self.rng.normal(size=(n+memory, memory+1))
            H = channel_matrix(h, n).toarray()
            y = self.rng.normal(size=n+memory) + 1j*self.rng.normal(size=n+memory)
            a = self.rng.normal(size=n)
            x = 2*np.array(list(product([0, 1], repeat=n)))-1
            w = -np.sum(abs(y[:, None]-H@x.T)**2, axis=0)/0.8+x@a/2
            for max_log in (False, True):
                reduce = np.max if max_log else logsumexp
                expected = np.array([reduce(w[x[:, k]==1])-reduce(w[x[:, k]==-1]) for k in range(n)])
                ext, app = map_equalize(y, h, 0.4, a, max_log_map=max_log)
                np.testing.assert_allclose(app, expected, atol=1e-10)
                np.testing.assert_allclose(ext, expected-a, atol=1e-10)

    def test_mmse_against_direct_cavity(self):
        n, memory = 12, 4
        h = self.rng.normal(size=(n+memory, memory+1)) + 1j*self.rng.normal(size=(n+memory, memory+1))
        H = channel_matrix(h, n).toarray()
        M = np.vstack([H.real, H.imag])
        y = self.rng.normal(size=n+memory) + 1j*self.rng.normal(size=n+memory)
        yr = np.r_[y.real, y.imag]
        a = self.rng.normal(size=n)*2
        m, v = np.tanh(a/2), 1-np.tanh(a/2)**2
        expected = []
        for k in range(n):
            vv, mm = v.copy(), m.copy()
            vv[k] = mm[k] = 0
            C = (M*vv)@M.T + 0.4*np.eye(yr.size)
            expected.append(2*M[:, k]@np.linalg.solve(C, yr-M@mm))
        ext, app = mmse_equalize(y, h, 0.4, a)
        np.testing.assert_allclose(ext, expected, atol=1e-10)
        np.testing.assert_allclose(app, ext+a)

    def test_memoryless_complex(self):
        y = self.rng.normal(size=20) + 1j*self.rng.normal(size=20)
        h = np.array([0.6+0.9j])
        expected = 2*(np.conj(h[0])*y).real/0.5
        for method in (map_equalize, mmse_equalize):
            for a in (np.zeros(20), self.rng.normal(size=20)*8):
                ext, app = method(y, h, 0.5, a)
                np.testing.assert_allclose(ext, expected, atol=1e-8)
                np.testing.assert_allclose(app, ext+a)

    def test_extrinsic_excludes_own_prior(self):
        n = 20
        h = np.array([0.6, 0.9, 0.3])
        y = self.rng.normal(size=n+2)
        a = self.rng.normal(size=n)
        changed = a.copy()
        changed[7] += 12
        for method in (map_equalize, mmse_equalize):
            original, _ = method(y, h, 0.4, a)
            updated, _ = method(y, h, 0.4, changed)
            self.assertAlmostEqual(original[7], updated[7], places=7)
            self.assertGreater(np.max(np.abs(original-updated)), 1e-4)

    def test_tdl_coefficients(self):
        x = bpsk_modulate(self.rng.integers(0, 2, 60))
        for profile in TDL_PROFILES.values():
            kwargs = dict(sampling_rate=100e6, max_doppler=100, seed=42, **profile)
            y, taps = apply_tdl_channel(x, return_taps=True, **kwargs)
            np.testing.assert_allclose(y, channel_matrix(taps, x.size)@x, atol=1e-12)
            np.testing.assert_array_equal(y, apply_tdl_channel(x, **kwargs))
            ext, _ = mmse_equalize(y, taps, 0.03)
            self.assertTrue(np.all(np.isfinite(ext)))

    def test_turbo_both_codes(self):
        bits = self.rng.integers(0, 2, 60)
        h = np.array([0.407, 0.815, 0.407])
        for code in ("conv", "ldpc"):
            coded, interleaved, interleaver, data = build_transmitter(bits, code, 42)
            y = np.convolve(bpsk_modulate(interleaved), h)
            for method in ("map", "mmse"):
                history = turbo_decode(y, h, 0.01, interleaver, data, code, method, 3, bits.size)
                self.assertEqual(len(history), 3)
                self.assertTrue(np.array_equal(history[-1]["decoded_bits"], bits))
                np.testing.assert_array_equal(history[1]["equalizer_prior"], history[0]["decoder_ext"])
                self.assertEqual(iteration_trajectory(interleaved, history).shape, (7, 2))

    def test_exit_and_memory_limit(self):
        bits = self.rng.integers(0, 2, 60)
        y = bpsk_modulate(bits)
        for method in ("map", "mmse"):
            ia, ie = measure_equalizer_exit_curve(bits, y, [1.0], 0.3, method, [0, 0.5, 0.9])
            np.testing.assert_allclose(ie, ie[0], atol=1e-9)
        self.assertEqual(select_equalizer("auto", np.ones(31)), "mmse")
        with self.assertRaises(ValueError):
            map_equalize(np.ones(40), np.ones(31), 0.1)

    def test_compare_smoke(self):
        results, *_ = run_experiments("conv", "all", "compare", 8, 24, 42, 2)
        self.assertEqual(len(results), 21)
        self.assertTrue(all(np.all(np.isfinite(r["ber"])) for r in results))


if __name__ == "__main__":
    unittest.main()
