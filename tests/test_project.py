import unittest
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from channels.channel import apply_proakis_channel, apply_tdl_channel, get_proakis_channels
from channels.tdl_profiles import TDL_PROFILES
from decoders.ldpc_decoder import ldpc_siso_decode
from decoders.siso_decoder import siso_decode
from encoders.conv_code import conv_encode, generate_trellis
from encoders.ldpc_code import generate_regular_h_matrix, ldpc_encode, make_systematic
from equalizers.baseline import make_channel_llr
from exit_analysis.decoder_exit import calculate_mutual_information, measure_decoder_exit_curve
from modulation.bpsk import bpsk_demodulate, bpsk_modulate
from modulation.interleaver import RandomInterleaver
from utils.plot_style import configure_plot_style
from main import build_transmitter, decode_received


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.bits = self.rng.integers(0, 2, 60)

    def test_bpsk_and_interleaving(self):
        interleaver = RandomInterleaver(self.bits.size)
        self.assertTrue(np.array_equal(self.bits, interleaver.deinterleave(interleaver.interleave(self.bits))))
        self.assertTrue(np.array_equal(self.bits, bpsk_demodulate(bpsk_modulate(self.bits))))

    def test_conv_decoder(self):
        coded = conv_encode(self.bits)
        self.assertEqual(coded.size, 2 * (self.bits.size + 6))
        for max_log in (False, True):
            ext, app = siso_decode(12.0 * bpsk_modulate(coded), generate_trellis(), max_log)
            self.assertEqual(ext.size, coded.size)
            self.assertTrue(np.array_equal(app > 0, self.bits))

    def test_ldpc_matrix_and_decoder(self):
        H = generate_regular_h_matrix(1200, 3, 6, seed=42)
        self.assertTrue(np.array_equal(H, generate_regular_h_matrix(1200, 3, 6, seed=42)))
        self.assertTrue(np.all(H.sum(axis=0) == 3))
        self.assertTrue(np.all(H.sum(axis=1) == 6))
        G = make_systematic(H)
        self.assertFalse(np.any((H @ G.T) % 2))
        u = self.rng.integers(0, 2, G.shape[0])
        coded = ldpc_encode(u, G)
        ext, app = ldpc_siso_decode(12.0 * bpsk_modulate(coded), H)
        self.assertTrue(np.array_equal(app > 0, u))
        self.assertTrue(np.all(ext * bpsk_modulate(coded) > 0))

    def test_ldpc_parity_sign(self):
        H = np.array([[1, 1, 1]])
        ext, app = ldpc_siso_decode(np.array([10.0, -10.0, 0.0]), H, max_iter=1)
        self.assertGreater(ext[2], 0)
        self.assertEqual(app.size, 2)

    def test_control_channel(self):
        for code in ("conv", "ldpc"):
            coded, interleaved, interleaver, decoder_data = build_transmitter(self.bits, code, 42)
            received = apply_proakis_channel(bpsk_modulate(interleaved), [1.0])
            llr = make_channel_llr(received, 0.1, coded.size)
            decoded, _, _ = decode_received(llr, interleaver, code, decoder_data)
            self.assertTrue(np.array_equal(decoded[:self.bits.size], self.bits))

    def test_channels(self):
        signal = bpsk_modulate(self.bits)
        for taps in get_proakis_channels().values():
            self.assertEqual(apply_proakis_channel(signal, taps).size, signal.size + taps.size - 1)
        for profile in TDL_PROFILES.values():
            y = apply_tdl_channel(signal, sampling_rate=100e6, max_doppler=100, seed=42, **profile)
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertEqual(y.size, signal.size + round(profile["delays"].max() * 100e6))

    def test_exit(self):
        self.assertAlmostEqual(calculate_mutual_information(self.bits, np.zeros(self.bits.size)), 0.0)
        self.assertGreater(calculate_mutual_information(self.bits, 20 * bpsk_modulate(self.bits)), 0.99)
        for code in ("conv", "ldpc"):
            coded, _, _, decoder_data = build_transmitter(self.bits, code, 42)
            ia, ie = measure_decoder_exit_curve(coded, decoder_data, code_type=code, mi_values=[0, 0.5, 0.9])
            self.assertEqual(ia.shape, ie.shape)
            self.assertTrue(np.all((ie >= 0) & (ie <= 1)))

    def test_plot_sizes(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            configure_plot_style()
        fig, ax = plt.subplots()
        ax.plot([0, 1], label="BER")
        ax.set(title="График", xlabel="SNR", ylabel="BER")
        ax.legend()
        fig.canvas.draw()
        for text in [ax.title, ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels(), *ax.get_legend().get_texts()]:
            self.assertEqual(text.get_fontsize(), 14)
        plt.close(fig)


if __name__ == "__main__":
    unittest.main()
