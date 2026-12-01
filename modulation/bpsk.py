import numpy as np


def generate_bits(n_bits, seed=None):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 2, n_bits)


def bpsk_modulate(bits):
    return 2 * bits - 1


def bpsk_demodulate(signal):
    return (signal.real >= 0).astype(int)
