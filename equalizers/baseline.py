"""Контрольный приём без компенсации МСИ."""

import numpy as np


def make_channel_llr(received, noise_variance, n_symbols):
    if noise_variance <= 0:
        raise ValueError("Оценка дисперсии шума должна быть положительной.")

    # При BPSK: L = ln(P(b=1|y) / P(b=0|y)).
    # Здесь нет эквализации: влияние МСИ рассматривается как неисправленная помеха.
    useful_samples = received[:n_symbols].real
    llr = 2.0 * useful_samples / noise_variance

    return np.clip(llr, -50.0, 50.0)
