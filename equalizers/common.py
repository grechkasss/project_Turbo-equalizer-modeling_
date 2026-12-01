"""Общий интерфейс SISO-эквалайзеров для BPSK."""

import numpy as np
from scipy.sparse import csr_matrix


def prepare_inputs(received, channel, noise_variance, apriori_llr):
    """Проверяет модель y[t] = sum_l h[t,l] x[t-l] + w[t].

    channel: вектор постоянных отводов или матрица отводов по отсчётам.
    noise_variance: дисперсия каждой вещественной компоненты AWGN.
    За пределами кадра передаваемые символы равны нулю.
    """
    y = np.asarray(received, dtype=complex)
    h = np.asarray(channel, dtype=complex)
    if y.ndim != 1 or h.ndim not in (1, 2) or not h.size:
        raise ValueError("Некорректная форма сигнала или отводов канала.")
    if h.ndim == 1:
        h = np.broadcast_to(h, (y.size, h.size))
    if h.shape[0] != y.size:
        raise ValueError("Число строк канала должно совпадать с длиной сигнала.")
    n = y.size - h.shape[1] + 1
    if n < 1:
        raise ValueError("Ожидается полный сигнал длиной N + L.")
    a = np.zeros(n) if apriori_llr is None else np.asarray(apriori_llr, dtype=float)
    if a.shape != (n,) or not np.all(np.isfinite(a)):
        raise ValueError("Ожидается N конечных априорных LLR.")
    if not np.all(np.isfinite(y)) or not np.all(np.isfinite(h)):
        raise ValueError("Сигнал и коэффициенты должны быть конечными.")
    if not np.isfinite(noise_variance) or noise_variance <= 0:
        raise ValueError("Дисперсия шума должна быть конечной и положительной.")
    return y, h, a


def channel_matrix(h, n):
    """Разреженная матрица полного линейного канала."""
    t, lag = np.indices(h.shape)
    k = t - lag
    valid = (k >= 0) & (k < n) & (h != 0)
    return csr_matrix((h[valid], (t[valid], k[valid])), shape=(h.shape[0], n))
