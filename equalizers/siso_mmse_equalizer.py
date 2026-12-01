"""Локальный MMSE-SIC на основе реализации команды проекта."""

import numpy as np

from .common import prepare_inputs


def build_local_channel_matrix(rows, cols, h):
    """Фрагмент матрицы канала для выбранных наблюдений и символов."""
    h = np.asarray(h)
    delays = rows[:, None] - cols[None, :]
    valid = (delays >= 0) & (delays < h.shape[-1])
    safe = np.clip(delays, 0, h.shape[-1] - 1)
    values = h[safe] if h.ndim == 1 else h[rows[:, None], safe]
    return np.where(valid, values, 0)


def _window_equalize(y, h, variance, a, n_before, n_after):
    """Внешние LLR с исключением целевого символа из ковариации."""
    n, memory = a.size, h.shape[1] - 1
    means = np.tanh(a / 2)
    variances = 1 - means**2
    ext = np.empty(n)
    for k in range(n):
        rows = np.arange(max(0, k - n_before), min(y.size, k + n_after + 1))
        cols = np.arange(max(0, rows[0] - memory), min(n, rows[-1] + 1))
        matrix = build_local_channel_matrix(rows, cols, h)
        # BPSK вещественна; используем обе компоненты комплексного наблюдения.
        matrix = np.vstack((matrix.real, matrix.imag))
        obs = np.r_[y[rows].real, y[rows].imag]
        other = cols != k
        interference = matrix[:, other]
        residual = obs - interference @ means[cols[other]]
        covariance = (interference * variances[cols[other]]) @ interference.T
        covariance += variance * np.eye(obs.size)
        target = matrix[:, ~other].ravel()
        ext[k] = 2 * target @ np.linalg.solve(covariance, residual)
    return ext, ext + a


def mmse_siso_equalizer(y, h, noise_var, apriori_llr=None):
    """Локальное окно [k, k+L]; возвращает (L_ext, L_app).

    BPSK x=2b-1, LLR=ln(P(1)/P(0)); полный кадр с хвостом свёртки.
    noise_var — дисперсия каждой вещественной компоненты AWGN.
    """
    y, h, a = prepare_inputs(y, h, noise_var, apriori_llr)
    return _window_equalize(y, h, noise_var, a, 0, h.shape[1] - 1)
