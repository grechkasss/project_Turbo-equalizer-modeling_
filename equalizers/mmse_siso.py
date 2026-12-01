"""Полно-блочный линейный MMSE-SISO с мягким подавлением МСИ."""

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded

from .common import channel_matrix, prepare_inputs


def _inverse_diagonal(chol):
    """Диагональ обратной матрицы по ленточному фактору Холецкого.

    Рекурсия выбранных элементов обратной матрицы: O(N L^2).
    Формат нижней ленты: chol[i-j, j] = L[i,j].
    """
    width, n = chol.shape[0] - 1, chol.shape[1]
    selected = np.zeros_like(chol)
    for i in range(n - 1, -1, -1):
        count = min(width, n - i - 1)
        if count:
            j = np.arange(i + 1, i + count + 1)
            weights = chol[1:count + 1, i] / chol[0, i]
            block = selected[np.abs(j[:, None] - j), np.minimum(j[:, None], j)]
            selected[1:count + 1, i] = -(weights @ block)
            selected[0, i] = 1 / chol[0, i] ** 2 - weights @ selected[1:count + 1, i]
        else:
            selected[0, i] = 1 / chol[0, i] ** 2
    return selected[0]


def mmse_equalize(received, channel, noise_variance, apriori_llr=None):
    """Возвращает (L_ext, L_app) для BPSK при известном канале.

    Комплексное наблюдение обрабатывается как вещественный вектор из
    действительных и мнимых частей. Внешний LLR вычисляется в гауссовском
    приближении остаточной МСИ, исключая собственный prior символа.
    """
    y, h, a = prepare_inputs(received, channel, noise_variance, apriori_llr)
    n = a.size
    matrix = channel_matrix(h, n)
    # Ограничение prior предотвращает потерю точности при v -> 0.
    m = np.tanh(np.clip(a, -20.0, 20.0) / 2)
    v = 1 - m * m
    root = np.sqrt(v)
    gram = (matrix.conjugate().T @ matrix).real / noise_variance
    z = (matrix.conjugate().T @ (y - matrix @ m)).real / noise_variance
    width = min(h.shape[1] - 1, n - 1)
    band = np.zeros((width + 1, n))
    for d in range(width + 1):
        band[d, :n-d] = gram.diagonal(-d) * root[d:] * root[:n-d]
    band[0] += 1
    chol = cholesky_banded(band, lower=True)
    diag = _inverse_diagonal(chol)
    r = cho_solve_banded((chol, True), root * z) / root
    # q = h_k^T C^-1 h_k; diag = 1 - v_k q.
    q = np.clip((1 - diag) / v, 0, gram.diagonal())
    ext = 2 * (r + q * m) / diag
    return ext, ext + a
