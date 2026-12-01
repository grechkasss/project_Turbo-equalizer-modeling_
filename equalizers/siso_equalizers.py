"""MAP/BCJR и оконный MMSE-SIC на основе реализаций команды."""

import numpy as np

from .common import prepare_inputs
from .map_bcjr import MAX_MEMORY
from .siso_mmse_equalizer import _window_equalize


def bcjr_equalizer(y, h, sigma2, La=None):
    """Log-MAP на решётке канала, возвращает (L_ext, L_app).

    В отличие от исходного варианта команды, учитывает нулевое дополнение
    и полный хвост свёртки, комплексные и изменяющиеся отводы, L=0.
    Соглашение проекта: x=2b-1, LLR=ln(P(1)/P(0)).
    """
    y, h, a = prepare_inputs(y, h, sigma2, La)
    n, memory = a.size, h.shape[1] - 1
    if memory > MAX_MEMORY:
        raise ValueError(f"MAP: память {memory} превышает предел {MAX_MEMORY}.")
    if memory == 0:
        ext = 2 * (h[:, 0].conj() * y).real / sigma2
        return ext, ext + a
    states = np.arange(2**memory)
    symbols = np.array([-1., 1.])
    past = 2 * ((states[:, None] >> np.arange(memory)) & 1) - 1
    nxt = ((states[:, None] << 1) | np.arange(2)) & (states.size - 1)
    prediction = np.empty((n, states.size, 2), complex)
    for k in range(n):
        active = min(k, memory)
        prediction[k] = (past[:, :active] @ h[k, 1:active+1])[:, None] + h[k, 0] * symbols
    obs = -np.abs(y[:n, None, None] - prediction)**2 / (2*sigma2)
    logpa = np.stack((-np.logaddexp(0., a), -np.logaddexp(0., -a)), axis=1)
    gamma = obs + logpa[:, None, :]
    b_in = states & 1
    p0, p1 = states >> 1, (states >> 1) | (states.size >> 1)
    alpha = np.full((n+1, states.size), -np.inf)
    alpha[0, 0] = 0.
    for k in range(n):
        metric = np.logaddexp(alpha[k, p0] + gamma[k, p0, b_in],
                              alpha[k, p1] + gamma[k, p1, b_in])
        alpha[k+1] = metric - metric.max()
    beta = np.zeros((n+1, states.size))
    for j in range(memory):
        count = min(n, memory-j)
        tail = past[:, :count] @ h[n+j, j+1:j+1+count]
        beta[n] -= np.abs(y[n+j] - tail)**2 / (2*sigma2)
    beta[n] -= beta[n].max()
    for k in range(n-1, -1, -1):
        metric = np.logaddexp(gamma[k, :, 0] + beta[k+1, nxt[:, 0]],
                              gamma[k, :, 1] + beta[k+1, nxt[:, 1]])
        beta[k] = metric - metric.max()
    ext = np.empty(n)
    for k in range(n):
        # Не включаем собственную априорную вероятность в выходной LLR.
        t0 = alpha[k] + obs[k, :, 0] + beta[k+1, nxt[:, 0]]
        t1 = alpha[k] + obs[k, :, 1] + beta[k+1, nxt[:, 1]]
        ext[k] = np.logaddexp.reduce(t1) - np.logaddexp.reduce(t0)
    return ext, ext + a


def mmse_sic_equalizer(y, h, sigma2, La=None, N1=None, N2=None):
    """Оконный MMSE-SIC [k-N1, k+N2], возвращает (L_ext, L_app).

    Использует ковариацию без целевого символа. Это эквивалентно
    фильтру команды с единичной дисперсией целевого символа и
    нормировкой 2*z/(1-mu), но без деления на малое 1-mu.
    """
    y, h, a = prepare_inputs(y, h, sigma2, La)
    memory = h.shape[1] - 1
    N1 = 2*memory + 2 if N1 is None else N1
    N2 = memory + 2 if N2 is None else N2
    if any(not isinstance(v, (int, np.integer)) or v < 0 for v in (N1, N2)):
        raise ValueError("N1 и N2 должны быть неотрицательными целыми числами.")
    return _window_equalize(y, h, sigma2, a, N1, N2)
