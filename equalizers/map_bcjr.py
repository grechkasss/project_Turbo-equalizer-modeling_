"""SISO MAP-эквалайзер канала на основе Log-MAP/Max-Log-MAP."""

import numpy as np
from scipy.special import logsumexp

from .common import prepare_inputs

MAX_MEMORY = 10


def map_equalize(received, channel, noise_variance, apriori_llr=None,
                 max_log_map=False, max_memory=MAX_MEMORY):
    """Возвращает (L_ext, L_app) в порядке переданных BPSK-символов.

    L = log(P(b=1)/P(b=0)); x = 2b-1. Используются все N+L отсчётов,
    включая хвост канала. Начальное и конечное дополнение символами 0
    не является дополнением битами 0. Поддерживается известный h[t,l].
    """
    y, h, a = prepare_inputs(received, channel, noise_variance, apriori_llr)
    n, memory = a.size, h.shape[1] - 1
    if memory > max_memory:
        raise ValueError(f"MAP: память {memory} превышает предел {max_memory}; используйте MMSE.")
    if not 0 <= max_memory <= 16:
        raise ValueError("max_memory должен находиться в диапазоне 0..16.")
    states = np.arange(1 << memory)
    symbols = 2 * np.arange(2) - 1
    past = 2 * ((states[:, None] >> np.arange(memory)) & 1) - 1
    next_state = ((states[:, None] << 1) | np.arange(2)) & (states.size - 1)
    # Две входящие ветви для каждого состояния (включая случай L=0).
    order = np.argsort(next_state.ravel(), kind="stable").reshape(-1, 2)
    prev_state, prev_bit = order // 2, order % 2
    reduce = np.max if max_log_map else logsumexp

    predicted = np.zeros((n, states.size, 2), dtype=complex)
    for t in range(n):
        active = min(t, memory)
        isi = past[:, :active] @ h[t, 1:active + 1]
        predicted[t] = isi[:, None] + h[t, 0] * symbols
    observation = -np.abs(y[:n, None, None] - predicted) ** 2 / (2 * noise_variance)
    gamma = observation + a[:, None, None] * symbols / 2
    alpha = np.full((n + 1, states.size), -np.inf)
    alpha[0, 0] = 0.0
    for t in range(n):
        alpha[t + 1] = reduce(alpha[t, prev_state] + gamma[t, prev_state, prev_bit], axis=1)
        alpha[t + 1] -= np.max(alpha[t + 1])

    # Вероятность наблюдения хвоста при каждом конечном состоянии.
    tail_metric = np.zeros(states.size)
    for j in range(memory):
        count = min(n, memory - j)
        tail_prediction = past[:, :count] @ h[n + j, j + 1:j + 1 + count]
        tail_metric -= np.abs(y[n + j] - tail_prediction) ** 2 / (2 * noise_variance)
    beta = tail_metric - np.max(tail_metric)
    ext = np.empty(n)
    for t in range(n - 1, -1, -1):
        # Исключаем собственную априорную метрику до расчёта L_ext.
        joint = alpha[t, :, None] + observation[t] + beta[next_state]
        ext[t] = reduce(joint[:, 1]) - reduce(joint[:, 0])
        beta = reduce(gamma[t] + beta[next_state], axis=1)
        beta -= np.max(beta)
    return ext, ext + a
