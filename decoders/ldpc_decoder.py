import numpy as np

from encoders.ldpc_code import _gf2_eliminate


def _gf2_rank(H: np.ndarray) -> int:
    """Вычисляет ранг проверочной матрицы над GF(2)."""
    return len(_gf2_eliminate(H)[1])


def ldpc_siso_decode(
    apriori_llr: np.ndarray, H: np.ndarray, max_iter: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Декодирует регулярный LDPC-код методом Log-SPA.

    Внешний формат LLR: log(P(b=1)/P(b=0)). Возвращает внешние LLR
    кодовых битов и апостериорные LLR систематических информационных битов.
    """
    H = np.asarray(H)
    apriori_llr = np.asarray(apriori_llr, dtype=float)
    if H.ndim != 2 or not H.size or not np.all((H == 0) | (H == 1)):
        raise ValueError("H должна быть непустой двоичной матрицей.")
    M, N = H.shape
    if apriori_llr.shape != (N,) or not np.all(np.isfinite(apriori_llr)):
        raise ValueError("Ожидаются N конечных априорных LLR.")
    if max_iter < 1:
        raise ValueError("Число итераций должно быть положительным.")
    d_c = int(H[0].sum())
    d_v = int(H[:, 0].sum())
    if d_c < 2 or d_v < 1 or not (
        np.all(H.sum(axis=1) == d_c) and np.all(H.sum(axis=0) == d_v)
    ):
        raise ValueError("Декодер поддерживает регулярные LDPC-коды.")

    _, cols = np.nonzero(H)
    E = cols.size
    vn_sort_idx = np.argsort(cols, kind="stable")
    inv_vn_sort_idx = np.empty_like(vn_sort_idx)
    inv_vn_sort_idx[vn_sort_idx] = np.arange(E)

    # Внутренний формат SPA: log(P(b=0)/P(b=1)).
    prior = -apriori_llr
    msg_v2c = prior[cols].copy()
    total_sum = prior.copy()

    for _ in range(max_iter):
        t = np.tanh(msg_v2c.reshape(M, d_c) / 2.0)
        # Исключающие произведения без деления на ноль.
        prefix = np.ones_like(t)
        suffix = np.ones_like(t)
        prefix[:, 1:] = np.cumprod(t[:, :-1], axis=1)
        suffix[:, :-1] = np.cumprod(t[:, :0:-1], axis=1)[:, ::-1]
        val = np.clip(prefix * suffix, -1 + 1e-15, 1 - 1e-15)
        msg_c2v = (2.0 * np.arctanh(val)).ravel()

        msg_c2v_by_vn = msg_c2v[vn_sort_idx].reshape(N, d_v)
        total_sum = prior + msg_c2v_by_vn.sum(axis=1)
        u_hat = (total_sum < 0).astype(int)
        if not np.any((H @ u_hat) % 2):
            break

        msg_v2c_by_vn = total_sum[:, None] - msg_c2v_by_vn
        msg_v2c = msg_v2c_by_vn.ravel()[inv_vn_sort_idx]

    llr_posteriori = -total_sum
    K = N - _gf2_rank(H)
    return llr_posteriori - apriori_llr, llr_posteriori[:K]
