import numpy as np


def _gf2_eliminate(H: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Выполняет исключение Гаусса над GF(2) справа налево."""
    A = np.asarray(H)
    if A.ndim != 2 or not np.all((A == 0) | (A == 1)):
        raise ValueError("H должна быть двоичной матрицей.")
    A = A.astype(np.uint8, copy=True)
    m, n = A.shape
    r = m - 1
    pivots = []
    for c in range(n - 1, -1, -1):
        if r < 0:
            break
        candidates = np.flatnonzero(A[:r + 1, c])
        if not candidates.size:
            continue
        pivot = candidates[-1]
        A[[r, pivot]] = A[[pivot, r]]
        rows = np.flatnonzero(A[:, c])
        rows = rows[rows != r]
        A[rows] ^= A[r]
        pivots.append(c)
        r -= 1
    return A[r + 1:], pivots[::-1]


def make_systematic(H: np.ndarray) -> np.ndarray:
    """Строит G = [I | P] для H с независимой правой частью."""
    H_sys, pivots = _gf2_eliminate(H)
    n = H_sys.shape[1]
    rank = len(pivots)
    k = n - rank
    if rank == 0 or pivots != list(range(k, n)):
        raise ValueError("Правая часть H не образует независимый базис.")
    return np.hstack((np.eye(k, dtype=int), H_sys[:, :k].T))


def generate_regular_h_matrix(
    n_cols: int, d_v: int, d_c: int, seed: int | None = None
) -> np.ndarray:
    """Строит регулярную матрицу Галлагера с проверочными столбцами справа."""
    if not 0 < d_v < d_c or n_cols <= 0 or n_cols % d_c:
        raise ValueError("Требуются 0 < d_v < d_c и N, кратное d_c.")
    rng = np.random.default_rng(seed)
    block_rows = n_cols // d_c
    base = np.repeat(np.eye(block_rows, dtype=np.uint8), d_c, axis=1)
    H = np.vstack([base[:, rng.permutation(n_cols)] for _ in range(d_v)])

    # Перестановка столбцов сохраняет регулярность исходной матрицы.
    _, pivots = _gf2_eliminate(H)
    free = np.setdiff1d(np.arange(n_cols), pivots)
    order = np.concatenate((free, pivots))
    return H[:, order].astype(int)


def ldpc_encode(u: np.ndarray, G: np.ndarray) -> np.ndarray:
    """Кодирует информационный вектор над GF(2)."""
    u = np.asarray(u)
    if u.ndim != 1 or u.size != G.shape[0]:
        raise ValueError("Длина u должна совпадать с числом строк G.")
    if not np.all((u == 0) | (u == 1)):
        raise ValueError("Информационный вектор должен быть двоичным.")
    return (u @ G) % 2
