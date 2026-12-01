import numpy as np


class RandomInterleaver:
    """
    Псевдослучайный перемежитель.
    Перестановка воспроизводится по параметру seed.
    """
    def __init__(self, size: int, seed: int = 42):
        self.size = size
        rng = np.random.default_rng(seed)

        # Прямая перестановка
        self.p = rng.permutation(size)
        # Обратная перестановка.
        self.inv_p = np.empty(size, dtype=int)
        self.inv_p[self.p] = np.arange(size)

    def interleave(self, data: np.ndarray) -> np.ndarray:
        """Выполняет прямую перестановку."""
        if len(data) != self.size:
            raise ValueError(f"Размер данных {len(data)} не совпадает с размером перемежителя {self.size}")
        return data[self.p]

    def deinterleave(self, data: np.ndarray) -> np.ndarray:
        """Выполняет обратную перестановку."""
        if len(data) != self.size:
            raise ValueError(f"Размер данных {len(data)} не совпадает с размером перемежителя {self.size}")
        return data[self.inv_p]
