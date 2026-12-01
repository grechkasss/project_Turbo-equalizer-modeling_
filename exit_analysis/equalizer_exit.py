"""EXIT-характеристика SISO-эквалайзера и совместная диаграмма."""

import numpy as np
import matplotlib.pyplot as plt

from equalizers.turbo import equalize, select_equalizer
from utils.plot_style import configure_plot_style
from .decoder_exit import calculate_mutual_information, find_sigma, generate_apriori_llr


def measure_equalizer_exit_curve(bits, received, channel, noise_variance,
                                 method="auto", mi_values=None, seed=1234,
                                 repeats=1, llr_limit=50.0):
    """Оценивает I_E при независимых гауссовских prior на фиксированном кадре."""
    bits = np.asarray(bits, dtype=int)
    method = select_equalizer(method, channel)
    if repeats < 1:
        raise ValueError("Число реализаций должно быть положительным.")
    grid = np.linspace(0, 0.95, 16) if mi_values is None else np.asarray(mi_values, dtype=float)
    rng = np.random.default_rng(seed)
    output = []
    for ia in grid:
        sigma = find_sigma(ia, rng)
        estimates = []
        for _ in range(repeats):
            prior = generate_apriori_llr(bits, sigma, rng)
            ext, _ = equalize(method, received, channel, noise_variance, prior)
            estimates.append(calculate_mutual_information(bits, np.clip(ext, -llr_limit, llr_limit)))
        output.append(np.mean(estimates))
    return grid, np.asarray(output)


def iteration_trajectory(interleaved_bits, history):
    """Координаты ступенчатой траектории: x = I_A,eq; y = I_E,eq."""
    points = [(0.0, 0.0)]
    for step in history:
        x = calculate_mutual_information(interleaved_bits, step["equalizer_prior"])
        y = calculate_mutual_information(interleaved_bits, step["equalizer_ext"])
        new_x = calculate_mutual_information(interleaved_bits, step["decoder_ext"])
        points.extend([(x, y), (new_x, y)])
    return np.asarray(points)


def plot_joint_exit(decoder_curve, equalizer_curves, trajectories=None, title="EXIT-диаграмма", show=True):
    """Ось x: I_A эквалайзера / I_E декодера; ось y: обратная пара."""
    configure_plot_style()
    fig, ax = plt.subplots(figsize=(9, 7))
    ia, ie = decoder_curve
    ax.plot(ie, ia, "k--", label="Декодер")
    for method, (ia, ie) in equalizer_curves.items():
        line, = ax.plot(ia, ie, marker="o", label=method.upper())
        if trajectories and method in trajectories:
            xy = trajectories[method]
            ax.plot(xy[:, 0], xy[:, 1], linestyle=":", marker=".",
                    color=line.get_color(), label=f"Итерации {method.upper()}")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="I_A эквалайзера / I_E декодера",
           ylabel="I_E эквалайзера / I_A декодера", title=title)
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    if show:
        plt.show()
    return fig
