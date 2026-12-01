"""Единые параметры оформления графиков Matplotlib."""

import warnings

import matplotlib as mpl
from matplotlib import font_manager


def configure_plot_style() -> None:
    """Устанавливает Times New Roman, 14 пт, включая легенду и оси."""
    family = "Times New Roman"
    try:
        font_manager.findfont(family, fallback_to_default=False)
    except ValueError:
        family = "Liberation Serif"
        warnings.warn(
            "Times New Roman не установлен. Используется Liberation Serif. "
            "Для требуемого оформления установите Times New Roman.",
            RuntimeWarning,
            stacklevel=2,
        )
    mpl.rcParams.update({
        "font.family": family,
        "font.size": 14,
        "axes.titlesize": 14,
        "axes.labelsize": 14,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
        "legend.title_fontsize": 14,
        "figure.titlesize": 14,
        "figure.labelsize": 14,
        "mathtext.fontset": "custom",
        "mathtext.rm": family,
        "mathtext.it": f"{family}:italic",
        "mathtext.bf": f"{family}:bold",
        "mathtext.default": "regular",
        "axes.unicode_minus": False,
    })
