"""Демонстрационные TDL-профили; не полные таблицы 3GPP."""

import numpy as np


TDL_PROFILES = {
    "TDL-A": {
        "delays": np.array([0, 30, 70, 100, 150]) * 1e-9,
        "powers_db": np.array([0, -3, -6, -8, -10]),
        "fading_type": "rayleigh"
    },

    "TDL-B": {
        "delays": np.array([0, 50, 100, 200, 300]) * 1e-9,
        "powers_db": np.array([0, -2, -5, -8, -12]),
        "fading_type": "rayleigh"
    },

    "TDL-C": {
        "delays": np.array([0, 10, 20, 40]) * 1e-9,
        "powers_db": np.array([0, -4, -8, -12]),
        "fading_type": "rayleigh"
    },

    "TDL-D": {
        "delays": np.array([0, 30, 70, 100, 150]) * 1e-9,
        "powers_db": np.array([0, -3, -6, -8, -10]),
        "fading_type": "rician"
    },

    "TDL-E": {
        "delays": np.array([0, 10, 20, 40]) * 1e-9,
        "powers_db": np.array([0, -4, -8, -12]),
        "fading_type": "rician"
    }
}
