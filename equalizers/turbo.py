"""Итеративный обмен внешними LLR между эквалайзером и декодером."""

import numpy as np

from decoders.siso_decoder import siso_decode
from decoders.ldpc_decoder import ldpc_siso_decode
from .baseline import make_channel_llr
from .map_bcjr import map_equalize, MAX_MEMORY
from .mmse_siso import mmse_equalize
from .siso_equalizers import bcjr_equalizer, mmse_sic_equalizer
from .siso_mmse_equalizer import mmse_siso_equalizer


def select_equalizer(method, channel):
    if method == "auto":
        method = "map" if np.asarray(channel).shape[-1] - 1 <= MAX_MEMORY else "mmse"
    if method not in ("map", "mmse", "baseline", "map_team", "mmse_local", "mmse_window"):
        raise ValueError("Неизвестный метод эквализации.")
    return method


def equalize(method, received, channel, noise_variance, apriori_llr):
    if method == "map":
        return map_equalize(received, channel, noise_variance, apriori_llr)
    if method == "mmse":
        return mmse_equalize(received, channel, noise_variance, apriori_llr)
    if method == "map_team":
        return bcjr_equalizer(received, channel, noise_variance, apriori_llr)
    if method == "mmse_local":
        return mmse_siso_equalizer(received, channel, noise_variance, apriori_llr)
    if method == "mmse_window":
        return mmse_sic_equalizer(received, channel, noise_variance, apriori_llr)
    if method == "baseline":
        ext = make_channel_llr(received, noise_variance, len(apriori_llr))
        return ext, ext + apriori_llr
    raise ValueError("Неизвестный метод эквализации.")


def turbo_decode(received, channel, noise_variance, interleaver, decoder_data,
                 code_type="conv", method="auto", iterations=4,
                 n_info_bits=None, ldpc_iterations=50, llr_limit=50.0):
    """Возвращает список результатов по внешним итерациям.

    Первый шаг соответствует раздельному приёму; затем только L_ext
    декодера возвращается в порядок канала. Ограничение LLR применяется
    на интерфейсах блоков, а не к метрикам ветвей MAP.
    """
    if iterations < 1 or not np.isfinite(llr_limit) or llr_limit <= 0:
        raise ValueError("Некорректное число итераций или предел LLR.")
    if code_type not in ("conv", "ldpc"):
        raise ValueError("Неизвестный тип кода.")
    method = select_equalizer(method, channel)
    prior = np.zeros(interleaver.size)
    history = []
    for _ in range(1 if method == "baseline" else iterations):
        ext, _ = equalize(method, received, channel, noise_variance, prior)
        ext = np.clip(ext, -llr_limit, llr_limit)
        decoder_input = interleaver.deinterleave(ext)
        if code_type == "conv":
            decoder_ext, app = siso_decode(decoder_input, decoder_data)
        else:
            decoder_ext, app = ldpc_siso_decode(decoder_input, decoder_data, max_iter=ldpc_iterations)
        # Для свёрточного кода фиксированные хвостовые биты могут давать inf.
        feedback = interleaver.interleave(np.clip(decoder_ext, -llr_limit, llr_limit))
        app = app if n_info_bits is None else app[:n_info_bits]
        history.append({"decoded_bits": (app > 0).astype(int), "info_llr": app,
                        "equalizer_ext": ext, "decoder_ext": feedback,
                        "equalizer_prior": prior.copy()})
        prior = feedback
    return history
