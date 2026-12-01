"""Сравнение раздельного и итеративного приёма в каналах с МСИ."""

import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter

from encoders.conv_code import conv_encode, generate_trellis
from encoders.ldpc_code import generate_regular_h_matrix, make_systematic, ldpc_encode
from decoders.siso_decoder import siso_decode
from decoders.ldpc_decoder import ldpc_siso_decode
from modulation.interleaver import RandomInterleaver
from modulation.bpsk import bpsk_modulate
from channels.channel import add_awgn, get_proakis_channels, apply_proakis_channel, apply_tdl_channel
from channels.tdl_profiles import TDL_PROFILES
from equalizers.map_bcjr import MAX_MEMORY
from equalizers.turbo import select_equalizer, turbo_decode
from exit_analysis.decoder_exit import measure_decoder_exit_curve, plot_decoder_exit_curve
from exit_analysis.equalizer_exit import measure_equalizer_exit_curve, iteration_trajectory, plot_joint_exit
from utils.plot_style import configure_plot_style

CODE_TYPE = "conv"        # conv, ldpc
CHANNEL_TYPE = "all"      # all, proakis, tdl, awgn
EQUALIZER_TYPE = "compare"  # compare, compare_team, auto, map, mmse, baseline, map_team, mmse_local, mmse_window
SNR_DB = 8.0
N_INFO_BITS = 600
SEED = 42
TURBO_ITERATIONS = 4
RUN_DECODER_EXIT = True
RUN_EQUALIZER_EXIT = True
EXIT_CHANNEL = "Proakis C"
TDL_SAMPLING_RATE = 100e6
TDL_MAX_DOPPLER = 100.0
TDL_K_FACTOR_DB = 6.0


def build_transmitter(info_bits, code_type, seed):
    if code_type == "conv":
        coded_bits = conv_encode(info_bits)
        decoder_data = generate_trellis()

    elif code_type == "ldpc":
        n_code_bits = 6 * ((2 * len(info_bits) + 5) // 6)
        H = generate_regular_h_matrix(
            n_cols=n_code_bits,
            d_v=3,
            d_c=6,
            seed=seed,
        )
        G = make_systematic(H)
        # Дополняем информационный блок до фактической размерности кода.
        padded_bits = np.pad(info_bits, (0, G.shape[0] - len(info_bits)))
        coded_bits = ldpc_encode(padded_bits, G)
        decoder_data = H

    else:
        raise ValueError("CODE_TYPE должен быть 'conv' или 'ldpc'.")

    interleaver = RandomInterleaver(len(coded_bits), seed=seed)
    interleaved_bits = interleaver.interleave(coded_bits)

    return coded_bits, interleaved_bits, interleaver, decoder_data


def decode_received(llr_interleaved, interleaver, code_type, decoder_data):
    llr_coded_order = interleaver.deinterleave(llr_interleaved)

    if code_type == "conv":
        llr_c_ext, llr_u_app = siso_decode(
            llr_coded_order,
            decoder_data,
        )

    else:
        llr_c_ext, llr_u_app = ldpc_siso_decode(
            llr_coded_order,
            decoder_data,
            max_iter=50,
        )

    decoded_bits = (llr_u_app > 0).astype(int)
    return decoded_bits, llr_c_ext, llr_u_app


def iter_channels(tx_symbols, channel_type, seed):
    """Формирует сигнал и точные отводы для каждой реализации канала."""
    if channel_type == "awgn":
        yield "AWGN", tx_symbols, np.array([1.0])
    if channel_type in ("all", "proakis"):
        for name, taps in get_proakis_channels().items():
            yield name, apply_proakis_channel(tx_symbols, taps), taps
    if channel_type in ("all", "tdl"):
        for index, (name, profile) in enumerate(TDL_PROFILES.items()):
            output, taps = apply_tdl_channel(
                tx_symbols, sampling_rate=TDL_SAMPLING_RATE,
                max_doppler=TDL_MAX_DOPPLER, k_factor_db=TDL_K_FACTOR_DB,
                seed=seed + index, return_taps=True, **profile)
            yield name, output, taps


def methods_for_channel(requested, taps):
    memory = np.asarray(taps).shape[-1] - 1
    if requested == "compare":
        return ["baseline", "mmse"] + (["map"] if memory <= MAX_MEMORY else [])
    if requested == "compare_team":
        return ["baseline", "mmse", "mmse_local", "mmse_window"] + (
            ["map", "map_team"] if memory <= MAX_MEMORY else [])
    return [select_equalizer(requested, taps)]


def run_experiments(code_type=CODE_TYPE, channel_type=CHANNEL_TYPE,
                    method=EQUALIZER_TYPE, snr_db=SNR_DB, n_info_bits=N_INFO_BITS,
                    seed=SEED, iterations=TURBO_ITERATIONS):
    """Один кадр на канал; одинаковый шум для всех сравниваемых методов."""
    if channel_type not in ("all", "proakis", "tdl", "awgn") or n_info_bits <= 0:
        raise ValueError("Недопустимый канал или длина информационного блока.")
    if iterations < 1 or not np.isfinite(snr_db):
        raise ValueError("Некорректный SNR или число итераций.")
    info = np.random.default_rng(seed).integers(0, 2, n_info_bits)
    coded, interleaved, interleaver, decoder_data = build_transmitter(info, code_type, seed)
    tx = bpsk_modulate(interleaved)
    results = []
    for index, (name, output, taps) in enumerate(iter_channels(tx, channel_type, seed)):
        methods = methods_for_channel(method, taps)
        if taps.shape[-1] - 1 > MAX_MEMORY:
            methods = [m for m in methods if m not in ("map", "map_team")]
        if method in ("compare", "compare_team", "map", "map_team") and not any(
                m in methods for m in ("map", "map_team")):
            print(f"{name}: MAP не применяется из-за длины памяти канала.")
        # add_awgn использует полную комплексную мощность шума;
        # каждый вещественный компонент имеет половину этой мощности.
        variance = np.mean(np.abs(output) ** 2) / (2 * 10 ** (snr_db / 10))
        received = add_awgn(output, snr_db, seed=seed + 1000 + index)
        for selected in methods:
            start = perf_counter()
            history = turbo_decode(received, taps, variance, interleaver, decoder_data,
                                   code_type, selected, iterations, n_info_bits)
            elapsed = perf_counter() - start
            ber = np.array([np.mean(step["decoded_bits"] != info) for step in history])
            bler = (ber > 0).astype(int)
            print(f"{name}, {selected.upper()}: BER по итерациям = "
                  + ", ".join(f"{value:.6g}" for value in ber)
                  + f"; время = {elapsed:.3f} с")
            results.append(dict(name=name, method=selected, ber=ber, bler=bler,
                                seconds=elapsed, history=history, received=received,
                                taps=taps, variance=variance))
    if not results:
        raise ValueError("Нет каналов, поддерживаемых выбранным методом.")
    return results, coded, interleaved, decoder_data


def plot_results(results, n_info_bits, snr_db, show=True):
    configure_plot_style()
    names = list(dict.fromkeys(item["name"] for item in results))
    for name in names:
        fig, ax = plt.subplots(figsize=(9, 6))
        for item in results:
            if item["name"] != name:
                continue
            ber = item["ber"]
            ax.semilogy(np.arange(1, ber.size + 1), np.maximum(ber, 1/n_info_bits),
                        marker="o", label=item["method"].upper())
        max_iter = max(len(item["ber"]) for item in results if item["name"] == name)
        ax.set(xticks=np.arange(1, max_iter + 1), xlabel="Номер итерации",
               ylabel="BER", title=f"{name}, SNR = {snr_db:g} дБ")
        ax.grid(True, which="both")
        ax.legend()
        fig.text(0.5, 0.015, "Нулевой BER показан на уровне 1/N", ha="center")
        fig.tight_layout(rect=(0, 0.05, 1, 1))
    if show:
        plt.show()


def main():
    print(f"Код: {CODE_TYPE}; SNR: {SNR_DB:g} дБ; информационных бит: {N_INFO_BITS}")
    results, coded, interleaved, decoder_data = run_experiments(
        CODE_TYPE, CHANNEL_TYPE, EQUALIZER_TYPE, SNR_DB, N_INFO_BITS, SEED, TURBO_ITERATIONS)
    plot_results(results, N_INFO_BITS, SNR_DB, show=False)
    if RUN_DECODER_EXIT or RUN_EQUALIZER_EXIT:
        decoder_curve = measure_decoder_exit_curve(coded, decoder_data, CODE_TYPE)
        if RUN_DECODER_EXIT:
            plot_decoder_exit_curve(*decoder_curve, CODE_TYPE, show=False)
        if RUN_EQUALIZER_EXIT:
            candidates = [r for r in results if r["method"] != "baseline"]
            selected = [r for r in candidates if r["name"] == EXIT_CHANNEL]
            if not selected and candidates:
                selected = [r for r in candidates if r["name"] == candidates[0]["name"]]
            if selected:
                curves, trajectories = {}, {}
                for r in selected:
                    curves[r["method"]] = measure_equalizer_exit_curve(
                        interleaved, r["received"], r["taps"], r["variance"], r["method"])
                    trajectories[r["method"]] = iteration_trajectory(interleaved, r["history"])
                plot_joint_exit(decoder_curve, curves, trajectories,
                                f"EXIT: {selected[0]['name']}, SNR = {SNR_DB:g} дБ", show=False)
            else:
                print("EXIT эквалайзера: нет результатов MAP/MMSE.")

    plt.show()


if __name__ == "__main__":
    main()
