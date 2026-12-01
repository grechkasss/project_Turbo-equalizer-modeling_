"""Статистическое моделирование BER/BLER–SNR методом Монте-Карло."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from channels.channel import add_awgn, get_proakis_channels
from channels.tdl_profiles import TDL_PROFILES
from encoders.conv_code import conv_encode, generate_trellis
from encoders.ldpc_code import generate_regular_h_matrix, ldpc_encode, make_systematic
from equalizers.map_bcjr import MAX_MEMORY
from equalizers.turbo import turbo_decode
from main import iter_channels, methods_for_channel
from modulation.bpsk import bpsk_modulate
from modulation.interleaver import RandomInterleaver
from utils.plot_style import configure_plot_style

# Параметры кампании по умолчанию. Аргументы командной строки имеют приоритет.
CODE_TYPE = "both"
CHANNEL_TYPE = "all"
EQUALIZER_TYPE = "compare"
SNR_VALUES = (0, 2, 4, 6, 8, 10)
N_INFO_BITS = 600
N_FRAMES = 100
TURBO_ITERATIONS = 8
SEED = 42
OUTPUT_DIR = Path("results/ber_bler_snr")
CHANNEL_CHOICES = ("all", "proakis", "tdl", "awgn", *get_proakis_channels(), *TDL_PROFILES)
METHOD_CHOICES = ("compare", "compare_team", "auto", "map", "mmse", "baseline",
                  "map_team", "mmse_local", "mmse_window")
CSV_FIELDS = ("code", "channel", "method", "snr_db", "iteration", "frames",
              "info_bits_per_frame", "total_bits", "bit_errors", "block_errors",
              "ber", "bler", "seconds_per_frame_all_iterations", "seed")


def make_encoder(code_type, n_info_bits, seed):
    """Создаёт один код для всех кадров и уровней SNR кампании."""
    if code_type == "conv":
        return conv_encode, generate_trellis()
    if code_type == "ldpc":
        n_code_bits = 6 * ((2 * n_info_bits + 5) // 6)
        H = generate_regular_h_matrix(n_code_bits, 3, 6, seed=seed)
        G = make_systematic(H)

        def encode(bits):
            padded = np.pad(bits, (0, G.shape[0] - bits.size))
            return ldpc_encode(padded, G)

        return encode, H
    raise ValueError("Неизвестный тип кода.")


def selected_channels(symbols, channel_type, seed):
    """Возвращает выбранную группу каналов или отдельный профиль."""
    group = channel_type
    if channel_type in get_proakis_channels():
        group = "proakis"
    elif channel_type in TDL_PROFILES:
        group = "tdl"
    for name, output, taps in iter_channels(symbols, group, seed):
        if channel_type == group or name == channel_type:
            yield name, output, taps


def campaign(code_type=CODE_TYPE, channel_type=CHANNEL_TYPE, method=EQUALIZER_TYPE,
             snr_values=SNR_VALUES, n_info_bits=N_INFO_BITS, n_frames=N_FRAMES,
             iterations=TURBO_ITERATIONS, seed=SEED, progress=None):
    """Выдаёт строки статистики после обработки каждого уровня SNR и кода.

    На каждом уровне SNR генерируются независимые кадры, перестановки, шум
    и реализации TDL. Все методы получают одинаковые наблюдения внутри кадра.
    BER и BLER рассчитываются по суммарному числу ошибок, без замены нулей.
    """
    snr_values = tuple(float(value) for value in snr_values)
    if (code_type not in ("conv", "ldpc", "both") or channel_type not in CHANNEL_CHOICES
            or method not in METHOD_CHOICES or n_info_bits < 1 or n_frames < 1
            or iterations < 1 or seed < 0 or not snr_values
            or not np.all(np.isfinite(snr_values)) or len(set(snr_values)) != len(snr_values)):
        raise ValueError("Некорректные параметры статистической кампании.")
    codes = ("conv", "ldpc") if code_type == "both" else (code_type,)
    for code in codes:
        code_index = 0 if code == "conv" else 1
        encode, decoder_data = make_encoder(code, n_info_bits, seed)
        for point_index, snr_db in enumerate(snr_values):
            rng = np.random.default_rng(np.random.SeedSequence([seed, code_index, point_index]))
            counters = {}
            for frame_index in range(n_frames):
                info = rng.integers(0, 2, n_info_bits)
                coded = encode(info)
                interleaver = RandomInterleaver(coded.size, seed=int(rng.integers(2**32)))
                symbols = bpsk_modulate(interleaver.interleave(coded))
                fading_seed = int(rng.integers(2**32))
                for name, output, taps in selected_channels(symbols, channel_type, fading_seed):
                    variance = np.mean(np.abs(output) ** 2) / (2 * 10 ** (snr_db / 10))
                    received = add_awgn(output, snr_db, seed=int(rng.integers(2**32)))
                    for selected in methods_for_channel(method, taps):
                        if selected in ("map", "map_team") and taps.shape[-1] - 1 > MAX_MEMORY:
                            continue
                        key = (name, selected)
                        length = 1 if selected == "baseline" else iterations
                        if key not in counters:
                            counters[key] = dict(bits=np.zeros(length, dtype=np.int64),
                                                 blocks=np.zeros(length, dtype=np.int64),
                                                 frames=0, seconds=0.0)
                        count = counters[key]
                        start = perf_counter()
                        history = turbo_decode(received, taps, variance, interleaver,
                                               decoder_data, code, selected, iterations, n_info_bits)
                        count["seconds"] += perf_counter() - start
                        errors = np.array([np.count_nonzero(step["decoded_bits"] != info)
                                           for step in history], dtype=np.int64)
                        count["bits"] += errors
                        count["blocks"] += errors > 0
                        count["frames"] += 1
                if progress is not None:
                    progress(code, snr_db, frame_index + 1, n_frames)
            if not counters:
                raise ValueError("Нет каналов, поддерживаемых выбранным методом.")
            rows = []
            for (name, selected), count in counters.items():
                frames = count["frames"]
                total_bits = frames * n_info_bits
                for index, (bit_errors, block_errors) in enumerate(zip(count["bits"], count["blocks"])):
                    rows.append(dict(code=code, channel=name, method=selected, snr_db=snr_db,
                                     iteration=index + 1, frames=frames, info_bits_per_frame=n_info_bits,
                                     total_bits=total_bits, bit_errors=int(bit_errors),
                                     block_errors=int(block_errors), ber=bit_errors / total_bits,
                                     bler=block_errors / frames,
                                     seconds_per_frame_all_iterations=count["seconds"] / frames,
                                     seed=seed))
            yield rows


def report_iterations(maximum):
    """Номера итераций для графиков и краткого вывода."""
    return {i for i in (1, 2, 4, 8, maximum) if i <= maximum}


def print_results(rows, iterations):
    print(f"\nКод: {rows[0]['code']}; SNR: {rows[0]['snr_db']:g} дБ; кадров: {rows[0]['frames']}", flush=True)
    for row in rows:
        if row["iteration"] in report_iterations(iterations):
            print(f"{row['channel']:10s} {row['method']:12s} ит. {row['iteration']:2d}: "
                  f"BER={row['ber']:.6e} ({row['bit_errors']}/{row['total_bits']}), "
                  f"BLER={row['bler']:.6e} ({row['block_errors']}/{row['frames']})")


def plot_results(rows, output_dir, iterations, show=False):
    """Сохраняет отдельные графики BER и BLER для каждого кода и канала."""
    configure_plot_style()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = sorted({(row["code"], row["channel"]) for row in rows})
    paths = []
    for code, channel in groups:
        group = [row for row in rows if (row["code"], row["channel"]) == (code, channel)]
        series = sorted({(row["method"], row["iteration"]) for row in group
                         if row["iteration"] in report_iterations(iterations)})
        for metric, denominator in (("ber", "total_bits"), ("bler", "frames")):
            fig, ax = plt.subplots(figsize=(11, 7))
            for method, iteration in series:
                data = sorted((row for row in group if (row["method"], row["iteration"]) == (method, iteration)),
                              key=lambda row: row["snr_db"])
                x = np.array([row["snr_db"] for row in data])
                actual = np.array([row[metric] for row in data])
                zero = actual == 0
                y = np.where(zero, [1 / row[denominator] for row in data], actual)
                label = "Без эквализации" if method == "baseline" else f"{method.upper()}, ит. {iteration}"
                line, = ax.semilogy(x, y, marker="o", label=label)
                if np.any(zero):
                    ax.scatter(x[zero], y[zero], marker="v", facecolors="none",
                               edgecolors=line.get_color(), s=65, zorder=4)
            ax.set(xlabel="SNR, дБ", ylabel=metric.upper(),
                   title=f"{channel}, код {code}: {metric.upper()}(SNR)")
            ax.grid(True, which="both")
            ax.legend(loc="best", ncol=2)
            fig.text(0.5, 0.02, "Пустой треугольник: 0 ошибок, показан уровень 1/N", ha="center")
            fig.tight_layout(rect=(0, 0.055, 1, 1))
            path = output_dir / f"{code}_{channel.replace(' ', '_')}_{metric}.png"
            fig.savefig(path, dpi=300)
            paths.append(path)
            if not show:
                plt.close(fig)
    if show:
        plt.show()
    return paths


def print_progress(code, snr_db, frame, total):
    """Периодически выводит ход расчёта без изменения статистики."""
    if frame == 1 or frame == total or frame % max(1, total // 10) == 0:
        print(f"{code}, SNR={snr_db:g} дБ: кадров {frame}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", choices=("conv", "ldpc", "both"), default=CODE_TYPE)
    parser.add_argument("--channel", choices=CHANNEL_CHOICES, default=CHANNEL_TYPE)
    parser.add_argument("--method", choices=METHOD_CHOICES, default=EQUALIZER_TYPE)
    parser.add_argument("--snr", nargs="+", type=float, default=SNR_VALUES)
    parser.add_argument("--bits", type=int, default=N_INFO_BITS)
    parser.add_argument("--frames", type=int, default=N_FRAMES)
    parser.add_argument("--iterations", type=int, default=TURBO_ITERATIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    plot_options = parser.add_mutually_exclusive_group()
    plot_options.add_argument("--no-plots", action="store_true", help="Только консоль и CSV.")
    plot_options.add_argument("--show", action="store_true", help="Сохранить и показать графики.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    csv_path = args.output / "ber_bler_snr.csv"
    rows = []
    print("Статистическая кампания BER/BLER–SNR.", flush=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for batch in campaign(args.code, args.channel, args.method, args.snr, args.bits,
                              args.frames, args.iterations, args.seed, progress=print_progress):
            writer.writerows(batch)
            file.flush()
            rows.extend(batch)
            print_results(batch, args.iterations)
    print(f"\nРезультаты CSV: {csv_path}", flush=True)
    if not args.no_plots:
        paths = plot_results(rows, args.output, args.iterations, args.show)
        print(f"Графиков сохранено: {len(paths)}. Каталог: {args.output}")


if __name__ == "__main__":
    main()
