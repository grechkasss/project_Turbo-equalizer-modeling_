"""Сравнение реализаций команды и основного проекта на одинаковых кадрах."""

import argparse
import numpy as np
from scipy.special import erfc

from channels.channel import get_proakis_channels
from equalizers.turbo import equalize, turbo_decode
from main import build_transmitter
from modulation.bpsk import bpsk_modulate

METHODS = ("mmse_local", "mmse_window", "mmse", "map_team", "map")


def uncoded(h, db, nbits, rng):
    bits = rng.integers(0, 2, nbits)
    x = bpsk_modulate(bits)
    variance = 1 / (2 * 10**(db / 10))
    clean = np.convolve(x, h)
    y = clean + rng.normal(0, np.sqrt(variance), clean.size)
    delay = int(np.argmax(np.abs(h)))
    direct = (y[delay:delay+nbits] * np.sign(h[delay]) > 0).astype(int)
    bound = 0.5 * erfc(np.linalg.norm(h) / np.sqrt(2*variance))
    print(f"Без кодирования, Eb/N0 = {db:g} дБ; BER без эквализации = {np.mean(direct != bits):.6g}")
    print(f"Граница при полностью известной МСИ: {bound:.6g}")
    for method in METHODS:
        _, app = equalize(method, y, h, variance, np.zeros(nbits))
        ext, _ = equalize(method, y, h, variance, 15.0*x)
        print(f"{method}: BER = {np.mean((app > 0) != bits):.6g}; "
              f"BER по внешнему LLR при |La|=15 = {np.mean((ext > 0) != bits):.6g}")


def turbo(h, db, nbits, frames, iterations, code_type, seed):
    rng = np.random.default_rng(seed)
    errors = {method: np.zeros(iterations, dtype=int) for method in METHODS}
    blocks = {method: np.zeros(iterations, dtype=int) for method in METHODS}
    for frame in range(frames):
        bits = rng.integers(0, 2, nbits)
        coded, interleaved, interleaver, decoder_data = build_transmitter(bits, code_type, seed+frame)
        rate = nbits / coded.size
        variance = 1 / (2 * rate * 10**(db/10))
        clean = np.convolve(bpsk_modulate(interleaved), h)
        received = clean + rng.normal(0, np.sqrt(variance), clean.size)
        for method in METHODS:
            history = turbo_decode(received, h, variance, interleaver, decoder_data,
                                   code_type, method, iterations, nbits)
            count = np.array([np.count_nonzero(s["decoded_bits"] != bits) for s in history])
            errors[method] += count
            blocks[method] += count > 0
    print(f"Итеративный приём: {code_type}, Eb/N0 = {db:g} дБ, {frames} кадров по {nbits} бит")
    for method in METHODS:
        ber = errors[method] / (frames * nbits)
        bler = blocks[method] / frames
        print(f"{method}: BER = {ber.tolist()}; BLER = {bler.tolist()}")
    return errors, blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", nargs="?", choices=("A", "B", "C"), default="B")
    parser.add_argument("--code", choices=("conv", "ldpc"), default="conv")
    parser.add_argument("--bits", type=int, default=400)
    parser.add_argument("--uncoded-bits", type=int, default=2000)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--ebn0", type=float, default=4.)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.bits, args.uncoded_bits, args.frames, args.iterations) < 1:
        parser.error("Размеры и число итераций должны быть положительными.")
    h = get_proakis_channels()[f"Proakis {args.channel}"]
    h = h / np.linalg.norm(h)
    uncoded(h, args.ebn0, args.uncoded_bits, np.random.default_rng(args.seed))
    turbo(h, args.ebn0, args.bits, args.frames, args.iterations, args.code, args.seed)


if __name__ == "__main__":
    main()
