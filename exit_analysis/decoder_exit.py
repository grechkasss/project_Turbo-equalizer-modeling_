import numpy as np
import matplotlib.pyplot as plt

from decoders.siso_decoder import siso_decode
from decoders.ldpc_decoder import ldpc_siso_decode
from utils.plot_style import configure_plot_style


def calculate_mutual_information(bits, llr):
    bits = np.asarray(bits, dtype=int).ravel()
    llr = np.asarray(llr, dtype=float).ravel()

    if bits.size != llr.size:
        raise ValueError("bits и llr должны иметь одинаковую длину")

    signs = 2.0 * bits - 1.0
    information = 1.0 - np.mean(
        np.logaddexp(0.0, -signs * llr) / np.log(2.0)
    )
    return float(np.clip(information, 0.0, 1.0))


def generate_apriori_llr(bits, sigma, rng):
    bits = np.asarray(bits, dtype=int).ravel()
    signs = 2.0 * bits - 1.0
    noise = rng.normal(0.0, 1.0, bits.size)
    return signs * (sigma ** 2) / 2.0 + sigma * noise


def find_sigma(target_mi, rng, n_bits=50000, iterations=35):
    if target_mi <= 0.0:
        return 0.0
    target_mi = min(float(target_mi), 0.999)

    bits = rng.integers(0, 2, n_bits)
    signs = 2.0 * bits - 1.0
    noise = rng.normal(0.0, 1.0, n_bits)

    left = 0.0
    right = 10.0

    for _ in range(iterations):
        middle = (left + right) / 2.0
        test_llr = signs * (middle ** 2) / 2.0 + middle * noise
        measured_mi = calculate_mutual_information(bits, test_llr)

        if measured_mi < target_mi:
            left = middle
        else:
            right = middle

    return (left + right) / 2.0


def measure_decoder_exit_curve(
    coded_bits,
    decoder_data,
    code_type="conv",
    mi_values=None,
    max_iter=50,
    seed=1234,
):
    coded_bits = np.asarray(coded_bits, dtype=int).ravel()
    if mi_values is None:
        mi_values = np.linspace(0.0, 0.95, 16)

    rng = np.random.default_rng(seed)
    output_mi = []

    for target_mi in mi_values:
        sigma = find_sigma(target_mi, rng)
        apriori_llr = generate_apriori_llr(coded_bits, sigma, rng)

        if code_type == "conv":
            extrinsic_llr, _ = siso_decode(apriori_llr, decoder_data)
        elif code_type == "ldpc":
            extrinsic_llr, _ = ldpc_siso_decode(
                apriori_llr,
                decoder_data,
                max_iter=max_iter,
            )
        else:
            raise ValueError("code_type должен быть 'conv' или 'ldpc'")

        output_mi.append(
            calculate_mutual_information(coded_bits, extrinsic_llr)
        )

    return np.asarray(mi_values), np.asarray(output_mi)


def plot_decoder_exit_curve(mi_values, decoder_mi, code_type, show=True):
    label = "Свёрточный BCJR-декодер" if code_type == "conv" else "LDPC SISO-декодер"

    configure_plot_style()
    plt.figure(figsize=(8, 6))
    plt.plot(mi_values, decoder_mi, marker="o", label=label)
    plt.plot([0, 1], [0, 1], linestyle="--", linewidth=1, label="I_E = I_A")
    plt.xlabel("Входная взаимная информация I_A")
    plt.ylabel("Выходная взаимная информация I_E")
    plt.title("EXIT-кривая декодера (без эквалайзера)")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    if show:
        plt.show()


def run_decoder_exit(coded_bits, decoder_data, code_type="conv"):
    mi_values = np.linspace(0.0, 0.95, 16)
    mi_values, decoder_mi = measure_decoder_exit_curve(
        coded_bits=coded_bits,
        decoder_data=decoder_data,
        code_type=code_type,
        mi_values=mi_values,
    )

    print("\nEXIT-анализ декодера:")
    for ia, ie in zip(mi_values, decoder_mi):
        print(f"I_A={ia:.3f}, I_E={ie:.3f}")

    plot_decoder_exit_curve(mi_values, decoder_mi, code_type)
    return mi_values, decoder_mi
