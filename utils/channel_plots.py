import matplotlib.pyplot as plt

from utils.plot_style import configure_plot_style


def plot_signal(results, n_samples=100):
    symbols = results["symbols"]
    channel_output = results["channel_output"]
    received_signal = results["received_signal"]

    n = min(n_samples, len(symbols))

    configure_plot_style()
    plt.figure(figsize=(12, 8))

    plt.subplot(3, 1, 1)
    plt.plot(symbols[:n].real, marker="o")
    plt.title("Переданный BPSK-сигнал")
    plt.grid()

    plt.subplot(3, 1, 2)
    plt.plot(channel_output[:n].real, marker="o")
    plt.title("Сигнал после канала")
    plt.grid()

    plt.subplot(3, 1, 3)
    plt.plot(received_signal[:n].real, marker="o")
    plt.title("Сигнал после AWGN")
    plt.grid()

    plt.tight_layout()
    plt.show()


def plot_ber(snr_values, ber_results):
    configure_plot_style()
    plt.figure(figsize=(10, 6))
    for name, ber_values in ber_results.items():
        plt.semilogy(
            snr_values,
            ber_values,
            marker="o",
            label=name
        )
    plt.xlabel("SNR, дБ")
    plt.ylabel("BER")
    plt.title("Сравнение каналов")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    plt.show()
