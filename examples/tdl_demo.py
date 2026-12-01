from channels.channel import simulate_tdl
from channels.tdl_profiles import TDL_PROFILES
from modulation.bpsk import generate_bits
from utils.channel_plots import plot_signal


def main():
    bits = generate_bits(10000, seed=42)
    profile = TDL_PROFILES["TDL-D"]
    results_tdl_d = simulate_tdl(
        bits=bits,
        delays=profile["delays"],
        powers_db=profile["powers_db"],
        sampling_rate=100e6,
        snr_db=10,
        fading_type=profile["fading_type"],
        max_doppler=100,
        k_factor_db=6,
        los_angle=0,
        seed=42
    )
    print("TDL-D BER:", results_tdl_d["ber"])
    plot_signal(results_tdl_d)


if __name__ == "__main__":
    main()
