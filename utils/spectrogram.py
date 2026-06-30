"""
utils/spectrogram.py
====================
Convert raw CW radar IQ data → micro-Doppler spectrograms (STFT / CWT).
Saves spectrograms as JPG/PNG images ready for CNN input.

Usage (CLI):
    python utils/spectrogram.py --input data/raw/ --output data/spectrograms/train/drone/
"""

import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")               # headless backend — no display needed
import matplotlib.pyplot as plt
from scipy.signal import stft, chirp
from pathlib import Path


# ── Constants ────────────────────────────────────────────────────────────────
CLASS_LABELS = {0: "bird", 1: "drone"}
DEFAULT_FS   = 2000          # radar PRF / sample rate (Hz) — adjust to dataset
DEFAULT_NPERSEG = 256        # STFT window length
DEFAULT_NOVERLAP = 224       # STFT overlap
COLORMAP = "jet"             # matches typical radar spectrogram colour scale


# ── Core conversion ──────────────────────────────────────────────────────────

def iq_to_spectrogram(
    iq_data: np.ndarray,
    fs: float = DEFAULT_FS,
    nperseg: int = DEFAULT_NPERSEG,
    noverlap: int = DEFAULT_NOVERLAP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute Short-Time Fourier Transform (STFT) of complex IQ radar data.

    Parameters
    ----------
    iq_data  : 1-D complex array  (I + jQ samples)
    fs       : sampling frequency in Hz
    nperseg  : STFT window length
    noverlap : overlap between windows

    Returns
    -------
    freqs, times, Sxx_dB  — frequency bins (Hz), time bins (s), power in dB
    """
    freqs, times, Zxx = stft(
        iq_data,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        return_onesided=False,   # two-sided for radar (positive & negative Doppler)
    )

    # Centre zero-frequency
    freqs = np.fft.fftshift(freqs)
    Zxx   = np.fft.fftshift(Zxx, axes=0)

    # Power in dB (clip floor at -80 dB to avoid log(0))
    Sxx    = np.abs(Zxx) ** 2
    Sxx_dB = 10 * np.log10(np.maximum(Sxx, 1e-8))

    return freqs, times, Sxx_dB


def save_spectrogram_image(
    freqs: np.ndarray,
    times: np.ndarray,
    Sxx_dB: np.ndarray,
    save_path: str,
    img_size: tuple[int, int] = (128, 128),
    vmin: float = -80,
    vmax: float = 0,
) -> None:
    """Render spectrogram to a fixed-size image (no axes / borders)."""
    dpi = 100
    fig, ax = plt.subplots(1, 1, figsize=(img_size[1] / dpi, img_size[0] / dpi), dpi=dpi)
    ax.pcolormesh(times, freqs, Sxx_dB, shading="auto", cmap=COLORMAP, vmin=vmin, vmax=vmax)
    ax.axis("off")
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def process_csv_file(
    csv_path: str,
    output_dir: str,
    fs: float = DEFAULT_FS,
    window_sec: float = 0.5,
    hop_sec: float = 0.25,
    img_size: tuple[int, int] = (128, 128),
) -> None:
    """
    Slice a long radar recording (CSV: columns I, Q) into overlapping windows
    and save each window as a spectrogram image.
    """
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
    I, Q = data[:, 0], data[:, 1]
    iq   = I + 1j * Q

    window_samples = int(window_sec * fs)
    hop_samples    = int(hop_sec * fs)
    stem           = Path(csv_path).stem

    os.makedirs(output_dir, exist_ok=True)
    idx = 0
    for start in range(0, len(iq) - window_samples + 1, hop_samples):
        segment = iq[start: start + window_samples]
        freqs, times, Sxx = iq_to_spectrogram(segment, fs=fs)
        out_path = os.path.join(output_dir, f"{stem}_w{idx:04d}.jpg")
        save_spectrogram_image(freqs, times, Sxx, out_path, img_size=img_size)
        idx += 1

    print(f"  ✓  {csv_path}  →  {idx} spectrograms saved to {output_dir}")


# ── Synthetic data generator (for testing without real radar) ─────────────────

def generate_synthetic_spectrogram(target: str = "drone", save_path: str = "test.jpg") -> None:
    """
    Create a *synthetic* micro-Doppler spectrogram for unit testing.
    Drone  → periodic narrow-band harmonic lines (rotor blade flashes).
    Bird   → broad, irregular modulation (wing flaps).
    """
    fs   = DEFAULT_FS
    T    = 1.0
    t    = np.linspace(0, T, int(fs * T))

    if target == "drone":
        # Quadcopter: four rotors at ~80 Hz blade flash period + harmonics
        rotor_freq = 80.0
        iq = sum(
            0.5 ** k * np.exp(2j * np.pi * rotor_freq * (k + 1) * t + 1j * np.random.randn())
            for k in range(4)
        )
    else:
        # Bird: slow wing-flap (~5 Hz) with wider Doppler spread
        flap_freq = 5.0
        iq = chirp(t, f0=0, f1=50, t1=T, method="linear") * np.sin(2 * np.pi * flap_freq * t)
        iq = iq.astype(complex)
        iq += 0.3j * np.random.randn(len(t))

    iq += 0.05 * (np.random.randn(len(t)) + 1j * np.random.randn(len(t)))  # noise

    freqs, times, Sxx = iq_to_spectrogram(iq, fs=fs)
    save_spectrogram_image(freqs, times, Sxx, save_path)
    print(f"  ✓  Synthetic '{target}' spectrogram saved → {save_path}")


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Radar IQ → Spectrogram Image converter")
    parser.add_argument("--input",      type=str,   required=True,  help="Directory of raw CSV files")
    parser.add_argument("--output",     type=str,   required=True,  help="Output directory for images")
    parser.add_argument("--fs",         type=float, default=DEFAULT_FS)
    parser.add_argument("--window_sec", type=float, default=0.5,   help="Sliding window size (s)")
    parser.add_argument("--hop_sec",    type=float, default=0.25,  help="Window hop (s)")
    parser.add_argument("--img_size",   type=int,   default=128,   help="Output image size (square)")
    args = parser.parse_args()

    csv_files = list(Path(args.input).glob("**/*.csv"))
    if not csv_files:
        print("No CSV files found — generating synthetic examples instead.")
        for cls in ["drone", "bird"]:
            out = os.path.join(args.output, cls)
            os.makedirs(out, exist_ok=True)
            for i in range(5):
                generate_synthetic_spectrogram(cls, os.path.join(out, f"synthetic_{i:03d}.jpg"))
        return

    for csv_path in csv_files:
        process_csv_file(
            str(csv_path),
            args.output,
            fs=args.fs,
            window_sec=args.window_sec,
            hop_sec=args.hop_sec,
            img_size=(args.img_size, args.img_size),
        )


if __name__ == "__main__":
    main()
