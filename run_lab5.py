"""ЛР №5: дискретное и быстрое преобразование Фурье.

Задание 1 — синусоида, ручное ДПФ/ОДПФ и сравнение с numpy.fft.
Задание 2 — АЧС и ФЧС сигналов тремора по варианту.
Задание 3 — БПФ (алгоритм Кули–Тьюки) и сравнение времени с ДПФ.
"""
from __future__ import annotations

import argparse
import cmath
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
DATA_DIR = BASE / "data"
FIG_DIR = BASE / "figures"

# Параметры синусоиды для задания 1
A0 = 2.0
W0 = 2.0
PHI0 = np.pi / 6
N_SINE = 128


def dft_manual(x: np.ndarray) -> np.ndarray:
    """Прямое ДПФ без библиотек преобразования Фурье: O(N^2)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    spectrum = np.empty(n, dtype=complex)
    for k in range(n):
        total = 0j
        for n_idx in range(n):
            angle = -2.0 * np.pi * k * n_idx / n
            total += x[n_idx] * cmath.exp(1j * angle)
        spectrum[k] = total
    return spectrum


def idft_manual(spectrum: np.ndarray) -> np.ndarray:
    """Обратное ДПФ без библиотек преобразования Фурье."""
    spectrum = np.asarray(spectrum, dtype=complex)
    n = len(spectrum)
    signal = np.empty(n, dtype=float)
    for n_idx in range(n):
        total = 0j
        for k in range(n):
            angle = 2.0 * np.pi * k * n_idx / n
            total += spectrum[k] * cmath.exp(1j * angle)
        signal[n_idx] = (total / n).real
    return signal


def _bit_reverse(value: int, bits: int) -> int:
    reversed_value = 0
    for _ in range(bits):
        reversed_value = (reversed_value << 1) | (value & 1)
        value >>= 1
    return reversed_value


def fft_cooley_tukey(x: np.ndarray) -> np.ndarray:
    """БПФ radix-2 (алгоритм Кули–Тьюки, decimation-in-time), O(N log N)."""
    x = np.asarray(x, dtype=complex)
    n = len(x)
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Длина сигнала для БПФ должна быть степенью двойки.")

    bits = n.bit_length() - 1
    spectrum = np.empty(n, dtype=complex)
    for i in range(n):
        spectrum[_bit_reverse(i, bits)] = x[i]

    half = 1
    while half < n:
        angle_step = -2.0 * np.pi / (2 * half)
        for block_start in range(0, n, 2 * half):
            for k in range(half):
                twiddle = cmath.exp(1j * angle_step * k)
                even_idx = block_start + k
                odd_idx = even_idx + half
                even_value = spectrum[even_idx]
                odd_value = spectrum[odd_idx] * twiddle
                spectrum[even_idx] = even_value + odd_value
                spectrum[odd_idx] = even_value - odd_value
        half *= 2

    return spectrum


def ifft_cooley_tukey(spectrum: np.ndarray) -> np.ndarray:
    """Обратное БПФ: IFFT(X) = conj(FFT(conj(X))) / N."""
    spectrum = np.asarray(spectrum, dtype=complex)
    return np.conj(fft_cooley_tukey(np.conj(spectrum))) / len(spectrum)


def frequency_axis(n: int, sample_rate: float = 1.0) -> np.ndarray:
    """Частотная ось для одностороннего спектра (0..N/2)."""
    return np.arange(n // 2 + 1) * sample_rate / n


def magnitude_spectrum(spectrum: np.ndarray) -> np.ndarray:
    half = len(spectrum) // 2 + 1
    return np.abs(spectrum[:half])


def phase_spectrum(spectrum: np.ndarray) -> np.ndarray:
    half = len(spectrum) // 2 + 1
    return np.angle(spectrum[:half])


def build_sine_signal(
    n: int = N_SINE,
    a0: float = A0,
    w0: float = W0,
    phi0: float = PHI0,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.arange(n, dtype=float)
    y = a0 * np.sin(w0 * x + phi0)
    return x, y


def read_tremor_file(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Файл данных не найден: {path}\n"
            "Скачайте файл варианта из ТЗ и положите его в папку data."
        )

    for encoding in ("utf-8", "cp1251", "latin-1"):
        try:
            df = pd.read_csv(path, sep=";", encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        raise UnicodeDecodeError("unknown", b"", 0, 1, "Не удалось прочитать файл данных")
    df.columns = [col.strip() for col in df.columns]
    rename_map = {}
    for col in df.columns:
        lower = col.lower()
        if "отсч" in lower:
            rename_map[col] = "sample"
        elif "канал0" in lower or "channel0" in lower:
            rename_map[col] = "channel0"
        elif "канал1" in lower or "channel1" in lower:
            rename_map[col] = "channel1"
    df = df.rename(columns=rename_map)

    required = {"sample", "channel0", "channel1"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"Ожидались колонки sample/channel0/channel1, получено: {list(df.columns)}"
        )

    for col in ("channel0", "channel1"):
        df[col] = pd.to_numeric(
            df[col].astype(str).str.replace(",", ".", regex=False),
            errors="coerce",
        )
    return df.dropna(subset=["channel0", "channel1"]).reset_index(drop=True)


def benchmark_transforms(signal: np.ndarray, repeats: int = 3) -> pd.DataFrame:
    """Сравнение времени ДПФ, БПФ и numpy.fft на одном сигнале."""
    timings: list[tuple[str, float]] = []

    def measure(name: str, func) -> None:
        func(signal)
        start = time.perf_counter()
        for _ in range(repeats):
            func(signal)
        elapsed = (time.perf_counter() - start) / repeats
        timings.append((name, elapsed))

    measure("ДПФ (ручное)", dft_manual)
    measure("БПФ Кули–Тьюки", fft_cooley_tukey)
    measure("numpy.fft.fft", lambda x: np.fft.fft(x))
    return pd.DataFrame(timings, columns=["method", "seconds"]).sort_values("seconds")


def plot_task1(
    x: np.ndarray,
    y: np.ndarray,
    spectrum_manual: np.ndarray,
    restored_manual: np.ndarray,
    spectrum_lib: np.ndarray,
    restored_lib: np.ndarray,
) -> None:
    freqs = frequency_axis(len(y))

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].plot(x, y, "C0", linewidth=1.8)
    axes[0, 0].set_title("Исходный сигнал: A·sin(w·x + φ)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("y")
    axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].stem(freqs, magnitude_spectrum(spectrum_manual), linefmt="C1-", markerfmt="C1o", basefmt=" ")
    axes[0, 1].set_title("Спектр после ручного ДПФ (амплитуда)")
    axes[0, 1].set_xlabel("частота")
    axes[0, 1].set_ylabel("|X_k|")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(x, restored_manual, "C2", linewidth=1.8, label="после ОДПФ")
    axes[1, 0].plot(x, y, "C0--", linewidth=1.0, alpha=0.7, label="исходный")
    axes[1, 0].set_title("Восстановленный сигнал (ручное ОДПФ)")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("y")
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)

    diff_manual = np.max(np.abs(restored_manual - y))
    diff_lib = np.max(np.abs(restored_lib.real - y))
    axes[1, 1].axis("off")
    axes[1, 1].text(
        0.0,
        0.85,
        "Сравнение ручной реализации и numpy.fft",
        fontsize=12,
        fontweight="bold",
    )
    axes[1, 1].text(
        0.0,
        0.55,
        f"max|ручное ОДПФ - исходный| = {diff_manual:.3e}\n"
        f"max|numpy.ifft - исходный| = {diff_lib:.3e}\n"
        f"max|ручное ДПФ - numpy.fft| = {np.max(np.abs(spectrum_manual - spectrum_lib)):.3e}",
        fontsize=11,
        family="monospace",
    )

    plt.tight_layout()
    plt.savefig(FIG_DIR / "task1_sine_dft.png", dpi=140)
    plt.close()


def plot_task2(df: pd.DataFrame, sample_rate: float) -> None:
    channels = [
        ("channel0", "Канал 0"),
        ("channel1", "Канал 1"),
    ]

    fig, axes = plt.subplots(len(channels), 2, figsize=(12, 8), sharex="col")
    if len(channels) == 1:
        axes = np.array([axes])

    for row, (column, title) in enumerate(channels):
        signal = df[column].to_numpy(dtype=float)
        spectrum = dft_manual(signal)
        freqs = frequency_axis(len(signal), sample_rate)
        mag = magnitude_spectrum(spectrum)
        phase = phase_spectrum(spectrum)

        axes[row, 0].plot(df["sample"], signal, linewidth=1.2)
        axes[row, 0].set_title(f"{title}: исходный сигнал тремора")
        axes[row, 0].set_xlabel("отсчёт")
        axes[row, 0].set_ylabel("амплитуда")
        axes[row, 0].grid(True, alpha=0.3)

        axes[row, 1].plot(freqs, mag, "C1", linewidth=1.5, label="АЧС")
        ax_phase = axes[row, 1].twinx()
        ax_phase.plot(freqs, np.degrees(phase), "C2", linewidth=1.2, alpha=0.8, label="ФЧС")
        axes[row, 1].set_title(f"{title}: АЧС и ФЧС")
        axes[row, 1].set_xlabel("частота")
        axes[row, 1].set_ylabel("|X(f)|")
        ax_phase.set_ylabel("φ(f), градусы")
        axes[row, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "task2_tremor_spectra.png", dpi=140)
    plt.close()

    fig, axes = plt.subplots(len(channels), 1, figsize=(12, 7), sharex=True)
    if len(channels) == 1:
        axes = [axes]

    for ax, (column, title) in zip(axes, channels):
        signal = df[column].to_numpy(dtype=float)
        spectrum = dft_manual(signal)
        freqs = frequency_axis(len(signal), sample_rate)
        ax.plot(freqs, magnitude_spectrum(spectrum), linewidth=1.5)
        ax.set_title(f"{title}: амплитудно-частотная характеристика")
        ax.set_ylabel("|X(f)|")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("частота")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "task2_tremor_achs.png", dpi=140)
    plt.close()

    fig, axes = plt.subplots(len(channels), 1, figsize=(12, 7), sharex=True)
    if len(channels) == 1:
        axes = [axes]

    for ax, (column, title) in zip(axes, channels):
        signal = df[column].to_numpy(dtype=float)
        spectrum = dft_manual(signal)
        freqs = frequency_axis(len(signal), sample_rate)
        ax.plot(freqs, np.degrees(phase_spectrum(spectrum)), linewidth=1.5, color="C2")
        ax.set_title(f"{title}: фазо-частотная характеристика")
        ax.set_ylabel("φ(f), градусы")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("частота")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "task2_tremor_fchs.png", dpi=140)
    plt.close()


def plot_timing(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(df["method"], df["seconds"], color=plt.cm.Set2.colors[: len(df)])
    ax.set_title("Сравнение времени преобразований")
    ax.set_ylabel("секунды")
    ax.grid(True, axis="y", alpha=0.3)
    for bar, value in zip(bars, df["seconds"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f}", ha="center", va="bottom")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "task3_timing.png", dpi=140)
    plt.close()


def run_task1() -> pd.DataFrame:
    x, y = build_sine_signal()
    spectrum_manual = dft_manual(y)
    restored_manual = idft_manual(spectrum_manual)
    spectrum_lib = np.fft.fft(y)
    restored_lib = np.fft.ifft(spectrum_lib)

    plot_task1(x, y, spectrum_manual, restored_manual, spectrum_lib, restored_lib)

    return pd.DataFrame(
        {
            "metric": [
                "max_abs_idft_error_manual",
                "max_abs_ifft_error_numpy",
                "max_abs_dft_diff_manual_vs_numpy",
            ],
            "value": [
                np.max(np.abs(restored_manual - y)),
                np.max(np.abs(restored_lib.real - y)),
                np.max(np.abs(spectrum_manual - spectrum_lib)),
            ],
        }
    )


def run_task2(data_path: Path, sample_rate: float) -> pd.DataFrame:
    tremor = read_tremor_file(data_path)
    plot_task2(tremor, sample_rate=sample_rate)

    rows = []
    for column, title in (("channel0", "Канал 0"), ("channel1", "Канал 1")):
        signal = tremor[column].to_numpy(dtype=float)
        spectrum = dft_manual(signal)
        freqs = frequency_axis(len(signal), sample_rate)
        mag = magnitude_spectrum(spectrum)
        peak_idx = int(np.argmax(mag[1:]) + 1) if len(mag) > 1 else 0
        rows.append(
            {
                "channel": title,
                "samples": len(signal),
                "dominant_frequency": freqs[peak_idx],
                "dominant_magnitude": mag[peak_idx],
            }
        )
    return pd.DataFrame(rows)


def run_task3(signal: np.ndarray) -> pd.DataFrame:
    timing_df = benchmark_transforms(signal)
    plot_timing(timing_df)

    dft_result = dft_manual(signal)
    fft_result = fft_cooley_tukey(signal)
    timing_df["max_abs_diff_vs_dft"] = np.nan
    timing_df.loc[timing_df["method"] == "БПФ Кули–Тьюки", "max_abs_diff_vs_dft"] = float(
        np.max(np.abs(fft_result - dft_result))
    )
    timing_df.loc[timing_df["method"] == "numpy.fft.fft", "max_abs_diff_vs_dft"] = float(
        np.max(np.abs(np.fft.fft(signal) - dft_result))
    )
    return timing_df


def run(variant: int, sample_rate: float) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    data_path = DATA_DIR / f"lab5_data{variant}.txt"

    print("=== ЛР №5. Преобразование Фурье ===")
    print(f"Вариант: {variant}")

    print("\n--- Задание 1: синусоида, ДПФ/ОДПФ ---")
    task1_df = run_task1()
    print(task1_df.to_string(index=False, float_format=lambda v: f"{v:.6e}"))

    print("\n--- Задание 2: АЧС и ФЧС тремора ---")
    task2_df = run_task2(data_path, sample_rate=sample_rate)
    print(task2_df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    print("\n--- Задание 3: БПФ и сравнение времени ---")
    _, sine = build_sine_signal()
    task3_df = run_task3(sine)
    print(task3_df.to_string(index=False, float_format=lambda v: f"{v:.6f}"))

    task1_df.to_csv(BASE / "task1_comparison.csv", index=False)
    task2_df.to_csv(BASE / "task2_summary.csv", index=False)
    task3_df.to_csv(BASE / "task3_timing.csv", index=False)

    print("\nСохранено:")
    print(f"  {BASE / 'task1_comparison.csv'}")
    print(f"  {BASE / 'task2_summary.csv'}")
    print(f"  {BASE / 'task3_timing.csv'}")
    print(f"  {FIG_DIR / 'task1_sine_dft.png'}")
    print(f"  {FIG_DIR / 'task2_tremor_spectra.png'}")
    print(f"  {FIG_DIR / 'task2_tremor_achs.png'}")
    print(f"  {FIG_DIR / 'task2_tremor_fchs.png'}")
    print(f"  {FIG_DIR / 'task3_timing.png'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ЛР №5: преобразование Фурье")
    parser.add_argument(
        "--variant",
        type=int,
        default=2,
        help="Номер варианта по ТЗ (1-6). По умолчанию 2.",
    )
    parser.add_argument(
        "--sample-rate",
        type=float,
        default=1.0,
        help="Частота дискретизации для данных тремора (Гц).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(variant=args.variant, sample_rate=args.sample_rate)
