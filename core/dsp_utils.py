"""Common DSP helpers for BCI course examples."""

from typing import Tuple

import numpy as np
from scipy.signal import butter, filtfilt


def design_bandpass_filter(
    lowcut: float,
    highcut: float,
    sample_rate: float,
    order: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Design a Butterworth band-pass filter."""
    nyq = 0.5 * sample_rate
    return butter(order, [lowcut / nyq, highcut / nyq], btype="band")


def apply_bandpass_filter(b: np.ndarray, a: np.ndarray, data: np.ndarray) -> np.ndarray:
    """Apply zero-phase band-pass filtering along the time axis."""
    return filtfilt(b, a, data, axis=1)


def compute_psd(data: np.ndarray, sample_rate: float, apply_window: bool = True):
    """Compute an averaged PSD using demean, optional Hanning window, and rFFT."""
    _, buffer_size = data.shape
    detrend = data - np.mean(data, axis=1, keepdims=True)
    if apply_window:
        win = np.hanning(buffer_size).reshape(1, -1)
        data_proc = detrend * win
    else:
        data_proc = detrend

    fft_vals = np.fft.rfft(data_proc, axis=1)
    psd = (np.abs(fft_vals) ** 2) / buffer_size
    avg_psd = np.mean(psd, axis=0)
    freq_axis = np.fft.rfftfreq(buffer_size, 1.0 / sample_rate)
    return freq_axis, avg_psd


def get_band_power(psd: np.ndarray, freq_axis: np.ndarray, low: float, high: float) -> float:
    """Sum PSD power within a frequency band."""
    idx = np.logical_and(freq_axis >= low, freq_axis <= high)
    return float(np.sum(psd[idx])) if np.any(idx) else 0.0
