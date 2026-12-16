import numpy as np

from ecg_analyzer.filters import bandpass

FS = 360
t = np.arange(20 * FS) / FS


def amplitude(x):
    """Amplituda w środkowej części sygnału (bez efektów brzegowych)."""
    mid = x[len(x) // 4: -len(x) // 4]
    return (mid.max() - mid.min()) / 2


def test_removes_baseline_wander():
    drift = np.sin(2 * np.pi * 0.1 * t)        # 0.1 Hz – poniżej pasma
    assert amplitude(bandpass(drift, FS)) < 0.1


def test_passes_qrs_band():
    sine = np.sin(2 * np.pi * 10 * t)          # 10 Hz – w paśmie
    assert amplitude(bandpass(sine, FS)) > 0.95


def test_removes_powerline_hum():
    hum = np.sin(2 * np.pi * 60 * t)           # 60 Hz – zakłócenie sieciowe (USA)
    assert amplitude(bandpass(hum, FS)) < 0.05


def test_zero_phase():
    """sosfiltfilt nie przesuwa sygnału w czasie – szczyt zostaje na miejscu."""
    pulse = np.exp(-0.5 * ((t - 10) / 0.01) ** 2)
    assert abs(np.argmax(bandpass(pulse, FS)) - np.argmax(pulse)) <= 1
