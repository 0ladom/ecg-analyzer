"""Wspólne narzędzia testów: syntetyczny sygnał EKG o znanych pozycjach R."""
import numpy as np
import pytest

FS = 360


def synthetic_ecg(rr, fs=FS, amplitudes=None, noise=0.02, seed=0):
    """Buduje sztuczne EKG z podanych odstępów RR [s].

    Każde uderzenie to suma funkcji Gaussa: załamek P, zespół QRS
    (Q, R, S) i załamek T. Do tego dryft linii bazowej (0.3 Hz)
    i szum biały. Zwraca (sygnał, indeksy szczytów R).
    """
    rng = np.random.default_rng(seed)
    r_times = 0.5 + np.concatenate([[0.0], np.cumsum(rr)])
    duration = r_times[-1] + 1.0
    t = np.arange(int(duration * fs)) / fs
    ecg = np.zeros_like(t)
    if amplitudes is None:
        amplitudes = np.ones(len(r_times))

    def gauss(center, width, height):
        return height * np.exp(-0.5 * ((t - center) / width) ** 2)

    for tr, a in zip(r_times, amplitudes):
        ecg += gauss(tr - 0.16, 0.025, 0.12)       # P
        ecg += gauss(tr - 0.025, 0.008, -0.1 * a)  # Q
        ecg += gauss(tr, 0.010, a)                 # R
        ecg += gauss(tr + 0.03, 0.010, -0.25 * a)  # S
        ecg += gauss(tr + 0.28, 0.05, 0.25)        # T
    ecg += 0.15 * np.sin(2 * np.pi * 0.3 * t)      # dryft linii bazowej
    ecg += noise * rng.standard_normal(len(t))
    return ecg, np.round(r_times * fs).astype(int)


@pytest.fixture
def regular_ecg():
    """2 minuty rytmu ~75/min z naturalną, niewielką zmiennością RR."""
    rng = np.random.default_rng(1)
    rr = 0.8 + 0.03 * rng.standard_normal(150)
    return synthetic_ecg(rr)
