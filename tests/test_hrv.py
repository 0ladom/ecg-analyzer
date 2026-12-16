import numpy as np
import pytest

from ecg_analyzer.hrv import heart_rate, nn_intervals, poincare_sd, time_domain


def test_constant_rhythm_has_zero_variability():
    hrv = time_domain(np.full(100, 1.0))
    assert hrv["mean_hr_bpm"] == pytest.approx(60.0)
    assert hrv["sdnn_ms"] == pytest.approx(0.0)
    assert hrv["rmssd_ms"] == pytest.approx(0.0)
    assert hrv["pnn50_pct"] == 0.0


def test_alternating_rhythm_hand_computed():
    # NN = 800, 900, 800, 900, 800 ms: każda różnica = 100 ms
    hrv = time_domain(np.array([0.8, 0.9, 0.8, 0.9, 0.8]))
    assert hrv["rmssd_ms"] == pytest.approx(100.0)
    assert hrv["pnn50_pct"] == pytest.approx(100.0)
    assert hrv["mean_rr_ms"] == pytest.approx(840.0)
    assert hrv["sdnn_ms"] == pytest.approx(np.std([800, 900, 800, 900, 800], ddof=1))


def test_heart_rate():
    assert heart_rate(np.array([1.0, 0.5])) == pytest.approx([60, 120])


def test_nn_excludes_ectopic_beats():
    peaks = np.arange(0, 10 * 360, 360)        # 10 uderzeń co 1 s
    labels = np.array(["N"] * 10)
    labels[5] = "V"                            # odstępy do i od V odpadają
    nn = nn_intervals(peaks, 360, labels)
    assert len(nn) == 9 - 2


def test_nn_rejects_outliers():
    rr = np.full(20, 0.8)
    rr[10] = 1.6                               # pominięta detekcja = podwójny RR
    peaks = np.concatenate([[0], np.cumsum(np.round(rr * 360))]).astype(int)
    nn = nn_intervals(peaks, 360)
    assert len(nn) == 19 and nn.max() < 0.85


def test_poincare_sd1_relates_to_rmssd():
    """Dla dowolnych NN: SD1 ≈ RMSSD / √2 (znana zależność)."""
    rng = np.random.default_rng(0)
    nn = 0.8 + 0.05 * rng.standard_normal(5000)
    sd1, _ = poincare_sd(nn)
    rmssd = np.sqrt(np.mean(np.diff(nn) ** 2))
    assert sd1 == pytest.approx(rmssd / np.sqrt(2), rel=0.01)
