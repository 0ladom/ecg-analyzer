import numpy as np
import pytest

from conftest import FS, synthetic_ecg
from ecg_analyzer.data import DATA_DIR, load_mlii
from ecg_analyzer.detection import pan_tompkins
from ecg_analyzer.validation import beat_samples, match_beats


def se_ppv(det, ref, fs=FS, tol=0.05):
    tp, fp, fn = match_beats(det, ref, fs, tol=tol)
    return tp / (tp + fn), tp / (tp + fp)


def test_detects_all_beats_on_synthetic_ecg(regular_ecg):
    ecg, r_true = regular_ecg
    det, _ = pan_tompkins(ecg, FS)
    se, ppv = se_ppv(det, r_true)
    assert se == 1.0 and ppv == 1.0


def test_r_peak_position_is_accurate(regular_ecg):
    ecg, r_true = regular_ecg
    det, _ = pan_tompkins(ecg, FS)
    errors = np.array([np.min(np.abs(r_true - d)) for d in det]) / FS
    assert np.median(errors) < 0.010           # mediana błędu < 10 ms


def _big_beats_ecg(ratio):
    """Co 10. uderzenie `ratio` razy większe od pozostałych."""
    rng = np.random.default_rng(2)
    rr = 0.8 + 0.03 * rng.standard_normal(150)
    amps = np.ones(151)
    amps[::10] = ratio
    return synthetic_ecg(rr, amplitudes=amps)


def test_adaptive_threshold_survives_big_beats():
    """Duże zespoły (np. komorowe) nie mogą 'zagłuszyć' zwykłych uderzeń.

    Ten przypadek psuł stary próg 0.3 * percentyl 99
    (nagranie 228: czułość 15%).
    """
    ecg, r_true = _big_beats_ecg(3.0)
    det, _ = pan_tompkins(ecg, FS)
    se, ppv = se_ppv(det, r_true)
    assert se > 0.99 and ppv > 0.99


@pytest.mark.xfail(reason="Znane ograniczenie: gdy zespoły są >= 4x większe "
                          "(16x więcej energii po podniesieniu do kwadratu), "
                          "zwykłe uderzenia trafiają do poziomu szumu NPKI "
                          "i próg już do nich nie wraca.", strict=True)
def test_known_limitation_very_big_beats():
    ecg, r_true = _big_beats_ecg(6.0)
    det, _ = pan_tompkins(ecg, FS)
    se, _ = se_ppv(det, r_true)
    assert se > 0.99


def test_tracks_slow_amplitude_change():
    """Amplituda spada z 1 do 0.3 mV – próg adaptacyjny musi za tym podążać."""
    rr = np.full(150, 0.8)
    amps = np.linspace(1.0, 0.3, 151)
    ecg, r_true = synthetic_ecg(rr, amplitudes=amps)
    det, _ = pan_tompkins(ecg, FS)
    se, ppv = se_ppv(det, r_true)
    assert se > 0.99 and ppv > 0.99


@pytest.mark.skipif(not (DATA_DIR / "100.dat").exists(),
                    reason="brak danych MIT-BIH (python -m ecg_analyzer.data)")
def test_record_100():
    """Test na prawdziwym nagraniu – jeśli dane są pobrane."""
    ecg, fs, ann = load_mlii("100")
    det, _ = pan_tompkins(ecg, fs)
    se, ppv = se_ppv(det, beat_samples(ann), fs, tol=0.15)
    assert se > 0.995 and ppv > 0.995
