import numpy as np

from conftest import FS, synthetic_ecg
from ecg_analyzer.features import extract_features, rr_features


def test_premature_beat_has_short_normalised_rr():
    rr = np.full(30, 0.8)
    rr[14], rr[15] = 0.5, 1.1                  # przedwczesne uderzenie + pauza
    peaks = np.concatenate([[0], np.cumsum(np.round(rr * FS))]).astype(int)
    f = rr_features(peaks, FS)
    assert f.loc[15, "pre_rr_norm"] < 0.7      # przyszło "za wcześnie"
    assert f.loc[15, "post_pre_ratio"] > 2     # pauza wyrównawcza


def test_extract_features_shape_and_no_nans(regular_ecg):
    ecg, r_true = regular_ecg
    feats, aligned = extract_features(ecg, FS, r_true)
    assert len(feats) == len(r_true) == len(aligned)
    assert not feats.isna().any().any()
    # typowe uderzenia są prawie identyczne ze wzorcem pacjenta
    assert feats["template_corr"].median() > 0.95


def test_wide_inverted_beat_differs_from_template():
    rr = np.full(40, 0.8)
    amps = np.ones(41)
    amps[20] = -1.5                            # odwrócony, większy zespół
    ecg, peaks = synthetic_ecg(rr, amplitudes=amps)
    feats, _ = extract_features(ecg, FS, peaks)
    assert feats.loc[20, "template_corr"] < feats["template_corr"].median() - 0.2
