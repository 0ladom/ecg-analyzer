import numpy as np

from ecg_analyzer.classify import per_class_metrics
from ecg_analyzer.rhythm import rhythm_flags

FS = 360


def flags_for(rr):
    peaks = np.concatenate([[0], np.cumsum(np.round(np.asarray(rr) * FS))]).astype(int)
    labels = np.array(["N"] * len(peaks))
    return rhythm_flags(peaks, labels, FS, int(peaks[-1]) + 1)


def test_tachycardia():
    f = flags_for(np.full(200, 0.5))           # 120 /min
    assert f["tachycardia"].all() and not f["bradycardia"].any()


def test_bradycardia():
    f = flags_for(np.full(100, 1.2))           # 50 /min
    assert f["bradycardia"].all() and not f["tachycardia"].any()


def test_regular_rhythm_is_not_irregular():
    rng = np.random.default_rng(0)
    f = flags_for(0.8 + 0.01 * rng.standard_normal(300))
    assert not f["irregular"].any()


def test_chaotic_rhythm_is_irregular():
    rng = np.random.default_rng(0)
    f = flags_for(rng.uniform(0.45, 1.1, 300))  # RR jak w migotaniu przedsionków
    assert f["irregular"].all()


def test_ventricular_beats_do_not_trigger_irregularity():
    rr = np.full(300, 0.8)
    rr[::8] = 0.45                              # częste pobudzenia V...
    rr[1::8] = 1.15                             # ...z pauzą wyrównawczą
    peaks = np.concatenate([[0], np.cumsum(np.round(rr * FS))]).astype(int)
    labels = np.array(["N"] * len(peaks))
    labels[1::8] = "V"                          # uderzenie kończące krótki RR
    f = rhythm_flags(peaks, labels, FS, int(peaks[-1]) + 1)
    assert not f["irregular"].any()


def test_per_class_metrics():
    y_true = np.array(["N", "N", "V", "V", "S"])
    y_pred = np.array(["N", "V", "V", "V", "N"])
    m = per_class_metrics(y_true, y_pred).set_index("class")
    assert m.loc["V", "Se"] == 1.0 and m.loc["V", "PPV"] == 2 / 3
    assert m.loc["S", "Se"] == 0.0
