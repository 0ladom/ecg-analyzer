"""Cechy uderzeń do klasyfikacji: rytm (RR) + kształt QRS.

Część cech normalizuję do pacjenta (RR / mediana RR, korelacja z jego
typowym uderzeniem) – model ma się uczyć odstępstwa od normy pacjenta,
a nie konkretnych wartości, które u nowej osoby będą inne.
"""
import numpy as np
import pandas as pd

from .filters import bandpass

# okna wokół R [s]
QRS_WIN = (-0.10, 0.10)     # sam QRS
BEAT_WIN = (-0.25, 0.40)    # całe uderzenie z T – do wzorca
N_QRS_POINTS = 20           # QRS zmniejszony do tylu punktów


def align_peaks(clean: np.ndarray, peaks: np.ndarray, fs: float,
                search: float = 0.075) -> np.ndarray:
    """Przesuwa szczyty na max |sygnału| w ±search.

    Detekcje i adnotacje wyrównuję tak samo, żeby model widział te same "kadry".
    """
    w = int(search * fs)
    aligned = np.empty_like(peaks)
    for i, p in enumerate(peaks):
        start, end = max(0, p - w), min(len(clean), p + w + 1)
        aligned[i] = start + np.argmax(np.abs(clean[start:end]))
    return aligned


def _windows(signal: np.ndarray, centers: np.ndarray, fs: float, win):
    """Wycinki sygnału (uderzenie × próbka) wokół środków."""
    offsets = np.arange(int(win[0] * fs), int(win[1] * fs))
    idx = centers[:, None] + offsets[None, :]
    idx = np.clip(idx, 0, len(signal) - 1)      # na brzegach powielam skrajną próbkę
    return signal[idx]


def rr_features(peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """Cechy RR każdego uderzenia; skrajne uderzenia dostają RR sąsiada."""
    rr = np.diff(peaks) / fs
    pre = np.r_[rr[0], rr]                 # RR przed
    post = np.r_[rr, rr[-1]]               # RR po
    # średnia z ostatnich 10 RR
    local = pd.Series(pre).rolling(10, min_periods=1).mean().to_numpy()
    record_mean = np.median(rr)            # mediana – pojedyncze pauzy jej nie ruszą
    return pd.DataFrame({
        "pre_rr": pre,
        "post_rr": post,
        "local_rr": local,
        "pre_rr_norm": pre / record_mean,      # jak bardzo za wcześnie
        "post_rr_norm": post / record_mean,
        "local_rr_norm": local / record_mean,
        "pre_local_ratio": pre / local,        # za wcześnie vs ostatnie uderzenia
        "post_pre_ratio": post / pre,          # pauza wyrównawcza
    })


def morphology_features(clean: np.ndarray, peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """Kształt QRS względem typowego uderzenia pacjenta."""
    beats = _windows(clean, peaks, fs, BEAT_WIN)
    qrs = _windows(clean, peaks, fs, QRS_WIN)

    # odejmuję linię bazową (mediana okna)
    baseline = np.median(beats, axis=1, keepdims=True)
    beats = beats - baseline
    qrs = qrs - baseline

    # wzorzec pacjenta = mediana uderzeń
    # (większość to N, więc to "normalny" kształt)
    template = np.median(beats, axis=0)
    scale = np.max(np.abs(template)) or 1.0

    # korelacja ze wzorcem: ~1 = typowe uderzenie
    b = beats - beats.mean(axis=1, keepdims=True)
    t = template - template.mean()
    corr = (b @ t) / (np.linalg.norm(b, axis=1) * np.linalg.norm(t) + 1e-12)

    # szerokość QRS: czas, gdy |sygnał| > 30% maksimum
    abs_qrs = np.abs(qrs)
    width = (abs_qrs > 0.3 * abs_qrs.max(axis=1, keepdims=True)).sum(axis=1) / fs

    qrs_n = qrs / scale
    df = pd.DataFrame({
        "template_corr": corr,
        "qrs_width": width,
        "r_amp": qrs_n.max(axis=1),               # max w górę
        "s_amp": qrs_n.min(axis=1),               # max w dół
        "qrs_energy": np.sum(qrs_n ** 2, axis=1) / qrs_n.shape[1],
        "beat_diff": np.sqrt(np.mean(((beats - template) / scale) ** 2, axis=1)),
    })

    # QRS uśredniony do N_QRS_POINTS punktów
    chunks = np.array_split(np.arange(qrs_n.shape[1]), N_QRS_POINTS)
    for k, ch in enumerate(chunks):
        df[f"qrs_{k:02d}"] = qrs_n[:, ch].mean(axis=1)
    return df


def extract_features(ecg: np.ndarray, fs: float, peaks: np.ndarray):
    """Wszystkie cechy. Zwraca (cechy, wyrównane szczyty). Min. 3 uderzenia."""
    clean = bandpass(ecg, fs)
    peaks = align_peaks(clean, np.asarray(peaks, dtype=int), fs)
    feats = pd.concat([rr_features(peaks, fs),
                       morphology_features(clean, peaks, fs)], axis=1)
    return feats, peaks
