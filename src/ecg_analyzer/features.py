"""Cechy pojedynczych uderzeń do klasyfikacji AAMI.

Dwie grupy cech:
1. Rytm (odstępy RR) – pobudzenia przedwczesne (S, V) przychodzą za wcześnie
   (krótki RR poprzedzający) i często po nich jest pauza (długi RR następny).
2. Kształt (morfologia) zespołu QRS – pobudzenia komorowe (V) są szerokie
   i zniekształcone, bo pobudzenie nie idzie układem przewodzącym.

Ważne przy podziale między pacjentami: amplitudy i tętno bardzo różnią się
między ludźmi, więc część cech normalizujemy względem danego nagrania
(np. RR / średni RR pacjenta, korelacja z typowym uderzeniem pacjenta).
Dzięki temu model uczy się "odstępstwa od normy tego pacjenta", a nie
konkretnych wartości, które u nowego pacjenta będą inne.
"""
import numpy as np
import pandas as pd

from .filters import bandpass

# Okna względem szczytu R [s]
QRS_WIN = (-0.10, 0.10)     # sam zespół QRS
BEAT_WIN = (-0.25, 0.40)    # całe uderzenie z falą T – do wzorca pacjenta
N_QRS_POINTS = 20           # do ilu punktów zmniejszamy okno QRS


def align_peaks(clean: np.ndarray, peaks: np.ndarray, fs: float,
                search: float = 0.075) -> np.ndarray:
    """Przesuwa każdy szczyt na maksimum |sygnału| w oknie ±search.

    Detektor i adnotacje mogą wskazywać nieco inne punkty zespołu
    (zwłaszcza przy ujemnych QRS). Wyrównanie obu tą samą regułą sprawia,
    że model uczony na adnotacjach widzi te same "kadry" co przy detekcjach.
    """
    w = int(search * fs)
    aligned = np.empty_like(peaks)
    for i, p in enumerate(peaks):
        start, end = max(0, p - w), min(len(clean), p + w + 1)
        aligned[i] = start + np.argmax(np.abs(clean[start:end]))
    return aligned


def _windows(signal: np.ndarray, centers: np.ndarray, fs: float, win):
    """Macierz wycinków sygnału (uderzenie × próbka) wokół podanych środków."""
    offsets = np.arange(int(win[0] * fs), int(win[1] * fs))
    idx = centers[:, None] + offsets[None, :]
    idx = np.clip(idx, 0, len(signal) - 1)      # brzegi: powielamy skrajną próbkę
    return signal[idx]


def rr_features(peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """Cechy RR dla każdego uderzenia (w sekundach i jako proporcje).

    Pierwsze i ostatnie uderzenie nie mają jednego z sąsiadów – uzupełniamy
    je wartością sąsiedniego odstępu, żeby nie tracić uderzeń.
    """
    rr = np.diff(peaks) / fs
    pre = np.r_[rr[0], rr]                 # RR poprzedzający uderzenie
    post = np.r_[rr, rr[-1]]               # RR następujący po uderzeniu
    # średnia lokalna: ostatnie 10 odstępów poprzedzających (z bieżącym)
    local = pd.Series(pre).rolling(10, min_periods=1).mean().to_numpy()
    record_mean = np.median(rr)            # mediana – odporna na pojedyncze pauzy
    return pd.DataFrame({
        "pre_rr": pre,
        "post_rr": post,
        "local_rr": local,
        "pre_rr_norm": pre / record_mean,      # jak bardzo przedwcześnie?
        "post_rr_norm": post / record_mean,
        "local_rr_norm": local / record_mean,
        "pre_local_ratio": pre / local,        # przedwczesność względem ostatnich uderzeń
        "post_pre_ratio": post / pre,          # pauza wyrównawcza po pobudzeniu
    })


def morphology_features(clean: np.ndarray, peaks: np.ndarray, fs: float) -> pd.DataFrame:
    """Cechy kształtu QRS, znormalizowane względem typowego uderzenia pacjenta."""
    beats = _windows(clean, peaks, fs, BEAT_WIN)
    qrs = _windows(clean, peaks, fs, QRS_WIN)

    # Usunięcie przesunięcia linii bazowej: odejmujemy medianę okna uderzenia
    baseline = np.median(beats, axis=1, keepdims=True)
    beats = beats - baseline
    qrs = qrs - baseline

    # Typowe uderzenie pacjenta = mediana wszystkich uderzeń w nagraniu
    # (większość uderzeń jest normalna, więc mediana to "normalny" kształt)
    template = np.median(beats, axis=0)
    scale = np.max(np.abs(template)) or 1.0

    # Korelacja każdego uderzenia z wzorcem: ~1 = kształt typowy dla pacjenta
    b = beats - beats.mean(axis=1, keepdims=True)
    t = template - template.mean()
    corr = (b @ t) / (np.linalg.norm(b, axis=1) * np.linalg.norm(t) + 1e-12)

    # Szerokość QRS: czas, w którym |sygnał| > 30% maksimum w oknie QRS
    abs_qrs = np.abs(qrs)
    width = (abs_qrs > 0.3 * abs_qrs.max(axis=1, keepdims=True)).sum(axis=1) / fs

    qrs_n = qrs / scale
    df = pd.DataFrame({
        "template_corr": corr,
        "qrs_width": width,
        "r_amp": qrs_n.max(axis=1),               # największe wychylenie dodatnie
        "s_amp": qrs_n.min(axis=1),               # największe wychylenie ujemne
        "qrs_energy": np.sum(qrs_n ** 2, axis=1) / qrs_n.shape[1],
        "beat_diff": np.sqrt(np.mean(((beats - template) / scale) ** 2, axis=1)),
    })

    # Kształt QRS zmniejszony do N_QRS_POINTS punktów (średnie w przedziałach)
    chunks = np.array_split(np.arange(qrs_n.shape[1]), N_QRS_POINTS)
    for k, ch in enumerate(chunks):
        df[f"qrs_{k:02d}"] = qrs_n[:, ch].mean(axis=1)
    return df


def extract_features(ecg: np.ndarray, fs: float, peaks: np.ndarray):
    """Pełny zestaw cech dla uderzeń w nagraniu.

    Zwraca (DataFrame cech, wyrównane pozycje szczytów).
    Wymaga co najmniej 3 uderzeń.
    """
    clean = bandpass(ecg, fs)
    peaks = align_peaks(clean, np.asarray(peaks, dtype=int), fs)
    feats = pd.concat([rr_features(peaks, fs),
                       morphology_features(clean, peaks, fs)], axis=1)
    return feats, peaks
