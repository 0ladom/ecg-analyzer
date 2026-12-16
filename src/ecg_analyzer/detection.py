import numpy as np
from scipy.signal import find_peaks
from .filters import bandpass


def adaptive_peaks(mwi: np.ndarray, fs: float):
    """Progi adaptacyjne z Pan & Tompkins (1985), tylko na mwi.

    SPKI / NPKI – poziom pików QRS / szumu (średnia wykładnicza, waga 1/8).
    THR1 = NPKI + 0.25 * (SPKI - NPKI), THR2 = THR1 / 2.
    Searchback: przerwa > 1.66 * śr. RR -> biorę największy pominięty pik > THR2.
    Zwraca (piki, THR1 w czasie – do wykresów).
    """
    refractory = int(0.2 * fs)                       # 200 ms refrakcji
    candidates, _ = find_peaks(mwi, distance=refractory)

    # start: pierwsze 2 s
    learn = mwi[: int(2 * fs)]
    spki = 0.25 * learn.max()
    npki = 0.5 * learn.mean()
    thr1 = npki + 0.25 * (spki - npki)

    qrs = []                 # przyjęte piki
    rr_recent = []           # ostatnie 8 RR (w próbkach)
    skipped = []             # odrzucone od ostatniego QRS
    thr_trace = np.zeros_like(mwi)
    last_idx = 0

    for c in candidates:
        thr_trace[last_idx:c] = thr1
        last_idx = c
        pk = mwi[c]

        # searchback – za długa przerwa?
        if qrs and rr_recent:
            rr_avg = np.mean(rr_recent)
            if c - qrs[-1] > 1.66 * rr_avg:
                thr2 = 0.5 * thr1
                cands = [s for s in skipped
                         if mwi[s] > thr2 and s - qrs[-1] > refractory]
                if cands:
                    best = max(cands, key=lambda s: mwi[s])
                    rr_recent = (rr_recent + [best - qrs[-1]])[-8:]
                    qrs.append(best)
                    # pik z searchbacku liczy się mocniej
                    spki = 0.25 * mwi[best] + 0.75 * spki
                    skipped = [s for s in skipped if s > best]

        if pk > thr1 and (not qrs or c - qrs[-1] > refractory):
            if qrs:
                rr_recent = (rr_recent + [c - qrs[-1]])[-8:]
            qrs.append(c)
            spki = 0.125 * pk + 0.875 * spki
            skipped = []
        else:
            npki = 0.125 * pk + 0.875 * npki
            skipped.append(c)

        thr1 = npki + 0.25 * (spki - npki)

    thr_trace[last_idx:] = thr1
    return np.array(qrs, dtype=int), thr_trace


def pan_tompkins(ecg: np.ndarray, fs: float):
    """Szczyty R algorytmem Pana-Tompkinsa. Zwraca (r_peaks, mwi)."""
    clean = bandpass(ecg, fs)                         # 0.5–40 Hz, do kroku 6

    # 1. 5–15 Hz – tu jest energia QRS
    filtered = bandpass(ecg, fs, low=5.0, high=15.0)
    # 2. pochodna – strome zbocza QRS
    deriv = np.gradient(filtered)
    # 3. kwadrat – duże wartości rosną najbardziej
    squared = deriv ** 2
    # 4. średnia krocząca 150 ms
    win = int(0.150 * fs)
    mwi = np.convolve(squared, np.ones(win) / win, mode="same")

    # 5. progi adaptacyjne (stały próg 0.3 * p99 padał,
    #    gdy kilka ogromnych QRS zawyżało percentyl,
    #    np. nagranie 228)
    peaks, _ = adaptive_peaks(mwi, fs)

    # 6. prawdziwy szczyt: max w ±0.1 s
    w = int(0.1 * fs)
    r_peaks = []
    for p in peaks:
        start = max(0, p - w)
        end = min(len(clean), p + w)
        r_peaks.append(start + np.argmax(clean[start:end]))

    return np.array(r_peaks), mwi
