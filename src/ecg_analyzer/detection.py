import numpy as np
from scipy.signal import find_peaks
from .filters import bandpass


def adaptive_peaks(mwi: np.ndarray, fs: float):
    """Wybiera piki QRS z sygnału po całkowaniu progami adaptacyjnymi.

    Wersja reguł z pracy Pan & Tompkins (1985), uproszczona do jednego
    sygnału (mwi):
    - SPKI – bieżący poziom pików uznanych za QRS,
    - NPKI – bieżący poziom pików uznanych za szum,
    - próg THR1 = NPKI + 0.25 * (SPKI - NPKI), próg niższy THR2 = 0.5 * THR1.
    Oba poziomy aktualizujemy średnią wykładniczą (nowy pik ma wagę 1/8),
    więc próg "podąża" za amplitudą sygnału zamiast być stały dla nagrania.

    Searchback: gdy od ostatniego QRS minęło > 1.66 średniego RR,
    wracamy i bierzemy największy pominięty pik powyżej THR2.

    Zwraca (indeksy pików, przebieg progu THR1 – do wykresów).
    """
    refractory = int(0.2 * fs)                       # 200 ms okresu refrakcji
    candidates, _ = find_peaks(mwi, distance=refractory)

    # Inicjalizacja na pierwszych 2 sekundach sygnału
    learn = mwi[: int(2 * fs)]
    spki = 0.25 * learn.max()
    npki = 0.5 * learn.mean()
    thr1 = npki + 0.25 * (spki - npki)

    qrs = []                 # zaakceptowane piki
    rr_recent = []           # ostatnie 8 odstępów RR (w próbkach)
    skipped = []             # piki odrzucone od ostatniego QRS (do searchback)
    thr_trace = np.zeros_like(mwi)
    last_idx = 0

    for c in candidates:
        thr_trace[last_idx:c] = thr1
        last_idx = c
        pk = mwi[c]

        # Searchback: zbyt długa przerwa od ostatniego QRS?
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
                    # pik z searchbacku aktualizuje SPKI z większą wagą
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
    """Wykrywa szczyty R algorytmem Pana-Tompkinsa.

    Zwraca indeksy szczytów R oraz sygnał po całkowaniu (mwi).
    """
    clean = bandpass(ecg, fs)                         # 0.5–40 Hz, do kroku 6

    # 1. Filtr pasmowy 5–15 Hz: pasmo, w którym skupia się energia QRS
    filtered = bandpass(ecg, fs, low=5.0, high=15.0)
    # 2. Pochodna: wzmacnia strome zbocza QRS
    deriv = np.gradient(filtered)
    # 3. Kwadrat: wszystko dodatnie, duże wartości rosną najbardziej
    squared = deriv ** 2
    # 4. Całkowanie w oknie 150 ms (średnia krocząca)
    win = int(0.150 * fs)
    mwi = np.convolve(squared, np.ones(win) / win, mode="same")

    # 5. Wybór pików progami adaptacyjnymi (wcześniej: stały próg
    #    0.3 * percentyl 99 – zawodził, gdy kilka ogromnych zespołów
    #    komorowych lub artefaktów zawyżało percentyl, np. nagranie 228)
    peaks, _ = adaptive_peaks(mwi, fs)

    # 6. Doprecyzowanie: maksimum oczyszczonego EKG w oknie ±0.1 s
    w = int(0.1 * fs)
    r_peaks = []
    for p in peaks:
        start = max(0, p - w)
        end = min(len(clean), p + w)
        r_peaks.append(start + np.argmax(clean[start:end]))

    return np.array(r_peaks), mwi
