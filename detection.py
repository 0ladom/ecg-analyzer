import numpy as np
from scipy.signal import find_peaks
from filters import bandpass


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

    # 5. Piki powyżej progu, odstęp min. 200 ms (okres refrakcji)
    threshold = 0.3 * np.percentile(mwi, 99)
    peaks, _ = find_peaks(mwi, height=threshold, distance=int(0.2 * fs))

    # 6. Doprecyzowanie: maksimum oczyszczonego EKG w oknie ±0.1 s
    w = int(0.1 * fs)
    r_peaks = []
    for p in peaks:
        start = max(0, p - w)
        end = min(len(clean), p + w)
        r_peaks.append(start + np.argmax(clean[start:end]))

    return np.array(r_peaks), mwi
