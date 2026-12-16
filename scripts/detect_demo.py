import numpy as np
import matplotlib.pyplot as plt
from ecg_analyzer.data import load_mlii
from ecg_analyzer.filters import bandpass
from ecg_analyzer.detection import adaptive_peaks, pan_tompkins

ecg, fs, ann = load_mlii("100")    # sygnał MLII, częstotliwość próbkowania, adnotacje

# Etapy pośrednie (te same kroki co w detection.py)
filtered = bandpass(ecg, fs, low=5.0, high=15.0)
deriv = np.gradient(filtered)
squared = deriv ** 2

# Wynik całego algorytmu
r_peaks, mwi = pan_tompkins(ecg, fs)
_, threshold = adaptive_peaks(mwi, fs)                     # próg adaptacyjny (zmienny w czasie)
clean = bandpass(ecg, fs)

# Pierwsze 10 sekund
n = int(10 * fs)
t = np.arange(n) / fs
det = r_peaks[r_peaks < n]                                   # detekcje algorytmu
samples = np.array(ann.sample)
symbols = np.array(ann.symbol)
true = samples[(samples < n) & (symbols != "+")]             # adnotacje kardiologów

fig, axes = plt.subplots(5, 1, figsize=(12, 10), sharex=True)

axes[0].plot(t, filtered[:n])
axes[0].set_title("1. Filtr pasmowy 5–15 Hz")

axes[1].plot(t, deriv[:n])
axes[1].set_title("2. Pochodna")

axes[2].plot(t, squared[:n])
axes[2].set_title("3. Kwadrat")

axes[3].plot(t, mwi[:n])
axes[3].plot(t, threshold[:n], color="r", linestyle="--", label="Próg adaptacyjny")
axes[3].set_title("4. Całkowanie w oknie 150 ms")
axes[3].legend()

axes[4].plot(t, clean[:n])
axes[4].scatter(t[det], clean[det], c="r", s=20, label="Detekcje", zorder=3)
axes[4].scatter(t[true], clean[true], c="g", marker="x", s=60,
                label="Adnotacje kardiologów", zorder=4)
axes[4].set_title("5. EKG z detekcjami i adnotacjami")
axes[4].set_xlabel("Czas [s]")
axes[4].legend()

plt.tight_layout()
plt.show()
