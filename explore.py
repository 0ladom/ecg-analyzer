import numpy as np
import wfdb
import matplotlib.pyplot as plt

record = wfdb.rdrecord("data/mitdb/100")
ann = wfdb.rdann("data/mitdb/100", "atr")

fs = record.fs
ecg = record.p_signal[:, 0]          # kolumna 0 = MLII

n = int(10 * fs)                    # TODO: ile próbek to 10 sekund?
t = np.arange(n) / fs              # TODO: oś czasu w sekundach dla n próbek (np.arange)

# TODO: wybierz adnotacje z pierwszych 10 s, które są uderzeniami (nie '+')
samples = np.array(ann.sample)
symbols = np.array(ann.symbol)
mask = (samples < n) & (symbols != "+")  # TODO: maska dla próbek < n i symboli != '+'
beats = samples[mask]

plt.figure(figsize=(12, 4))
plt.plot(t, ecg[:n])
plt.plot(t[beats], ecg[beats], "ro")  # TODO: kropki: czas i amplituda w miejscach uderzeń
plt.xlabel("Czas [s]")
plt.ylabel("Napięcie [mV]")
plt.title("MIT-BIH 100, odprowadzenie MLII")
plt.show()