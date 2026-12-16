import numpy as np
import matplotlib.pyplot as plt
from ecg_analyzer.data import load_mlii
from ecg_analyzer.filters import bandpass

ecg, fs, ann = load_mlii("100")    # sygnał MLII, częstotliwość próbkowania, adnotacje

ecg_raw = ecg
ecg_filt = bandpass(ecg_raw, fs)
n = int(10 * fs)                   
t = np.arange(n) / fs              


samples = np.array(ann.sample)
symbols = np.array(ann.symbol)
mask = (samples < n) & (symbols != "+") 
beats = samples[mask]

plt.figure(figsize=(12, 4))
plt.plot(t, ecg[:n])
plt.plot(t[beats], ecg[beats], "ro")  
plt.xlabel("Czas [s]")
plt.ylabel("Napięcie [mV]")
plt.title("MIT-BIH 100, odprowadzenie MLII")
plt.show()
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
ax1.plot(t, ecg_raw[:n])
ax1.plot(t[beats], ecg_raw[beats], "ro")
ax1.set_ylabel("Napięcie [mV]")
ax1.set_title("Sygnał surowy")
ax2.plot(t, ecg_filt[:n])
ax2.plot(t[beats], ecg_filt[beats], "ro")
ax2.set_xlabel("Czas [s]")
ax2.set_ylabel("Napięcie [mV]")
ax2.set_title("Sygnał przefiltrowany")
plt.show()  