"""Tętno i HRV w dziedzinie czasu.

NN = RR między dwoma uderzeniami N (pobudzenia dodatkowe sztucznie zawyżają zmienność).
SDNN – całkowita zmienność, RMSSD – z uderzenia na uderzenie, pNN50 – % różnic > 50 ms.
Poincaré: SD1 w poprzek linii tożsamości, SD2 wzdłuż.
"""
import numpy as np
from scipy.ndimage import median_filter


def rr_intervals(r_peaks: np.ndarray, fs: float) -> np.ndarray:
    """RR [s] z indeksów szczytów."""
    return np.diff(np.asarray(r_peaks)) / fs


def heart_rate(rr: np.ndarray) -> np.ndarray:
    """Tętno chwilowe [/min] z RR [s]."""
    return 60.0 / np.asarray(rr)


def nn_intervals(r_peaks: np.ndarray, fs: float, labels=None,
                 min_rr: float = 0.3, max_rr: float = 2.0,
                 max_dev: float = 0.2) -> np.ndarray:
    """Odstępy NN [s].

    Wyrzucam RR, gdy: któreś uderzenie nie jest N (jeśli są labels), RR jest
    poza [min_rr, max_rr] albo odbiega o > max_dev od mediany 11 sąsiadów.
    """
    rr = rr_intervals(r_peaks, fs)
    keep = (rr >= min_rr) & (rr <= max_rr)

    if labels is not None:
        labels = np.asarray(labels)
        keep &= (labels[:-1] == "N") & (labels[1:] == "N")

    if len(rr) >= 3:
        local_median = median_filter(rr, size=11, mode="nearest")
        keep &= np.abs(rr - local_median) <= max_dev * local_median

    return rr[keep]


def time_domain(nn: np.ndarray) -> dict:
    """Parametry HRV z NN [s].

    Różnice liczę po filtrowaniu – przy kilku wyrzuconych RR to bez znaczenia.
    """
    nn = np.asarray(nn)
    if len(nn) < 3:
        return {k: float("nan") for k in
                ("n_nn", "mean_rr_ms", "mean_hr_bpm", "sdnn_ms", "rmssd_ms",
                 "pnn50_pct", "sd1_ms", "sd2_ms")} | {"n_nn": len(nn)}
    diff = np.diff(nn)
    sdnn = np.std(nn, ddof=1)
    sd1, sd2 = poincare_sd(nn)
    result = {
        "n_nn": len(nn),
        "mean_rr_ms": 1000 * nn.mean(),
        "mean_hr_bpm": 60.0 / nn.mean(),
        "sdnn_ms": 1000 * sdnn,
        "rmssd_ms": 1000 * np.sqrt(np.mean(diff ** 2)),
        "pnn50_pct": 100 * np.mean(np.abs(diff) > 0.050),
        "sd1_ms": 1000 * sd1,
        "sd2_ms": 1000 * sd2,
    }
    return {k: float(v) if k != "n_nn" else v for k, v in result.items()}


def poincare_sd(nn: np.ndarray):
    """SD1 i SD2 [s] – punkty (NN[n], NN[n+1]) obrócone o 45°."""
    x, y = nn[:-1], nn[1:]
    sd1 = np.std((y - x) / np.sqrt(2), ddof=1)
    sd2 = np.std((y + x) / np.sqrt(2), ddof=1)
    return sd1, sd2


def plot_poincare(nn: np.ndarray, ax=None, title: str = "Wykres Poincarégo",
                  identity_label: str = "linia tożsamości"):
    """Wykres Poincarégo w ms z elipsą SD1/SD2. Zwraca oś.

    identity_label – podpis linii tożsamości (po angielsku do README).
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse

    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5))
    nn_ms = 1000 * np.asarray(nn)
    x, y = nn_ms[:-1], nn_ms[1:]
    ax.scatter(x, y, s=4, alpha=0.4)

    lo, hi = nn_ms.min() - 50, nn_ms.max() + 50
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label=identity_label)

    if len(nn_ms) >= 3:
        sd1, sd2 = poincare_sd(nn_ms)
        center = nn_ms.mean()
        # elipsa: SD2 wzdłuż linii tożsamości, SD1 w poprzek
        ax.add_patch(Ellipse((center, center), width=2 * sd2, height=2 * sd1,
                             angle=45, fill=False, color="r", lw=1.5,
                             label=f"SD1={sd1:.0f} ms, SD2={sd2:.0f} ms"))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("NN[n] [ms]")
    ax.set_ylabel("NN[n+1] [ms]")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    return ax
