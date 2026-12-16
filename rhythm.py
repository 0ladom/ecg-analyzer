"""Proste flagi rytmu w oknach czasowych: tachykardia, bradykardia,
nieregularny rytm (podejrzenie migotania przedsionków, AF).

Reguły:
- tachykardia: średnie tętno w oknie > 100 /min,
- bradykardia: średnie tętno w oknie < 60 /min,
- nieregularność: znormalizowany RMSSD (RMSSD / średni RR) odstępów
  między uderzeniami nie-komorowymi > IRREGULAR_THR.

Dlaczego pomijamy uderzenia komorowe (V) przy nieregularności?
Pojedyncze pobudzenie V daje krótki RR i długą pauzę – to też "nieregularność",
ale nie migotanie przedsionków. Uderzeń S nie pomijamy: w AF klasyfikator
często myli zwykłe uderzenia z S (bo przychodzą w nieregularnych odstępach),
a ich usunięcie ukryłoby właśnie tę nieregularność, której szukamy.

Uwaga: to heurystyka edukacyjna, a nie zwalidowany klinicznie detektor AF.

Uruchomienie walidacji:  python rhythm.py
"""
import numpy as np
import pandas as pd

TACHY_BPM = 100
BRADY_BPM = 60
IRREGULAR_THR = 0.20          # dobrane na DS1, patrz tune_irregular_threshold()
WINDOW_S = 30.0
MIN_INTERVALS = 10            # mniej odstępów w oknie = za mało, by ocenić


def window_irregularity(rr: np.ndarray) -> float:
    """Znormalizowany RMSSD: zmienność kolejnych RR względem średniego RR."""
    if len(rr) < 3:
        return float("nan")
    return float(np.sqrt(np.mean(np.diff(rr) ** 2)) / np.mean(rr))


def rhythm_flags(peaks: np.ndarray, labels, fs: float, n_samples: int,
                 window_s: float = WINDOW_S,
                 irregular_thr: float = IRREGULAR_THR) -> pd.DataFrame:
    """Dzieli nagranie na okna i dla każdego zwraca tętno i flagi.

    peaks  – indeksy szczytów R, labels – klasy AAMI tych uderzeń.
    """
    peaks = np.asarray(peaks)
    labels = np.asarray(labels)
    rr = np.diff(peaks) / fs
    rr_end = peaks[1:]                          # odstęp "należy" do okna, w którym się kończy
    non_v = (labels[:-1] != "V") & (labels[1:] != "V")
    physio = (rr >= 0.25) & (rr <= 3.0)         # odrzucamy oczywiste artefakty

    rows = []
    step = int(window_s * fs)
    for start in range(0, n_samples - step + 1, step):
        in_win = (rr_end >= start) & (rr_end < start + step) & physio
        rr_all = rr[in_win]
        rr_irr = rr[in_win & non_v]
        enough = len(rr_all) >= MIN_INTERVALS
        hr = 60.0 / rr_all.mean() if len(rr_all) else float("nan")
        irr = window_irregularity(rr_irr) if len(rr_irr) >= MIN_INTERVALS else float("nan")
        rows.append({
            "start_s": start / fs,
            "end_s": (start + step) / fs,
            "hr_bpm": hr,
            "n_intervals": int(len(rr_all)),
            "irregularity": irr,
            "tachycardia": bool(enough and hr > TACHY_BPM),
            "bradycardia": bool(enough and hr < BRADY_BPM),
            "irregular": bool(not np.isnan(irr) and irr > irregular_thr),
        })
    return pd.DataFrame(rows)


def af_ground_truth(ann, windows: pd.DataFrame, fs: float) -> np.ndarray:
    """Czy okno jest w > 50% migotaniem/trzepotaniem przedsionków wg adnotacji."""
    from validation import rhythm_episodes
    n = int(windows["end_s"].max() * fs) + 1
    af = np.zeros(n, dtype=bool)
    for name in ("(AFIB", "(AFL"):
        for s, e in rhythm_episodes(ann, name, n):
            af[s:e] = True
    return np.array([af[int(r.start_s * fs):int(r.end_s * fs)].mean() > 0.5
                     for r in windows.itertuples()])


def _window_table(records, use_detector: bool, bundle=None) -> pd.DataFrame:
    """Okna z flagami i prawdą o AF dla listy nagrań."""
    from aami import annotated_beats
    from evaluate import load_mlii
    frames = []
    for rec in records:
        ecg, fs, ann = load_mlii(rec)
        if use_detector:
            from classify import classify_beats
            from detection import pan_tompkins
            det, _ = pan_tompkins(ecg, fs)
            peaks, labels = classify_beats(ecg, fs, det, bundle)
        else:
            peaks, labels = annotated_beats(ann)
        w = rhythm_flags(peaks, labels, fs, len(ecg))
        w["af_true"] = af_ground_truth(ann, w, fs)
        w["record"] = rec
        frames.append(w)
    return pd.concat(frames, ignore_index=True)


def _af_metrics(w: pd.DataFrame, thr: float) -> dict:
    """Se i specyficzność flagi nieregularności względem adnotacji AF."""
    w = w.dropna(subset=["irregularity"])
    flag = w["irregularity"] > thr
    truth = w["af_true"]
    tp, fn = (flag & truth).sum(), (~flag & truth).sum()
    tn, fp = (~flag & ~truth).sum(), (flag & ~truth).sum()
    return {"thr": thr, "windows": len(w), "AF_windows": int(truth.sum()),
            "Se": tp / (tp + fn), "Sp": tn / (tn + fp), "PPV": tp / (tp + fp)}


def tune_irregular_threshold(candidates=(0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40)):
    """Dobór progu na DS1 (adnotacje): maksimum średniej z Se i Sp."""
    from classify import DS1
    w = _window_table(DS1, use_detector=False)
    res = pd.DataFrame([_af_metrics(w, t) for t in candidates])
    res["balanced"] = (res.Se + res.Sp) / 2
    print(res.round(3).to_string(index=False))
    return float(res.loc[res.balanced.idxmax(), "thr"])


if __name__ == "__main__":
    from pathlib import Path

    from classify import DS2, load_model

    print("Dobór progu nieregularności na DS1 (rytm z adnotacji):")
    best = tune_irregular_threshold()
    print(f"Najlepszy próg: {best} (w kodzie: IRREGULAR_THR = {IRREGULAR_THR})\n")

    print("Test na DS2, pełny potok: detektor -> klasyfikator (DS1) -> flagi:")
    w = _window_table(DS2, use_detector=True, bundle=load_model())
    m = _af_metrics(w, IRREGULAR_THR)
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()})

    per_rec = w.groupby("record").agg(
        windows=("irregular", "size"), AF_true=("af_true", "sum"),
        flagged_irregular=("irregular", "sum"), tachy=("tachycardia", "sum"),
        brady=("bradycardia", "sum"))
    print(per_rec.to_string())
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame([m]).to_csv("results/af_flag.csv", index=False, float_format="%.4f")
    per_rec.to_csv("results/rhythm_flags_ds2.csv")
