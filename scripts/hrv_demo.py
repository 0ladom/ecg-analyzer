"""HRV dla wszystkich nagrań: z naszego detektora vs z adnotacji kardiologów.

- "ref": szczyty R i typy uderzeń z adnotacji (NN = między uderzeniami N),
- "det": szczyty R z detektora Pana-Tompkinsa, bez informacji o typie
  uderzeń (odrzucane są tylko odstępy odstające od lokalnej mediany).
Porównanie pokazuje, ile tracimy, nie znając typu uderzeń.
Zapisuje results/hrv.csv i docs/images/poincare.png.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from ecg_analyzer.aami import annotated_beats
from ecg_analyzer.detection import pan_tompkins
from ecg_analyzer.data import RECORDS, load_mlii
from ecg_analyzer.hrv import nn_intervals, plot_poincare, time_domain

rows = []
for rec in RECORDS:
    ecg, fs, ann = load_mlii(rec)
    ref_peaks, ref_labels = annotated_beats(ann)
    det_peaks, _ = pan_tompkins(ecg, fs)

    ref = time_domain(nn_intervals(ref_peaks, fs, ref_labels))
    det = time_domain(nn_intervals(det_peaks, fs))
    row = {"record": rec}
    for key in ("mean_hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct"):
        row[f"{key}_ref"] = ref[key]
        row[f"{key}_det"] = det[key]
    rows.append(row)

df = pd.DataFrame(rows)
Path("results").mkdir(exist_ok=True)
df.to_csv("results/hrv.csv", index=False, float_format="%.2f")
print(df.round(1).to_string(index=False))

# Zgodność det vs ref: mediana błędu bezwzględnego
for key in ("mean_hr_bpm", "sdnn_ms", "rmssd_ms", "pnn50_pct"):
    err = (df[f"{key}_det"] - df[f"{key}_ref"]).abs()
    print(f"{key:12s} mediana |det - ref| = {err.median():.2f}, max = {err.max():.2f}")

# Wykres Poincarégo: rytm zatokowy (100) vs migotanie przedsionków (221)
# (podpisy po angielsku – rysunek trafia do README)
fig, axes = plt.subplots(1, 2, figsize=(10, 5))
for ax, rec, title in [(axes[0], "100", "Record 100 – sinus rhythm"),
                       (axes[1], "221", "Record 221 – atrial fibrillation")]:
    ecg, fs, ann = load_mlii(rec)
    peaks, labels = annotated_beats(ann)
    plot_poincare(nn_intervals(peaks, fs, labels, max_dev=1.0), ax=ax, title=title,
                  identity_label="line of identity")
fig.tight_layout()
Path("docs/images").mkdir(parents=True, exist_ok=True)
fig.savefig("docs/images/poincare.png", dpi=110)
print("Zapisano: results/hrv.csv, docs/images/poincare.png")
