"""Walidacja detektora na wszystkich nagraniach -> results/detection.csv.

Epizody VFL wyłączone (EC57) – nie ma tam pojedynczych QRS (tylko nagranie 207).
python -m ecg_analyzer.evaluate
"""
from pathlib import Path

import pandas as pd

from .data import RECORDS, load_mlii
from .detection import pan_tompkins
from .validation import beat_samples, match_beats, outside_episodes, rhythm_episodes

RESULTS_DIR = Path("results")


def evaluate_record(record_id: str, tol: float = 0.150) -> dict:
    """Metryki detekcji dla jednego nagrania."""
    ecg, fs, ann = load_mlii(record_id)
    detected, _ = pan_tompkins(ecg, fs)
    reference = beat_samples(ann)

    # VFL out (EC57) – i detekcje, i adnotacje
    vfl = rhythm_episodes(ann, "(VFL", len(ecg))
    detected = outside_episodes(detected, vfl)
    reference = outside_episodes(reference, vfl)
    tp, fp, fn = match_beats(detected, reference, fs, tol=tol)
    return {
        "record": record_id,
        "beats": len(reference),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        # Se: ile prawdziwych uderzeń znalazłam
        "Se": tp / (tp + fn) if tp + fn else float("nan"),
        # PPV: ile moich detekcji to prawdziwe uderzenia
        "PPV": tp / (tp + fp) if tp + fp else float("nan"),
        # ile sekund wyleciało jako VFL
        "excluded_s": round(sum(e - s for s, e in vfl) / fs, 1),
    }


def evaluate_all(records=RECORDS) -> pd.DataFrame:
    """Wszystkie nagrania + wiersz TOTAL (z sumy TP/FP/FN, a nie średnia z Se)."""
    df = pd.DataFrame([evaluate_record(r) for r in records])
    tp, fp, fn = df["TP"].sum(), df["FP"].sum(), df["FN"].sum()
    total = {"record": "TOTAL", "beats": df["beats"].sum(), "TP": tp, "FP": fp,
             "FN": fn, "Se": tp / (tp + fn), "PPV": tp / (tp + fp),
             "excluded_s": df["excluded_s"].sum()}
    return pd.concat([df, pd.DataFrame([total])], ignore_index=True)


if __name__ == "__main__":
    results = evaluate_all()

    RESULTS_DIR.mkdir(exist_ok=True)
    results.to_csv(RESULTS_DIR / "detection.csv", index=False, float_format="%.4f")

    # Se i PPV w % do wydruku
    shown = results.copy()
    shown["Se"] = (100 * shown["Se"]).map("{:.2f}%".format)
    shown["PPV"] = (100 * shown["PPV"]).map("{:.2f}%".format)
    print(shown.to_string(index=False))
    print(f"\nZapisano: {RESULTS_DIR / 'detection.csv'}")
