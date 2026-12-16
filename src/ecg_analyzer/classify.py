"""Klasyfikacja uderzeń AAMI (N, S, V, F, Q) lasem losowym.

Trening na DS1, test na DS2 (de Chazal 2004) – różni pacjenci, czyli uczciwy test.
Podział losowy liczę tylko dla porównania: jest zawyżony, bo model "zna" pacjentów.
S_WEIGHT dobrana walidacją po pacjentach tylko na DS1.

python -m ecg_analyzer.classify          (trening + ocena)
python -m ecg_analyzer.classify --tune   (dobór wagi S)
"""
from pathlib import Path

import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import GroupKFold, train_test_split

from .aami import AAMI_CLASSES, annotated_beats
from .data import load_mlii
from .features import extract_features

DS1 = ["101", "106", "108", "109", "112", "114", "115", "116", "118", "119",
       "122", "124", "201", "203", "205", "207", "208", "209", "215", "220",
       "223", "230"]
DS2 = ["100", "103", "105", "111", "113", "117", "121", "123", "200", "202",
       "210", "212", "213", "214", "219", "221", "222", "228", "231", "232",
       "233", "234"]

MODEL_PATH = Path("models/beat_classifier.joblib")

# mnożnik prawdopodobieństwa S (z tune_s_weight na DS1)
S_WEIGHT = 3.0


def build_dataset(records) -> pd.DataFrame:
    """Cechy + etykiety z adnotacji.

    Uczę na pozycjach z adnotacji, żeby błędy detektora nie mieszały się z klasyfikatorem.
    """
    frames = []
    for rec in records:
        ecg, fs, ann = load_mlii(rec)
        peaks, labels = annotated_beats(ann)
        feats, _ = extract_features(ecg, fs, peaks)
        feats["label"] = labels
        feats["record"] = rec
        frames.append(feats)
    return pd.concat(frames, ignore_index=True)


def make_model() -> RandomForestClassifier:
    """Las losowy z wagami klas – bez nich mówiłby prawie zawsze 'N' (~90% uderzeń)."""
    return RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,          # min. 3 uderzenia w liściu – mniej przeuczenia
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )


def per_class_metrics(y_true, y_pred, classes=AAMI_CLASSES) -> pd.DataFrame:
    """Se i PPV dla każdej klasy (jedna vs reszta)."""
    rows = []
    for c in classes:
        tp = np.sum((y_true == c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        fp = np.sum((y_true != c) & (y_pred == c))
        rows.append({
            "class": c,
            "count": int(np.sum(y_true == c)),
            "TP": int(tp), "FN": int(fn), "FP": int(fp),
            "Se": tp / (tp + fn) if tp + fn else np.nan,
            "PPV": tp / (tp + fp) if tp + fp else np.nan,
        })
    return pd.DataFrame(rows)


def predict_weighted(model, X, s_weight: float = S_WEIGHT) -> np.ndarray:
    """Predykcja z prawdopodobieństwem S pomnożonym przez s_weight."""
    proba = model.predict_proba(X)
    weights = np.array([s_weight if c == "S" else 1.0 for c in model.classes_])
    return model.classes_[np.argmax(proba * weights, axis=1)]


def tune_s_weight(candidates=(1, 2, 3, 5, 8)) -> float:
    """Waga S z GroupKFold na DS1 (podział po nagraniach), kryterium: F1 klasy S."""
    ds1 = build_dataset(DS1)
    cols = feature_columns(ds1)
    X, y, groups = ds1[cols], ds1["label"].to_numpy(), ds1["record"].to_numpy()

    # prawdopodobieństwa spoza treningu dla DS1
    proba = np.zeros((len(y), len(AAMI_CLASSES)))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = make_model().fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])
        for j, c in enumerate(m.classes_):
            proba[te, AAMI_CLASSES.index(c)] = p[:, j]

    best_w, best_f1 = 1.0, -1.0
    for w in candidates:
        weights = np.array([w if c == "S" else 1.0 for c in AAMI_CLASSES])
        pred = np.array(AAMI_CLASSES)[np.argmax(proba * weights, axis=1)]
        m = per_class_metrics(y, pred).set_index("class").loc["S"]
        f1 = 2 * m.Se * m.PPV / (m.Se + m.PPV) if m.Se + m.PPV else 0
        print(f"waga S = {w}: Se = {100 * m.Se:.1f}%, PPV = {100 * m.PPV:.1f}%, F1 = {f1:.3f}")
        if f1 > best_f1:
            best_w, best_f1 = float(w), f1
    print(f"Najlepsza waga S: {best_w}")
    return best_w


def feature_columns(df: pd.DataFrame):
    """Kolumny cech (bez label i record)."""
    return [c for c in df.columns if c not in ("label", "record")]


def train_and_evaluate():
    """DS1 -> DS2 + porównanie z podziałem losowym; zapisuje wyniki i model."""
    print("Ekstrakcja cech...")
    ds1 = build_dataset(DS1)
    ds2 = build_dataset(DS2)
    cols = feature_columns(ds1)

    print("Liczność klas:")
    print(pd.DataFrame({"DS1": ds1["label"].value_counts(),
                        "DS2": ds2["label"].value_counts()})
          .reindex(AAMI_CLASSES).fillna(0).astype(int).to_string())

    # --- między pacjentami (właściwy test) ---
    model = make_model().fit(ds1[cols], ds1["label"])
    pred = predict_weighted(model, ds2[cols])
    inter = per_class_metrics(ds2["label"].to_numpy(), pred)
    acc = np.mean(pred == ds2["label"].to_numpy())

    # --- losowo po uderzeniach (tylko porównanie) ---
    both = pd.concat([ds1, ds2], ignore_index=True)
    tr, te = train_test_split(both, test_size=0.3, random_state=42,
                              stratify=both["label"])
    rnd_pred = predict_weighted(make_model().fit(tr[cols], tr["label"]), te[cols])
    rnd = per_class_metrics(te["label"].to_numpy(), rnd_pred)

    # --- zapis ---
    Path("results").mkdir(exist_ok=True)
    inter.to_csv("results/classification.csv", index=False, float_format="%.4f")
    rnd.to_csv("results/classification_random_split.csv", index=False,
               float_format="%.4f")
    cm = confusion_matrix(ds2["label"], pred, labels=AAMI_CLASSES)
    pd.DataFrame(cm, index=[f"true_{c}" for c in AAMI_CLASSES],
                 columns=[f"pred_{c}" for c in AAMI_CLASSES]
                 ).to_csv("results/confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=AAMI_CLASSES).plot(
        ax=ax, cmap="Blues", values_format="d", colorbar=False)
    # podpisy po angielsku, bo do README
    ax.set_title("Confusion matrix – DS2 (unseen patients)")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class (cardiologists)")
    fig.tight_layout()
    Path("docs/images").mkdir(parents=True, exist_ok=True)
    fig.savefig("docs/images/confusion_matrix.png", dpi=110)

    importances = pd.Series(model.feature_importances_, index=cols)
    importances.sort_values(ascending=False).to_csv(
        "results/feature_importance.csv", header=["importance"], float_format="%.4f")

    # model do dashboardu uczony na DS1 – nagrania z DS2
    # pokazują działanie na nowych pacjentach
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "columns": cols, "train_records": DS1}, MODEL_PATH)

    fmt = lambda df: df.assign(Se=(100 * df.Se).round(1), PPV=(100 * df.PPV).round(1))
    print("\n=== Podział między pacjentami (DS1 -> DS2) ===")
    print(fmt(inter).to_string(index=False))
    print(f"Dokładność ogólna: {100 * acc:.1f}%")
    print("\nMacierz pomyłek (wiersze: prawda, kolumny: predykcja):")
    print(pd.DataFrame(cm, index=AAMI_CLASSES, columns=AAMI_CLASSES).to_string())
    print("\n=== Podział losowy po uderzeniach (zawyżony!) ===")
    print(fmt(rnd).to_string(index=False))
    print("\nNajważniejsze cechy:")
    print(importances.sort_values(ascending=False).head(10).round(3).to_string())


def load_model():
    """Wczytuje model, a jak go jeszcze nie ma – trenuje."""
    if not MODEL_PATH.exists():
        train_and_evaluate()
    return joblib.load(MODEL_PATH)


def classify_beats(ecg: np.ndarray, fs: float, peaks: np.ndarray, bundle=None):
    """Klasyfikuje podane uderzenia. Zwraca (wyrównane szczyty, klasy AAMI)."""
    bundle = bundle or load_model()
    feats, aligned = extract_features(ecg, fs, peaks)
    labels = predict_weighted(bundle["model"], feats[bundle["columns"]])
    return aligned, labels


if __name__ == "__main__":
    if "--tune" in sys.argv:
        tune_s_weight()
    else:
        train_and_evaluate()
