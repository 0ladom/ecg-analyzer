import numpy as np

# Symbole uderzeń w MIT-BIH (wszystko inne to znaczniki: +, ~, |, " itd.)
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


def beat_samples(ann) -> np.ndarray:
    """Zwraca indeksy próbek tylko dla adnotacji, które są uderzeniami."""
    return np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS])


def match_beats(det: np.ndarray, ref: np.ndarray, fs: float, tol: float = 0.150):
    """Zwraca (TP, FP, FN). Każda detekcja może pasować tylko do jednej adnotacji."""
    if len(det) == 0:
        return 0, 0, len(ref)

    tol_samples = int(tol * fs)
    used = np.zeros(len(det), dtype=bool)   # które detekcje już przypisano
    tp = 0
    for r in ref:
        distances = np.abs(det - r).astype(float)
        distances[used] = np.inf             # zajęte detekcje są wykluczone
        min_idx = np.argmin(distances)
        if distances[min_idx] <= tol_samples:
            tp += 1
            used[min_idx] = True

    fn = len(ref) - tp
    fp = int(np.sum(~used))
    return tp, fp, fn


def rhythm_episodes(ann, rhythm: str, n_samples: int):
    """Zwraca listę epizodów (start, koniec) danego rytmu, np. "(VFL".

    W MIT-BIH zmiana rytmu to adnotacja '+' z opisem w aux_note,
    np. "(N", "(AFIB", "(VFL". Epizod trwa do następnej zmiany rytmu
    albo do końca nagrania (n_samples).
    """
    changes = [(s, a.strip("\x00 ")) for s, a in zip(ann.sample, ann.aux_note)
               if a.startswith("(")]
    episodes = []
    for i, (start, name) in enumerate(changes):
        if name == rhythm:
            end = changes[i + 1][0] if i + 1 < len(changes) else n_samples
            episodes.append((start, end))
    return episodes


def outside_episodes(samples: np.ndarray, episodes) -> np.ndarray:
    """Zostawia tylko próbki leżące poza podanymi epizodami."""
    keep = np.ones(len(samples), dtype=bool)
    for start, end in episodes:
        keep &= ~((samples >= start) & (samples < end))
    return samples[keep]
