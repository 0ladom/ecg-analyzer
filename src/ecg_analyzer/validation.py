import numpy as np

# symbole uderzeń; reszta (+, ~, |, " ...) to znaczniki
BEAT_SYMBOLS = set("NLRBAaJSVrFejnE/fQ")


def beat_samples(ann) -> np.ndarray:
    """Próbki tylko dla adnotacji, które są uderzeniami."""
    return np.array([s for s, sym in zip(ann.sample, ann.symbol) if sym in BEAT_SYMBOLS])


def match_beats(det: np.ndarray, ref: np.ndarray, fs: float, tol: float = 0.150):
    """(TP, FP, FN). Jedna detekcja pasuje max do jednej adnotacji."""
    if len(det) == 0:
        return 0, 0, len(ref)

    tol_samples = int(tol * fs)
    used = np.zeros(len(det), dtype=bool)   # które detekcje są już zajęte
    tp = 0
    for r in ref:
        distances = np.abs(det - r).astype(float)
        distances[used] = np.inf             # zajęte odpadają
        min_idx = np.argmin(distances)
        if distances[min_idx] <= tol_samples:
            tp += 1
            used[min_idx] = True

    fn = len(ref) - tp
    fp = int(np.sum(~used))
    return tp, fp, fn


def rhythm_episodes(ann, rhythm: str, n_samples: int):
    """Epizody (start, koniec) danego rytmu, np. "(VFL".

    Zmiana rytmu w MIT-BIH to '+' z opisem w aux_note; epizod trwa
    do następnej zmiany albo do końca nagrania.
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
    """Tylko próbki poza epizodami."""
    keep = np.ones(len(samples), dtype=bool)
    for start, end in episodes:
        keep &= ~((samples >= start) & (samples < end))
    return samples[keep]
