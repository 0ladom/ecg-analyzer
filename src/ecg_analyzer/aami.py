"""Symbole uderzeń MIT-BIH -> klasy AAMI (EC57): N, S, V, F, Q."""
import numpy as np

AAMI_MAP = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
AAMI_CLASSES = ["N", "S", "V", "F", "Q"]


def annotated_beats(ann):
    """(próbki, klasy AAMI) – tylko adnotacje, które są uderzeniami."""
    pairs = [(s, AAMI_MAP[sym]) for s, sym in zip(ann.sample, ann.symbol)
             if sym in AAMI_MAP]
    samples = np.array([p[0] for p in pairs], dtype=int)
    labels = np.array([p[1] for p in pairs])
    return samples, labels
