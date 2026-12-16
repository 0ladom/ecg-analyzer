"""Mapowanie symboli uderzeń MIT-BIH na klasy AAMI (norma ANSI/AAMI EC57).

N – uderzenia normalne i zatokowe z blokiem odnogi (N, L, R) oraz
    pobudzenia zastępcze (e, j),
S – pobudzenia nadkomorowe przedwczesne/ektopowe (A, a, J, S),
V – pobudzenia komorowe (V, E),
F – zlanie pobudzenia komorowego i normalnego (F),
Q – nieklasyfikowalne i stymulowane (/, f, Q).
"""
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
    """Zwraca (indeksy próbek, klasy AAMI) dla adnotacji będących uderzeniami."""
    pairs = [(s, AAMI_MAP[sym]) for s, sym in zip(ann.sample, ann.symbol)
             if sym in AAMI_MAP]
    samples = np.array([p[0] for p in pairs], dtype=int)
    labels = np.array([p[1] for p in pairs])
    return samples, labels
