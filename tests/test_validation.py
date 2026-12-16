from types import SimpleNamespace

import numpy as np

from ecg_analyzer.validation import (beat_samples, match_beats,
                                     outside_episodes, rhythm_episodes)

FS = 100   # 1 próbka = 10 ms, łatwo liczyć w pamięci


def test_perfect_match():
    ref = np.array([100, 200, 300])
    assert match_beats(ref, ref, FS) == (3, 0, 0)


def test_tolerance():
    ref = np.array([100, 200, 300])
    det = np.array([110, 215, 330])            # przesunięcia 100, 150, 300 ms
    assert match_beats(det, ref, FS, tol=0.150) == (2, 1, 1)


def test_one_detection_matches_only_one_beat():
    ref = np.array([100, 105])                 # dwa uderzenia blisko siebie
    det = np.array([102])
    assert match_beats(det, ref, FS) == (1, 0, 1)


def test_no_detections():
    assert match_beats(np.array([], dtype=int), np.array([1, 2]), FS) == (0, 0, 2)


def test_beat_samples_skips_non_beat_annotations():
    ann = SimpleNamespace(sample=np.array([10, 20, 30, 40]),
                          symbol=["N", "+", "V", "~"])
    assert list(beat_samples(ann)) == [10, 30]


def test_rhythm_episodes_and_exclusion():
    ann = SimpleNamespace(sample=np.array([0, 500, 800]),
                          aux_note=["(N", "(VFL", "(N"])
    episodes = rhythm_episodes(ann, "(VFL", n_samples=1000)
    assert episodes == [(500, 800)]
    kept = outside_episodes(np.array([100, 600, 900]), episodes)
    assert list(kept) == [100, 900]
