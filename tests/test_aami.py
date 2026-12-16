from types import SimpleNamespace

import numpy as np

from ecg_analyzer.aami import AAMI_MAP, annotated_beats


def test_mapping_of_key_symbols():
    assert AAMI_MAP["L"] == "N"                # blok lewej odnogi – nadal klasa N
    assert AAMI_MAP["A"] == "S"
    assert AAMI_MAP["V"] == "V"
    assert AAMI_MAP["F"] == "F"
    assert AAMI_MAP["/"] == "Q"


def test_annotated_beats_skips_rhythm_markers():
    ann = SimpleNamespace(sample=np.array([1, 2, 3, 4]),
                          symbol=["+", "N", "A", "~"])
    samples, labels = annotated_beats(ann)
    assert list(samples) == [2, 3]
    assert list(labels) == ["N", "S"]
