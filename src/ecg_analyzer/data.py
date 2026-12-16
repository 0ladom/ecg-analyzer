"""Nagrania MIT-BIH: lista, pobieranie (python -m ecg_analyzer.data) i wczytywanie."""
from pathlib import Path

import wfdb

DATA_DIR = Path("data/mitdb")

# 102, 104, 107, 217 – pacjenci z rozrusznikiem, pomijam
# (impulsy stymulatora psują detekcję)
ALL_RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
PACED_RECORDS = {"102", "104", "107", "217"}
RECORDS = [r for r in ALL_RECORDS if r not in PACED_RECORDS]


def download_records(records=RECORDS, data_dir: Path = DATA_DIR) -> None:
    """Pobiera brakujące nagrania + adnotacje 'atr'."""
    data_dir = Path(data_dir)
    missing = [r for r in records if not (data_dir / f"{r}.atr").exists()]
    if not missing:
        print(f"Wszystkie {len(records)} nagrania są już w {data_dir}")
        return
    print(f"Pobieranie {len(missing)} nagrań do {data_dir} ...")
    wfdb.dl_database("mitdb", str(data_dir), records=missing,
                     annotators=["atr"], verbose=False)
    print("Gotowe.")


def load_mlii(record_id: str, data_dir: Path = DATA_DIR):
    """(sygnał MLII w mV, fs, adnotacje).

    Kanał biorę po nazwie, bo w 114 MLII jest w kanale 1, a nie 0.
    """
    path = str(Path(data_dir) / record_id)
    record = wfdb.read_record(path, layout="uniform", channel_names=["MLII"])
    ann = wfdb.read_annotations(path, annotator="atr")
    return record.signals.values[:, 0], record.metadata.fs, ann


if __name__ == "__main__":
    download_records()
