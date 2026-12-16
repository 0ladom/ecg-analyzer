# ECG Analyzer – MIT-BIH Arrhythmia Database

> ⚠️ **Educational project – not a medical device.**
> This software was written to learn biomedical signal processing and machine learning.
> It has not been clinically validated and must not be used for diagnosis, monitoring
> or any other medical decision.

Hi! I'm Aleksandra, a Biomedical Engineering student at Gdańsk University of Technology (Poland).
I built this project to understand how ECG analysis really works: how a computer
gets from a raw, noisy signal to *"this beat looks ventricular"* or *"this rhythm is irregular"*.

It started as a single plot of one recording and grew, step by step, into a full pipeline that
runs on the public [MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/)
from PhysioNet. Every step is checked against the annotations made by cardiologists, so the
numbers below show what actually works and what doesn't.

## What it does

1. **Finds every heartbeat (QRS detection)** with the Pan–Tompkins algorithm, using adaptive
   thresholds and search-back.
2. **Checks itself** against the cardiologists' reference annotations on all 44 non-paced records.
3. **Measures heart rate and HRV**: RR/NN intervals, SDNN, RMSSD, pNN50 and a Poincaré plot.
4. **Classifies beats** into the AAMI classes (N, S, V, F, Q) with a Random Forest, evaluated with
   the **inter-patient** DS1/DS2 split of de Chazal et al., i.e. on patients the model has never seen.
5. **Flags rhythm problems**: tachycardia, bradycardia and irregular rhythm (possible atrial fibrillation).
6. **Shows it all in an interactive Streamlit dashboard.**

![Dashboard – record 233 (test set)](docs/images/dashboard_233.png)

**Highlights:** QRS detection reaches **99.66 % sensitivity and 99.71 % positive predictivity**
on 100 733 annotated beats. Ventricular ectopic beats are recognised in unseen patients with
**91.7 % sensitivity and 96.2 % PPV**. Some things work much less well, and the
[results](#results) section explains why.

---

<a id="results"></a>
## Results

All numbers below come from the scripts in this repository. The CSV files are in [`results/`](results/).

### 1. QRS detection (44 records, MLII lead)

A detection counts as correct if it lies within 150 ms of an annotated beat. Following
ANSI/AAMI EC57, the ventricular flutter episode in record 207 (144 s) is excluded, because it
contains no individual QRS complexes to count.

| | TP | FP | FN | Sensitivity (Se) | Positive predictivity (PPV) |
|---|---:|---:|---:|---:|---:|
| **All 44 records** | 100 387 | 295 | 346 | **99.66 %** | **99.71 %** |

Hardest records: 108 (PPV 90.9 %, large P waves and noise), 201 and 203 (Se ≈ 97 %,
atrial fibrillation and changing QRS morphology). Full table: [`results/detection.csv`](results/detection.csv).

**Fixed vs adaptive threshold.** The first version used one fixed threshold per record
(`0.3 × 99th percentile` of the integrated signal). It reached only **Se = 93.0 %** overall and
**15 %** on record 228. A few huge ventricular beats pushed the percentile up, so normal beats
never crossed the threshold. Replacing it with the adaptive signal/noise thresholds and search-back
of the original Pan & Tompkins (1985) paper raised overall Se to **99.66 %**.

### 2. Beat classification – inter-patient evaluation (DS1 → DS2)

The model is trained on 22 patients (DS1) and tested on 22 **different** patients (DS2; see the 201/202 caveat under *Limitations*)
([de Chazal et al., 2004](#references)). This mimics the real use case: classifying beats of a person the
model has never seen.

| AAMI class | Beats in DS2 | Se | PPV |
|---|---:|---:|---:|
| N – normal | 44 259 | 96.8 % | 95.6 % |
| S – supraventricular ectopic | 1 837 | 19.3 % | 20.0 % |
| V – ventricular ectopic | 3 221 | **91.7 %** | **96.2 %** |
| F – fusion | 388 | 2.3 % | 27.3 % |
| Q – unclassifiable | 7 | 0 % | – |

<img src="docs/images/confusion_matrix.png" width="480" alt="Confusion matrix on DS2">

**Why a random split would be misleading.** If the same beats are split randomly (70/30)
instead, the scores look excellent: **S Se 97.6 %, F Se 79.7 %**
([`results/classification_random_split.csv`](results/classification_random_split.csv)). The
reason is that beats of the *same patient* end up in both training and test sets, so the model
partly learns to recognise patients rather than beat types. The inter-patient numbers above are
the honest ones.

**What works and what doesn't, and why:**

- **V beats work well.** They are wide and differently shaped. The most important features are
  correlation with the patient's own median beat and the prematurity of the RR interval.
- **S beats are poor.** Their QRS looks like a normal beat, so the model has to rely almost
  entirely on RR timing. Two records dominate the errors:
  - **Record 232** contains 1 382 of the 1 837 S beats in DS2, and only 11 of them are found. In this
    patient atrial premature beats are the majority. They therefore define the patient's "normal"
    RR interval and median beat shape, and the patient-normalised features see nothing unusual.
    Without record 232, S sensitivity would be about 75 %.
  - **Most false S** come from atrial fibrillation records (222, 219, 221, 210). There, every beat
    arrives at an irregular time and looks "premature".
- **F beats are almost never recognised.** There are only 415 training examples. Fusion beats are
  by definition a mix of a normal and a ventricular beat, so they sit between the two classes.
- **Q** has 8 training and 7 test beats, which is far too few to learn from.

The decision weight of class S (×3) was tuned **only on DS1**, with patient-grouped
cross-validation (`GroupKFold`). DS2 was never used to choose any parameter.

### 3. Heart rate and HRV

HRV is computed from NN intervals: RR intervals between two normal beats, after removing
physiologically implausible values and outliers (> 20 % from the local median).
Running the full pipeline (our detector, without beat labels) and comparing it with the reference
annotations over 44 records gives these median absolute errors: **heart rate 0.08 bpm,
SDNN 2.6 ms, RMSSD 4.5 ms, pNN50 0.8 %**. Errors are much larger in records with frequent
ectopic beats (e.g. 208, 233), which is why the dashboard uses the classifier's labels to exclude
non-normal beats ([`results/hrv.csv`](results/hrv.csv)).

![Poincaré plots: sinus rhythm vs atrial fibrillation](docs/images/poincare.png)

### 4. Rhythm flags (30-second windows)

| Flag | Rule |
|---|---|
| Tachycardia | mean HR > 100 bpm |
| Bradycardia | mean HR < 60 bpm |
| Irregular rhythm (possible AF) | normalised RMSSD of RR intervals between non-ventricular beats > 0.20 |

The irregularity threshold was chosen on DS1. On DS2, running the full pipeline
(detector → classifier → flags) and comparing with the annotated AF/atrial flutter episodes gives
**window-level Se 73 %, specificity 86 %, PPV 49 %**
([`results/af_flag.csv`](results/af_flag.csv)). Most false alarms come from record 232
(frequent atrial premature beats and long pauses) and record 222 (atrial flutter and nodal
rhythm: irregular, but not AF). This is a simple heuristic, not a validated AF detector.

![Dashboard – record 221 with atrial fibrillation](docs/images/dashboard_221.png)

---

## What I learned

- **A detector that looks perfect on one recording can fail badly on another.** My first version
  used a single fixed threshold and worked flawlessly on record 100. On record 228 it found only
  15 % of the beats, because a few huge ventricular beats "stole" the threshold. Switching to the
  adaptive thresholds from the original Pan & Tompkins paper fixed it.
- **How you evaluate matters as much as the model.** With a random train/test split the
  classifier seems to recognise 97.6 % of supraventricular beats. On patients it has never seen,
  it finds 19.3 %. Only the second number tells you how it would work on a new person.
- **Real data is messy.** A large part of the errors comes from a handful of unusual records
  (for example 232, with more atrial premature beats than normal ones). Looking at individual
  failures taught me more than the averages did.

## How this project was built

I wrote the first stages myself (loading the data, filtering, the first Pan–Tompkins version and
the logic for matching detections to annotations), and then developed the rest together with Claude Code, reviewing, running and testing every step. The commit history
shows how the project grew, one stage at a time.

## Project structure

```
ecg-analyzer/
├── app.py                      # Streamlit dashboard
├── src/ecg_analyzer/
│   ├── data.py                 # record lists, PhysioNet download, loading the MLII lead
│   ├── filters.py              # Butterworth band-pass filter (zero-phase)
│   ├── detection.py            # Pan–Tompkins with adaptive thresholds
│   ├── validation.py           # matching detections to annotations, rhythm episodes
│   ├── evaluate.py             # detector validation on all records
│   ├── hrv.py                  # RR/NN intervals, SDNN, RMSSD, pNN50, Poincaré
│   ├── aami.py                 # MIT-BIH symbol → AAMI class mapping
│   ├── features.py             # RR and QRS-morphology features
│   ├── classify.py             # Random Forest, DS1/DS2 split, metrics
│   └── rhythm.py               # tachycardia / bradycardia / irregular-rhythm flags
├── scripts/                    # exploratory plots (raw vs filtered, Pan–Tompkins stages, HRV)
├── tests/                      # pytest suite (synthetic ECG with known R-peak positions)
├── results/                    # CSV results reported above
└── docs/images/                # figures and screenshots
```

Code comments and docstrings are written in Polish, my native language.

## How to run

Requires **Python ≥ 3.12**.

```bash
git clone https://github.com/<your-username>/ecg-analyzer.git && cd ecg-analyzer
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # also installs this package (pip install -e .)

python -m ecg_analyzer.data              # download 44 MIT-BIH records (~85 MB) into data/mitdb
```

Reproduce the results (run from the project root):

```bash
python -m ecg_analyzer.evaluate          # QRS detection → results/detection.csv
python -m ecg_analyzer.classify          # train on DS1, test on DS2 → results/classification*.csv
python -m ecg_analyzer.classify --tune   # (optional) re-tune the class-S weight on DS1
python -m ecg_analyzer.rhythm            # rhythm flags, AF validation on DS2
python scripts/hrv_demo.py               # HRV for all records, Poincaré figure
```

Start the dashboard:

```bash
streamlit run app.py
```

On first start the classifier is trained automatically (about 40 s) and saved to `models/`.

Run the tests:

```bash
pytest
```

The tests use synthetic ECG with known R-peak positions, so they do not need the dataset. One
extra test runs on record 100 if the data has been downloaded. One test is marked `xfail` on purpose
(see *Limitations*).

**Troubleshooting (macOS + iCloud Desktop/Documents):** if `import ecg_analyzer` fails right
after installation, iCloud may have set the *hidden* flag on files inside `.venv`. Python ≥ 3.12
skips hidden `.pth` files. Create the virtual environment outside iCloud (e.g.
`~/.venvs/ecg-analyzer`) and symlink it as `.venv` in the project.

## Limitations

- **Not a medical device.** No clinical validation, no regulatory review. Do not use on patients.
- **One database, one lead.** Everything is developed and tested on MIT-BIH: 48 half-hour
  recordings from 47 patients, recorded in 1975–1979 at 360 Hz, MLII lead. Performance on other
  devices, leads or populations is unknown.
- **The detector is tested on the data it was designed on.** The adaptive thresholds come from
  the literature and were not tuned per record. Still, the MIT-BIH score is not an independent
  test. A known failure mode: if some QRS complexes are ≥ 4× larger than the rest, normal beats are
  absorbed into the noise level and missed (documented by an `xfail` test).
- **The DS1/DS2 split is not perfectly patient-disjoint.** Records 201 (DS1) and 202 (DS2) come
  from the same subject. This is a known property of the standard de Chazal split, kept here so
  the results stay comparable with the literature.
- **Classifier.** S and F sensitivity on unseen patients is low (19 % and 2 %). The model is trained
  on annotated R-peak positions. In the dashboard it classifies beats found by the detector, so
  detection errors propagate.
- **Rhythm flags** are simple threshold rules on 30-second windows. The AF flag confuses AF with
  frequent atrial ectopy and other irregular rhythms. Its threshold was tuned on only two AF
  records in DS1.
- **HRV** from 30-minute arrhythmia recordings is not comparable to standardised short-term
  (5 min, resting) or 24-hour HRV measurements.

## References

- Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng Med Biol Mag. 2001;20(3):45–50.
- Goldberger AL, et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation. 2000;101(23):e215–e220.
- Pan J, Tompkins WJ. *A real-time QRS detection algorithm.* IEEE Trans Biomed Eng. 1985;32(3):230–236.
- de Chazal P, O'Dwyer M, Reilly RB. *Automatic classification of heartbeats using ECG morphology and heartbeat interval features.* IEEE Trans Biomed Eng. 2004;51(7):1196–1206.
- ANSI/AAMI EC57: *Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms.*
- Task Force of the ESC and NASPE. *Heart rate variability: standards of measurement, physiological interpretation and clinical use.* Circulation. 1996;93(5):1043–1065.

## Data

The MIT-BIH Arrhythmia Database is available from PhysioNet under the
[Open Data Commons Attribution License v1.0](https://physionet.org/content/mitdb/view-license/1.0.0/).
The data is **not** included in this repository. Download it with `python -m ecg_analyzer.data`.
