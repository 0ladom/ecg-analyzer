"""Dashboard Streamlit: analiza nagrania EKG z bazy MIT-BIH.

Uruchomienie:  streamlit run app.py

Interfejs jest po angielsku (projekt w portfolio na GitHubie),
komentarze w kodzie – po polsku.
"""
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from ecg_analyzer.aami import AAMI_CLASSES, annotated_beats
from ecg_analyzer.classify import DS1, classify_beats, load_model
from ecg_analyzer.detection import pan_tompkins
from ecg_analyzer.data import DATA_DIR, PACED_RECORDS, load_mlii
from ecg_analyzer.filters import bandpass
from ecg_analyzer.hrv import nn_intervals, plot_poincare, time_domain
from ecg_analyzer.rhythm import rhythm_flags
from ecg_analyzer.validation import match_beats

CLASS_NAMES = {
    "N": "N – normal",
    "S": "S – supraventricular ectopic",
    "V": "V – ventricular ectopic",
    "F": "F – fusion",
    "Q": "Q – unknown",
}
CLASS_COLORS = {"N": "#4C78A8", "S": "#F58518", "V": "#E45756",
                "F": "#B279A2", "Q": "#9D9D9D"}

st.set_page_config(page_title="ECG Analyzer – MIT-BIH", layout="wide")


# ---------- Obliczenia (cache: liczone raz na nagranie) ----------

@st.cache_resource
def get_model():
    """Model wczytywany raz na cały czas działania aplikacji."""
    return load_model()


@st.cache_data(show_spinner="Analysing record...")
def analyse(record_id: str) -> dict:
    """Cały potok dla nagrania: detekcja -> klasyfikacja -> HRV -> flagi."""
    ecg, fs, ann = load_mlii(record_id)
    detected, _ = pan_tompkins(ecg, fs)
    peaks, labels = classify_beats(ecg, fs, detected, get_model())

    nn = nn_intervals(peaks, fs, labels)
    flags = rhythm_flags(peaks, labels, fs, len(ecg))

    ref_peaks, ref_labels = annotated_beats(ann)
    tp, fp, fn = match_beats(peaks, ref_peaks, fs)

    return {
        "fs": fs,
        "clean": bandpass(ecg, fs),
        "peaks": peaks,
        "labels": labels,
        "nn": nn,
        "hrv": time_domain(nn),
        "flags": flags,
        "ref_peaks": ref_peaks,
        "ref_labels": ref_labels,
        "detection": {"TP": tp, "FP": fp, "FN": fn},
    }


def available_records():
    """Nagrania obecne w data/mitdb (bez nagrań z rozrusznikiem)."""
    recs = sorted(p.stem for p in Path(DATA_DIR).glob("*.hea"))
    return [r for r in recs if r not in PACED_RECORDS]


def fmt_time(seconds: float) -> str:
    """Sekundy -> mm:ss."""
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


# ---------- Panel boczny ----------

records = available_records()
if not records:
    st.error(f"No records found in `{DATA_DIR}`. Download them first – see README.")
    st.stop()

with st.sidebar:
    st.header("Record")
    record_id = st.selectbox("MIT-BIH record", records,
                             index=records.index("233") if "233" in records else 0)
    res = analyse(record_id)
    fs = res["fs"]
    duration = len(res["clean"]) / fs

    st.header("Segment")
    window = st.slider("Window length [s]", 5, 60, 10)
    start = st.slider("Start [s]", 0, int(duration - window), 0, step=1,
                      format="%d s")
    show_ref = st.checkbox("Show cardiologist annotations", value=True)

    if record_id in DS1:
        st.warning("This record belongs to the **training set (DS1)** – "
                   "classification results here are optimistic.")
    else:
        st.success("This record belongs to the **test set (DS2)** – "
                   "the model has never seen this patient.")

# ---------- Nagłówek i podsumowanie ----------

st.title(f"ECG Analyzer – MIT-BIH record {record_id}")
st.caption("Educational project – **not a medical device**. "
           "Results must not be used for diagnosis.")

hrv = res["hrv"]
labels = res["labels"]
cols = st.columns(6)
cols[0].metric("Mean heart rate", f"{60 * len(labels) / duration:.0f} bpm")
cols[1].metric("Beats detected", f"{len(labels)}")
cols[2].metric("Ectopic beats (S+V)",
               f"{np.isin(labels, ['S', 'V']).sum()}")
cols[3].metric("SDNN", f"{hrv['sdnn_ms']:.0f} ms")
cols[4].metric("RMSSD", f"{hrv['rmssd_ms']:.0f} ms")
cols[5].metric("pNN50", f"{hrv['pnn50_pct']:.1f} %")

# ---------- Sygnał z detekcjami ----------

st.subheader(f"ECG signal {fmt_time(start)} – {fmt_time(start + window)}")
i0, i1 = int(start * fs), int((start + window) * fs)
t = np.arange(i0, i1) / fs
sig = res["clean"][i0:i1]

# Altair rysuje płynnie do kilkunastu tysięcy punktów; przy długich oknach
# rozrzedzamy sam przebieg (detekcje zostają w pełnej rozdzielczości)
step = max(1, len(sig) // 8000)
signal_df = pd.DataFrame({"time_s": t[::step], "mV": sig[::step]})

peaks, mask = res["peaks"], (res["peaks"] >= i0) & (res["peaks"] < i1)
beats_df = pd.DataFrame({
    "time_s": peaks[mask] / fs,
    "mV": res["clean"][peaks[mask]],
    "class": labels[mask],
})
beats_df["class_name"] = beats_df["class"].map(CLASS_NAMES)

y_top = float(sig.max()) + 0.15 * float(np.ptp(sig) or 1)
line = alt.Chart(signal_df).mark_line(strokeWidth=1, color="#555").encode(
    x=alt.X("time_s:Q", title="Time [s]", scale=alt.Scale(domain=[start, start + window])),
    y=alt.Y("mV:Q", title="Amplitude [mV]"),
)
points = alt.Chart(beats_df).mark_circle(size=70, opacity=0.9).encode(
    x="time_s:Q", y="mV:Q",
    color=alt.Color("class_name:N", title="Predicted class",
                    scale=alt.Scale(domain=list(CLASS_NAMES.values()),
                                    range=list(CLASS_COLORS.values()))),
    tooltip=[alt.Tooltip("time_s:Q", format=".2f"), "class_name:N"],
)
layers = [line, points]

if show_ref:
    rp, rl = res["ref_peaks"], res["ref_labels"]
    rmask = (rp >= i0) & (rp < i1)
    ref_df = pd.DataFrame({"time_s": rp[rmask] / fs, "y": y_top, "label": rl[rmask]})
    layers.append(alt.Chart(ref_df).mark_text(fontSize=12, fontWeight="bold").encode(
        x="time_s:Q", y="y:Q", text="label:N",
        color=alt.Color("label:N", scale=alt.Scale(domain=list(CLASS_COLORS),
                                                   range=list(CLASS_COLORS.values())),
                        legend=None),
        tooltip=[alt.Tooltip("label:N", title="Cardiologist label")],
    ))

st.altair_chart(alt.layer(*layers).properties(height=320).interactive(bind_y=False),
                width="stretch")
if show_ref:
    st.caption("Dots: detected beats coloured by predicted class. "
               "Letters above the signal: cardiologists' reference labels (AAMI class).")

# ---------- Tętno, HRV, nieprawidłowości ----------

left, right = st.columns([3, 2])

with left:
    st.subheader("Heart rate and rhythm flags (30 s windows)")
    flags = res["flags"].copy()
    flags["minute"] = flags["start_s"] / 60
    hr_chart = alt.Chart(flags).mark_line(point=True).encode(
        x=alt.X("minute:Q", title="Time [min]"),
        y=alt.Y("hr_bpm:Q", title="Heart rate [bpm]", scale=alt.Scale(zero=False)),
        tooltip=[alt.Tooltip("minute:Q", format=".1f"),
                 alt.Tooltip("hr_bpm:Q", format=".0f"),
                 "tachycardia", "bradycardia", "irregular"],
    )
    rules = alt.Chart(pd.DataFrame({"y": [60, 100]})).mark_rule(
        strokeDash=[4, 4], color="#999").encode(y="y:Q")
    current = alt.Chart(pd.DataFrame({"x": [start / 60], "x2": [(start + window) / 60]})
                        ).mark_rect(opacity=0.15, color="#F58518").encode(x="x:Q", x2="x2:Q")
    st.altair_chart((current + rules + hr_chart).properties(height=250),
                    width="stretch")

    st.subheader("Detected abnormalities")
    n_win = len(flags)
    findings = []
    for col, name in [("tachycardia", "Tachycardia (HR > 100 bpm)"),
                      ("bradycardia", "Bradycardia (HR < 60 bpm)"),
                      ("irregular", "Irregular rhythm – possible atrial fibrillation")]:
        hit = flags[flags[col]]
        if len(hit):
            periods = ", ".join(f"{fmt_time(a)}–{fmt_time(b)}"
                                for a, b in zip(hit.start_s.head(6), hit.end_s.head(6)))
            more = " …" if len(hit) > 6 else ""
            findings.append(f"- **{name}**: {len(hit)} of {n_win} windows "
                            f"({100 * len(hit) / n_win:.0f}%) – e.g. {periods}{more}")
    counts = pd.Series(labels).value_counts()
    for c, name in [("V", "Ventricular ectopic beats"), ("S", "Supraventricular ectopic beats")]:
        if counts.get(c, 0):
            findings.append(f"- **{name}**: {counts[c]} "
                            f"({100 * counts[c] / len(labels):.1f}% of beats)")
    st.markdown("\n".join(findings) if findings else "No abnormalities flagged.")

with right:
    st.subheader("Poincaré plot (NN intervals)")
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    if len(res["nn"]) >= 3:
        plot_poincare(res["nn"], ax=ax, title="")
        ax.set_xlabel("NN[n] [ms]")
        ax.set_ylabel("NN[n+1] [ms]")
        # plot_poincare ma polskie opisy – w angielskim UI podmieniamy legendę
        handles, texts = ax.get_legend_handles_labels()
        ax.legend(handles, ["line of identity"] + texts[1:], loc="upper left", fontsize=8)
    else:
        ax.text(0.5, 0.5, "Too few normal-to-normal intervals", ha="center")
    st.pyplot(fig, width="stretch")

# ---------- Porównanie z adnotacjami ----------

with st.expander("Comparison with cardiologists' annotations (whole record)"):
    d = res["detection"]
    se = d["TP"] / (d["TP"] + d["FN"])
    ppv = d["TP"] / (d["TP"] + d["FP"])
    st.markdown(f"**QRS detection:** TP = {d['TP']}, FP = {d['FP']}, FN = {d['FN']} "
                f"→ Se = {100 * se:.2f}%, PPV = {100 * ppv:.2f}%")
    table = pd.DataFrame({
        "Predicted": pd.Series(labels).value_counts(),
        "Reference": pd.Series(res["ref_labels"]).value_counts(),
    }).reindex(AAMI_CLASSES).fillna(0).astype(int)
    table.index = [CLASS_NAMES[c] for c in table.index]
    st.markdown("**Beat counts per AAMI class:**")
    st.dataframe(table)
