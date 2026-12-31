"""Streamlit page: plan a calibration study or set an assured threshold. Research use only."""
import pandas as pd
import streamlit as st

from assurance.rules import (allowed_misses, assurance_probability, attainment_distribution, min_positives,
                             select_threshold)

st.set_page_config(page_title="Sensitivity assurance", layout="centered")
st.title("Sensitivity assurance calculator")
st.caption("Research software. Not a medical device. Assumes future patients resemble the calibration patients.")
c1, c2 = st.columns(2)
target = c1.slider("Target sensitivity (%)", 80, 99, 95) / 100
conf = c2.slider("Confidence (%)", 80, 99, 95) / 100
plan, check, setter = st.tabs(["Plan a study", "Check a result", "Set a threshold"])
with plan:
    st.dataframe(pd.DataFrame({"Missed cancers allowed": range(6),
                               "Cancers needed": [min_positives(target, 1 - conf, k) for k in range(6)]}), hide_index=True)
with check:
    n = st.number_input("Cancers in the calibration or test set", 1, 100000, 100)
    k = st.number_input("Cancers missed", 0, int(n) - 1, min(5, int(n) - 1))
    st.metric(f"Confidence that true sensitivity is at least {target:.0%}", f"{assurance_probability(int(n), int(k), target):.1%}")
    st.write(f"With {conf:.0%} confidence, true sensitivity is at least {attainment_distribution(int(n), int(k)).ppf(1 - conf):.1%}.")
with setter:
    up = st.file_uploader("CSV with columns score and label (1 = cancer). Use held-out or cross-fitted scores.", type="csv")
    if up is not None:
        f = pd.read_csv(up)
        if not {"score", "label"} <= set(f.columns):
            st.error("The file needs the columns score and label.")
        elif not (f.label == 1).any():
            st.error("The file has no rows with label 1.")
        else:
            s = f.loc[f.label == 1, "score"].to_numpy(float); m = allowed_misses(len(s), target, "assured", 1 - conf)
            if m is None:
                st.error(f"Not possible with {len(s)} cancers. At least {min_positives(target, 1 - conf)} are needed.")
            else:
                t = select_threshold(s, target, "assured", 1 - conf)
                st.success(f"Flag a patient when score ≥ {t:.6g}. This misses {m} of {len(s)} calibration cancers.")
                st.write(f"Specificity in these data: {(f.loc[f.label == 0, 'score'] < t).mean():.1%}")
