import pickle
from pathlib import Path
import pandas as pd
import streamlit as st

MODEL = Path(__file__).parent / "results" / "model.pkl"
UNITS = {"density": "g/mL", "alcohol": "% vol", "pH": "",
         "free sulfur dioxide": "mg/L", "total sulfur dioxide": "mg/L"}
# Physical limits only. Values inside them can still be unusual for this model.
LIMITS = {"pH": 14.0, "density": 2.0, "alcohol": 100.0}

st.title("Wine tasting shortlist")
st.write("Enter lab measurements to screen for a sensory rating of 7 or higher.")
st.caption("Defaults are training medians. Use the units shown.")
if not MODEL.exists():
    st.error("results/model.pkl is missing. Run python src/experiments.py first.")
    st.stop()
with open(MODEL, "rb") as file:
    saved = pickle.load(file)
model, name, cut = saved["model"], saved["name"], saved["cut"]
defaults, low, high = saved["defaults"], saved["low"], saved["high"]

values = {}
with st.form("wine"):
    color = st.radio("Wine type", ["White", "Red"], horizontal=True)
    columns = st.columns(2)
    for i, key in enumerate(defaults.drop("red").index):
        values[key] = columns[i % 2].number_input(
            key + " " + UNITS.get(key, "g/L"), min_value=0.0,
            max_value=LIMITS.get(key), value=float(defaults[key]), format="%.5f",
            step=0.00001 if key == "density" else 0.01)
    values["red"] = int(color == "Red")
    submit = st.form_submit_button("Screen wine")

if submit:
    sample = pd.DataFrame([values])[defaults.index]
    unusual = [key for key in defaults.index
               if not low[key] <= values[key] <= high[key]]
    if hasattr(model, "predict_proba"):
        score = model.predict_proba(sample)[0, 1]
    else:
        score = model.decision_function(sample)[0]
    st.subheader("Recommend second tasting" if score >= cut else "Routine review")
    st.write(f"{name} positive score {score:.3f} · Decision cutoff {cut:.3f}")
    st.caption(f"Rule: refer when the score is at least {cut:.3f}. This cutoff gave the "
               f"lowest validation cost when missing a 7+ wine counts as "
               f"{saved['miss_cost']} unnecessary tastings. The panel makes the final decision.")
    if unusual:
        st.error("Outside the training range, so this result is unreliable: "
                 + ", ".join(f"{key} (seen {low[key]:g} to {high[key]:g})"
                             for key in unusual))

st.warning("Uncalibrated scores are not reliable probabilities. Trained on Portuguese "
           "Vinho Verde only. Unusual inputs or measurement drift can mislead the "
           "model. Confirm with human tasting.")
