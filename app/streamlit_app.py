from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Truck APS Failure Screening", page_icon="🚚", layout="wide")

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "final_model.joblib"
SAMPLE_PATH = Path(__file__).resolve().parent / "sample_trucks.csv"

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow:wght@400;600;800&display=swap');
.hero, .footer {font-family: 'Barlow', sans-serif; background: #12355B; color: #FFFFFF; border-radius: 14px;}
.hero {display: flex; flex-wrap: wrap; align-items: center; gap: 24px; padding: 32px; border-bottom: 8px solid #F2B705;}
.hero div {flex: 1 1 320px;}
.hero h1 {color: #FFFFFF; font-weight: 800; font-size: 2.4rem; margin: 0; padding: 0;}
.hero p {font-size: 1.1rem; margin: 12px 0 0;}
.hero svg {flex: 0 1 300px; width: 100%;}
.footer {text-align: center; padding: 24px; margin-top: 48px; border-top: 8px solid #F2B705;}
.footer a {display: inline-block; margin: 10px 6px 0; padding: 8px 18px; border-radius: 8px;
           background: #F2B705; color: #12355B !important; font-weight: 600; text-decoration: none;}
.footer a:hover, .footer a:focus {background: #FFFFFF;}
</style>
"""

# A simple truck drawing, so the app needs no image files
TRUCK = (
    '<svg viewBox="0 0 300 150" role="img" aria-label="Truck">'
    '<rect x="10" y="25" width="180" height="85" rx="6" fill="#FFFFFF"/>'
    '<path d="M198 50h50l32 34v26h-82z" fill="#F2B705"/>'
    '<path d="M210 60h32l20 22h-52z" fill="#12355B"/>'
    '<g fill="#111827" stroke="#FFFFFF" stroke-width="5">'
    '<circle cx="55" cy="115" r="20"/><circle cx="105" cy="115" r="20"/>'
    '<circle cx="240" cy="115" r="20"/></g></svg>'
)

HERO = (
    '<div class="hero"><div><h1>Truck air pressure failure screening</h1>'
    "<p>Pick a truck and see whether the model would send it to a mechanic.</p>"
    f"</div>{TRUCK}</div>"
)

FOOTER = (
    '<div class="footer">Made by sanjyotsingh, 2026❤️<br>'
    '<a href="https://github.com/wsanjyot" target="_blank">GitHub</a>'
    '<a href="https://wsanjyot.github.io" target="_blank">Portfolio</a></div>'
)


@st.cache_resource  # load the model once, not on every rerun
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_sample():
    return pd.read_csv(SAMPLE_PATH, na_values="na")


def test_one_truck():
    saved = load_model()
    model, threshold = saved["model"], saved["threshold"]
    data = load_sample()

    number = st.selectbox("Choose a truck", range(1, len(data) + 1),
                          format_func=lambda n: f"Truck {n}")
    row = data.iloc[[number - 1]]  # double brackets keep it a one-row table
    risk = float(model.predict_proba(row[list(model.feature_names_in_)])[0, 1])
    flagged = risk >= threshold
    failed = row["class"].iloc[0] == "pos"

    col1, col2, col3 = st.columns(3)
    col1.metric("Risk score", f"{risk:.4f}")
    col2.metric("Model says", "Check it" if flagged else "No APS check")
    col3.metric("What really happened", "APS failure" if failed else "No APS failure")

    if flagged and failed:
        st.success("Correct: a real APS failure was caught.")
    elif not flagged and not failed:
        st.success("Correct: no unnecessary check.")
    elif flagged:
        st.warning("False alarm: an unnecessary check, cost 10.")
    else:
        st.error("Missed failure: the costly mistake, cost 500.")
    st.caption(f"Trucks are flagged at a score of {threshold:.4f} or higher.")

    with st.expander("See this truck's sensor readings"):
        st.dataframe(row.drop(columns="class").T.rename(columns=lambda _: "Value"),
                     use_container_width=True)


def show_insights():
    st.subheader("Results on 16,000 unseen trucks")
    col1, col2, col3 = st.columns(3)
    col1.metric("Failures caught", "358 of 375")
    col2.metric("Estimated cost", "11,370", "-94% vs no checks", delta_color="inverse")
    col3.metric("Flags that were right", "55.5%")

    st.subheader("Models compared on validation data, threshold 0.5")
    st.dataframe(pd.DataFrame({
        "Model": ["Logistic regression, balanced", "XGBoost", "LightGBM",
                  "Random forest", "Logistic regression, unweighted"],
        "PR-AUC": [0.719, 0.911, 0.905, 0.860, 0.760],
        "Cost": [12090, 15810, 15840, 22050, 35940],
    }), hide_index=True, use_container_width=True)

    st.subheader("What the project showed")
    st.markdown("""
- **Accuracy misleads.** Flagging no truck scores over 98% and catches nothing.
- **Missing data carries a signal.** One sensor was blank for 83% of other trucks, but 9% of APS failures.
- **The threshold matters.** Moving XGBoost off 0.5 cut validation cost from 15,810 to 6,470.
- **Tuning is not automatically better.** Optuna's model cost more on validation, but won in cross-validation.
""")
    st.caption("Data: APS Failure at Scania Trucks, UCI Machine Learning Repository.")


st.markdown(STYLE + HERO, unsafe_allow_html=True)
st.write("")

if not (MODEL_PATH.exists() and SAMPLE_PATH.exists()):
    st.error("Add models/final_model.joblib and app/sample_trucks.csv, then reload.")
else:
    tab1, tab2 = st.tabs(["Test a truck", "Insights"])
    with tab1:
        test_one_truck()
    with tab2:
        show_insights()

st.markdown(FOOTER, unsafe_allow_html=True)