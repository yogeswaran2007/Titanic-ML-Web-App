
import streamlit as st
import pandas as pd
import joblib

FEATURES = ["pclass", "sex", "age", "fare"]

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to predict "
    "the estimated chance of survival."
)

st.divider()

st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["female", "male"],
    horizontal=True
)

age = st.slider(
    "Age",
    1,
    80,
    30
)

fare = st.slider(
    "Fare Paid",
    0.0,
    500.0,
    30.0
)

if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        sex_value = 1 if sex == "female" else 0

        passenger = pd.DataFrame(
            [[pclass, sex_value, age, fare]],
            columns=FEATURES
        )

        probability = model.predict_proba(passenger)[0][1]

        st.metric(
            "Estimated Chance of Survival",
            f"{probability:.0%}"
        )

        prediction = model.predict(passenger)[0]

        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.warning("The model predicts: Not Survived")

    except FileNotFoundError:
        st.error(
            "Model file is missing. "
            "Please add model.joblib to this folder."
        )

    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.divider()

st.caption(
    "This is an educational model trained on historical "
    "Titanic passenger data. Predictions are not guaranteed."
)
