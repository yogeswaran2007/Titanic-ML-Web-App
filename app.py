import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Titanic Survival Predictor", page_icon="🚢", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("model.joblib")

st.title("🚢 Titanic Survival Predictor")
st.write("Enter passenger details to predict the estimated chance of survival.")
st.divider()
st.subheader("Passenger Details")

pclass = st.selectbox("Ticket Class", [1, 2, 3])
sex = st.radio("Sex", ["female", "male"], horizontal=True)
age = st.slider("Age", 1, 80, 30)
sibsp = st.number_input("Number of siblings/spouses aboard (SibSp)", min_value=0, max_value=8, value=0, step=1)
parch = st.number_input("Number of parents/children aboard (Parch)", min_value=0, max_value=6, value=0, step=1)
fare = st.number_input("Fare Paid", min_value=0.0, max_value=600.0, value=30.0, step=1.0)
embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"],
                        format_func=lambda x: {"S": "Southampton (S)", "C": "Cherbourg (C)", "Q": "Queenstown (Q)"}[x])

if st.button("Predict Survival", type="primary"):
    try:
        model = load_model()
        passenger = pd.DataFrame([{
            "Pclass": pclass,
            "Sex": sex,
            "Age": age,
            "SibSp": sibsp,
            "Parch": parch,
            "Fare": fare,
            "Embarked": embarked
        }])
        probabilities = model.predict_proba(passenger)[0]
        classes = list(model.classes_)
        survival_probability = probabilities[classes.index(1)]
        prediction = model.predict(passenger)[0]

        st.metric("Estimated Chance of Survival", f"{survival_probability:.0%}")
        if prediction == 1:
            st.success("The model predicts: Survived")
        else:
            st.warning("The model predicts: Not Survived")
    except FileNotFoundError:
        st.error("Model file is missing. Please add model.joblib to this folder.")
    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.divider()
st.caption("Educational model trained on historical Titanic passenger data. Predictions are estimates, not guarantees.")
