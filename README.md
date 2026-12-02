# Titanic-ML-Web-App

# 🚢 Titanic Survival Prediction – Machine Learning Web App

## 📌 Project Overview

The **Titanic Survival Prediction** project is a Machine Learning web application built using Python, Scikit-learn, and Streamlit.

This application predicts the estimated survival probability of a Titanic passenger based on passenger details using a Decision Tree Classifier.

Users can enter passenger information through an interactive web interface and get a survival prediction instantly.

## 🎯 Project Objectives

- Build a Machine Learning model using the Titanic dataset.
- Train a Decision Tree Classifier.
- Predict passenger survival using 7 input features.
- Develop an interactive web application using Streamlit.
- Deploy the application online using Streamlit Community Cloud.

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Streamlit
- Joblib
- GitHub
- Streamlit Community Cloud

## 📊 Dataset

Dataset: Kaggle Titanic Dataset

The model uses the following 7 input features:

1. Pclass – Passenger ticket class
2. Sex – Passenger gender
3. Age – Passenger age
4. SibSp – Number of siblings/spouses aboard
5. Parch – Number of parents/children aboard
6. Fare – Ticket fare
7. Embarked – Port of embarkation

**Target Variable:** Survived

- 0 – Not Survived
- 1 – Survived

Dataset Source: https://www.kaggle.com/competitions/titanic/data

## 🤖 Machine Learning Model

- Algorithm: Decision Tree Classifier
- Library: Scikit-learn
- Model File: `model.joblib`
- Missing values are handled during preprocessing.
- Categorical features are encoded as part of the model pipeline.

## 🌐 Live Demo

**Try the application here:**

https://titanic-ml-web-app-l6i2az4mkvxmf2rwux47q6.streamlit.app/

## 📂 Project Structure

```text
Titanic-ML-Web-App/
│
├── app.py
├── model.joblib
├── requirements.txt
├── train_model.py
└── README.md
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/yogeswaran2007/Titanic-ML-Web-App.git
```

### 2. Open the project folder

```bash
cd Titanic-ML-Web-App
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 🔮 How to Use

1. Open the Titanic Survival Prediction web application.
2. Select the passenger's ticket class.
3. Select sex and enter age.
4. Enter the number of siblings/spouses and parents/children.
5. Enter the ticket fare.
6. Select the port of embarkation.
7. Click the **Predict Survival** button.
8. View the estimated survival probability and prediction.

## 📌 Expected Outcome

An interactive Machine Learning web application that predicts the estimated survival probability of Titanic passengers using seven input features.

## ⚠️ Disclaimer

This project is developed for educational purposes only. Predictions are based on historical Titanic passenger data and are not guaranteed to be accurate.

## 👨‍💻 Author

**Yogeswaran S**

GitHub: https://github.com/yogeswaran2007

Project: Titanic Survival Prediction – Project 05

