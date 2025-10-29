# day77_ensemble_stacking.py
import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, StackingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.exceptions import NotFittedError
import seaborn as sns
import matplotlib.pyplot as plt
import joblib
import os

st.set_page_config(page_title="Ensemble Stacking Classifier", layout="centered")
st.title("🤖 Ensemble Stacking – Combine Multiple Models")

st.markdown("""
Ensemble learning combines multiple models to achieve better performance.  
Here we use a **Stacking Classifier**, where base models learn separately, and their outputs are combined by a **meta-model**.
""")

# -----------------------
# Load dataset
# -----------------------
@st.cache_data
def load_data():
    data = load_iris()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)
    return X, y, data.target_names

X, y, target_names = load_data()

st.subheader("📊 Dataset Preview")
st.write(X.head())

# -----------------------
# Split data
# -----------------------
test_size = st.sidebar.slider("Test size (%)", 10, 40, 20)
random_state = 42

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size/100, random_state=random_state, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------
# Define base learners
# -----------------------
base_learners = [
    ("lr", LogisticRegression(max_iter=1000)),
    ("rf", RandomForestClassifier(n_estimators=100, random_state=random_state)),
    ("gb", GradientBoostingClassifier(random_state=random_state))
]

meta_model = LogisticRegression(max_iter=1000)
stacking_clf = StackingClassifier(estimators=base_learners, final_estimator=meta_model, cv=5)

# -----------------------
# Train & Evaluate
# -----------------------
train_btn = st.button("🚀 Train Ensemble Stacking Model")

if train_btn:
    st.info("Training models... please wait.")
    stacking_clf.fit(X_train_scaled, y_train)
    preds = stacking_clf.predict(X_test_scaled)

    acc = accuracy_score(y_test, preds)
    st.success(f"✅ Test Accuracy: **{acc:.4f}**")

    st.text("Classification Report:")
    st.text(classification_report(y_test, preds, target_names=target_names))

    # Confusion Matrix
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=target_names, yticklabels=target_names, ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    st.pyplot(fig)

    # Save model
    joblib.dump({"model": stacking_clf, "scaler": scaler}, "ensemble_stacking_model.joblib")
    st.info("💾 Model saved as `ensemble_stacking_model.joblib`")

# -----------------------
# Load Saved Model
# -----------------------
model_loaded = False
if st.button("📂 Load Saved Model"):
    if os.path.exists("ensemble_stacking_model.joblib"):
        saved = joblib.load("ensemble_stacking_model.joblib")
        stacking_clf = saved["model"]
        scaler = saved["scaler"]
        model_loaded = True
        st.success("✅ Model loaded successfully!")
    else:
        st.error("⚠️ No saved model found! Train and save one first.")

# -----------------------
# Predict a new sample
# -----------------------
st.subheader("🔮 Try Custom Prediction")

sepal_length = st.number_input("Sepal Length (cm)", 4.0, 8.0, 5.1)
sepal_width = st.number_input("Sepal Width (cm)", 2.0, 5.0, 3.5)
petal_length = st.number_input("Petal Length (cm)", 1.0, 7.0, 1.4)
petal_width = st.number_input("Petal Width (cm)", 0.1, 3.0, 0.2)

if st.button("Predict Flower Type"):
    try:
        sample = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
        sample_scaled = scaler.transform(sample)

        # Check if model is trained
        try:
            pred = stacking_clf.predict(sample_scaled)[0]
            st.success(f"🌸 Predicted Flower: **{target_names[pred]}**")
        except NotFittedError:
            st.error("⚠️ Model not trained yet! Please train or load a model first.")
    except Exception as e:
        st.error(f"Error: {e}")
