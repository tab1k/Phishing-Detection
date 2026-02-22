import streamlit as st
import pandas as pd
import pickle
import numpy as np


# Load the trained model
@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as f:
        model = pickle.load(f)
    return model


model = load_model()

# Title and description
st.set_page_config(page_title="Phishing Website Detector", page_icon="🛡️", layout="wide")
st.title("🛡️ Phishing Website Detector")
st.write(
    """
This application uses a Machine Learning model (CatBoost) to detect whether a website is a **Phishing** site or a **Legitimate** one based on various features of its URL and HTML content.
"""
)


# Load columns to know what features the model expects
@st.cache_data
def load_feature_names():
    # Load just one row to get column names
    df = pd.read_csv("data/X_train.csv", nrows=1)
    return df.columns.tolist()


features = load_feature_names()

st.sidebar.header("Input Website Features")
st.sidebar.write("Adjust the features below to test the model.")

# Create a dictionary to store user inputs
user_input = {}

# We have 30 features in this dataset. To make the UI friendly,
# we will provide selectboxes since most features are categorical (-1, 0, 1)
# -1: Legitimate, 0: Suspicious, 1: Phishing (in original dataset mapping, but we'll keep the numerical inputs)

# We'll display the top 10 most important features for brevity and fill the rest with safe defaults (1)
top_features = [
    "SSLfinal_State",
    "URL_of_Anchor",
    "web_traffic",
    "having_Sub_Domain",
    "Links_in_tags",
    "Prefix_Suffix",
    "SFH",
    "Request_URL",
    "Domain_registeration_length",
    "age_of_domain",
]

# Create two columns for the UI
col1, col2 = st.columns(2)

with col1:
    st.subheader("Top Important Features")
    for feat in top_features:
        if feat in features:
            # Most features in this dataset take values 1, 0, -1
            # We'll map them to human-readable text for the UI
            options = {1: "Legitimate (1)", 0: "Suspicious (0)", -1: "Phishing (-1)"}

            # Selectbox for user input
            choice = st.selectbox(
                f"{feat}",
                options=[1, 0, -1],
                format_func=lambda x: options[x],
                help=f"Select the status for {feat}",
            )
            user_input[feat] = choice

st.sidebar.markdown("---")
st.sidebar.write(
    "The other 20 features are set to 'Legitimate (1)' by default for this demo."
)

# Fill the rest of the features with default '1' (Legitimate)
for feat in features:
    if feat not in user_input:
        user_input[feat] = 1

# Convert user input to DataFrame
input_df = pd.DataFrame([user_input])

# Ensure columns are in the exact same order as training data
input_df = input_df[features]

with col2:
    st.subheader("Prediction Result")

    if st.button("Predict URL Legitimacy", type="primary"):
        # Make prediction
        prediction = model.predict(input_df)[0]

        # In CatBoost, predict might return a probability or a class.
        # If prediction is an array, take the first element
        if isinstance(prediction, (np.ndarray, list)):
            prediction = prediction[0]

        # CatBoost might return float or int
        prediction = int(prediction)

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            confidence = proba[prediction] * 100
        else:
            confidence = 100.0

        st.markdown("---")
        if prediction == 1:
            st.error(f"## 🚨 PHISHING DETECTED")
            st.write(
                f"The model is **{confidence:.2f}%** confident this is a malicious website."
            )
            st.image("https://img.icons8.com/color/96/000000/high-risk.png", width=100)
        else:
            st.success(f"## ✅ SAFE WEBSITE")
            st.write(
                f"The model is **{confidence:.2f}%** confident this website is legitimate."
            )
            st.image(
                "https://img.icons8.com/color/96/000000/security-checked--v1.png",
                width=100,
            )

    st.markdown("---")
    st.write("### Model Performance Metrics")
    st.write("The model used is CatBoost, trained on OpenML dataset ID 4534.")
    try:
        from PIL import Image

        img1 = Image.open("results/confusion_matrix.png")
        img2 = Image.open("results/feature_importance.png")
        st.image(img1, caption="Confusion Matrix", use_container_width=True)
        st.image(img2, caption="Feature Importances", use_container_width=True)
    except Exception as e:
        st.write("Performance plots will appear here once the model is trained.")
