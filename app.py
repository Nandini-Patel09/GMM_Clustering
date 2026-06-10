import streamlit as st
import pickle
import numpy as np

# Load model
with open("models/gmm_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

st.title("Iris Flower Clustering using GMM")

sepal_length = st.number_input("Sepal Length", min_value=0.0)
sepal_width = st.number_input("Sepal Width", min_value=0.0)
petal_length = st.number_input("Petal Length", min_value=0.0)
petal_width = st.number_input("Petal Width", min_value=0.0)

if st.button("Predict Cluster"):

    sample = np.array([
        [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]
    ])

    sample_scaled = scaler.transform(sample)

    cluster = model.predict(sample_scaled)[0]

    probabilities = model.predict_proba(sample_scaled)[0]

    st.success(f"Cluster: {cluster}")

    st.subheader("Cluster Probabilities")

    for i, prob in enumerate(probabilities):
        st.write(f"Cluster {i}: {prob:.4f}")