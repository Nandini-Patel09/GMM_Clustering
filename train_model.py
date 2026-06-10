import pandas as pd
import pickle
import os

from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Load dataset
df = pd.read_csv("data/Iris.csv")

# Remove non-feature columns
X = df.drop(columns=["Id", "Species"])

# Scale data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train GMM
gmm = GaussianMixture(
    n_components=3,
    random_state=42
)

gmm.fit(X_scaled)

# Save
os.makedirs("models", exist_ok=True)

with open("models/gmm_model.pkl", "wb") as f:
    pickle.dump(gmm, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("GMM Model Saved Successfully!")