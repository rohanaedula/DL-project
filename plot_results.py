import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import pickle

model = load_model("load_forecaster.keras")
with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

df = pd.read_csv("household_load.csv")
series = df["load_kw"].values
lookback = scaler["lookback"]

norm = (series - scaler["min"]) / (scaler["max"] - scaler["min"])
X, y = [], []
for i in range(len(norm) - lookback):
    X.append(norm[i:i + lookback])
    y.append(norm[i + lookback])
X = np.array(X).reshape(-1, lookback, 1)
y = np.array(y)

preds = model.predict(X, verbose=0).flatten()
# Denormalize
preds_kw = preds * (scaler["max"] - scaler["min"]) + scaler["min"]
actual_kw = y * (scaler["max"] - scaler["min"]) + scaler["min"]

plt.figure(figsize=(10, 4))
plt.plot(actual_kw[-200:], label="Actual", alpha=0.7)
plt.plot(preds_kw[-200:], label="LSTM Forecast", alpha=0.7)
plt.xlabel("Hour index")
plt.ylabel("Load (kW)")
plt.title("Household Load: Actual vs LSTM Forecast")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("forecast_plot.png", dpi=100)
print("Saved forecast_plot.png")
