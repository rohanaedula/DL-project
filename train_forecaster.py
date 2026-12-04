import numpy as np
import pandas as pd
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import pickle

# ---------- CONFIG ----------
LOOKBACK = 24          # use last 24 hours to predict next hour
FORECAST_HORIZON = 1   # predict 1 hour ahead
EPOCHS = 25
BATCH_SIZE = 32
TRAIN_SPLIT = 0.85

# ---------- 1. LOAD DATA ----------
df = pd.read_csv("household_load.csv", parse_dates=["timestamp"])
series = df["load_kw"].values.astype("float32")

# ---------- 2. NORMALIZE ----------
# Save min/max so we can invert predictions later
data_min, data_max = series.min(), series.max()
series_norm = (series - data_min) / (data_max - data_min)

# ---------- 3. CREATE SEQUENCES ----------
def make_sequences(data, lookback, horizon):
    X, y = [], []
    for i in range(len(data) - lookback - horizon + 1):
        X.append(data[i:i + lookback])
        y.append(data[i + lookback:i + lookback + horizon])
    return np.array(X), np.array(y)

X, y = make_sequences(series_norm, LOOKBACK, FORECAST_HORIZON)
X = X.reshape((X.shape[0], LOOKBACK, 1))

# ---------- 4. TRAIN/TEST SPLIT (chronological!) ----------
split = int(len(X) * TRAIN_SPLIT)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")

# ---------- 5. BUILD MODEL ----------
model = Sequential([
    LSTM(48, activation="tanh", input_shape=(LOOKBACK, 1),
         return_sequences=False),
    Dropout(0.2),
    Dense(24, activation="relu"),
    Dense(FORECAST_HORIZON)  # linear output
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# ---------- 6. TRAIN ----------
early_stop = EarlyStopping(monitor="val_loss", patience=5,
                            restore_best_weights=True)

history = model.fit(
    X_train, y_train,
    validation_split=0.15,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[early_stop],
    verbose=1
)

# ---------- 7. EVALUATE ----------
loss, mae = model.evaluate(X_test, y_test, verbose=0)
print(f"\nTest MSE: {loss:.5f} | Test MAE: {mae:.5f} (normalized)")

# Convert back to kW for interpretable error
mae_kw = mae * (data_max - data_min)
print(f"Test MAE: {mae_kw:.3f} kW  ← average prediction error")

# ---------- 8. SAVE MODEL + SCALER ----------
model.save("load_forecaster.keras")
with open("scaler.pkl", "wb") as f:
    pickle.dump({"min": float(data_min), "max": float(data_max),
                 "lookback": LOOKBACK}, f)
print("\n✅ Model saved to load_forecaster.keras")
