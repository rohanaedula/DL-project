import numpy as np
import pickle
from tensorflow.keras.models import load_model

def load_forecaster(model_path="load_forecaster.keras",
                    scaler_path="scaler.pkl"):
    model = load_model(model_path)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

def forecast_next_hours(model, scaler, recent_series, n_hours=1):
    """
    recent_series: list/array of last `lookback` hours of load (kW).
    Returns predicted load(s) in kW.
    """
    lookback = scaler["lookback"]
    assert len(recent_series) >= lookback, \
        f"Need at least {lookback} past values"

    window = np.array(recent_series[-lookback:], dtype="float32")
    # normalize
    window = (window - scaler["min"]) / (scaler["max"] - scaler["min"])

    preds = []
    for _ in range(n_hours):
        x = window.reshape(1, lookback, 1)
        p = model.predict(x, verbose=0)[0][0]
        preds.append(p)
        # roll window forward with the new prediction
        window = np.append(window[1:], p)

    # denormalize
    return np.array(preds) * (scaler["max"] - scaler["min"]) + scaler["min"]


# ---------- DEMO ----------
if __name__ == "__main__":
    import pandas as pd

    model, scaler = load_forecaster()
    df = pd.read_csv("household_load.csv")
    series = df["load_kw"].values

    # Use last 24 hours as input
    recent = series[-24:]
    forecast = forecast_next_hours(model, scaler, recent, n_hours=1)
    actual = series[-1] if len(series) else None

    print(f"Last known load:    {recent[-1]:.2f} kW")
    print(f"Predicted next hour: {forecast[0]:.2f} kW")

    # Multi-step forecast (4 hours ahead)
    forecast_4h = forecast_next_hours(model, scaler, recent, n_hours=4)
    print("\n4-hour forecast:")
    for i, f in enumerate(forecast_4h, 1):
        print(f"  +{i}h: {f:.2f} kW")
