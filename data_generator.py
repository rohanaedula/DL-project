import numpy as np
import pandas as pd

def generate_household_load(days=30, seed=42):
    """
    Generate synthetic but realistic household electricity load (kW).
    Pattern includes:
      - Morning peak (7-9 AM)
      - Evening peak (6-10 PM)
      - Base load (always-on appliances)
      - Weekend variation
      - Random noise
    """
    np.random.seed(seed)
    hours = days * 24
    t = np.arange(hours)

    # Base load (fridge, standby) ~ 0.2 kW
    base = 0.2

    # Morning peak (centered 8 AM)
    morning = 1.5 * np.exp(-((t % 24 - 8) ** 2) / 4)

    # Evening peak (centered 8 PM)
    evening = 2.5 * np.exp(-((t % 24 - 20) ** 2) / 6)

    # Weekend boost (+40% during day)
    weekend = np.where((t // 24) % 7 >= 5, 0.8, 0.0)

    # Seasonal drift (slow sine)
    seasonal = 0.3 * np.sin(2 * np.pi * t / (24 * 30))

    # Noise (appliance switching)
    noise = np.random.normal(0, 0.15, hours)

    load = base + morning + evening + weekend + seasonal + noise
    load = np.clip(load, 0.1, None)  # never negative

    timestamps = pd.date_range("2024-01-01", periods=hours, freq="h")
    return pd.DataFrame({"timestamp": timestamps, "load_kw": load})


if __name__ == "__main__":
    df = generate_household_load(days=30)
    df.to_csv("household_load.csv", index=False)
    print(f"Generated {len(df)} hourly readings")
    print(df.head())
    print(f"\nStats: mean={df.load_kw.mean():.2f} kW, "
          f"max={df.load_kw.max():.2f} kW, min={df.load_kw.min():.2f} kW")
