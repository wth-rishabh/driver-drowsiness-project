
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

file_path = Path(
    "data/processed/ear_calibration/"
    "ear_session_20261203_233135.csv"
)

df = pd.read_csv(file_path)
df = df[df["face_detected"] == 1].dropna(
    subset=["average_ear"]
)

# Graph 1: EAR over time
plt.figure(figsize=(14, 5))

plt.plot(
    df["elapsed_seconds"],
    df["average_ear"],
    linewidth=0.8
)

plt.xlabel("Time (seconds)")
plt.ylabel("Average EAR")
plt.title("EAR Variation During Calibration")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Graph 2: EAR distribution
plt.figure(figsize=(10, 5))

plt.hist(
    df["average_ear"],
    bins=40,
    edgecolor="black"
)

plt.xlabel("Average EAR")
plt.ylabel("Frequency")
plt.title("EAR Distribution During Calibration")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
