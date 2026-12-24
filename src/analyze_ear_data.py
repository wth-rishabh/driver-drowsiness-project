
import pandas as pd
from pathlib import Path

file_path = Path(
    "data/processed/ear_calibration/"
    "ear_session_20261203_233135.csv"
)

df = pd.read_csv(file_path)

# Keep only valid face measurements
df = df[df["face_detected"] == 1]

ear = df["average_ear"].dropna()

print("\n========== EAR DATA ANALYSIS ==========")

print("\nBasic Statistics:")
print(ear.describe())

print("\nEAR Percentiles:")
print(ear.quantile([
    0.01, 0.05, 0.10, 0.25,
    0.50, 0.75, 0.90, 0.95, 0.99
]))

print("\nData Quality:")
print("Total valid measurements:", len(ear))
print("Missing values:", df["average_ear"].isna().sum())

print("\n=======================================")
