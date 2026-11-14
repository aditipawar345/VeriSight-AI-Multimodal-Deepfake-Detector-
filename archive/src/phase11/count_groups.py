import pandas as pd

df = pd.read_csv("results/phase8/speaker_groups.csv")
print("Total rows:", len(df))
print("Unique speaker_group IDs:", df["speaker_group"].nunique())
