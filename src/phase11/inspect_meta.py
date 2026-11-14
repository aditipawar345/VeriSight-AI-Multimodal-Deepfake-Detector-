import pandas as pd

df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
print("Total rows:", len(df))
print("\nType counts:")
print(df["type"].value_counts())
print("\nCategory counts:")
print(df["category"].value_counts())
print("\nMethod counts:")
print(df["method"].value_counts())
print("\nSource counts (unique IDs):", df["source"].nunique())
print("Target1 counts (unique IDs):", df["target1"].nunique())
print("Target2 counts (unique IDs):", df["target2"].nunique())
