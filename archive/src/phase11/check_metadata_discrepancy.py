"""
Investigate why FakeAVCeleb row count is 21,566 vs category sum 21,560.
Checks headers, trailing lines, and blank rows.
"""

import pandas as pd

def main():
    with open("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv", "r", encoding="utf-8") as f:
        lines = f.readlines()
    print("Total lines in file:", len(lines))
    print("Header line:", lines[0].strip())
    print("Last 10 lines:")
    for l in lines[-10:]:
        print(repr(l.strip()))

    df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
    print("\nDataFrame len:", len(df))
    print("Category value counts:")
    print(df["category"].value_counts(dropna=False))
    print("Total categories sum:", df["category"].value_counts().sum())
    
    # Check null category rows
    null_cat = df[df["category"].isna()]
    print("Rows with null category:", len(null_cat))
    if len(null_cat) > 0:
        print(null_cat)

if __name__ == "__main__":
    main()
