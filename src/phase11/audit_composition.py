"""
Composition Analysis:
For DEV and TEST:
- Counts by demographic cell
- Counts by category (RVrRA, RVfAu, FVrAu, FVfAu)
- Counts by FVrAu method (Wav2Lip, FSGAN, Faceswap)
Against the full FakeAVCeleb population.
"""

import pandas as pd

def main():
    df = pd.read_csv("data/manifests/phase11_split_manifest.csv")
    
    print("=" * 80)
    print("Composition Breakdown: DEV vs TEST vs FULL Dataset")
    print("=" * 80)
    
    # 1. Demographic cell
    print("\n--- 1. Demographic Cell Breakdown ---")
    demo_full = pd.crosstab(df["race"], df["gender"], margins=True)
    demo_dev = pd.crosstab(df[df["split"]=="dev"]["race"], df[df["split"]=="dev"]["gender"], margins=True)
    demo_test = pd.crosstab(df[df["split"]=="test"]["race"], df[df["split"]=="test"]["gender"], margins=True)
    
    print("\nFULL Dataset Demographic Distribution:")
    print(demo_full.to_string())
    print("\nDEV Pool Demographic Distribution (n = 2,956):")
    print(demo_dev.to_string())
    print("\nTEST Pool Demographic Distribution (n = 8,286):")
    print(demo_test.to_string())
    
    # 2. Category Breakdown
    print("\n--- 2. Category Breakdown (type) ---")
    cat_df = pd.DataFrame({
        "Full Dataset": df["type"].value_counts(),
        "Full (%)": (df["type"].value_counts(normalize=True)*100).round(2),
        "DEV Pool": df[df["split"]=="dev"]["type"].value_counts(),
        "DEV (%)": (df[df["split"]=="dev"]["type"].value_counts(normalize=True)*100).round(2),
        "TEST Pool": df[df["split"]=="test"]["type"].value_counts(),
        "TEST (%)": (df[df["split"]=="test"]["type"].value_counts(normalize=True)*100).round(2),
    })
    print(cat_df.to_string())
    
    # 3. FVrAu Method Breakdown
    print("\n--- 3. FVrAu Method Breakdown ---")
    fvrau_full = df[df["type"]=="FakeVideo-RealAudio"]["method"].value_counts()
    fvrau_dev = df[(df["split"]=="dev") & (df["type"]=="FakeVideo-RealAudio")]["method"].value_counts()
    fvrau_test = df[(df["split"]=="test") & (df["type"]=="FakeVideo-RealAudio")]["method"].value_counts()
    
    meth_df = pd.DataFrame({
        "Full FVrAu": fvrau_full,
        "Full (%)": (fvrau_full / fvrau_full.sum() * 100).round(2),
        "DEV FVrAu": fvrau_dev,
        "DEV (%)": (fvrau_dev / fvrau_dev.sum() * 100).round(2),
        "TEST FVrAu": fvrau_test,
        "TEST (%)": (fvrau_test / fvrau_test.sum() * 100).round(2),
    })
    print(meth_df.to_string())
    print("=" * 80)

if __name__ == "__main__":
    main()
