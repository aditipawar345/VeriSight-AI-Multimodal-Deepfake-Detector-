"""
Formal Chi-Square Composition Tests for Phase 11 Amendment 02 (Strict Definition):
Compares demographic cells, manipulation categories, and FVrAu methods:
- DEV vs Full Dataset
- TEST vs Full Dataset
- DEV vs TEST
Reports:
- Chi-square test statistic
- Degrees of freedom
- p-value
- Cramér's V effect size
- Verdict: Whether distribution is statistically representative (p > 0.05) or significantly diverged (p <= 0.05).
"""

import numpy as np
import pandas as pd
from scipy.stats import chisquare, chi2_contingency

def compute_cramers_v(contingency_table):
    chi2 = chi2_contingency(contingency_table)[0]
    n = contingency_table.sum().sum()
    min_dim = min(contingency_table.shape) - 1
    if min_dim == 0 or n == 0:
        return 0.0
    return np.sqrt(chi2 / (n * min_dim))

def goodness_of_fit(observed_counts, expected_probs):
    # Scale expected probs to match observed total sum
    total = observed_counts.sum()
    expected_counts = expected_probs * total
    chi2, p_val = chisquare(observed_counts, expected_counts)
    # Effect size: Cohen's w = sqrt(chi2 / N)
    w = np.sqrt(chi2 / total) if total > 0 else 0.0
    return chi2, len(observed_counts) - 1, p_val, w

def main():
    df = pd.read_csv("data/manifests/phase11_split_manifest_amendment02.csv")
    full_df = pd.read_csv("data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/meta_data.csv")
    
    dev_df = df[df["split"] == "dev"]
    test_df = df[df["split"] == "test"]
    
    print("=" * 85)
    print("Formal Chi-Square Composition Analysis (Phase 11 Amendment 02 - Definition A-Strict)")
    print("=" * 85)
    print(f"Sample Sizes: Full Dataset N = {len(full_df)}, DEV N = {len(dev_df)}, TEST N = {len(test_df)}")

    # 1. Demographic Cells (10 cells)
    print("\n" + "-" * 85)
    print("1. Demographic Distribution (10 Cells: Race x Gender)")
    print("-" * 85)
    full_demo = full_df["race"] + " / " + full_df["gender"]
    dev_demo = dev_df["race"] + " / " + dev_df["gender"]
    test_demo = test_df["race"] + " / " + test_df["gender"]

    all_cells = sorted(full_demo.unique())
    full_demo_counts = full_demo.value_counts().reindex(all_cells, fill_value=0)
    full_demo_probs = full_demo_counts / full_demo_counts.sum()
    
    dev_demo_counts = dev_demo.value_counts().reindex(all_cells, fill_value=0)
    test_demo_counts = test_demo.value_counts().reindex(all_cells, fill_value=0)

    # DEV vs Full Goodness-of-Fit
    chi2_dev, dof_dev, p_dev, w_dev = goodness_of_fit(dev_demo_counts, full_demo_probs)
    print(f"DEV vs Full Population:   chi2 = {chi2_dev:.2f}, dof = {dof_dev}, p = {p_dev:.4e}, Cohen's w = {w_dev:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_dev > 0.05 else 'NO (Statistically Significant Divergence)'}")

    # TEST vs Full Goodness-of-Fit
    chi2_test, dof_test, p_test, w_test = goodness_of_fit(test_demo_counts, full_demo_probs)
    print(f"TEST vs Full Population:  chi2 = {chi2_test:.2f}, dof = {dof_test}, p = {p_test:.4e}, Cohen's w = {w_test:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_test > 0.05 else 'NO (Statistically Significant Divergence)'}")

    # DEV vs TEST 2-way Contingency
    demo_contingency = pd.DataFrame({"DEV": dev_demo_counts, "TEST": test_demo_counts})
    chi2_ct, p_ct, dof_ct, _ = chi2_contingency(demo_contingency)
    v_ct = compute_cramers_v(demo_contingency)
    print(f"DEV vs TEST Contingency:  chi2 = {chi2_ct:.2f}, dof = {dof_ct}, p = {p_ct:.4e}, Cramer's V = {v_ct:.4f}")

    # 2. Category / Type (4 categories)
    print("\n" + "-" * 85)
    print("2. Manipulation Category / Type (4 Categories: RVrRA, RVfAu, FVrAu, FVfAu)")
    print("-" * 85)
    all_types = sorted(full_df["type"].unique())
    full_type_counts = full_df["type"].value_counts().reindex(all_types, fill_value=0)
    full_type_probs = full_type_counts / full_type_counts.sum()
    
    dev_type_counts = dev_df["type"].value_counts().reindex(all_types, fill_value=0)
    test_type_counts = test_df["type"].value_counts().reindex(all_types, fill_value=0)

    chi2_dev_t, dof_dev_t, p_dev_t, w_dev_t = goodness_of_fit(dev_type_counts, full_type_probs)
    print(f"DEV vs Full Population:   chi2 = {chi2_dev_t:.2f}, dof = {dof_dev_t}, p = {p_dev_t:.4e}, Cohen's w = {w_dev_t:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_dev_t > 0.05 else 'NO (Statistically Significant Divergence)'}")

    chi2_test_t, dof_test_t, p_test_t, w_test_t = goodness_of_fit(test_type_counts, full_type_probs)
    print(f"TEST vs Full Population:  chi2 = {chi2_test_t:.2f}, dof = {dof_test_t}, p = {p_test_t:.4e}, Cohen's w = {w_test_t:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_test_t > 0.05 else 'NO (Statistically Significant Divergence)'}")

    type_contingency = pd.DataFrame({"DEV": dev_type_counts, "TEST": test_type_counts})
    chi2_ct_t, p_ct_t, dof_ct_t, _ = chi2_contingency(type_contingency)
    v_ct_t = compute_cramers_v(type_contingency)
    print(f"DEV vs TEST Contingency:  chi2 = {chi2_ct_t:.2f}, dof = {dof_ct_t}, p = {p_ct_t:.4e}, Cramer's V = {v_ct_t:.4f}")

    # 3. FVrAu Manipulation Method (3 methods: Wav2Lip, FSGAN, Faceswap)
    print("\n" + "-" * 85)
    print("3. FVrAu Manipulation Method (Wav2Lip, FSGAN, Faceswap)")
    print("-" * 85)
    full_fvrau = full_df[full_df["type"] == "FakeVideo-RealAudio"]["method"]
    dev_fvrau = dev_df[dev_df["type"] == "FakeVideo-RealAudio"]["method"]
    test_fvrau = test_df[test_df["type"] == "FakeVideo-RealAudio"]["method"]

    all_methods = sorted(full_fvrau.unique())
    full_meth_counts = full_fvrau.value_counts().reindex(all_methods, fill_value=0)
    full_meth_probs = full_meth_counts / full_meth_counts.sum()
    
    dev_meth_counts = dev_fvrau.value_counts().reindex(all_methods, fill_value=0)
    test_meth_counts = test_fvrau.value_counts().reindex(all_methods, fill_value=0)

    chi2_dev_m, dof_dev_m, p_dev_m, w_dev_m = goodness_of_fit(dev_meth_counts, full_meth_probs)
    print(f"DEV vs Full Population:   chi2 = {chi2_dev_m:.2f}, dof = {dof_dev_m}, p = {p_dev_m:.4e}, Cohen's w = {w_dev_m:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_dev_m > 0.05 else 'NO (Statistically Significant Divergence)'}")

    chi2_test_m, dof_test_m, p_test_m, w_test_m = goodness_of_fit(test_meth_counts, full_meth_probs)
    print(f"TEST vs Full Population:  chi2 = {chi2_test_m:.2f}, dof = {dof_test_m}, p = {p_test_m:.4e}, Cohen's w = {w_test_m:.4f}")
    print(f"  Representative (p > 0.05)? {'YES' if p_test_m > 0.05 else 'NO (Statistically Significant Divergence)'}")

    meth_contingency = pd.DataFrame({"DEV": dev_meth_counts, "TEST": test_meth_counts})
    chi2_ct_m, p_ct_m, dof_ct_m, _ = chi2_contingency(meth_contingency)
    v_ct_m = compute_cramers_v(meth_contingency)
    print(f"DEV vs TEST Contingency:  chi2 = {chi2_ct_m:.2f}, dof = {dof_ct_m}, p = {p_ct_m:.4e}, Cramer's V = {v_ct_m:.4f}")
    print("=" * 85)

if __name__ == "__main__":
    main()
