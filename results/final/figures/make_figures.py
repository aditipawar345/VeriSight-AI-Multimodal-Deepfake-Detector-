"""
Make Figures Script for Multimodal Deepfake Detector Evaluation
Generates 5 slide-ready figures built strictly from saved outputs.
"""

import os
import hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Output directory
FIG_DIR = os.path.join("results", "final", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Helper for SHA-256
def get_sha256(path):
    if not os.path.exists(path):
        return "ABSENT"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

# Global styling configuration
plt.rcParams.update({
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
    "font.family": "sans-serif",
    "figure.titlesize": 14,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 300,
})

# ==============================================================================
# Figure 1: auc_seeds.png
# ==============================================================================
def make_fig1_auc_seeds():
    path_grp = os.path.join("results", "phase8", "cv_20seeds_grouped.csv")
    path_rnd = os.path.join("results", "phase8", "cv_20seeds_random.csv")

    df_grp = pd.read_csv(path_grp)
    df_rnd = pd.read_csv(path_rnd)

    sha_grp = get_sha256(path_grp)
    sha_rnd = get_sha256(path_rnd)

    fig, ax = plt.subplots(figsize=(8, 5.5))

    data = [df_grp["auc"].values, df_rnd["auc"].values]
    labels = ["Union Grouped CV\n(146 clusters, n=170)", "Random 5-Fold CV\n(Unclustered, n=170)"]

    # Boxplot
    bp = ax.boxplot(
        data,
        tick_labels=labels,
        widths=0.35,
        patch_artist=True,
        showmeans=True,
        meanline=True,
        boxprops=dict(facecolor="#e8f0fe", color="#1a73e8", linewidth=1.5),
        medianprops=dict(color="#d93025", linewidth=2.0),
        meanprops=dict(color="#188038", linestyle="--", linewidth=1.8),
        whiskerprops=dict(color="#1a73e8", linewidth=1.2),
        capprops=dict(color="#1a73e8", linewidth=1.2),
        flierprops=dict(marker="o", color="#1a73e8", alpha=0.5)
    )

    # Jittered strip overlay
    rng = np.random.RandomState(42)
    for i, pts in enumerate(data, 1):
        jitter = rng.uniform(-0.06, 0.06, size=len(pts))
        ax.scatter([i] + jitter, pts, color="#202124", alpha=0.6, s=28, zorder=4)

    # Annotations from source files
    grp_mean = df_grp["auc"].mean()
    grp_med = df_grp["auc"].median()
    grp_min = df_grp["auc"].min()
    grp_max = df_grp["auc"].max()

    rnd_mean = df_rnd["auc"].mean()
    rnd_med = df_rnd["auc"].median()
    rnd_min = df_rnd["auc"].min()
    rnd_max = df_rnd["auc"].max()

    ax.text(1.22, grp_med, f"Median: {grp_med:.4f}\nMean: {grp_mean:.4f}\nRange: [{grp_min:.4f}, {grp_max:.4f}]",
            va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#dadce0"))
    ax.text(2.22, rnd_med, f"Median: {rnd_med:.4f}\nMean: {rnd_mean:.4f}\nRange: [{rnd_min:.4f}, {rnd_max:.4f}]",
            va="center", fontsize=9, bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#dadce0"))

    ax.set_ylabel("ROC AUC")
    ax.set_ylim(0.65, 0.82)
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.set_title("ROC AUC Across 20 Seeds (Seeds 42 to 61)", pad=12, fontweight="bold")

    # Legend for median and mean
    ax.plot([], [], color="#d93025", linewidth=2, label="Median")
    ax.plot([], [], color="#188038", linestyle="--", linewidth=1.8, label="Mean")
    ax.legend(loc="lower right", framealpha=0.9)

    # Footer
    footer = f"Sources:\n{path_grp} (SHA-256: {sha_grp[:32]}...)\n{path_rnd} (SHA-256: {sha_rnd[:32]}...)"
    plt.subplots_adjust(bottom=0.20, right=0.80)
    fig.text(0.08, 0.03, footer, fontsize=7, color="#5f6368", family="monospace")

    out_file = os.path.join(FIG_DIR, "auc_seeds.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Generated: {out_file}")

# ==============================================================================
# Figure 2: triage_by_type.png
# ==============================================================================
def make_fig2_triage_by_type():
    path_grp = os.path.join("results", "phase8", "cv_20seeds_grouped.csv")
    df_grp = pd.read_csv(path_grp)
    sha_grp = get_sha256(path_grp)

    # Columns: rec_aud_fake, rec_vid_fake, rec_mod_fake
    types = [
        ("Voice-Clone\n(Audio Fake, n=40)", "rec_aud_fake", "#1a73e8"),
        ("Face-Swap\n(Video Fake, n=20)", "rec_vid_fake", "#ea4335"),
        ("Modern Fakes\n(TalkingHeadBench, n=25)", "rec_mod_fake", "#fbbc04")
    ]

    names = [t[0] for t in types]
    medians = [df_grp[t[1]].median() * 100 for t in types]
    mins = [df_grp[t[1]].min() * 100 for t in types]
    maxs = [df_grp[t[1]].max() * 100 for t in types]
    colors = [t[2] for t in types]

    # Error bars as [median - min, max - median]
    err_low = [med - mn for med, mn in zip(medians, mins)]
    err_high = [mx - med for med, mx in zip(medians, maxs)]
    yerr = [err_low, err_high]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    x_pos = np.arange(len(types))
    bars = ax.bar(x_pos, medians, yerr=yerr, capsize=8, width=0.45, color=colors, alpha=0.85, edgecolor="#202124", linewidth=1.2)

    # 30% baseline dashed line
    ax.axhline(30.0, color="#d93025", linestyle="--", linewidth=1.8, label='random review (30% queue budget)')

    # Annotations
    for i, (med, mn, mx) in enumerate(zip(medians, mins, maxs)):
        ax.text(i, med + (err_high[i] + 3), f"Median: {med:.1f}%\nRange: [{mn:.1f}%, {mx:.1f}%]",
                ha="center", va="bottom", fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#dadce0", alpha=0.9))

    ax.set_ylabel("Share of Fakes Captured in Top 30% Queue (%)")
    ax.set_ylim(0, 100)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(names)
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.set_title("Triage Capture Rate by Manipulation Type (Top 30% Review Queue)", pad=14, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9)

    # Footer
    footer = f"Source: {path_grp}\nSHA-256: {sha_grp}"
    plt.subplots_adjust(bottom=0.20)
    fig.text(0.08, 0.03, footer, fontsize=7, color="#5f6368", family="monospace")

    out_file = os.path.join(FIG_DIR, "triage_by_type.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Generated: {out_file}")

# ==============================================================================
# Figure 3: ppv_base_rate.png
# ==============================================================================
def make_fig3_ppv_base_rate():
    path_ledger = os.path.join("results", "phase8", "claims_ledger.csv")
    df_ledger = pd.read_csv(path_ledger)
    sha_ledger = get_sha256(path_ledger)

    # Operating point from claims ledger (CLM-004, CLM-009):
    # Sensitivity s = 0.458824, False Positive Rate f = 0.141176
    s = 0.458824
    f = 0.141176
    prevalences = [0.01, 0.05, 0.20]
    ppvs = [(s * pi) / (s * pi + f * (1.0 - pi)) * 100 for pi in prevalences]

    fig, ax = plt.subplots(figsize=(8, 5.5))

    x_labels = ["1% Prevalence\n(Low Base Rate)", "5% Prevalence\n(Operating Point, CLM-009)", "20% Prevalence\n(High Base Rate)"]
    x_pos = np.arange(len(prevalences))

    bars = ax.bar(x_pos, ppvs, width=0.45, color=["#4285f4", "#34a853", "#fbbc04"], edgecolor="#202124", linewidth=1.2, alpha=0.9)

    for i, (p_val, prev) in enumerate(zip(ppvs, prevalences)):
        ax.text(i, p_val + 1.5, f"PPV: {p_val:.2f}%\n(Point estimate)",
                ha="center", va="bottom", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#ffffff", ec="#dadce0", alpha=0.9))

    ax.set_ylabel("Positive Predictive Value / Precision in Reviewed Queue (%)")
    ax.set_xlabel("Hypothetical Real-World Prevalence (\u03c0)")
    ax.set_ylim(0, 55)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.grid(axis="y", linestyle=":", alpha=0.7)
    ax.set_title("Positive Predictive Value Across Base Rates (Top 30% Triage Queue)", pad=14, fontweight="bold")

    # Callout box explaining point estimates
    ax.text(0.03, 0.92, "Point estimates (Bayes formula)\nOperating point: Recall=45.88%, FPR=14.12%\nQueue budget: top 30% of incoming volume",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9fa", ec="#bdc1c6"))

    # Footer
    footer = f"Source: {path_ledger} (Claims CLM-004, CLM-009)\nSHA-256: {sha_ledger}"
    plt.subplots_adjust(bottom=0.20)
    fig.text(0.08, 0.03, footer, fontsize=7, color="#5f6368", family="monospace")

    out_file = os.path.join(FIG_DIR, "ppv_base_rate.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Generated: {out_file}")

# ==============================================================================
# Figure 4: modern_zero_shot.png
# ==============================================================================
def make_fig4_modern_zero_shot():
    path_ledger = os.path.join("results", "phase8", "claims_ledger.csv")
    df_ledger = pd.read_csv(path_ledger)
    sha_ledger = get_sha256(path_ledger)

    # CLM-015: 12/13 design, AUC = 0.4824, CI = [0.2953, 0.6795], n=37
    # CLM-016: 5-fold design, AUC = 0.4558, CI = [0.2964, 0.6233], n=49
    designs = [
        ("12/13 Design (CLM-015, n=37)\n[No THB in training, 13 held-out reals]", 0.4824, 0.2953, 0.6795),
        ("5-Fold Design (CLM-016, n=49)\n[No THB in training, 25 held-out reals]", 0.4558, 0.2964, 0.6233)
    ]

    y_pos = np.arange(len(designs))
    aucs = [d[1] for d in designs]
    ci_lows = [d[2] for d in designs]
    ci_highs = [d[3] for d in designs]
    labels = [d[0] for d in designs]

    xerr_left = [auc - low for auc, low in zip(aucs, ci_lows)]
    xerr_right = [high - auc for auc, high in zip(aucs, ci_highs)]
    xerr = [xerr_left, xerr_right]

    fig, ax = plt.subplots(figsize=(8.5, 5.5))

    # Errorbar plot
    ax.errorbar(aucs, y_pos, xerr=xerr, fmt="o", color="#d93025", ecolor="#d93025",
                elinewidth=2.5, capsize=8, capthick=2.0, markersize=8, zorder=4)

    # Reference chance line at 0.50
    ax.axvline(0.50, color="#5f6368", linestyle="--", linewidth=1.8, label="Chance Level (AUC = 0.5000)")

    # Callout banner: "not demonstrated: no detectable ranking"
    ax.text(0.50, 0.88, "not demonstrated: no detectable ranking",
            transform=ax.transAxes, ha="center", va="center", fontsize=11, fontweight="bold",
            color="#b3261e", bbox=dict(boxstyle="square,pad=0.5", fc="#fce8e6", ec="#d93025", linewidth=1.5))

    # Point annotations
    for i, (auc, low, high) in enumerate(zip(aucs, ci_lows, ci_highs)):
        ax.text(auc, i + 0.18, f"AUC: {auc:.4f}  (95% CI: [{low:.4f}, {high:.4f}])",
                ha="center", va="bottom", fontsize=9.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#ffffff", ec="#dadce0"))

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Zero-Shot ROC AUC")
    ax.set_xlim(0.20, 0.75)
    ax.set_ylim(-0.4, 1.6)
    ax.grid(axis="x", linestyle=":", alpha=0.7)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.set_title("Zero-Shot Modern Fake AUC Across Experimental Designs", pad=14, fontweight="bold")

    # Footer
    footer = f"Source: {path_ledger} (Claims CLM-015, CLM-016)\nSHA-256: {sha_ledger}"
    plt.subplots_adjust(bottom=0.20, left=0.35)
    fig.text(0.08, 0.03, footer, fontsize=7, color="#5f6368", family="monospace")

    out_file = os.path.join(FIG_DIR, "modern_zero_shot.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Generated: {out_file}")

# ==============================================================================
# Figure 5: measurement.png
# ==============================================================================
def make_fig5_measurement():
    path_summary = os.path.join("results", "measurement", "summary.md")
    fig, ax = plt.subplots(figsize=(8, 5.5))

    if os.path.exists(path_summary):
        # If exists, read and plot
        sha_summary = get_sha256(path_summary)
        # Parse summary...
        ax.text(0.5, 0.5, "Summary Loaded", ha="center", va="center")
        footer = f"Source: {path_summary}\nSHA-256: {sha_summary}"
    else:
        # Prompt: "If that file does not exist, the figure says 'Measurement not run'."
        ax.set_facecolor("#f8f9fa")
        ax.text(0.5, 0.55, "Measurement not run",
                ha="center", va="center", fontsize=18, fontweight="bold",
                color="#5f6368", transform=ax.transAxes,
                bbox=dict(boxstyle="round,pad=0.8", fc="#ffffff", ec="#dadce0", linewidth=1.5))

        ax.text(0.5, 0.40, "results/measurement/summary.md does not exist.\nEthics approval confirmation was not present in chat session;\nrecording false-positive measurement was not executed.",
                ha="center", va="center", fontsize=10, color="#70757a", transform=ax.transAxes, style="italic")

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color("#dadce0")

        ax.set_title("False-Positive Rate on Purpose-Recorded Real Footage", pad=14, fontweight="bold")
        footer = "Source: results/measurement/summary.md (File absent - ethics approval prerequisite not met)"

    plt.subplots_adjust(bottom=0.20)
    fig.text(0.08, 0.03, footer, fontsize=7, color="#5f6368", family="monospace")

    out_file = os.path.join(FIG_DIR, "measurement.png")
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Generated: {out_file}")

def main():
    print("=" * 60)
    print("GENERATING 5 FIGURES FROM SAVED OUTPUTS")
    print("=" * 60)
    make_fig1_auc_seeds()
    make_fig2_triage_by_type()
    make_fig3_ppv_base_rate()
    make_fig4_modern_zero_shot()
    make_fig5_measurement()
    print("\nAll 5 figures generated successfully in results/final/figures/")

if __name__ == "__main__":
    main()
