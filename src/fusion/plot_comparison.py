"""
Generate publication-quality charts for the project report:
  1. results/modality_comparison.png: Overall CV accuracy comparison across single-modality
     baselines and tri-modal fusion (plus FF++ baseline).
  2. results/fake_type_breakdown.png: Per-manipulation-type breakdown highlighting
     single-modality blind spots and fusion performance (including the named finding
     on video_fake).

Run from project root:
    python src/fusion/plot_comparison.py
"""

import os
import matplotlib.pyplot as plt
import numpy as np

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def plot_overall():
    labels = [
        "Video-only\n(FF++ baseline)",
        "Video-only\n(FakeAVCeleb MAR)",
        "Audio-only\n(MFCCs)",
        "Text-only\n(Whisper NLP)",
        "Tri-modal\nFusion"
    ]
    accuracies = [60.0, 57.5, 70.8, 48.3, 72.5]
    colors = ["#90caf9", "#64b5f6", "#ffb74d", "#ba68c8", "#4caf50"]

    plt.figure(figsize=(9, 5.5))
    bars = plt.bar(labels, accuracies, color=colors, edgecolor="#333333", width=0.55, linewidth=1.2)
    plt.axhline(50.0, color="gray", linestyle="--", alpha=0.7, label="Chance Level (50%)")

    for bar, acc in zip(bars, accuracies):
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2.0, yval + 1.2, f"{acc:.1f}%", ha="center", va="bottom", fontweight="bold", fontsize=10)

    plt.title("Overall 5-Fold Cross-Validation Accuracy by Configuration", fontsize=13, fontweight="bold", pad=15)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.ylim(0, 100)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend(loc="upper left")
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "modality_comparison.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

def plot_breakdown():
    categories = ["Real\n(n=60)", "Audio Fake\n(n=40)", "Video Fake\n(n=20)"]
    x = np.arange(len(categories))
    width = 0.20

    # Data from evaluate_by_fake_type.py
    audio_acc = [76.7, 95.0, 5.0]
    video_acc = [61.7, 52.5, 55.0]
    text_acc  = [40.0, 60.0, 50.0]
    fusion_acc= [73.3, 97.5, 20.0]

    plt.figure(figsize=(10, 6))
    plt.bar(x - 1.5*width, audio_acc, width, label="Audio-only", color="#ff9800", edgecolor="#333")
    plt.bar(x - 0.5*width, video_acc, width, label="Video-only", color="#2196f3", edgecolor="#333")
    plt.bar(x + 0.5*width, text_acc,  width, label="Text-only",  color="#9c27b0", edgecolor="#333")
    plt.bar(x + 1.5*width, fusion_acc, width, label="Tri-modal Fusion", color="#4caf50", edgecolor="#333", hatch="//")

    plt.axhline(50.0, color="gray", linestyle="--", alpha=0.5, label="Chance Level (50%)")

    # Add annotations for key findings
    # Audio blind spot
    plt.annotate("Audio Blind Spot\n(5.0%)", xy=(2 - 1.5*width, 5.0), xytext=(2 - 1.5*width, 25),
                 arrowprops=dict(facecolor="black", arrowstyle="->"), ha="center", fontsize=8.5, fontweight="bold")
    # Video > Fusion on Video Fake
    plt.annotate("Video-only (55.0%)\n> Fusion (20.0%)\n[Imbalance bias]", xy=(2 + 1.5*width, 20.0), xytext=(1.8, 68),
                 arrowprops=dict(facecolor="red", arrowstyle="->", color="red"), ha="center", fontsize=8.5, fontweight="bold", color="darkred")

    plt.title("Per-Manipulation-Type Accuracy Breakdown (Held-Out 5-Fold CV)", fontsize=13, fontweight="bold", pad=15)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.xticks(x, categories, fontsize=10, fontweight="bold")
    plt.ylim(0, 110)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", framealpha=0.9)
    plt.tight_layout()

    out_path = os.path.join(OUTPUT_DIR, "fake_type_breakdown.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    plot_overall()
    plot_breakdown()
