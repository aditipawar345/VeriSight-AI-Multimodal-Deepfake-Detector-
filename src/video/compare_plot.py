"""
Step 6b: Compare Mouth Aspect Ratio (MAR) curves between two videos
(typically a real video and its fake counterpart) to visually inspect
lip-movement differences.

Usage:
    python src/video/compare_plot.py <real_csv> <fake_csv> <output_png>

Example:
    python src/video/compare_plot.py data/features/183_real.csv data/features/183_fake_deepfakes.csv data/features/183_comparison.png
"""

import csv
import sys
import os
import matplotlib.pyplot as plt


def load_mar_series(csv_path):
    frames, mars = [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            frames.append(int(row["frame"]))
            mars.append(float(row["mar"]))
    return frames, mars


def main():
    if len(sys.argv) != 4:
        print("Usage: python src/video/compare_plot.py <real_csv> <fake_csv> <output_png>")
        return

    real_csv, fake_csv, output_png = sys.argv[1], sys.argv[2], sys.argv[3]

    for path in (real_csv, fake_csv):
        if not os.path.exists(path):
            print(f"ERROR: File not found: {path}")
            return

    real_frames, real_mars = load_mar_series(real_csv)
    fake_frames, fake_mars = load_mar_series(fake_csv)

    os.makedirs(os.path.dirname(output_png), exist_ok=True)

    plt.figure(figsize=(12, 5))
    plt.plot(real_frames, real_mars, label="Real", color="#2ca02c", linewidth=1.5)
    plt.plot(fake_frames, fake_mars, label="Fake (Deepfakes)", color="#d62728", linewidth=1.5)
    plt.xlabel("Frame")
    plt.ylabel("Mouth Aspect Ratio (MAR)")
    plt.title("Mouth Aspect Ratio Over Time: Real vs Fake")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_png, dpi=150)

    # Print some basic stats for a quick numeric comparison too
    def stats(name, mars):
        avg = sum(mars) / len(mars)
        variance = sum((m - avg) ** 2 for m in mars) / len(mars)
        print(f"{name}: mean={avg:.4f}, std={variance**0.5:.4f}, min={min(mars):.4f}, max={max(mars):.4f}")

    print("\n--- MAR statistics ---")
    stats("Real", real_mars)
    stats("Fake", fake_mars)
    print(f"\nPlot saved to: {output_png}")


if __name__ == "__main__":
    main()
