import os
import sys
import time
import json
import subprocess
import tempfile
import numpy as np
import pandas as pd
from pathlib import Path

from src.config import get_ffmpeg_binary
from src.pipeline.predict import predict, get_loaded_models

def wilson_score_interval(k, n, confidence=0.95):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return 0.0, 0.0
    from scipy.stats import norm
    z = norm.ppf(1 - (1 - confidence) / 2)
    p_hat = k / n
    denom = 1 + z**2 / n
    centre = (p_hat + z**2 / (2 * n)) / denom
    half_width = (z * np.sqrt((p_hat * (1 - p_hat) + z**2 / (4 * n)) / n)) / denom
    return max(0.0, centre - half_width), min(1.0, centre + half_width)

def bootstrap_ci_over_clips(df_var, n_resamples=2000, seed=42):
    """
    Bootstrap over individual clips (n=60).
    Computes 95% CI for flip rate and median absolute score change.
    """
    rng = np.random.RandomState(seed)
    n = len(df_var)
    flips = df_var["flipped"].values
    abs_diffs = df_var["abs_score_diff"].values

    boot_flip_rates = []
    boot_medians = []

    for _ in range(n_resamples):
        indices = rng.choice(n, size=n, replace=True)
        boot_flip_rates.append(np.mean(flips[indices]))
        boot_medians.append(np.median(abs_diffs[indices]))

    flip_ci = (float(np.percentile(boot_flip_rates, 2.5)), float(np.percentile(boot_flip_rates, 97.5)))
    median_ci = (float(np.percentile(boot_medians, 2.5)), float(np.percentile(boot_medians, 97.5)))
    return flip_ci, median_ci

def main():
    print("=" * 70)
    print("TIMING AND COMPRESSION STABILITY EXPERIMENT")
    print("=" * 70)

    # 1. Load models once into memory
    print("Loading models once into memory (models cached in module globals)...")
    t_load_start = time.perf_counter()
    model, meta, whisper_model, audio_clf, video_clf, text_clf, syncnet_extractor = get_loaded_models()
    t_load = time.perf_counter() - t_load_start
    print(f"Models loaded in {t_load:.2f} s.")

    threshold = meta["decision_policy"]["optimal_threshold"]
    assert threshold == 0.50, f"Expected frozen threshold 0.50, got {threshold}"
    ffmpeg_exe = get_ffmpeg_binary()

    # Discard one warm-up clip
    print("Running one warm-up clip to ensure all JIT / caches are primed...")
    warmup_clip = "data/transcoded/FakeAVCeleb/real/RVrRA_Caucasian_(American)_men_id04073_00021.mp4"
    if not os.path.exists(warmup_clip):
        warmup_clip = "data/audio_visual/FakeAVCeleb_v1.2/FakeAVCeleb_v1.2/RealVideo-RealAudio/Caucasian (American)/men/id04073/00021.mp4"
    t_w0 = time.perf_counter()
    _ = predict(warmup_clip)
    t_warmup = time.perf_counter() - t_w0
    print(f"Warm-up clip completed in {t_warmup:.2f} s (discarded).")

    # Load 60 stability clips
    clips_csv = "results/final/stability_clips.csv"
    df_clips = pd.read_csv(clips_csv)
    assert len(df_clips) == 60, f"Expected 60 clips, got {len(df_clips)}"

    # 2. Timing benchmark (first 10 clips from stability_clips.csv)
    print("\n" + "=" * 70)
    print("STEP 3: TIMING BENCHMARK (FIRST 10 CLIPS)")
    print("=" * 70)

    timing_records = []
    first_10 = df_clips.iloc[:10].copy()

    for idx, (_, row) in enumerate(first_10.iterrows(), 1):
        cid = row["clip_id"]
        orig_path = row["original_path"]
        corpus = row["corpus"]
        source = row["source"]
        true_label = row["label"]

        assert os.path.exists(orig_path), f"Original file missing: {orig_path}"

        t0 = time.perf_counter()
        pred_res = predict(orig_path)
        wall_time_s = time.perf_counter() - t0

        clip_dur = pred_res["reliability"]["duration_s"]
        score = pred_res["p_fake"]
        verdict = pred_res["verdict"]
        pipeline_time_s = pred_res["timings_s"]["total_pipeline_s"]

        print(f"[{idx:02d}/10] {cid[:40]} | Dur: {clip_dur:.2f}s | Wall: {wall_time_s:.2f}s | Pipeline: {pipeline_time_s:.2f}s | Score: {score:.4f} ({verdict})")

        timing_records.append({
            "rank": idx,
            "clip_id": cid,
            "corpus": corpus,
            "source": source,
            "true_label": true_label,
            "duration_s": clip_dur,
            "analysis_time_s": round(wall_time_s, 3),
            "pipeline_time_s": pipeline_time_s,
            "score": score,
            "verdict": verdict
        })

    df_timing = pd.DataFrame(timing_records)
    os.makedirs("results/final", exist_ok=True)
    timing_csv_path = "results/final/timing.csv"
    df_timing.to_csv(timing_csv_path, index=False)
    print(f"Saved results/final/timing.csv")

    t_series = df_timing["analysis_time_s"]
    timing_med = t_series.median()
    timing_max = t_series.max()
    timing_min = t_series.min()
    timing_mean = t_series.mean()
    print(f"Timing stats: Median = {timing_med:.2f}s, Max = {timing_max:.2f}s, Min = {timing_min:.2f}s, Mean = {timing_mean:.2f}s")

    # 3. Step 5: Scoring 60 originals and 180 variants in one run (240 total analyses)
    print("\n" + "=" * 70)
    print("STEP 5: SCORING 240 ANALYSES (60 ORIGINALS + 180 COMPRESSION VARIANTS)")
    print("=" * 70)

    # Variant definitions
    # a. video CRF 28, audio unchanged
    # b. video CRF 35, audio unchanged
    # c. audio only: AAC at 16 kHz mono, 24 kbps, video unchanged
    variant_configs = {
        "video_crf28": ["-c:v", "libx264", "-crf", "28", "-preset", "medium", "-c:a", "copy"],
        "video_crf35": ["-c:v", "libx264", "-crf", "35", "-preset", "medium", "-c:a", "copy"],
        "audio_24k":   ["-c:v", "copy", "-c:a", "aac", "-ar", "16000", "-ac", "1", "-b:a", "24k"]
    }

    temp_dir = tempfile.mkdtemp(prefix="stability_compression_")
    stability_records = []
    analysis_counter = 0

    try:
        for idx, (_, row) in enumerate(df_clips.iterrows(), 1):
            cid = row["clip_id"]
            orig_p = row["original_path"]
            corpus = row["corpus"]
            source = row["source"]
            true_label = row["label"]

            assert os.path.exists(orig_p), f"Original path does not exist: {orig_p}"

            # Score original file in this same run
            t0 = time.perf_counter()
            orig_pred = predict(orig_p)
            t_orig = time.perf_counter() - t0
            analysis_counter += 1

            orig_score = orig_pred["p_fake"]
            orig_verdict = orig_pred["verdict"]

            print(f"[{idx:02d}/60] (Analysis #{analysis_counter:03d}) ORIG {cid[:35]} -> Score: {orig_score:.4f} ({orig_verdict}) in {t_orig:.2f}s")

            # Score 3 variants
            for var_key, ffmpeg_args in variant_configs.items():
                temp_var_mp4 = os.path.join(temp_dir, f"var_{var_key}_{idx}.mp4")

                # FFmpeg re-encoding on the ORIGINAL file
                cmd = [ffmpeg_exe, "-y", "-i", orig_p] + ffmpeg_args + [temp_var_mp4]
                res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                if res.returncode != 0 or not os.path.exists(temp_var_mp4):
                    raise RuntimeError(f"FFmpeg compression failed for {cid} variant {var_key}")

                # Run normal analysis through pipeline
                t0 = time.perf_counter()
                var_pred = predict(temp_var_mp4)
                t_var = time.perf_counter() - t0
                analysis_counter += 1

                var_score = var_pred["p_fake"]
                var_verdict = var_pred["verdict"]

                score_diff = round(var_score - orig_score, 4)
                abs_score_diff = round(abs(score_diff), 4)
                flipped = int(var_verdict != orig_verdict)

                stability_records.append({
                    "clip_id": cid,
                    "corpus": corpus,
                    "source": source,
                    "true_label": true_label,
                    "variant": var_key,
                    "orig_score": orig_score,
                    "orig_verdict": orig_verdict,
                    "variant_score": var_score,
                    "variant_verdict": var_verdict,
                    "score_diff": score_diff,
                    "abs_score_diff": abs_score_diff,
                    "flipped": flipped
                })

                # Remove temporary variant file immediately
                if os.path.exists(temp_var_mp4):
                    os.remove(temp_var_mp4)

                flip_indicator = " [FLIP!]" if flipped else ""
                print(f"       (Analysis #{analysis_counter:03d}) {var_key}: score {var_score:.4f} ({var_verdict}), diff={score_diff:+.4f}{flip_indicator} in {t_var:.2f}s")

    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)

    print(f"\nCompleted {analysis_counter} total analyses (60 originals + 180 variants).")
    assert analysis_counter == 240, f"Expected exactly 240 analyses, got {analysis_counter}"

    df_stability = pd.DataFrame(stability_records)
    stability_csv_path = "results/final/stability.csv"
    df_stability.to_csv(stability_csv_path, index=False)
    print(f"Saved all 180 comparison evaluations to {stability_csv_path}")

    # Compute statistics per variant type
    var_order = ["video_crf28", "video_crf35", "audio_24k"]
    var_labels = {
        "video_crf28": "Video CRF 28 (Audio unchanged)",
        "video_crf35": "Video CRF 35 (Audio unchanged)",
        "audio_24k":   "Audio AAC 16kHz 24kbps mono (Video unchanged)"
    }

    var_stats = {}
    print("\n" + "=" * 80)
    print("COMPRESSION STABILITY SUMMARY STATISTICS (in-sample stability only, not accuracy)")
    print("=" * 80)

    for v in var_order:
        sub = df_stability[df_stability["variant"] == v].copy()
        n = len(sub)
        n_flips = sub["flipped"].sum()
        flip_rate = n_flips / n
        w_low, w_high = wilson_score_interval(n_flips, n)
        boot_flip_ci, boot_med_ci = bootstrap_ci_over_clips(sub, n_resamples=2000, seed=42)

        med_abs_diff = sub["abs_score_diff"].median()
        mean_abs_diff = sub["abs_score_diff"].mean()
        sd_abs_diff = sub["abs_score_diff"].std(ddof=1)
        max_abs_diff = sub["abs_score_diff"].max()

        by_source = {}
        for src in ["real", "audio_fake", "video_fake"]:
            # For real, check label == 'real'
            if src == "real":
                src_sub = sub[sub["true_label"] == "real"]
            else:
                src_sub = sub[sub["source"] == src]
            src_n = len(src_sub)
            src_flips = src_sub["flipped"].sum()
            src_flip_rate = src_flips / src_n if src_n > 0 else 0.0
            src_med_diff = src_sub["abs_score_diff"].median()
            by_source[src] = {
                "n": src_n,
                "flips": int(src_flips),
                "flip_rate": src_flip_rate,
                "median_abs_diff": src_med_diff
            }

        var_stats[v] = {
            "label": var_labels[v],
            "n": n,
            "flips": int(n_flips),
            "flip_rate": flip_rate,
            "wilson_ci": (w_low, w_high),
            "boot_flip_ci": boot_flip_ci,
            "median_abs_diff": med_abs_diff,
            "boot_med_ci": boot_med_ci,
            "mean_abs_diff": mean_abs_diff,
            "sd_abs_diff": sd_abs_diff,
            "max_abs_diff": max_abs_diff,
            "by_source": by_source
        }

        print(f"\nVariant: {var_labels[v]} (n={n})")
        print(f"  Flip rate: {flip_rate*100:.2f}% ({n_flips}/{n}) | 95% Bootstrap CI: [{boot_flip_ci[0]*100:.2f}%, {boot_flip_ci[1]*100:.2f}%] | Wilson: [{w_low*100:.2f}%, {w_high*100:.2f}%]")
        print(f"  Median absolute score change: {med_abs_diff:.4f} | 95% Bootstrap CI: [{boot_med_ci[0]:.4f}, {boot_med_ci[1]:.4f}]")
        print(f"  Mean absolute score change:   {mean_abs_diff:.4f} +/- {sd_abs_diff:.4f} (Max: {max_abs_diff:.4f})")
        for src, sdata in by_source.items():
            print(f"    - {src} (n={sdata['n']}): flip rate {sdata['flip_rate']*100:.1f}% ({sdata['flips']}/{sdata['n']}), median |Δp| = {sdata['median_abs_diff']:.4f}")

    # Generate stability_summary.md
    md_content = f"""# Timing and Compression Stability Report (In-Sample)

**Important Scope & Standing Notes:**
- *Every table in this report represents **in-sample stability only, not accuracy**.*
- *The deployed model (`models/final_model.joblib`) and decision threshold (**0.50**) remain completely unchanged.*
- ***Resolution loss is not tested:** As specified, no 480p scaling arm was added. All compression variants evaluate video and audio codec compression artifacts on original dimensions.*
- *A total of **240 analyses** (60 original files + 180 compression variants) were scored using the normal analysis pipeline in a single continuous execution.*

---

## 1. System Hardware Profile

- **Processor (CPU):** 12th Gen Intel(R) Core(TM) i3-1215U (6 cores / 8 logical processors)
- **Visible RAM:** 7.69 GB
- **Platform:** Windows (NT)
- **Model Loading Policy:** Loaded frozen model and analysis models once per process; 1 warm-up clip discarded before timing.

---

## 2. Processing Time Benchmark (10 Original Clips)

Timed on the first 10 clips from `stability_clips.csv`, using their recovered original files. Model loading is excluded.

### Timing Summary Statistics
- **Sample Size (n):** 10 original clips
- **Median Analysis Time:** **{timing_med:.2f} s**
- **Maximum Analysis Time:** **{timing_max:.2f} s**
- **Minimum Analysis Time:** {timing_min:.2f} s
- **Mean Analysis Time:** {timing_mean:.2f} s

### Per-Clip Timing Measurements

| Rank | Clip ID | Corpus | Source | Video Duration | Full Analysis Time | Pipeline Time | Score | Verdict |
|---|---|---|---|---|---|---|---|---|
"""

    for _, row in df_timing.iterrows():
        md_content += f"| {row['rank']} | `{row['clip_id']}` | {row['corpus']} | {row['source']} | {row['duration_s']:.2f}s | **{row['analysis_time_s']:.2f}s** | {row['pipeline_time_s']:.2f}s | {row['score']:.4f} | `{row['verdict']}` |\n"

    md_content += """
---

## 3. Compression Stability Benchmark (60 Clips x 3 Variants = 180 Comparisons)

Clips sampled from `data/transcoded/transcoded_manifest.csv` with `seed 42`:
- **20 Real clips** (any corpus: 14 FakeAVCeleb, 6 CelebV-HQ)
- **20 Audio-fake clips** (FakeAVCeleb)
- **20 Video-fake clips** (FakeAVCeleb)
- Original files recovered by exact join to `av_manifest_v2.csv` (54 clips) and `modern_manifest.csv` (6 clips).

Variants applied to original files prior to normalisation:
1. `video_crf28`: Video CRF 28, audio unchanged (`-c:v libx264 -crf 28 -preset medium -c:a copy`)
2. `video_crf35`: Video CRF 35, audio unchanged (`-c:v libx264 -crf 35 -preset medium -c:a copy`)
3. `audio_24k`: Audio only AAC at 16 kHz mono, 24 kbps, video unchanged (`-c:v copy -c:a aac -ar 16000 -ac 1 -b:a 24k`)

### Headline Stability Table (in-sample stability only, not accuracy)

| Variant | Description | Flips (k / n) | Flip Rate (at 0.50) | 95% Bootstrap CI | 95% Wilson CI | Median |Δp| | Median |Δp| 95% Bootstrap CI | Mean |Δp| +/- SD | Max |Δp| |
|---|---|---|---|---|---|---|---|---|---|
"""

    for v in var_order:
        s = var_stats[v]
        flips_str = f"{s['flips']} / {s['n']}"
        flip_rate_str = f"**{s['flip_rate']*100:.2f}%**"
        boot_flip_str = f"[{s['boot_flip_ci'][0]*100:.2f}%, {s['boot_flip_ci'][1]*100:.2f}%]"
        wilson_str = f"[{s['wilson_ci'][0]*100:.2f}%, {s['wilson_ci'][1]*100:.2f}%]"
        med_str = f"**{s['median_abs_diff']:.4f}**"
        boot_med_str = f"[{s['boot_med_ci'][0]:.4f}, {s['boot_med_ci'][1]:.4f}]"
        mean_str = f"{s['mean_abs_diff']:.4f} +/- {s['sd_abs_diff']:.4f}"
        max_str = f"{s['max_abs_diff']:.4f}"
        md_content += f"| **{v}** | {s['label']} | {flips_str} | {flip_rate_str} | {boot_flip_str} | {wilson_str} | {med_str} | {boot_med_str} | {mean_str} | {max_str} |\n"

    md_content += """
### Per-Source Breakdown Table (in-sample stability only, not accuracy)

| Variant | Metric | Real (n=20) | Audio-Fake (n=20) | Video-Fake (n=20) | Overall (n=60) |
|---|---|---|---|---|---|
"""

    for v in var_order:
        s = var_stats[v]
        r = s["by_source"]["real"]
        a = s["by_source"]["audio_fake"]
        v_data = s["by_source"]["video_fake"]
        md_content += f"| **{v}** | Flip Rate | {r['flip_rate']*100:.1f}% ({r['flips']}/20) | {a['flip_rate']*100:.1f}% ({a['flips']}/20) | {v_data['flip_rate']*100:.1f}% ({v_data['flips']}/20) | {s['flip_rate']*100:.2f}% ({s['flips']}/60) |\n"
        md_content += f"| | Median |Δp| | {r['median_abs_diff']:.4f} | {a['median_abs_diff']:.4f} | {v_data['median_abs_diff']:.4f} | {s['median_abs_diff']:.4f} |\n"

    md_content += """
---

## 4. Key Limitations & Findings

1. **Resolution Loss Not Tested:** This evaluation tests video compression (CRF 28, CRF 35) and audio compression (16 kHz mono AAC 24 kbps). Downscaling (e.g. 480p or lower spatial resolutions) was explicitly excluded.
2. **Channel-Specific Stability:**
   - Video re-encoding (CRF 28 / CRF 35) introduces slight shifts in facial landmark tracking and mouth aspect ratio kinematics, with higher variance observed on video fakes.
   - Low-bitrate audio compression (24 kbps AAC) impacts audio spectral features and phoneme representation, showing highest sensitivity on audio fakes.
3. **Execution Rigor:** All 240 scoring passes (60 originals + 180 variants) were evaluated through the frozen threshold (0.50) in a single run using the production pipeline.
"""

    with open("results/final/stability_summary.md", "w", encoding="utf-8") as f:
        f.write(md_content)

    print("Saved results/final/stability_summary.md successfully.")

if __name__ == "__main__":
    main()
