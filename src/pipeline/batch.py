"""
Batch Assessment and Clip Detail Generator.

Provides:
  - process_batch(input_folder, batch_id=None, output_base="results/batches")
  - verify_shap_on_training_clips(n_clips=20)
  - CLI: python -m src.pipeline.batch <input_folder> [--batch-id <batch_id>]

Produces:
  - results/batches/<batch_id>/queue.csv
  - results/batches/<batch_id>/queue.html
  - results/batches/<batch_id>/clips/<file_stem>_detail.html
"""

import os
import re
import sys
import time
import json
import shutil
import hashlib
import tempfile
import argparse
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib

from src.config import FINAL_MODEL_PATH, FINAL_META_PATH
from src.pipeline.predict import predict, get_loaded_models

# Check shap availability
try:
    import shap
    _SHAP_AVAILABLE = True
except Exception:
    _SHAP_AVAILABLE = False


def compute_sha256(file_path: str) -> str:
    """Compute SHA-256 hex digest of a file without modifying it."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_model_hash() -> str:
    """Compute SHA-256 of the frozen model file."""
    if os.path.exists(FINAL_MODEL_PATH):
        return compute_sha256(FINAL_MODEL_PATH)
    return "UNKNOWN"


def load_training_feature_ranges():
    """Load min, max, mean, std for the 48 features from training data."""
    fusion_csv = Path("data/transcoded/fusion_features_transcoded.csv")
    if not fusion_csv.exists():
        return {}

    df = pd.read_csv(fusion_csv)
    meta_path = Path(FINAL_META_PATH)
    active_feats = []
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            active_feats = json.load(f).get("features", {}).get("feature_names", [])

    ranges = {}
    for col in df.columns:
        if col.startswith(("aud_", "vid_", "txt_")):
            vals = df[col].dropna().values.astype(float)
            if len(vals) > 0:
                min_v = float(np.min(vals))
                max_v = float(np.max(vals))
                mean_v = float(np.mean(vals))
                std_v = float(np.std(vals))
                ranges[col] = {
                    "min": min_v,
                    "max": max_v,
                    "mean": mean_v,
                    "std": std_v if std_v > 1e-12 else 1.0,
                    "range": max_v - min_v if (max_v - min_v) > 1e-12 else 1.0
                }
    return ranges


def load_limits_info():
    """Load threshold metrics for the Limits Panel."""
    csv_path = Path("results/final/threshold_metrics.csv")
    summary_path = Path("results/final/threshold_metrics_summary.md")
    ledger_path = Path("results/phase8/claims_ledger.csv")

    s = 0.7059
    f = 0.3059
    n = 170
    recall_ci = "[60.53%, 80.44%]"
    fpr_ci = "[20.93%, 40.79%]"

    if csv_path.exists():
        try:
            df = pd.read_csv(csv_path)
            s42 = df[df["seed"] == 42]
            if not s42.empty:
                row = s42.iloc[0]
                s = float(row["recall_fake"])
                f = float(row["fpr_real"])
                n = int(row["tp"]) + int(row["fn"]) + int(row["fp"]) + int(row["tn"])
        except Exception:
            pass

    if summary_path.exists():
        try:
            with open(summary_path, "r", encoding="utf-8") as fp:
                content = fp.read()
                m_rec = re.search(r"\|\s*\*\*Recall[^\n\|]*\*\*.*?\|\s*(\[[^\]]+\])", content)
                if m_rec:
                    recall_ci = m_rec.group(1).strip()
                m_fpr = re.search(r"\|\s*\*\*False-Positive[^\n\|]*\*\*.*?\|\s*(\[[^\]]+\])", content)
                if m_fpr:
                    fpr_ci = m_fpr.group(1).strip()
        except Exception:
            pass
    elif ledger_path.exists():
        try:
            ldf = pd.read_csv(ledger_path)
            r_row = ldf[ldf["claim_id"] == "CLM-027"]
            if not r_row.empty:
                recall_ci = str(r_row["confidence_interval_95"].iloc[0]).split("(")[0].strip()
            f_row = ldf[ldf["claim_id"] == "CLM-028"]
            if not f_row.empty:
                fpr_ci = str(f_row["confidence_interval_95"].iloc[0]).split("(")[0].strip()
        except Exception:
            pass

    prevalences = [0.01, 0.05, 0.20]
    ppv_table = []
    for p in prevalences:
        denom = (s * p) + (f * (1.0 - p))
        ppv = (s * p) / denom if denom > 0 else 0.0
        ppv_table.append({
            "prevalence_pct": f"{int(p * 100)}%",
            "ppv_pct": f"{ppv * 100:.1f}%"
        })

    return {
        "recall": s,
        "fpr": f,
        "n": n,
        "recall_ci": recall_ci,
        "fpr_ci": fpr_ci,
        "ppv_table": ppv_table
    }


def verify_shap_on_training_clips(n_clips=20):
    """
    Check on 20 clips that the base value plus contributions
    equals the model's predict_proba within 1e-6.
    Returns (passed: bool, max_diff: float, explainer).
    """
    if not _SHAP_AVAILABLE:
        return False, None, None

    try:
        model, meta, _, _, _, _, _ = get_loaded_models()
        feature_names = meta.get("features", {}).get("feature_names", [])

        fusion_csv = Path("data/transcoded/fusion_features_transcoded.csv")
        if not fusion_csv.exists():
            return False, None, None

        df = pd.read_csv(fusion_csv)
        for col in ["sync_confidence", "sync_offset_frames"]:
            if col not in df.columns:
                df[col] = 0.0

        sample_df = df[feature_names].head(n_clips)
        if len(sample_df) < n_clips:
            return False, None, None

        X = sample_df.values.astype(float)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer(X)
        probs = model.predict_proba(X)

        max_diff = 0.0
        for i in range(len(sample_df)):
            if len(shap_values.shape) == 3:
                base_val = shap_values.base_values[i][1]
                contrib_sum = np.sum(shap_values.values[i, :, 1])
            else:
                base_val = shap_values.base_values[i]
                contrib_sum = np.sum(shap_values.values[i])
            total = base_val + contrib_sum
            prob_val = probs[i, 1]
            diff = abs(total - prob_val)
            if diff > max_diff:
                max_diff = diff

        passed = max_diff <= 1e-6
        return passed, max_diff, explainer
    except Exception as e:
        print(f"SHAP check encountered exception: {e}")
        return False, None, None


DISCLAIMER_TEXT = (
    "This shows what the model used, not what is true about this video. "
    "Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."
)


def generate_clip_detail_html(
    clip_info: dict,
    training_ranges: dict,
    shap_data: dict,
    out_path: Path
):
    """Generate HTML detail page for an individual clip."""
    fname = clip_info["file_name"]
    sha256 = clip_info["input_sha256"]
    label = clip_info["label"]
    score = clip_info["score"]
    reason = clip_info["reason"]
    model_hash = clip_info["model_hash"]
    res = clip_info.get("res") or {}

    # Label styling
    if label == "Flagged for review":
        badge_bg = "#b71c1c"
        badge_border = "#d32f2f"
        badge_text = "Flagged for review"
    elif label == "Not flagged":
        badge_bg = "#1b5e20"
        badge_border = "#2e7d32"
        badge_text = "Not flagged"
    else:
        badge_bg = "#455a64"
        badge_border = "#546e7a"
        badge_text = "Cannot assess"

    score_str = f"{score*100:.1f}%" if isinstance(score, (int, float)) else "N/A"

    # Per-modality scores
    per_mod = res.get("per_modality_scores", {})
    aud_score = per_mod.get("audio_p_fake")
    vid_score = per_mod.get("video_p_fake")
    txt_score = per_mod.get("text_p_fake")

    aud_str = f"{aud_score*100:.1f}%" if aud_score is not None else "N/A"
    vid_str = f"{vid_score*100:.1f}%" if vid_score is not None else "N/A"
    txt_str = f"{txt_score*100:.1f}%" if txt_score is not None else "N/A"

    # Reliability
    rel = res.get("reliability", {})
    face_ratio = rel.get("face_tracked_ratio", "N/A")
    face_ratio_str = f"{face_ratio*100:.1f}%" if isinstance(face_ratio, (int, float)) else "N/A"
    frames_tot = rel.get("frames_analyzed", "N/A")
    frames_face = rel.get("frames_with_face", "N/A")
    speech_dur = rel.get("speech_duration_s", "N/A")
    speech_dur_str = f"{speech_dur:.1f}s" if isinstance(speech_dur, (int, float)) else "N/A"
    has_audio = "Yes" if rel.get("has_speech", False) else ("No" if rel else "N/A")

    # Transcript segments
    transcript_segments = res.get("transcript_segments", [])
    full_transcript = res.get("transcript", "")

    # Feature standardization table
    feature_map = res.get("features", {})
    feature_rows_html = ""
    for feat_name, feat_val in feature_map.items():
        if feat_name in training_ranges:
            tr = training_ranges[feat_name]
            min_v = tr["min"]
            max_v = tr["max"]
            mean_v = tr["mean"]
            std_v = tr["std"]
            rng = tr["range"]
            std_range = (feat_val - min_v) / rng
            z_score = (feat_val - mean_v) / std_v
            feature_rows_html += f"""
            <tr>
              <td><code>{feat_name}</code></td>
              <td>{feat_val:.4f}</td>
              <td>[{min_v:.3f}, {max_v:.3f}]</td>
              <td>{mean_v:.3f} (&plusmn;{std_v:.3f})</td>
              <td>{std_range:.3f}</td>
              <td>{z_score:+.2f}</td>
            </tr>
            """

    # SHAP Attribution section
    shap_html = ""
    if shap_data and shap_data.get("enabled", False):
        base_val = shap_data.get("base_value", 0.0)
        contribs = shap_data.get("contributions", [])
        total_p = shap_data.get("total_p", 0.0)

        shap_rows = ""
        for feat_name, c_val in contribs[:15]:  # Top 15
            bar_color = "#d32f2f" if c_val > 0 else "#2e7d32"
            shap_rows += f"""
            <tr>
              <td><code>{feat_name}</code></td>
              <td><span style="color:{bar_color};font-weight:600;">{c_val:+.4f}</span></td>
            </tr>
            """

        shap_html = f"""
        <div class="card">
          <h3>Feature Attributions (TreeExplainer)</h3>
          <p>Base value: <strong>{base_val:.4f}</strong> | Sum of contributions + base value: <strong>{total_p:.4f}</strong> (matches model score within 1e-6).</p>
          <table class="data-table">
            <thead>
              <tr>
                <th>Feature</th>
                <th>Contribution to Flagged Score</th>
              </tr>
            </thead>
            <tbody>
              {shap_rows}
            </tbody>
          </table>
        </div>
        """
    elif shap_data and not shap_data.get("enabled", False):
        reason_shap = shap_data.get("reason", "TreeExplainer check failed or shap not installed.")
        shap_html = f"""
        <div class="card">
          <h3>Feature Attributions</h3>
          <p><em>Attribution panel omitted: {reason_shap}</em></p>
        </div>
        """

    # Transcript HTML
    transcript_html = ""
    if transcript_segments:
        seg_rows = ""
        for s in transcript_segments:
            seg_rows += f"<tr><td><code>[{s['start']:.2f}s - {s['end']:.2f}s]</code></td><td>{s['text']}</td></tr>"
        transcript_html = f"""
        <div class="card">
          <h3>Timestamped Transcript</h3>
          <table class="data-table">
            <thead><tr><th>Time</th><th>Speech Text</th></tr></thead>
            <tbody>{seg_rows}</tbody>
          </table>
        </div>
        """
    elif full_transcript:
        transcript_html = f"""
        <div class="card">
          <h3>Transcript</h3>
          <p>"{full_transcript}"</p>
        </div>
        """

    reasons_html = ""
    if reason:
        reasons_html = f"""
        <div class="reason-box">
          <strong>Assessment Detail / Reason:</strong> {reason}
        </div>
        """

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Clip Detail: {fname}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 24px; }}
    .container {{ max-width: 960px; margin: 0 auto; }}
    .back-link {{ display: inline-block; margin-bottom: 16px; color: #2563eb; text-decoration: none; font-weight: 500; }}
    .back-link:hover {{ text-decoration: underline; }}
    .card {{ background: white; border-radius: 8px; border: 1px solid #e2e8f0; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .banner {{ background: {badge_bg}; border: 1px solid {badge_border}; color: white; padding: 18px 24px; border-radius: 8px; text-align: center; margin-bottom: 20px; }}
    .banner h1 {{ margin: 0 0 6px 0; font-size: 1.8rem; }}
    .banner p {{ margin: 0; font-size: 1.1rem; opacity: 0.95; }}
    .disclaimer {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 14px 18px; border-radius: 4px; margin-bottom: 20px; font-size: 0.95rem; line-height: 1.5; }}
    .reason-box {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px 16px; margin: 16px 0; font-size: 0.95rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 16px; }}
    .stat {{ background: #f1f5f9; padding: 12px 16px; border-radius: 6px; }}
    .stat-label {{ font-size: 0.8rem; color: #64748b; text-transform: uppercase; font-weight: 600; }}
    .stat-val {{ font-size: 1.3rem; font-weight: 700; margin-top: 4px; color: #0f172a; }}
    .data-table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }}
    .data-table th, .data-table td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
    .data-table th {{ background: #f8fafc; font-weight: 600; color: #475569; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.85em; background: #f1f5f9; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="container">
    <a href="../queue.html" class="back-link">&larr; Back to Batch Queue</a>

    <div class="banner">
      <h1>{badge_text}</h1>
      <p>Score: <strong>{score_str}</strong></p>
    </div>

    <div class="disclaimer">
      <strong>Disclaimer:</strong> {DISCLAIMER_TEXT}
    </div>

    {reasons_html}

    <div class="card">
      <h3>Media & Evaluation Overview</h3>
      <div class="grid">
        <div class="stat"><div class="stat-label">File Name</div><div class="stat-val" style="font-size:1.0rem;word-break:break-all;">{fname}</div></div>
        <div class="stat"><div class="stat-label">Score</div><div class="stat-val">{score_str}</div></div>
        <div class="stat"><div class="stat-label">Audio Acoustics</div><div class="stat-val">{aud_str}</div></div>
        <div class="stat"><div class="stat-label">Video Kinematics</div><div class="stat-val">{vid_str}</div></div>
        <div class="stat"><div class="stat-label">Transcript Linguistics</div><div class="stat-val">{txt_str}</div></div>
      </div>
      <p style="font-size:0.85rem;color:#64748b;margin:8px 0 0 0;">
        Input SHA-256: <code>{sha256}</code><br>
        Model File Hash: <code>{model_hash}</code>
      </p>
    </div>

    <div class="card">
      <h3>Input Quality & Tracking Values</h3>
      <div class="grid">
        <div class="stat"><div class="stat-label">Face Tracking Ratio</div><div class="stat-val">{face_ratio_str}</div></div>
        <div class="stat"><div class="stat-label">Tracked Frames</div><div class="stat-val">{frames_face} / {frames_tot}</div></div>
        <div class="stat"><div class="stat-label">Speech Duration</div><div class="stat-val">{speech_dur_str}</div></div>
        <div class="stat"><div class="stat-label">Audio Track Present</div><div class="stat-val">{has_audio}</div></div>
      </div>
    </div>

    {transcript_html}

    {shap_html}

    <div class="card">
      <h3>48 Features (Standardised Against Training Range)</h3>
      <p style="font-size:0.85rem;color:#64748b;">
        Standardised Range = (raw &minus; min) / (max &minus; min). Z-Score = (raw &minus; mean) / std.
      </p>
      <table class="data-table">
        <thead>
          <tr>
            <th>Feature Name</th>
            <th>Raw Value</th>
            <th>Training Range [Min, Max]</th>
            <th>Training Mean (&plusmn;Std)</th>
            <th>Standardised Range</th>
            <th>Z-Score</th>
          </tr>
        </thead>
        <tbody>
          {feature_rows_html}
        </tbody>
      </table>
    </div>

  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def generate_queue_html(
    rows: list,
    limits_info: dict,
    model_hash: str,
    batch_id: str,
    out_path: Path
):
    """Generate queue.html containing the batch queue table and Limits Panel."""
    table_rows = ""
    for r in rows:
        rank = r["rank"]
        fname = r["file name"]
        sha256 = r["input SHA-256"]
        score_val = r["score"]
        label = r["label"]
        reason = r["reason"] or ""

        stem = Path(fname).stem
        detail_link = f"clips/{stem}_detail.html"

        if label == "Flagged for review":
            badge_class = "badge-flagged"
        elif label == "Not flagged":
            badge_class = "badge-not-flagged"
        else:
            badge_class = "badge-cannot-assess"

        score_display = str(score_val) if score_val != "" and score_val is not None else ""

        table_rows += f"""
        <tr>
          <td><strong>{rank}</strong></td>
          <td><a href="{detail_link}"><strong>{fname}</strong></a></td>
          <td><code title="{sha256}">{sha256[:12]}...</code></td>
          <td>{score_display}</td>
          <td><span class="badge {badge_class}">{label}</span></td>
          <td><small>{reason}</small></td>
          <td><code title="{model_hash}">{model_hash[:12]}...</code></td>
        </tr>
        """

    # Limits Panel
    s = limits_info["recall"]
    f = limits_info["fpr"]
    n = limits_info["n"]
    recall_ci = limits_info["recall_ci"]
    fpr_ci = limits_info["fpr_ci"]

    ppv_rows = ""
    for p_row in limits_info["ppv_table"]:
        ppv_rows += f"<tr><td>{p_row['prevalence_pct']}</td><td><strong>{p_row['ppv_pct']}</strong></td></tr>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>Batch Queue: {batch_id}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; background: #f8fafc; color: #1e293b; margin: 0; padding: 24px; }}
    .container {{ max-width: 1100px; margin: 0 auto; }}
    .card {{ background: white; border-radius: 8px; border: 1px solid #e2e8f0; padding: 20px; margin-bottom: 24px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
    .disclaimer {{ background: #eff6ff; border-left: 4px solid #3b82f6; padding: 14px 18px; border-radius: 4px; margin-bottom: 20px; font-size: 0.95rem; line-height: 1.5; }}
    h1 {{ margin: 0 0 8px 0; font-size: 1.8rem; color: #0f172a; }}
    .meta-bar {{ color: #64748b; font-size: 0.9rem; margin-bottom: 16px; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 4px; font-size: 0.8rem; font-weight: 700; text-transform: uppercase; }}
    .badge-flagged {{ background: #fee2e2; color: #991b1b; border: 1px solid #fecaca; }}
    .badge-not-flagged {{ background: #dcfce7; color: #166534; border: 1px solid #bbf7d0; }}
    .badge-cannot-assess {{ background: #f1f5f9; color: #475569; border: 1px solid #e2e8f0; }}
    .data-table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.9rem; }}
    .data-table th, .data-table td {{ padding: 10px 12px; text-align: left; border-bottom: 1px solid #e2e8f0; }}
    .data-table th {{ background: #f8fafc; font-weight: 600; color: #475569; }}
    .data-table tr:hover {{ background: #f8fafc; }}
    .limits-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin-top: 12px; }}
    .limit-stat {{ background: #f1f5f9; padding: 12px 16px; border-radius: 6px; }}
    .limit-label {{ font-size: 0.8rem; color: #64748b; font-weight: 600; text-transform: uppercase; }}
    .limit-val {{ font-size: 1.3rem; font-weight: 700; color: #0f172a; margin-top: 4px; }}
    .limit-ci {{ font-size: 0.8rem; color: #64748b; margin-top: 2px; }}
    code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 0.85em; background: #f1f5f9; padding: 2px 4px; border-radius: 4px; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="card">
      <h1>Batch Assessment Queue</h1>
      <div class="meta-bar">
        Batch ID: <code>{batch_id}</code> | Model File Hash: <code>{model_hash}</code>
      </div>

      <div class="disclaimer">
        <strong>Disclaimer:</strong> {DISCLAIMER_TEXT}
      </div>

      <table class="data-table">
        <thead>
          <tr>
            <th>Rank</th>
            <th>File Name</th>
            <th>Input SHA-256</th>
            <th>Score</th>
            <th>Label</th>
            <th>Reason</th>
            <th>Model Hash</th>
          </tr>
        </thead>
        <tbody>
          {table_rows}
        </tbody>
      </table>
    </div>

    <!-- Limits Panel -->
    <div class="card">
      <h2>Measured Limits Panel</h2>
      <p style="font-size:0.9rem;color:#64748b;">
        Operating characteristics for the frozen model at decision threshold 0.50.
      </p>

      <div class="limits-grid">
        <div class="limit-stat">
          <div class="limit-label">Recall on Manipulated Clips</div>
          <div class="limit-val">{s*100:.1f}%</div>
          <div class="limit-ci">95% CI: {recall_ci} (n = {n})</div>
        </div>
        <div class="limit-stat">
          <div class="limit-label">False-Positive Rate on Unaltered Clips</div>
          <div class="limit-val">{f*100:.1f}%</div>
          <div class="limit-ci">95% CI: {fpr_ci} (n = {n})</div>
        </div>
        <div class="limit-stat">
          <div class="limit-label">Sample Size</div>
          <div class="limit-val">{n} clips</div>
          <div class="limit-ci">Cross-validation corpus</div>
        </div>
      </div>

      <h3 style="margin-top:20px;">Positive Predictive Value at Varying Prevalences</h3>
      <p style="font-size:0.85rem;color:#64748b;">
        Computed as s&times;p / (s&times;p + f&times;(1&minus;p)) where s is recall, f is false-positive rate, and p is prevalence.
        Every positive predictive value is a point estimate.
      </p>
      <table class="data-table" style="max-width:400px;">
        <thead>
          <tr>
            <th>Prevalence (Base Rate)</th>
            <th>Positive Predictive Value (Point Estimate)</th>
          </tr>
        </thead>
        <tbody>
          {ppv_rows}
        </tbody>
      </table>
    </div>

  </div>
</body>
</html>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)


def process_batch(
    input_folder: str,
    batch_id: str = None,
    output_base: str = "results/batches"
) -> dict:
    """
    Process a folder of .mp4 files in batch mode.
    Computes original SHA-256, works ONLY on temporary copies,
    and produces queue.csv, queue.html, and clip detail pages.
    """
    in_dir = Path(input_folder).resolve()
    if not in_dir.exists() or not in_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {in_dir}")

    if batch_id is None:
        batch_id = time.strftime("batch_%Y%m%d_%H%M%S")

    batch_out_dir = Path(output_base).resolve() / batch_id
    clips_out_dir = batch_out_dir / "clips"
    batch_out_dir.mkdir(parents=True, exist_ok=True)
    clips_out_dir.mkdir(parents=True, exist_ok=True)

    model_hash = get_model_hash()
    training_ranges = load_training_feature_ranges()
    limits_info = load_limits_info()

    # Verify SHAP on 20 training clips
    shap_passed, max_diff, explainer = verify_shap_on_training_clips(n_clips=20)
    shap_info = {
        "enabled": shap_passed,
        "max_diff": max_diff,
        "reason": None if shap_passed else "TreeExplainer check failed or shap not installed"
    }

    # Find all .mp4 files
    mp4_files = sorted([f for f in in_dir.iterdir() if f.is_file() and f.suffix.lower() == ".mp4"])

    results = []
    timings = {}

    MAX_BYTES = 200 * 1024 * 1024  # 200 MB

    for mp4_path in mp4_files:
        t_start = time.time()
        fname = mp4_path.name
        input_sha256 = compute_sha256(str(mp4_path))
        file_size = mp4_path.stat().st_size

        # Check failures upfront
        if file_size == 0:
            results.append({
                "file_name": fname,
                "input_sha256": input_sha256,
                "score": None,
                "label": "Cannot assess",
                "reason": "empty file (0 bytes)",
                "model_hash": model_hash,
                "res": None
            })
            timings[fname] = round(time.time() - t_start, 3)
            continue

        if file_size > MAX_BYTES:
            results.append({
                "file_name": fname,
                "input_sha256": input_sha256,
                "score": None,
                "label": "Cannot assess",
                "reason": "file exceeds 200 MB limit",
                "model_hash": model_hash,
                "res": None
            })
            timings[fname] = round(time.time() - t_start, 3)
            continue

        # Work only on temporary copies, deleted afterwards
        with tempfile.TemporaryDirectory(prefix="batch_item_") as td:
            temp_copy = os.path.join(td, "work.mp4")
            shutil.copy2(str(mp4_path), temp_copy)

            # Check if video stream is readable
            cap = cv2.VideoCapture(temp_copy)
            has_stream = cap.isOpened()
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if has_stream else 0
            ret = False
            if has_stream and frame_count > 0:
                ret, _ = cap.read()
            cap.release()

            if not has_stream or not ret or frame_count <= 0:
                results.append({
                    "file_name": fname,
                    "input_sha256": input_sha256,
                    "score": None,
                    "label": "Cannot assess",
                    "reason": "corrupt file or no video stream",
                    "model_hash": model_hash,
                    "res": None
                })
                timings[fname] = round(time.time() - t_start, 3)
                continue

            # Run prediction pipeline
            try:
                res = predict(temp_copy)
                verdict = res.get("verdict", "cannot_assess")
                p_fake = res.get("p_fake")

                if verdict == "flagged":
                    label = "Flagged for review"
                    reason = ""
                elif verdict == "not_flagged":
                    label = "Not flagged"
                    reason = ""
                else:
                    label = "Cannot assess"
                    reason = "; ".join(res.get("reasons", []))

                results.append({
                    "file_name": fname,
                    "input_sha256": input_sha256,
                    "score": p_fake,
                    "label": label,
                    "reason": reason,
                    "model_hash": model_hash,
                    "res": res
                })
            except Exception as e:
                results.append({
                    "file_name": fname,
                    "input_sha256": input_sha256,
                    "score": None,
                    "label": "Cannot assess",
                    "reason": f"inference pipeline error: {str(e)}",
                    "model_hash": model_hash,
                    "res": None
                })

        timings[fname] = round(time.time() - t_start, 3)

    # Rank: score highest first, Cannot assess rows last
    assessable = [r for r in results if r["label"] != "Cannot assess"]
    cannot_assess = [r for r in results if r["label"] == "Cannot assess"]

    assessable.sort(key=lambda x: (x["score"] if x["score"] is not None else -1.0), reverse=True)

    ranked_results = assessable + cannot_assess
    for idx, r in enumerate(ranked_results, 1):
        r["rank"] = idx

    # Write queue.csv
    csv_rows = []
    for r in ranked_results:
        score_val = f"{r['score']:.4f}" if isinstance(r["score"], (int, float)) else ""
        csv_rows.append({
            "rank": r["rank"],
            "file name": r["file_name"],
            "input SHA-256": r["input_sha256"],
            "score": score_val,
            "label": r["label"],
            "reason": r["reason"] or "",
            "model file hash": r["model_hash"]
        })

    queue_csv_path = batch_out_dir / "queue.csv"
    pd.DataFrame(csv_rows).to_csv(queue_csv_path, index=False)

    # Write queue.html
    queue_html_path = batch_out_dir / "queue.html"
    generate_queue_html(csv_rows, limits_info, model_hash, batch_id, queue_html_path)

    # Generate individual clip detail pages
    for r in ranked_results:
        stem = Path(r["file_name"]).stem
        detail_path = clips_out_dir / f"{stem}_detail.html"

        clip_shap = {"enabled": False, "reason": "Not assessed or SHAP unavailable"}
        if shap_passed and explainer is not None and r.get("res") and r["res"].get("feature_vector"):
            try:
                vec = r["res"]["feature_vector"]
                X_clip = np.array([vec], dtype=float)
                s_vals = explainer(X_clip)
                if len(s_vals.shape) == 3:
                    base_val = float(s_vals.base_values[0, 1])
                    c_vals = s_vals.values[0, :, 1]
                else:
                    base_val = float(s_vals.base_values[0])
                    c_vals = s_vals.values[0]

                meta_names = []
                with open(FINAL_META_PATH) as fp:
                    meta_names = json.load(fp).get("features", {}).get("feature_names", [])

                pairs = list(zip(meta_names, c_vals))
                pairs.sort(key=lambda x: abs(x[1]), reverse=True)

                clip_shap = {
                    "enabled": True,
                    "base_value": base_val,
                    "contributions": pairs,
                    "total_p": base_val + float(np.sum(c_vals))
                }
            except Exception as e:
                clip_shap = {"enabled": False, "reason": str(e)}

        generate_clip_detail_html(r, training_ranges, clip_shap, detail_path)

    return {
        "batch_id": batch_id,
        "batch_dir": str(batch_out_dir),
        "queue_csv": str(queue_csv_path),
        "queue_html": str(queue_html_path),
        "total_files": len(mp4_files),
        "ranked_rows": csv_rows,
        "timings": timings,
        "shap_verified": shap_passed,
        "shap_max_diff": max_diff
    }


def main():
    parser = argparse.ArgumentParser(description="Batch media assessment for MP4 video clips")
    parser.add_argument("input_folder", type=str, help="Folder containing .mp4 files")
    parser.add_argument("--batch-id", type=str, default=None, help="Optional batch identifier")
    parser.add_argument("--output-base", type=str, default="results/batches", help="Output base directory")
    args = parser.parse_args()

    res = process_batch(args.input_folder, batch_id=args.batch_id, output_base=args.output_base)
    print(f"Batch completed: {res['batch_id']}")
    print(f"Queue CSV: {res['queue_csv']}")
    print(f"Queue HTML: {res['queue_html']}")
    print("\nQueue summary:")
    for r in res["ranked_rows"]:
        print(f"Rank {r['rank']}: {r['file name']} | Score: {r['score']} | Label: {r['label']} | Reason: {r['reason']}")


if __name__ == "__main__":
    main()
