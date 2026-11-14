"""
Streamlit Interface for Multimodal Media Assessment.

Displays:
  - Three-State Verdict Banner:
      * 'Flagged for review'
      * 'Not flagged'
      * 'Cannot assess'
  - Mandatory Disclaimer
  - Reliability & Tracking Audit Panel
  - Measured Limits Panel (Recall, FPR, n, CI, Base-Rate Table of PPV)
  - Modality Suspicion Levels (Acoustics, Kinematics, Linguistics, Fusion)
  - Transcript (Whisper)

Run from project root:
    streamlit run src/api/app.py
"""

import os
import re
import json
import requests
import pandas as pd
import streamlit as st
from pathlib import Path

# Local fallback or remote API
API_URL = "http://localhost:8000/predict"
HEALTH_URL = "http://localhost:8000/health"

META_FILE_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "final_model_meta.json"
METRICS_CSV_PATH = Path(__file__).resolve().parent.parent.parent / "results" / "final" / "threshold_metrics.csv"
SUMMARY_MD_PATH = Path(__file__).resolve().parent.parent.parent / "results" / "final" / "threshold_metrics_summary.md"
LEDGER_CSV_PATH = Path(__file__).resolve().parent.parent.parent / "results" / "phase8" / "claims_ledger.csv"

st.set_page_config(
    page_title="Multimodal Media Assessment",
    page_icon="🛡️",
    layout="centered",
)

@st.cache_data(ttl=60)
def load_model_metadata():
    """Fetch model metadata from API health endpoint or fallback to local JSON file."""
    try:
        r = requests.get(HEALTH_URL, timeout=2)
        if r.status_code == 200:
            return r.json().get("metadata", {})
    except Exception:
        pass

    if META_FILE_PATH.exists():
        try:
            with open(META_FILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}

@st.cache_data(ttl=60)
def load_limits_data():
    """Dynamically reads recall, false-positive rate, n, and CI from threshold_metrics.csv and threshold_metrics_summary.md."""
    s = 0.7059
    f = 0.3059
    n = 170
    recall_ci_str = "[60.53%, 80.44%]"
    fpr_ci_str = "[20.93%, 40.79%]"

    if METRICS_CSV_PATH.exists():
        try:
            df = pd.read_csv(METRICS_CSV_PATH)
            s42 = df[df["seed"] == 42]
            if not s42.empty:
                row = s42.iloc[0]
                s = float(row["recall_fake"])
                f = float(row["fpr_real"])
                n = int(row["tp"]) + int(row["fn"]) + int(row["fp"]) + int(row["tn"])
        except Exception:
            pass

    if SUMMARY_MD_PATH.exists():
        try:
            with open(SUMMARY_MD_PATH, "r", encoding="utf-8") as fp:
                content = fp.read()
                m_rec = re.search(r"\|\s*\*\*Recall[^\n\|]*\*\*.*?\|\s*(\[[^\]]+\])", content)
                if m_rec:
                    recall_ci_str = m_rec.group(1).strip()
                m_fpr = re.search(r"\|\s*\*\*False-Positive[^\n\|]*\*\*.*?\|\s*(\[[^\]]+\])", content)
                if m_fpr:
                    fpr_ci_str = m_fpr.group(1).strip()
        except Exception:
            pass
    elif LEDGER_CSV_PATH.exists():
        try:
            ldf = pd.read_csv(LEDGER_CSV_PATH)
            r_row = ldf[ldf["claim_id"] == "CLM-027"]
            if not r_row.empty:
                recall_ci_str = str(r_row["confidence_interval_95"].iloc[0]).split("(")[0].strip()
            f_row = ldf[ldf["claim_id"] == "CLM-028"]
            if not f_row.empty:
                fpr_ci_str = str(f_row["confidence_interval_95"].iloc[0]).split("(")[0].strip()
        except Exception:
            pass

    prevalences = [0.01, 0.05, 0.20]
    table = []
    for p in prevalences:
        denom = (s * p) + (f * (1.0 - p))
        ppv = (s * p) / denom if denom > 0 else 0.0
        table.append({
            "Prevalence (Base Rate)": f"{int(p * 100)}%",
            "Positive Predictive Value (Point Estimate)": f"{ppv * 100:.1f}%"
        })
    ppv_df = pd.DataFrame(table)

    return {
        "recall": s,
        "fpr": f,
        "n": n,
        "recall_ci": recall_ci_str,
        "fpr_ci": fpr_ci_str,
        "ppv_table": ppv_df
    }

meta = load_model_metadata()
opt_th = meta.get("decision_policy", {}).get("optimal_threshold", 0.50)

# Header
st.title("🛡️ Multimodal Media Assessment")
st.markdown(
    "Multimodal assessment evaluating audio acoustics (32-dim MFCCs), "
    "video kinematics (8-dim facial geometry), and transcript linguistics (8-dim Whisper NLP) "
    "through a calibrated Random Forest fusion classifier."
)
st.divider()

# File Uploader
uploaded = st.file_uploader(
    "Upload an MP4 video clip to analyze",
    type=["mp4"],
    help="Upload talking-head clips. Pipeline standardizes video, extracts multimodal features, and evaluates classification score.",
)

if uploaded is not None:
    st.video(uploaded)
    st.divider()

    with st.spinner("Standardizing video (256x256 25fps CFR) & extracting multimodal features..."):
        try:
            resp = requests.post(
                API_URL,
                files={"file": (uploaded.name, uploaded.getvalue(), "video/mp4")},
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("API server offline. Start it in Terminal with: `venv\\Scripts\\python -m uvicorn src.api.main:app --port 8000`")
            st.stop()
        except requests.exceptions.HTTPError as he:
            try:
                err_detail = resp.json().get("detail", str(he))
            except Exception:
                err_detail = str(he)
            st.error(f"Inference error: {err_detail}")
            st.stop()
        except Exception as e:
            st.error(f"Analysis error: {e}")
            st.stop()

    verdict = data.get("verdict", "cannot_assess").lower()
    p_fake = data.get("p_fake", 0.5)
    reasons = data.get("reasons", [])
    reliability = data.get("reliability", {})
    per_mod = data.get("per_modality_scores", {})
    transcript = data.get("transcript", "")
    timings = data.get("timings_s", {})

    # ── Three-State Verdict Banner ──────────────────────────────────────────
    if verdict == "flagged":
        banner_bg = "#b71c1c"
        banner_title = "Flagged for review"
        subtitle = f"Score: {p_fake*100:.1f}% (at or above decision threshold {opt_th*100:.1f}%)"
    elif verdict == "not_flagged":
        banner_bg = "#1b5e20"
        banner_title = "Not flagged"
        subtitle = f"Score: {p_fake*100:.1f}% (below decision threshold {opt_th*100:.1f}%)"
    else:  # cannot_assess
        banner_bg = "#455a64"
        banner_title = "Cannot assess"
        subtitle = "Evaluation halted due to input characteristics"

    st.markdown(
        f"""
        <div style="background:{banner_bg};padding:24px 28px;border-radius:12px;text-align:center;margin-bottom:20px;box-shadow: 0 4px 6px rgba(0,0,0,0.15);">
          <span style="font-size:2.2rem;font-weight:800;color:white;letter-spacing:1px;">
            {banner_title}
          </span><br>
          <span style="font-size:1.15rem;color:rgba(255,255,255,0.95);font-weight:500;">
            {subtitle}
          </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Mandatory Disclaimer ────────────────────────────────────────────────
    st.info(
        "**Disclaimer:** This shows what the model used, not what is true about this video. "
        "Not checked: audio-visual sync, generator identity, image-only edits, footage without a visible speaking face."
    )

    # ── Reliability & Video Audit ───────────────────────────────────────────
    st.subheader("🔍 Input Quality & Tracking Audit")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        face_ratio = reliability.get("face_tracked_ratio", 0.0)
        st.metric("Face Tracking Ratio", f"{face_ratio*100:.1f}%", delta=">=50%" if face_ratio >= 0.5 else "<50%", delta_color="normal" if face_ratio >= 0.5 else "inverse")
    with c2:
        frames_face = reliability.get("frames_with_face", 0)
        tot_frames = reliability.get("frames_analyzed", 0)
        st.metric("Tracked Frames", f"{frames_face}/{tot_frames}")
    with c3:
        has_aud = "Yes" if reliability.get("has_speech", False) else "No"
        st.metric("Audio Track Present", has_aud)
    with c4:
        speech_dur = reliability.get("speech_duration_s", 0.0)
        st.metric("Speech Duration", f"{speech_dur:.1f}s", delta=">=3.0s" if speech_dur >= 3.0 else "<3.0s", delta_color="normal" if speech_dur >= 3.0 else "inverse")

    if reasons:
        with st.container():
            st.markdown("**Assessment Details / Reasons:**")
            for r in reasons:
                st.markdown(f"- {r}")

    st.divider()

    # ── Limits Panel ────────────────────────────────────────────────────────
    st.subheader("Measured Limits Panel")
    st.caption("Measured operating characteristics and base-rate sensitivities for the frozen model at threshold 0.50.")

    limits_data = load_limits_data()
    s_val = limits_data["recall"]
    f_val = limits_data["fpr"]
    n_val = limits_data["n"]
    recall_ci_val = limits_data["recall_ci"]
    fpr_ci_val = limits_data["fpr_ci"]

    col_l1, col_l2, col_l3 = st.columns(3)
    with col_l1:
        st.metric(
            "Recall on Manipulated Clips",
            f"{s_val*100:.1f}%",
            help=f"95% CI: {recall_ci_val}, n = {n_val}"
        )
        st.caption(f"95% CI: {recall_ci_val} (n = {n_val})")
    with col_l2:
        st.metric(
            "False-Positive Rate on Unaltered Clips",
            f"{f_val*100:.1f}%",
            help=f"95% CI: {fpr_ci_val}, n = {n_val}"
        )
        st.caption(f"95% CI: {fpr_ci_val} (n = {n_val})")
    with col_l3:
        st.metric("Sample Size (Clips)", f"{n_val}")
        st.caption("Standardized cross-validation corpus")

    st.markdown("#### Positive Predictive Value at Varying Prevalences")
    st.markdown(
        "Positive predictive value represents the probability that a flagged clip is manipulated, "
        "conditioned on the prevalence (base rate) of manipulated content in the evaluated population. "
        "Computed as s×p / (s×p + f×(1-p)) where s is recall, f is false-positive rate, "
        "and p is prevalence. Every positive predictive value is a point estimate."
    )
    st.table(limits_data["ppv_table"])

    st.divider()

    # ── Per-Modality Suspicion Scores ───────────────────────────────────────
    st.subheader("📊 Modality Suspicion Levels")

    def render_modality_row(name, score, description):
        col_label, col_bar = st.columns([1.6, 3.4])
        with col_label:
            st.markdown(f"**{name}**")
            st.caption(description)
        with col_bar:
            if score is None:
                st.markdown(
                    """
                    <div style="background:#eeeeee;border-radius:6px;height:24px;width:100%;margin-top:8px;display:flex;align-items:center;padding-left:10px;">
                      <span style="color:#757575;font-size:0.85rem;font-weight:600;">N/A (unassessed or unavailable)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                bar_color = "#e53935" if score >= 0.5 else "#43a047"
                pct = max(min(score * 100, 100), 5)
                st.markdown(
                    f"""
                    <div style="background:#eeeeee;border-radius:6px;height:24px;width:100%;margin-top:8px;">
                      <div style="background:{bar_color};width:{pct}%;height:24px;border-radius:6px;
                                  display:flex;align-items:center;padding-left:10px;">
                        <span style="color:white;font-size:0.85rem;font-weight:700;">{score*100:.1f}%</span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    render_modality_row("🔊 Audio Acoustics", per_mod.get("audio_p_fake"), "32-dim MFCCs & spectral energy (voice synthesis anomalies)")
    render_modality_row("🎥 Video Kinematics", per_mod.get("video_p_fake"), "8-dim lip aspect ratio & motion jitter (geometric anomalies)")
    render_modality_row("📝 Transcript Linguistics", per_mod.get("text_p_fake"), "8-dim lexical diversity & character entropy")
    render_modality_row("⚡ Multimodal Fusion", p_fake, "48-dim Random Forest (final classifier score)")

    st.divider()

    # ── Speech Transcript ───────────────────────────────────────────────────
    if transcript:
        st.subheader("📄 Whisper Transcript")
        st.info(f'"{transcript}"')

    # Timings breakdown
    if timings:
        with st.expander("⏱️ Processing Latency"):
            cols = st.columns(len(timings))
            for i, (k, v) in enumerate(timings.items()):
                with cols[i]:
                    st.metric(k.replace("_s", " (s)"), f"{v}s")

st.divider()

# ── Dynamic Model Specifications Expander ───────────────────────────────────
with st.expander("ℹ️ Model Specifications & Architecture", expanded=False):
    if not meta:
        st.write("Model specifications not currently available.")
    else:
        dec_pol = meta.get("decision_policy", {})
        feats = meta.get("features", {})

        opt_threshold = dec_pol.get("optimal_threshold", 0.50)

        st.markdown(f"### Model Version: `{meta.get('model_version', '6.0-standardized')}`")
        st.markdown(f"**Training Date**: {meta.get('training_date', 'N/A')}")
        st.markdown(f"**Decision Threshold**: **{opt_threshold*100:.1f}%**")
        st.markdown(f"- **Active Feature Count**: {feats.get('selected_feature_count', 48)}")
        st.markdown(
            "Empirical operating limits and positive predictive values across prevalence rates "
            "are measured and reported in the Limits Panel."
        )
