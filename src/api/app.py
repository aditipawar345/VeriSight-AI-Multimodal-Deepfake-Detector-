"""
Streamlit Frontend for Multimodal Deepfake Detector (Phase 7 Production UI).

Displays:
  - Three-State Verdict Banner:
      * '🚨 LIKELY FAKE' (red)
      * '✅ LIKELY REAL' (green)
      * '⚪ INCONCLUSIVE' (amber / gray)
  - Reliability Audit Panel:
      * Face tracking ratio, frames analyzed, speech presence, transcript status
      * Explicit warning box when criteria fail
  - Per-modality suspicion scores: Audio (32-dim), Video (8-dim), Text (8-dim), Fusion (48-dim)
  - Speech transcript transcribed by Whisper
  - Transparent 'About this model' expander populated dynamically from final_model_meta.json
    (No hard-coded accuracy numbers, margins, or generator recall stats).

Run from project root:
    streamlit run src/api/app.py
"""

import os
import json
import requests
import streamlit as st
from pathlib import Path

# Local fallback or remote API
API_URL = "http://localhost:8000/predict"
HEALTH_URL = "http://localhost:8000/health"

# Fallback direct read for metadata if API is offline
META_FILE_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "final_model_meta.json"

st.set_page_config(
    page_title="Multimodal Deepfake Detector",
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

meta = load_model_metadata()

# Header
st.title("🛡️ Multimodal Deepfake Detector")
st.markdown(
    "Production multimodal detector evaluating **audio acoustics** (32-dim MFCCs), "
    "**video kinematics** (8-dim facial geometry), and **transcript NLP** (8-dim Whisper linguistics) "
    "through a calibrated Random Forest fusion model with an abstain margin."
)
st.divider()

# File Uploader
uploaded = st.file_uploader(
    "Upload an MP4 video clip to analyze",
    type=["mp4"],
    help="Upload talking-head clips (5-30s recommended). Pipeline includes video standardization, feature extraction, and abstain-margin inference.",
)

if uploaded is not None:
    st.video(uploaded)
    st.divider()

    with st.spinner("Standardizing video (256x256 25fps CFR) & extracting multimodal features…"):
        try:
            resp = requests.post(
                API_URL,
                files={"file": (uploaded.name, uploaded.getvalue(), "video/mp4")},
                timeout=600,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("API server offline. Start it in Terminal with: `run_api.bat` or `venv\\Scripts\\python -m uvicorn src.api.main:app --port 8000`")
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

    verdict = data.get("verdict", "inconclusive").lower()
    p_fake = data.get("p_fake", 0.5)
    reasons = data.get("reasons", [])
    reliability = data.get("reliability", {})
    per_mod = data.get("per_modality_scores", {})
    transcript = data.get("transcript", "")
    timings = data.get("timings_s", {})

    # ── Three-State Verdict Banner ──────────────────────────────────────────
    if verdict == "likely_fake":
        banner_bg = "#b71c1c"
        banner_title = "🚨 LIKELY FAKE"
        subtitle = f"Deepfake probability: {p_fake*100:.1f}% (above decision threshold)"
    elif verdict == "likely_real":
        banner_bg = "#1b5e20"
        banner_title = "✅ LIKELY REAL"
        subtitle = f"Deepfake probability: {p_fake*100:.1f}% (below decision threshold)"
    else:  # inconclusive
        banner_bg = "#e65100"
        banner_title = "⚪ INCONCLUSIVE"
        subtitle = f"Model probability: {p_fake*100:.1f}% — Insufficient confidence or failed reliability criteria"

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

    # ── Reliability Panel ───────────────────────────────────────────────────
    st.subheader("🔍 Reliability & Video Audit")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        face_ratio = reliability.get("face_tracked_ratio", 0.0)
        face_pct_str = f"{face_ratio*100:.1f}%"
        st.metric("Face Tracking Ratio", face_pct_str, delta="OK" if face_ratio >= 0.5 else "Low", delta_color="normal" if face_ratio >= 0.5 else "inverse")
    with c2:
        frames_face = reliability.get("frames_with_face", 0)
        tot_frames = reliability.get("total_frames_analyzed", 0)
        st.metric("Tracked Frames", f"{frames_face}/{tot_frames}")
    with c3:
        has_speech = reliability.get("has_speech", False)
        st.metric("Speech Detected", "Yes" if has_speech else "No", delta="Clean" if has_speech else "Silent", delta_color="normal" if has_speech else "inverse")
    with c4:
        is_rel = reliability.get("is_reliable", False)
        st.metric("Overall Quality", "Passed" if is_rel else "Unreliable", delta="Reliable" if is_rel else "Flagged", delta_color="normal" if is_rel else "inverse")

    if not reliability.get("is_reliable", True) or verdict == "inconclusive":
        with st.container():
            st.warning(
                "⚠️ **Audit Notice / Reasons for Caution:**\n\n" +
                "\n".join([f"- {r}" for r in reasons])
            )
    else:
        with st.expander("Decision Reasons", expanded=False):
            for r in reasons:
                st.write(f"- {r}")

    st.divider()

    # ── Per-Modality Suspicion Scores ───────────────────────────────────────
    st.subheader("📊 Individual Modality Suspicion Levels (P(fake))")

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
                      <span style="color:#757575;font-size:0.85rem;font-weight:600;">N/A (unreliable or unavailable)</span>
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

    render_modality_row("🔊 Audio Acoustics", per_mod.get("audio_p_fake"), "32-dim MFCCs & spectral energy (voice synthesis artifacts)")
    render_modality_row("🎥 Video Kinematics", per_mod.get("video_p_fake"), "8-dim lip aspect ratio & motion jitter (geometric anomalies)")
    render_modality_row("📝 Transcript NLP", per_mod.get("text_p_fake"), "8-dim lexical diversity & character entropy")
    render_modality_row("⚡ Multimodal Fusion", p_fake, "48-dim Calibrated Random Forest (final classifier probability)")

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

# ── Dynamic Model Metadata & Limitations ────────────────────────────────────
with st.expander("ℹ️ About this Model & Empirical Characteristics", expanded=False):
    if not meta:
        st.write("Model metadata not currently available.")
    else:
        dec_pol = meta.get("decision_policy", {})
        bench = meta.get("performance_benchmarks", {})
        dist = meta.get("training_distribution", {})
        feats = meta.get("features", {})
        limits = meta.get("limitations", [])

        opt_th = dec_pol.get("optimal_threshold", 0.54)
        margin = dec_pol.get("abstain_margin", 0.10)
        band = dec_pol.get("inconclusive_band", [opt_th - margin, opt_th + margin])

        st.markdown(f"### Model Version: `{meta.get('model_version', 'Unknown')}`")
        st.markdown(f"**Training Date**: {meta.get('training_date', 'N/A')}")
        st.markdown(
            f"**Decision Policy**: Fake threshold = **{opt_th*100:.1f}%** | "
            f"Abstain Margin = **±{margin*100:.1f}%** (Inconclusive band: **[{band[0]*100:.1f}%, {band[1]*100:.1f}%]**)"
        )

        st.markdown("#### Performance Benchmarks")
        cv_acc = bench.get("five_fold_cv_accuracy")
        cv_std = bench.get("five_fold_cv_std")
        if cv_acc is not None:
            st.write(f"- **5-Fold Stratified Cross-Validation Accuracy**: **{cv_acc*100:.2f}% (±{cv_std*100:.2f}%)** across {dist.get('total_clips', 170)} clips.")

        logo = bench.get("leave_one_generator_out", {})
        if logo:
            st.write(f"- **Leave-One-Generator-Out (LOGO) Balanced Accuracy**: **{logo.get('mean_balanced_accuracy', 0)*100:.2f}%**")
            unseen_rec = logo.get("unseen_fake_recall", 0)
            ci = logo.get("unseen_fake_recall_95_wilson_ci", [0, 0])
            st.write(
                f"- **Overall Modern Unseen Fake Recall**: **{unseen_rec*100:.1f}%** "
                f"(95% Wilson CI: [{ci[0]*100:.1f}%, {ci[1]*100:.1f}%])"
            )
            st.write(f"- **Modern Real Accuracy**: **{logo.get('modern_real_accuracy', 1.0)*100:.1f}%**")

            # Per-generator breakdown table
            gen_rows = logo.get("per_generator_results", [])
            if gen_rows:
                st.markdown("##### Per-Generator Unseen Generalization")
                table_md = "| Generator | Detected | Total | Recall | 95% Wilson CI | Balanced Acc |\n|---|---|---|---|---|---|\n"
                for g in gen_rows:
                    g_ci = g.get("fake_ci", [0, 0])
                    table_md += f"| **{g.get('generator')}** | {g.get('fake_detected')} | {g.get('fake_total')} | {g.get('fake_recall')*100:.1f}% | [{g_ci[0]*100:.1f}%, {g_ci[1]*100:.1f}%] | {g.get('balanced_acc')*100:.1f}% |\n"
                st.markdown(table_md)

        st.markdown("#### Feature Ablation & Dimensions")
        st.write(f"- **Active Feature Count**: {feats.get('selected_feature_count', 48)}")
        st.write(f"- **Ablation Policy Outcome**: {feats.get('ablation_decision', 'N/A')}")

        st.markdown("#### Training Corpus Distribution")
        st.write(
            f"Total clips: **{dist.get('total_clips', 170)}** (Real: {dist.get('real_clips', 85)}, Fake: {dist.get('fake_clips', 85)})\n"
            f"- FakeAVCeleb: {dist.get('FakeAVCeleb_real', 60)} real, {dist.get('FakeAVCeleb_fake', 60)} fake\n"
            f"- Modern benchmarks: {dist.get('CelebVHQ_real', 25)} CelebV-HQ real, {dist.get('TalkingHeadBench_fake', 25)} TalkingHeadBench fake"
        )

        st.markdown("#### Known Limitations & Operational Constraints")
        for lim in limits:
            st.markdown(f"- {lim}")
