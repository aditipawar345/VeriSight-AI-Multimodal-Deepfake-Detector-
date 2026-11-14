"""
Generate a professional PowerPoint presentation (.pptx) summarizing
the Multimodal Deepfake Detector project.
"""

from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.enum.shapes import MSO_SHAPE

def create_deck(output_path="Multimodal_Deepfake_Detector_Presentation.pptx"):
    prs = Presentation()
    prs.slide_width = Inches(13.333)  # 16:9 widescreen
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    # Professional color palette
    NAVY = RGBColor(16, 37, 66)        # #102542 primary dark
    SLATE = RGBColor(40, 75, 99)       # #284B63 secondary
    CYAN = RGBColor(0, 168, 150)       # #00A896 accent teal
    RED = RGBColor(192, 57, 43)        # #C0392B alert red
    LIGHT_BG = RGBColor(248, 249, 250) # #F8F9FA
    CARD_BG = RGBColor(255, 255, 255)
    BORDER_COL = RGBColor(220, 224, 230)
    TEXT_MAIN = RGBColor(30, 41, 59)
    TEXT_MUTED = RGBColor(100, 116, 139)

    def add_bg(slide):
        bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = LIGHT_BG
        bg.line.fill.background()

    def add_header(slide, title_text, category_text="MULTIMODAL DEEPFAKE DETECTOR"):
        add_bg(slide)
        # Top banner category
        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.4), Inches(11.7), Inches(0.4))
        p = tb.text_frame.paragraphs[0]
        p.text = category_text.upper()
        p.font.size = Pt(11)
        p.font.bold = True
        p.font.color.rgb = CYAN

        # Slide Title
        tb_title = slide.shapes.add_textbox(Inches(0.8), Inches(0.7), Inches(11.7), Inches(0.8))
        p2 = tb_title.text_frame.paragraphs[0]
        p2.text = title_text
        p2.font.size = Pt(24)
        p2.font.bold = True
        p2.font.color.rgb = NAVY

    def add_card(slide, left, top, width, height, title, body_bullets, accent_color=CYAN):
        card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        card.fill.solid()
        card.fill.fore_color.rgb = CARD_BG
        card.line.color.rgb = BORDER_COL
        card.line.width = Pt(1.5)

        # Accent indicator
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, Inches(0.08))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()

        tb = slide.shapes.add_textbox(left + Inches(0.2), top + Inches(0.15), width - Inches(0.4), height - Inches(0.3))
        tf = tb.text_frame
        tf.word_wrap = True

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(16)
        p.font.bold = True
        p.font.color.rgb = NAVY

        for b in body_bullets:
            p_b = tf.add_paragraph()
            p_b.text = f"• {b}"
            p_b.font.size = Pt(12)
            p_b.font.color.rgb = TEXT_MAIN
            p_b.space_before = Pt(6)

    # ==========================================
    # SLIDE 1: Title Slide
    # ==========================================
    s1 = prs.slides.add_slide(blank_layout)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    # Title box
    tb = s1.shapes.add_textbox(Inches(1.0), Inches(1.8), Inches(11.333), Inches(2.2))
    p = tb.text_frame.paragraphs[0]
    p.text = "Multimodal Deepfake Detection"
    p.font.size = Pt(38)
    p.font.bold = True
    p.font.color.rgb = RGBColor(255, 255, 255)

    p2 = tb.text_frame.add_paragraph()
    p2.text = "Exposing Generational Blind Spots via Cross-Modal Feature Fusion"
    p2.font.size = Pt(20)
    p2.font.color.rgb = CYAN
    p2.space_before = Pt(10)

    # Subtitle / Details
    tb_sub = s1.shapes.add_textbox(Inches(1.0), Inches(4.3), Inches(11.333), Inches(2.0))
    p3 = tb_sub.text_frame.paragraphs[0]
    p3.text = "Standardized Tri-Modal Architecture: Audio Acoustics | Video Kinematics | Transcript NLP"
    p3.font.size = Pt(14)
    p3.font.color.rgb = RGBColor(200, 215, 235)

    p4 = tb_sub.text_frame.add_paragraph()
    p4.text = "Includes Leave-One-Generator-Out (LOGO) Benchmark & Calibrated Abstain Margin Decision Policy"
    p4.font.size = Pt(13)
    p4.font.color.rgb = RGBColor(160, 180, 205)
    p4.space_before = Pt(8)

    # ==========================================
    # SLIDE 2: Problem Statement & Motivation
    # ==========================================
    s2 = prs.slides.add_slide(blank_layout)
    add_header(s2, "The Deepfake Problem & Single-Modality Blind Spots")
    add_card(s2, Inches(0.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "1. Audio Modality Blind Spot",
             ["Audio acoustic classifiers (MFCCs, spectral energy) detect cloned voices effectively (95.0% recall).",
              "Critical Blind Spot: Collapses to 5.0% on video-only fakes (e.g., FaceSwap with authentic speech).",
              "Reason: Pristine real speech carries zero forensic signal of facial manipulation."],
             accent_color=RED)

    add_card(s2, Inches(4.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "2. Video Modality Blind Spot",
             ["Facial geometry classifiers (MAR, lip jitter) track unnatural mouth movements (55.0% recall).",
              "Critical Blind Spot: Drops to chance (52.5%) on audio-only fakes (voice cloning / dubbing).",
              "Reason: Visual facial landmarks remain untouched when only speech is manipulated."],
             accent_color=RED)

    add_card(s2, Inches(8.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "3. The Generational Gap",
             ["Older benchmark models (FakeAVCeleb 2020) fail on modern 2024-2026 generators.",
              "Diffusion talking heads (LivePortrait, Hallo2, AniPortrait) produce smooth, high-fidelity lips.",
              "Single-modality baselines are vulnerable to partial manipulation."],
             accent_color=SLATE)

    # ==========================================
    # SLIDE 3: System Architecture
    # ==========================================
    s3 = prs.slides.add_slide(blank_layout)
    add_header(s3, "End-to-End System Architecture (Tri-Modal Pipeline)")
    add_card(s3, Inches(0.8), Inches(1.8), Inches(2.7), Inches(5.0),
             "Input & Preprocessing",
             ["Single Source of Truth (normalize_video).",
              "Resolution: Standardized 256x256.",
              "Constant Frame Rate: CFR 25.0 fps.",
              "Video Codec: H.264 (yuv420p, CRF 23).",
              "Audio Track: 16 kHz mono AAC.",
              "Loudness: EBU R128 dual-pass (-16 LUFS, TP -1.5)."],
             accent_color=CYAN)

    add_card(s3, Inches(3.8), Inches(1.8), Inches(2.7), Inches(5.0),
             "Feature Extraction (48-D)",
             ["Audio Acoustics (32 feats): MFCCs 0-12 (mean & std), spectral centroid, ZCR, RMS energy.",
              "Video Kinematics (8 feats): MediaPipe FaceLandmarker Mouth Aspect Ratio (MAR) min/max/range/std, lip jitter.",
              "Transcript NLP (8 feats): Whisper ASR lexical diversity, entropy, word counts."],
             accent_color=SLATE)

    add_card(s3, Inches(6.8), Inches(1.8), Inches(2.7), Inches(5.0),
             "Reliability Audit Gate",
             ["Input Quality Filter before classification:",
              "Face tracking ratio >= 50% and >= 30 frames.",
              "Speech presence verification (RMS > 0.001).",
              "Non-empty Whisper transcript.",
              "Failing clips abstain directly as INCONCLUSIVE with transparent reason."],
             accent_color=NAVY)

    add_card(s3, Inches(9.8), Inches(1.8), Inches(2.7), Inches(5.0),
             "Calibrated Classifier",
             ["Random Forest Fusion (48-D vector).",
              "Pre-registered ablation: Kept all 48 feats (72.0% balanced acc vs 70.1% AV).",
              "Optimal decision threshold: 0.54.",
              "Abstain Margin: +/- 0.10 band [0.44, 0.64].",
              "Output: likely_fake | likely_real | inconclusive."],
             accent_color=CYAN)

    # ==========================================
    # SLIDE 4: Empirical Findings & ANOVA
    # ==========================================
    s4 = prs.slides.add_slide(blank_layout)
    add_header(s4, "Empirical Rigor: Falsifying 1D Audio-Visual Consistency")
    add_card(s4, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0),
             "The 1D Cross-Correlation Hypothesis Tested",
             ["Hypothesis: Can 1D cross-modal correlation between lip opening (MAR) and speech volume (RMS) detect deepfakes?",
              "Tested across all 120 FakeAVCeleb clips (Real, Audio-Fake, Video-Fake).",
              "One-Way ANOVA Statistical Analysis:",
              "  • av_correlation: F = 2.782, p = 0.066 (Not statistically significant).",
              "  • av_max_cross_corr: F = 2.029, p = 0.136 (Not statistically significant).",
              "  • optimal_lag_ms: F = 0.114, p = 0.893 (Indistinguishable noise across classes)."],
             accent_color=RED)

    add_card(s4, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0),
             "Outcome & Archival Decision",
             ["Adding 3 consistency features (48 -> 51 feats) degraded 5-fold CV accuracy from 72.5% to 70.0% (-2.5 pp).",
              "Video-fake recall dropped from 20.0% to 15.0%.",
              "Audio-fake recall dropped from 97.5% to 92.5%.",
              "No heuristic rules added: Falsified code was permanently archived with ANOVA documentation.",
              "Scientific Takeaway: Audio-visual synchrony requires deep phoneme-viseme embeddings (e.g. SyncNet), not scalar envelope correlation."],
             accent_color=SLATE)

    # ==========================================
    # SLIDE 5: Addressing the Generational Gap (LOGO)
    # ==========================================
    s5 = prs.slides.add_slide(blank_layout)
    add_header(s5, "Closing the Generational Gap (2024-2026 Generators)")
    add_card(s5, Inches(0.8), Inches(1.8), Inches(5.6), Inches(5.0),
             "Modern Benchmark Datasets",
             ["Historical model caught only 36% of modern fakes (9/25) while passing 92% of reals.",
              "Acquired Modern Standardized Dataset:",
              "  • TalkingHeadBench: 25 modern fakes across 6 state-of-the-art generators (Hallo, Hallo2, LivePortrait, AniPortraitAudio, AniPortraitVideo, EmoPortrait).",
              "  • CelebV-HQ: 25 modern high-definition authentic talking heads.",
              "  • FakeAVCeleb: 120 baseline clips (60 real, 60 fake).",
              "Audited & eliminated framerate/bitrate/resolution confounds via standardized transcoding."],
             accent_color=CYAN)

    add_card(s5, Inches(6.8), Inches(1.8), Inches(5.6), Inches(5.0),
             "Leave-One-Generator-Out (LOGO) Results",
             ["LOGO Balanced Accuracy: 72.02%",
              "Modern Real Accuracy: 100.0% (Zero false alarms on unseen modern reals).",
              "Overall Modern Unseen Fake Recall: 56.0% (95% Wilson CI: [37.1%, 73.3%]).",
              "Per-Generator Unseen Detection Recall:",
              "  • Hallo: 80.0% [37.6%, 96.4%]",
              "  • AniPortraitAudio: 75.0% [30.1%, 95.4%]",
              "  • Hallo2 / LivePortrait: 60.0% [23.1%, 88.2%]",
              "  • AniPortraitVideo: 33.3% | EmoPortrait: 0.0%"],
             accent_color=NAVY)

    # ==========================================
    # SLIDE 6: Production Features & Decision Policy
    # ==========================================
    s6 = prs.slides.add_slide(blank_layout)
    add_header(s6, "Decision Policy, Abstain Margin & Production Deployment")
    add_card(s6, Inches(0.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "Decision Policy & Abstain Band",
             ["Optimal Decision Threshold: 0.54 (tuned on out-of-fold cross-validation).",
              "Abstain Margin: +/- 0.10 (band [0.44, 0.64]).",
              "When model is confident (answered):",
              "  • Answered Accuracy: 78.49%",
              "  • Answered Balanced Acc: 78.63%",
              "  • Coverage: 54.71%",
              "Eliminates false confidence near boundary."],
             accent_color=CYAN)

    add_card(s6, Inches(4.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "Production Software Stack",
             ["FastAPI Backend (src/api/main.py):",
              "  • GET /health: Dynamic metadata.",
              "  • POST /predict: 200MB limit, isolated temp dirs, guaranteed cleanup.",
              "Streamlit UI (src/api/app.py):",
              "  • Three-state verdict banner.",
              "  • Reliability audit indicators.",
              "  • Per-modality suspicion bars.",
              "  • Dynamic 'About this model' panel."],
             accent_color=SLATE)

    add_card(s6, Inches(8.8), Inches(1.8), Inches(3.6), Inches(5.0),
             "Quality Assurance & Verification",
             ["100% Automated Test Suite Passing:",
              "  • Feature Parity (tests/test_parity.py): 5/5 passed (<1e-3 tolerance).",
              "  • Smoke Suite (tests/test_smoke.py): 11/11 passed across real, fake, silent, and corrupt media.",
              "One-click launchers: run_all.bat, run_api.bat, run_dashboard.bat.",
              "Self-check: src/startup_check.py."],
             accent_color=NAVY)

    # ==========================================
    # SLIDE 7: Summary & Conclusion
    # ==========================================
    s7 = prs.slides.add_slide(blank_layout)
    add_header(s7, "Conclusion & Key Takeaways")
    add_card(s7, Inches(0.8), Inches(1.8), Inches(11.6), Inches(5.0),
             "Key Contributions & Milestones",
             ["1. Multimodal Defense: Exposed and bridged single-modality blind spots (audio fails on video fakes; video fails on audio fakes) via 48-D cross-modal fusion.",
              "2. Empirical Honesty: Proved 1D temporal cross-correlation is ineffective for deepfakes via ANOVA; archived code rather than tuning heuristic thresholds.",
              "3. Generational Gap Quantified: Evaluated 6 modern 2024-2026 generators under standardized transcoding with Leave-One-Generator-Out (LOGO) cross-validation (72.0% balanced accuracy, 100% real accuracy).",
              "4. Calibrated Production System: Shipped complete FastAPI + Streamlit application with calibrated abstain margin (78.5% answered accuracy), quality gating, automated test suite, and one-click startup."],
             accent_color=CYAN)

    prs.save(output_path)
    print(f"Presentation saved successfully to {output_path}")

if __name__ == "__main__":
    create_deck()
