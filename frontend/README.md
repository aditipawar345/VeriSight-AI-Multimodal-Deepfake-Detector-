# [PRODUCT NAME] — Modern Multi-Modal Deepfake & Synthetic Media Detection Frontend

A modern, responsive, enterprise-grade web application and forensic intelligence portal for detecting AI deepfakes, face-swaps, and neural voice clones across video, image, and audio media.

Inspired by the tool-first workflow of [deepfakedetection.io](https://deepfakedetection.io/) and the technical cybersecurity visual language of [facia.ai](https://facia.ai/features/deepfake-detection/).

---

## Quickstart (Run with One Command)

```bash
# 1. Install dependencies
npm install

# 2. Run local development server
npm run dev
```

The application will be live at `http://localhost:5173/`.

To build for production:
```bash
npm run build
npm run preview
```

---

## Pages & User Flows

1. **Home (`/`)**:
   - **Hero**: Bold headline, one-line value proposition, social-proof counter ("50,000+ files analyzed", 4.9/5 rating), primary "Scan Media Free Now" CTA, and an interactive forensic dashboard preview.
   - **Certification Strip**: SOC 2 Type II, GDPR Zero-Retention, ISO 27001, NIST Evaluated, IEEE AI Ethics.
   - **Active Threat Vectors** (from Facia.ai): Propaganda & Disinformation, Executive Impersonation & Voice Clones, Real-Time Video Face-Swaps & KYC Bypass.
   - **4-Step Pipeline** (from deepfakedetection.io): Upload, Multi-Modal AI Analysis, View Verdict, Download/Share.
   - **Detection Engines Tab Switcher**: Video Deepfakes, Images & Portraits, Voice Clones.
   - **Headline Stat Showcase**: Empirical `0.7548 AUC*` (with 95% bootstrap CI and whitepaper link), 8.13s median latency, 75.0% voice triage recall.
   - **Use Cases Grid**: Newsrooms, Financial KYC, Scam Calls, Executive Defense, Social Moderation, Court Evidence (each with visual thumbnail and score badge).
   - **Field Testimonials**: Verified practitioner reviews.
   - **FAQ Accordion**: Interactive, accessible FAQ with key technical questions.
   - **Closing CTA & Multi-Column Footer**: Newsletter, tools, legal, and standing protocol disclaimer.

2. **Detect Tool (`/detect`)**:
   - Drag-and-drop upload zone with format tabs (`All`, `Video (MP4, MOV)`, `Image (JPG, PNG)`, `Audio (MP3, WAV)`).
   - 100MB file size safeguard.
   - Quick sample selector ("Sample Deepfake", "Sample Authentic") for instant testing without needing media files.
   - Real-time animated 5-step progress telemetry:
     1. *File Validation & Normalization (CFR 25fps, 16kHz EBU R128)*
     2. *Spatial & Facial Kinematics (468 landmarks, MAR, eye glint)*
     3. *Audio & Spectral Acoustic Analysis (MFCCs, 14kHz cutoff)*
     4. *Neural Model Inference (48 multi-modal features at 0.50 threshold)*
     5. *Compiling Forensic Report & Heatmap Overlay*
   - Local scan queue history.

3. **Results & Case Audit (`/results/:id`)**:
   - Dynamic 0–100% SVG circular authenticity gauge.
   - Clear verdict badge: Green (`Likely Authentic`), Amber (`Uncertain / Flagged for Review`), Red (`Likely Manipulated`).
   - Plain-English forensic executive summary.
   - **Interactive Thermal Heatmap Viewer**: Toggle between Thermal Heatmap, Original Feed, and Interactive Side-by-Side Split-Screen Slider.
   - **Forensic Signal Telemetry**: 48-feature breakdown across Facial Kinematics, Gaze/Corneal Glint, Lighting/Shadows, Acoustic Harmonics, and Codec Metadata.
   - Export court-ready signed PDF audit certificate with SHA-256 media digest.
   - Instant shareable link generator with toast notifications.

4. **Features (`/features`)**:
   - **Two Deployment Options Side-by-Side** (Facia.ai pattern): Turnkey Standalone Web Portal vs. High-Volume REST API & Python SDK.
   - Split technical blocks for Video Mouth Kinematics (MAR jitter) and 32-feature Audio Harmonics.
   - Automated Reliability Gating Protocol documentation (`cannot_assess` conditions).

5. **Pricing (`/pricing`)**:
   - Three tiers: **Free Community**, **Pro Forensic** (recommended), and **Enterprise SLA**.
   - Monthly vs. Annual billing toggle (with 25% savings badge).
   - Comprehensive feature comparison matrix across modalities, limits, and SLAs.

6. **About & Contact (`/about`, `/contact`)**:
   - Mission, scientific reproducibility commitment, 146 disjoint speaker union clusters methodology.
   - Forensic research leadership profiles.
   - Contact and Book Demo form with labeled fields, sector dropdown, input validation, and submission confirmation.

7. **Authentication (`/auth` & Global Modal)**:
   - Dedicated `/auth` route plus global accessible modal triggered from any page.
   - Toggle between Sign In and Sign Up.
   - Google and GitHub mock SSO integrations.

---

## Technical Stack

- **Framework**: React 18 + TypeScript + Vite 6
- **Routing**: React Router v6
- **Styling**: Tailwind CSS with custom design tokens and dark/light mode classes
- **Icons**: Lucide React
- **Service Layer**: `src/services/detect.ts` (supports mock data and connects to REST API)
- **Responsive Breakpoints**: Verified at 375px (mobile), 768px (tablet), 1280px (desktop), and 1920px (large screens) with zero horizontal overflow.
- **Accessibility**: Semantic HTML5 tags, ARIA attributes, keyboard-navigable accordions/modals, visible focus rings, WCAG AA contrast colors.

---

## Design Tokens Summary

| Token Name | Light Mode Value (deepfakedetection.io) | Dark Mode Value (facia.ai) |
|:---|:---|:---|
| `--color-brand-primary` | `#2563eb` (Electric Royal Blue) | `#0084ff` / `#00e5ff` (Cyber Neon Cyan) |
| `--bg-primary` | `#ffffff` (Pure White) | `#070c26` (Midnight Navy) |
| `--bg-secondary` | `#f8fafc` / `#f1f5f9` (Cool Slate) | `#0b1338` / `#0e1638` (Dark Obsidian) |
| `--text-primary` | `#0f172a` (Slate 900) | `#ffffff` (Pure White) |
| `--text-secondary` | `#475569` (Slate 600) | `#cbd5e1` / `#94a3b8` (Silver Slate) |
| `--verdict-authentic` | `#15803d` / `#dcfce7` | `#4ade80` / `rgba(34, 197, 94, 0.14)` |
| `--verdict-uncertain` | `#b45309` / `#fef3c7` | `#fbbf24` / `rgba(245, 158, 11, 0.14)` |
| `--verdict-manipulated` | `#b91c1c` / `#fef2f2` | `#f87171` / `rgba(239, 68, 68, 0.14)` |
| `--radius-card` | `16px` (`rounded-2xl`) | `24px` (`rounded-3xl`) |
| `--radius-pill` | `9999px` (`rounded-full`) | `9999px` (`rounded-full`) |
| `--shadow-card` | `0 4px 20px -2px rgba(15, 23, 42, 0.06)` | `0 10px 30px -10px rgba(0, 0, 0, 0.6)` |

---

## License

MIT License. Designed and engineered for high-assurance synthetic media verification.
