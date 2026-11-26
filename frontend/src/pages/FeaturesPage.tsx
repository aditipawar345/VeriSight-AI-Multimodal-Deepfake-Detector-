import React from 'react';
import { 
  Cpu, 
  Video, 
  Image as ImageIcon, 
  Mic, 
  Server, 
  Cloud, 
  Code2, 
  ShieldCheck, 
  Terminal, 
  ArrowRight,
  Database,
  Layers,
  Sparkles,
  Lock
} from 'lucide-react';
import { Link } from 'react-router-dom';
import { Button } from '../components/common/Button';

export const FeaturesPage: React.FC = () => {
  return (
    <div className="py-12 sm:py-20 bg-white dark:bg-dark-bg transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-20">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-3">
            <Cpu className="w-4 h-4" />
            Forensic Architecture & Capabilities
          </div>
          <h1 className="text-4xl sm:text-6xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            Comprehensive Forensic Defense Engine
          </h1>
          <p className="mt-4 text-base sm:text-lg text-slate-600 dark:text-slate-400 leading-relaxed">
            Multi-modal neural architecture inspecting acoustic harmonics, facial kinematics, and container metadata without black-box guesswork.
          </p>
        </div>

        {/* 1. Analysis Workspace Overview */}
        <div className="mb-24">
          <div className="max-w-4xl mx-auto rounded-3xl p-8 sm:p-10 bg-slate-50 dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
            <div className="w-12 h-12 rounded-2xl bg-brand-50 text-brand-600 dark:bg-white/5 dark:text-cyan-400 flex items-center justify-center mb-6 shadow-xs">
              <Cloud className="w-6 h-6" />
            </div>
            <span className="text-xs font-mono font-bold px-2.5 py-1 rounded-full bg-blue-100 text-blue-800 dark:bg-blue-950/60 dark:text-cyan-400">
              Interactive Web Workspace
            </span>
            <h3 className="text-2xl sm:text-3xl font-bold font-display text-slate-900 dark:text-white mt-3 mb-3">
              Standardized Media Analysis Workspace
            </h3>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-400 leading-relaxed mb-6">
              Web workspace designed for investigative triage. Upload an MP4 video clip to extract facial kinematics, acoustic spectral features, and transcript alignment, evaluated directly against the frozen 0.50 threshold.
            </p>

            <ul className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs sm:text-sm text-slate-700 dark:text-slate-300 mb-8">
              <li className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full bg-brand-500"></span>
                Standardized video normalization at CFR 25.0 fps
              </li>
              <li className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full bg-brand-500"></span>
                Standardized 16 kHz mono acoustic feature extraction
              </li>
              <li className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full bg-brand-500"></span>
                Deterministic triage verdicts: Flagged for review, Not flagged, or Cannot assess
              </li>
              <li className="flex items-center gap-2.5">
                <span className="w-1.5 h-1.5 rounded-full bg-brand-500"></span>
                Inspection of complete raw JSON output from the model endpoint
              </li>
            </ul>

            <Link to="/detect">
              <Button variant="primary" size="md">
                Open Analysis Workspace
              </Button>
            </Link>
          </div>
        </div>

        {/* 2. Split Feature Blocks */}
        <div className="space-y-24 mb-24">
          
          {/* Feature Block 1: Video Kinematics */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            <div className="lg:col-span-6 space-y-5">
              <div className="w-10 h-10 rounded-xl bg-blue-50 text-brand-600 dark:bg-white/5 dark:text-cyan-400 flex items-center justify-center">
                <Video className="w-5 h-5" />
              </div>
              <h3 className="text-2xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white">
                Mouth Kinematics & Lip-Sync Velocity
              </h3>
              <p className="text-base text-slate-600 dark:text-slate-300 leading-relaxed">
                Generative talking-head models struggle to maintain continuous temporal velocity across syllabic transitions. VeriSight AI calculates the frame-to-frame Mouth Aspect Ratio (MAR) across 468 MediaPipe 3D facial landmarks to spot micro-stutters and boundary blending seams.
              </p>
              <div className="p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200/80 dark:border-white/5 text-xs font-mono text-slate-700 dark:text-slate-300 space-y-1">
                <div>• Normalized frame rate: 25.00 fps constant (CFR)</div>
                <div>• Evaluated landmark features: MAR mean, min, max, range, frame-diff & lip-jitter</div>
                <div>• Reliability gate: Automatically requires &ge;50% tracked frames</div>
              </div>
            </div>

            <div className="lg:col-span-6">
              <div className="p-6 rounded-3xl bg-slate-900 text-white border border-slate-800 shadow-xl">
                <div className="flex justify-between items-center text-xs font-mono text-slate-400 mb-4 border-b border-slate-800 pb-2">
                  <span>MAR Waveform Analysis</span>
                  <span className="text-cyan-400 font-bold">Kinematics Profile</span>
                </div>
                <div className="aspect-video bg-slate-950 rounded-xl p-4 flex flex-col justify-end border border-slate-800">
                  <div className="flex items-end gap-1.5 h-32">
                    {[20, 25, 30, 45, 60, 85, 90, 80, 40, 25, 30, 85, 95, 90, 40, 20, 25, 30, 90, 85].map((val, idx) => (
                      <div
                        key={idx}
                        className={`flex-1 rounded-t-sm transition-all ${
                          val > 80 ? 'bg-cyan-400 shadow-[0_0_8px_#00e5ff]' : 'bg-cyan-600/70'
                        }`}
                        style={{ height: `${val}%` }}
                      ></div>
                    ))}
                  </div>
                  <div className="flex justify-between text-[10px] font-mono text-slate-400 mt-2">
                    <span>Frame 001</span>
                    <span className="text-cyan-300 font-semibold">Normalized Frame Delta</span>
                    <span>Frame 200</span>
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Feature Block 2: Voice-Clone Acoustics */}
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-center">
            <div className="lg:col-span-6 lg:order-2 space-y-5">
              <div className="w-10 h-10 rounded-xl bg-purple-50 text-purple-600 dark:bg-white/5 dark:text-purple-400 flex items-center justify-center">
                <Mic className="w-5 h-5" />
              </div>
              <h3 className="text-2xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white">
                Acoustic Harmonics & Spectral Inspection
              </h3>
              <p className="text-base text-slate-600 dark:text-slate-300 leading-relaxed">
                Neural voice-cloning models synthesize phonemes mathematically, often leaving unnatural spectral drops in high-frequency bands and artificial micro-pause cadences. Our audio pipeline decomposes 16 kHz audio into spectral centroid and MFCC vectors for evaluation against our baseline.
              </p>
              <div className="p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200/80 dark:border-white/5 text-xs font-mono text-slate-700 dark:text-slate-300 space-y-1">
                <div>• Audio standard: 16 kHz Mono audio standardization</div>
                <div>• Extracted vectors: 13 MFCC means, 13 MFCC stds, spectral centroid, zero-crossing, RMS</div>
                <div>• Evaluated on union-clustered validation splits (146 clusters, 170 clips)</div>
              </div>
            </div>

            <div className="lg:col-span-6 lg:order-1">
              <div className="p-6 rounded-3xl bg-slate-900 text-white border border-slate-800 shadow-xl">
                <div className="flex justify-between items-center text-xs font-mono text-slate-400 mb-4 border-b border-slate-800 pb-2">
                  <span>Spectral Spectrogram (0Hz - 16kHz)</span>
                  <span className="text-purple-400 font-bold">Acoustic Analysis</span>
                </div>
                <div className="aspect-video bg-slate-950 rounded-xl p-4 flex items-center justify-center border border-slate-800 relative overflow-hidden">
                  <svg className="w-full h-full" viewBox="0 0 500 240" fill="none">
                    {/* Natural harmonics */}
                    <path d="M 20 180 Q 120 40 220 180 T 420 180" stroke="#00e5ff" strokeWidth="2" fill="none"/>
                    <path d="M 20 160 Q 120 70 220 160 T 420 160" stroke="#3b82f6" strokeWidth="1.5" fill="none"/>
                    {/* Frequency boundary */}
                    <line x1="360" y1="20" x2="360" y2="220" stroke="#38bdf8" strokeWidth="2" strokeDasharray="4 4" />
                    <text x="370" y="40" fill="#38bdf8" fontFamily="monospace" fontSize="10">14 kHz CUTOFF</text>
                  </svg>
                  <div className="absolute bottom-3 left-4 text-[10px] font-mono text-slate-400">
                    Spectral flux and MFCC coefficient analysis
                  </div>
                </div>
              </div>
            </div>
          </div>

        </div>

        {/* 3. Operational Reliability Gating Banner */}
        <div className="rounded-3xl p-8 sm:p-12 bg-slate-50 dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
          <div className="max-w-3xl">
            <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-amber-50 dark:bg-amber-950/40 text-amber-700 dark:text-amber-400 text-xs font-semibold mb-3 border border-amber-200 dark:border-amber-800/40">
              <Lock className="w-4 h-4" />
              Transparent Operational Safeguards
            </div>
            <h3 className="text-2xl sm:text-3xl font-extrabold font-display text-slate-900 dark:text-white mb-3">
              Automated Reliability Gating Protocol
            </h3>
            <p className="text-sm sm:text-base text-slate-600 dark:text-slate-300 leading-relaxed mb-6">
              To prevent false positives and unreliable scores, VeriSight AI automatically verifies input quality before scoring. If operational criteria are not met, the system transparently returns <code className="px-1.5 py-0.5 rounded bg-slate-200 dark:bg-white/10 font-mono text-xs font-bold">cannot_assess</code> with an explicit logged explanation:
            </p>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs font-mono text-slate-700 dark:text-slate-300">
              <div className="p-3 rounded-xl bg-white dark:bg-white/5 border border-slate-200/60 dark:border-white/5 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-500"></span>
                <span>Face tracked on &lt; 50% of frames</span>
              </div>
              <div className="p-3 rounded-xl bg-white dark:bg-white/5 border border-slate-200/60 dark:border-white/5 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-500"></span>
                <span>Speech duration &lt; 3.0 seconds</span>
              </div>
              <div className="p-3 rounded-xl bg-white dark:bg-white/5 border border-slate-200/60 dark:border-white/5 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-500"></span>
                <span>Missing or silent audio track</span>
              </div>
              <div className="p-3 rounded-xl bg-white dark:bg-white/5 border border-slate-200/60 dark:border-white/5 flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-amber-500"></span>
                <span>Corrupted / unreadable container</span>
              </div>
            </div>
          </div>
        </div>

      </div>
    </div>
  );
};
