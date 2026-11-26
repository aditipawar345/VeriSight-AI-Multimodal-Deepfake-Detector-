import React, { useState } from 'react';
import { Video, Image as ImageIcon, Mic, CheckCircle2, ArrowRight, ShieldCheck, Zap } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Button } from '../common/Button';

export const DetectionTypes: React.FC = () => {
  const [activeTab, setActiveTab] = useState<'video' | 'image' | 'audio'>('video');

  const content = {
    video: {
      title: "Video Deepfake & Lip-Sync Analysis",
      subtitle: "Temporal kinematics and facial landmark stability checking.",
      badge: "Video Kinematics",
      badgeType: "flagged",
      features: [
        "Frame-by-frame mouth aspect ratio (MAR) jitter & velocity calculation",
        "Corneal glint vector alignment across dynamic head rotation",
        "468 3D facial landmark mesh tracking with 25fps standardization",
        "Automatic reliability gating for occluded faces and short clips",
      ],
      sampleDetails: {
        file: "speech_sample.mp4",
        fps: "25.00 CFR",
        signals: "MAR velocity & tracking continuity",
      },
      link: "/detect?type=video",
    },
    image: {
      title: "AI Image & Portrait Forensics",
      subtitle: "Inspect generative diffusion models, face-swaps, and digital synthesis.",
      badge: "Spatial Analysis",
      badgeType: "flagged",
      features: [
        "Noise residual & frequency domain Fourier transform artifacts",
        "Corneal reflection symmetry between left and right ocular surfaces",
        "Hairline boundary blending and skin pore texture irregularity",
        "Metadata headers and compression structure analysis",
      ],
      sampleDetails: {
        file: "portrait_sample.jpg",
        fps: "Still Portrait",
        signals: "Frequency spectrum & glint alignment",
      },
      link: "/detect?type=image",
    },
    audio: {
      title: "Voice Clone & Synthetic Audio Verification",
      subtitle: "Spectral acoustic inspection for synthetic speech and voice clones.",
      badge: "Acoustic Spectrum",
      badgeType: "not_flagged",
      features: [
        "Acoustic features: MFCC mean/std, spectral centroid, zero-crossing rate",
        "High-frequency acoustic harmonics inspection",
        "Physiological breathing cadence & natural micro-pause inspection",
        "Phoneme-to-viseme temporal synchrony matching",
      ],
      sampleDetails: {
        file: "speech_sample.wav",
        fps: "16kHz Mono Audio",
        signals: "MFCC coefficients & spectral flux",
      },
      link: "/detect?type=audio",
    },
  };

  const current = content[activeTab];

  return (
    <section className="py-20 bg-slate-50 dark:bg-dark-surface/40 border-t border-slate-200/60 dark:border-white/5 transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-12">
          <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-3">
            <Zap className="w-4 h-4" />
            Specialized Forensic Engines
          </div>
          <h2 className="text-3xl sm:text-5xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            Comprehensive Multi-Modal Coverage
          </h2>
          <p className="mt-4 text-slate-600 dark:text-slate-400 text-base sm:text-lg">
            Switch between specialized engines tailored for video, image, and voice modalities.
          </p>
        </div>

        {/* Tab Controls (deepfakedetection.io style) */}
        <div className="flex justify-center mb-10">
          <div className="inline-flex p-1.5 rounded-2xl bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 shadow-xs">
            <button
              onClick={() => setActiveTab('video')}
              className={`flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold transition-all ${
                activeTab === 'video'
                  ? 'bg-brand-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <Video className="w-4 h-4" />
              Video Deepfakes
            </button>
            <button
              onClick={() => setActiveTab('image')}
              className={`flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold transition-all ${
                activeTab === 'image'
                  ? 'bg-brand-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <ImageIcon className="w-4 h-4" />
              Images & Portraits
            </button>
            <button
              onClick={() => setActiveTab('audio')}
              className={`flex items-center gap-2 px-5 py-2.5 rounded-xl text-sm font-semibold transition-all ${
                activeTab === 'audio'
                  ? 'bg-brand-600 text-white shadow-sm'
                  : 'text-slate-600 dark:text-slate-400 hover:text-slate-900 dark:hover:text-white'
              }`}
            >
              <Mic className="w-4 h-4" />
              Voice Clones
            </button>
          </div>
        </div>

        {/* Tab Content Display */}
        <div className="rounded-3xl p-6 sm:p-10 bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft-lg">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            
            {/* Feature Description */}
            <div className="lg:col-span-6 space-y-6">
              <div className="flex items-center gap-2">
                <span className="text-xs font-mono font-semibold px-2.5 py-1 rounded-full bg-brand-50 text-brand-700 dark:bg-cyan-950/60 dark:text-cyan-400 border border-brand-200 dark:border-cyan-800/40">
                  {current.badge}
                </span>
                <span className="text-xs text-slate-400 font-mono">0.50 Operational Point</span>
              </div>

              <h3 className="text-2xl sm:text-3xl font-extrabold font-display text-slate-900 dark:text-white">
                {current.title}
              </h3>

              <p className="text-base text-slate-600 dark:text-slate-300 leading-relaxed">
                {current.subtitle}
              </p>

              <ul className="space-y-3 pt-2">
                {current.features.map((feat, i) => (
                  <li key={i} className="flex items-start gap-3 text-sm text-slate-700 dark:text-slate-300">
                    <CheckCircle2 className="w-5 h-5 text-emerald-500 shrink-0 mt-0.5" />
                    <span>{feat}</span>
                  </li>
                ))}
              </ul>

              <div className="pt-4">
                <Link to={current.link}>
                  <Button variant="primary" size="md" rightIcon={<ArrowRight className="w-4 h-4" />}>
                    Launch {activeTab.toUpperCase()} Scanner
                  </Button>
                </Link>
              </div>
            </div>

            {/* Visual Sample Card (Facia / deepfakedetection.io visual pattern) */}
            <div className="lg:col-span-6">
              <div className="rounded-2xl p-5 bg-slate-950 text-white border border-slate-800 shadow-xl space-y-4">
                
                <div className="flex items-center justify-between text-xs font-mono text-slate-400 border-b border-slate-800 pb-3">
                  <span>File: {current.sampleDetails.file}</span>
                  <span className="text-cyan-400 font-semibold">{current.sampleDetails.fps}</span>
                </div>

                {/* Visual Representation: High-Resolution Real Forensic Engine View */}
                <div className="relative aspect-video rounded-xl bg-slate-950 flex items-center justify-center overflow-hidden border border-slate-800 shadow-2xl group">
                  {/* Actual Photorealistic Forensic Media Graphic */}
                  <img
                    src={
                      activeTab === 'video'
                        ? '/images/video_forensic_analysis.jpg'
                        : activeTab === 'image'
                        ? '/images/image_forensic_analysis.jpg'
                        : '/images/audio_forensic_analysis.jpg'
                    }
                    alt={`${current.title} Forensic Telemetry`}
                    className="w-full h-full object-cover transition-transform duration-700 group-hover:scale-105"
                  />

                  {/* Dark subtle gradient overlay to ensure UI elements pop */}
                  <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-transparent to-slate-950/40 pointer-events-none" />

                  {/* Top Right Status Badge */}
                  <div className="absolute top-3 right-3 flex items-center gap-2 z-10">
                    <span className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-900/90 text-slate-300 border border-slate-700/80 text-xs font-mono font-bold shadow-xl backdrop-blur-md">
                      <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse"></span>
                      {activeTab === 'audio' ? 'SPECTRAL ANALYSIS' : activeTab === 'image' ? 'SPATIAL DOMAIN' : 'KINEMATIC TRACKING'}
                    </span>
                  </div>

                  {/* Top Left Live Stream Tag */}
                  <div className="absolute top-3 left-3 flex items-center gap-2 z-10">
                    <span className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-900/90 border border-slate-700/70 text-[11px] font-mono text-cyan-300 backdrop-blur-md">
                      <span className="w-1.5 h-1.5 rounded-full bg-cyan-400"></span>
                      {activeTab === 'audio' ? 'AUDIO SPECTRUM' : activeTab === 'image' ? 'FREQUENCY FFT' : 'FACIAL ROI'}
                    </span>
                  </div>

                  {/* Bottom Video / Audio Scrubber Controls */}
                  <div className="absolute bottom-3 left-3 right-3 z-10 flex flex-col gap-1.5">
                    {/* Mini Timeline Scrub Bar */}
                    <div className="w-full bg-slate-800/80 rounded-full h-1.5 overflow-hidden backdrop-blur-sm relative">
                      <div className="bg-cyan-400 h-1.5 rounded-full w-[45%]"></div>
                    </div>

                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-300 bg-slate-950/85 backdrop-blur-md px-3 py-1.5 rounded-lg border border-white/10 shadow-lg">
                      <span className="text-cyan-400">
                        {activeTab === 'audio' ? 'SAMPLE: 16kHz MONO' : activeTab === 'image' ? 'SPATIAL RESIDUAL' : 'FRAME: 25.00 CFR'}
                      </span>
                      <span className="text-slate-300 font-semibold">
                        {activeTab === 'audio' ? 'HARMONIC ANALYSIS' : activeTab === 'image' ? 'FOURIER ANALYSIS' : 'LANDMARK TRACKING'}
                      </span>
                    </div>
                  </div>
                </div>

                <div className="text-xs text-slate-400 font-mono flex items-center justify-between">
                  <span>Telemetry: {current.sampleDetails.signals}</span>
                  <span className="text-emerald-400 font-semibold">Triage Pass</span>
                </div>

              </div>
            </div>

          </div>
        </div>

      </div>
    </section>
  );
};
