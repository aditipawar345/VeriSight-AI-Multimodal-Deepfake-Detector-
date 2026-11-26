import React from 'react';
import { Link } from 'react-router-dom';
import { ShieldCheck, ArrowRight, Play, Star, CheckCircle, Sparkles, AlertCircle, Eye, Cpu } from 'lucide-react';
import { Button } from '../common/Button';

interface HeroProps {
  onOpenDemo?: () => void;
}

export const Hero: React.FC<HeroProps> = ({ onOpenDemo }) => {
  return (
    <section className="relative pt-12 pb-20 md:pt-20 md:pb-32 overflow-hidden bg-white dark:bg-dark-bg transition-colors">
      
      {/* Background ambient radial gradients & subtle grid pattern */}
      <div className="absolute inset-0 bg-grid-pattern opacity-60 pointer-events-none"></div>
      <div className="absolute -top-40 left-1/2 -translate-x-1/2 w-[1000px] h-[500px] bg-gradient-to-b from-brand-100/70 via-cyan-100/30 to-transparent dark:from-brand-950/40 dark:via-cyan-950/20 dark:to-transparent rounded-full blur-3xl pointer-events-none"></div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10">
        
        {/* Motto Pill */}
        <div className="flex flex-col sm:flex-row items-center justify-center gap-3 mb-8">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-slate-100 dark:bg-white/5 border border-slate-200 dark:border-white/10 text-xs text-slate-700 dark:text-slate-300 shadow-xs">
            <ShieldCheck className="w-4 h-4 text-cyan-600 dark:text-cyan-400" />
            <span className="font-semibold text-slate-900 dark:text-white">Detect. Verify. Trust.</span>
            <span className="text-slate-400">|</span>
            <span className="text-slate-600 dark:text-slate-300">Frozen 0.50 Decision Threshold</span>
          </div>

          <div className="hidden sm:inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-cyan-50 dark:bg-cyan-950/40 border border-cyan-200 dark:border-cyan-800/40 text-cyan-800 dark:text-cyan-300 text-xs font-semibold">
            <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse"></span>
            Model Pipeline v6.0
          </div>
        </div>

        {/* Hero Headline & Tagline (Heading: VeriSight AI, small tagline below, no logo on page - logo only on top) */}
        <div className="text-center max-w-4xl mx-auto space-y-5">
          
          {/* Main Heading */}
          <h1 className="text-5xl sm:text-7xl lg:text-8xl font-black font-display tracking-tight text-slate-900 dark:text-white leading-[1.05]">
            VeriSight <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-500 via-blue-500 to-indigo-500">AI</span>
          </h1>

          {/* Small Tagline */}
          <p className="text-xl sm:text-2xl font-bold text-cyan-600 dark:text-cyan-400 tracking-wide font-display">
            See Beyond the Fake.
          </p>

          {/* Value Proposition Copy */}
          <div className="space-y-3 max-w-2xl mx-auto pt-2">
            <p className="text-lg sm:text-xl font-medium text-slate-800 dark:text-slate-200 leading-snug">
              In a world where digital content can be manipulated, knowing what is real matters.
            </p>
            <p className="text-base sm:text-lg text-slate-600 dark:text-slate-300 leading-relaxed font-normal">
              VeriSight AI evaluates synchronized acoustic, facial kinematic, and linguistic features under out-of-fold cross-validation at a frozen decision threshold.
            </p>
          </div>

          {/* Value Motto Badge */}
          <div className="pt-2">
            <div className="inline-flex items-center gap-3 px-5 py-2 rounded-full bg-slate-100 dark:bg-white/5 border border-slate-200 dark:border-white/10 text-sm font-extrabold tracking-wide shadow-xs">
              <span className="text-cyan-600 dark:text-cyan-400">Detect.</span>
              <span className="text-slate-300 dark:text-slate-600">•</span>
              <span className="text-blue-600 dark:text-blue-400">Verify.</span>
              <span className="text-slate-300 dark:text-slate-600">•</span>
              <span className="text-emerald-600 dark:text-emerald-400">Trust.</span>
            </div>
          </div>

          {/* Dual CTAs ([Start Detection] [Learn More]) */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4 pt-3">
            <Link to="/detect" className="w-full sm:w-auto">
              <Button
                variant="primary"
                size="lg"
                rightIcon={<ArrowRight className="w-5 h-5" />}
                className="w-full sm:w-auto shadow-lg shadow-cyan-500/25 text-base font-semibold bg-gradient-to-r from-brand-600 to-cyan-600 hover:from-brand-700 hover:to-cyan-700"
              >
                Start Detection
              </Button>
            </Link>

            <Link to="/features" className="w-full sm:w-auto">
              <Button
                variant="secondary"
                size="lg"
                className="w-full sm:w-auto text-base font-semibold"
              >
                Learn More
              </Button>
            </Link>
          </div>

          {/* Scope note */}
          <div className="flex flex-wrap items-center justify-center gap-6 pt-4 text-xs sm:text-sm text-slate-500 dark:text-slate-400">
            <div className="flex items-center gap-1.5">
              <CheckCircle className="w-4 h-4 text-emerald-500" />
              <span>Frozen 0.50 decision threshold (no post-hoc tuning)</span>
            </div>
            <div className="flex items-center gap-1.5">
              <CheckCircle className="w-4 h-4 text-emerald-500" />
              <span>Evaluated on 170 clips across 146 union clusters</span>
            </div>
            <div className="flex items-center gap-1.5">
              <CheckCircle className="w-4 h-4 text-emerald-500" />
              <span>Standardized CFR 25fps video input</span>
            </div>
          </div>

        </div>

        {/* Interface Architecture Showcase */}
        <div className="mt-14 max-w-5xl mx-auto">
          <div className="relative rounded-3xl p-3 bg-gradient-to-b from-slate-200 to-slate-100 dark:from-white/15 dark:to-white/5 border border-slate-200 dark:border-white/10 shadow-2xl">
            
            {/* Top Bar */}
            <div className="bg-slate-900 rounded-t-2xl px-4 py-3 flex items-center justify-between border-b border-slate-800">
              <div className="flex items-center gap-2">
                <span className="w-3 h-3 rounded-full bg-rose-500/80"></span>
                <span className="w-3 h-3 rounded-full bg-amber-500/80"></span>
                <span className="w-3 h-3 rounded-full bg-emerald-500/80"></span>
                <span className="text-xs font-mono text-slate-400 ml-2 hidden sm:inline-block">
                  local://pipeline/predict
                </span>
              </div>
              <div className="flex items-center gap-2 text-xs text-slate-400">
                <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse"></span>
                <span className="font-mono">THRESHOLD 0.50 FROZEN</span>
              </div>
            </div>

            {/* Inner Architecture Display */}
            <div className="bg-slate-950 text-white rounded-b-2xl p-4 sm:p-6 lg:p-8 grid grid-cols-1 lg:grid-cols-12 gap-6">
              
              {/* Left Column: Multimodal Feature Pipeline */}
              <div className="lg:col-span-7 flex flex-col justify-between bg-slate-900/90 rounded-2xl p-5 border border-slate-800 space-y-4">
                <div className="flex items-center justify-between text-xs font-mono text-slate-400 pb-3 border-b border-slate-800">
                  <span className="flex items-center gap-1.5 text-cyan-400 font-semibold">
                    <Cpu className="w-4 h-4" /> Feature Extraction Modules
                  </span>
                  <span>CFR 25fps • 16kHz</span>
                </div>

                <div className="space-y-3 text-xs font-mono">
                  <div className="p-3 rounded-xl bg-slate-950 border border-slate-800/80 space-y-1">
                    <div className="text-slate-300 font-bold flex justify-between">
                      <span>Video Kinematics</span>
                      <span className="text-cyan-400">468 Landmarks</span>
                    </div>
                    <div className="text-slate-500 text-[11px]">
                      Mouth aspect ratio (MAR) mean, min, max, range, frame difference, and lip velocity
                    </div>
                  </div>

                  <div className="p-3 rounded-xl bg-slate-950 border border-slate-800/80 space-y-1">
                    <div className="text-slate-300 font-bold flex justify-between">
                      <span>Acoustic Harmonics</span>
                      <span className="text-cyan-400">32 Features</span>
                    </div>
                    <div className="text-slate-500 text-[11px]">
                      MFCC means and standard deviations, spectral centroid, zero-crossing rate, RMS energy
                    </div>
                  </div>

                  <div className="p-3 rounded-xl bg-slate-950 border border-slate-800/80 space-y-1">
                    <div className="text-slate-300 font-bold flex justify-between">
                      <span>Linguistic & Transcript</span>
                      <span className="text-cyan-400">Whisper ASR</span>
                    </div>
                    <div className="text-slate-500 text-[11px]">
                      Automatic speech recognition text extraction and alignment
                    </div>
                  </div>
                </div>

                <div className="pt-2 flex items-center justify-between text-[11px] font-mono text-slate-400 border-t border-slate-800">
                  <span>Input container: MP4 video</span>
                  <span>Standardized: 25.00 fps</span>
                </div>
              </div>

              {/* Right Column: Decision Outcomes */}
              <div className="lg:col-span-5 flex flex-col justify-between space-y-4">
                
                <div className="bg-slate-900/90 rounded-2xl p-5 border border-slate-800 space-y-3">
                  <div className="text-xs font-mono uppercase text-slate-400 font-semibold">
                    Allowed Presentation Labels
                  </div>
                  
                  <div className="space-y-2 text-xs font-mono">
                    <div className="p-2.5 rounded-xl bg-rose-950/40 border border-rose-800/40 flex items-center justify-between">
                      <span className="text-rose-300 font-bold">Flagged for review</span>
                      <span className="text-rose-400 text-[11px]">p_fake &ge; 0.50</span>
                    </div>

                    <div className="p-2.5 rounded-xl bg-emerald-950/40 border border-emerald-800/40 flex items-center justify-between">
                      <span className="text-emerald-300 font-bold">Not flagged</span>
                      <span className="text-emerald-400 text-[11px]">p_fake &lt; 0.50</span>
                    </div>

                    <div className="p-2.5 rounded-xl bg-amber-950/40 border border-amber-800/40 flex items-center justify-between">
                      <span className="text-amber-300 font-bold">Cannot assess</span>
                      <span className="text-amber-400 text-[11px]">quality gate failed</span>
                    </div>
                  </div>

                  <p className="text-[11px] text-slate-400 leading-relaxed pt-1">
                    Decisions are evaluated against the frozen 0.50 threshold without subjective post-hoc tuning.
                  </p>
                </div>

                <Link to="/detect" className="block">
                  <Button variant="cyan" size="md" className="w-full justify-center">
                    Go to Assessment
                  </Button>
                </Link>

              </div>

            </div>

          </div>
        </div>

      </div>
    </section>
  );
};
