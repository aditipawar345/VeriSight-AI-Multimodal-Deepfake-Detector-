import React from 'react';
import { Database, Clock, ShieldCheck } from 'lucide-react';

export const StatBlock: React.FC = () => {
  return (
    <section className="py-20 relative overflow-hidden bg-slate-900 text-white dark:bg-[#05091e]">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 relative z-10">
        
        {/* Main Measured Evaluation Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/10 text-cyan-400 text-xs font-semibold mb-4 border border-white/10 backdrop-blur-md">
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
            Measured Performance at Threshold 0.50
          </div>
          
          <h2 className="text-3xl sm:text-4xl font-extrabold font-display tracking-tight text-white mb-3">
            Out-of-Fold Cross-Validation Metrics
          </h2>

          <p className="text-sm sm:text-base text-slate-300 leading-relaxed max-w-2xl mx-auto">
            Source: <code className="font-mono text-cyan-300">results/final/threshold_metrics.csv</code> and <code className="font-mono text-cyan-300">results/final/timing.csv</code>. Evaluated across n = 170 clips (146 union clusters) under 5-fold StratifiedGroupKFold across 20 random seeds (42 to 61) at the frozen 0.50 threshold.
          </p>
        </div>

        {/* Measured Metrics Cards with exact n and intervals */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-6">
          
          {/* Card 1: Balanced Accuracy */}
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-sm">
            <div className="w-10 h-10 rounded-xl bg-cyan-500/20 text-cyan-400 flex items-center justify-center mb-4">
              <Database className="w-5 h-5" />
            </div>
            <div className="text-3xl font-extrabold text-white font-mono mb-1">
              68.24%
            </div>
            <div className="text-sm font-semibold text-slate-200 mb-2">
              Balanced Accuracy (Median)
            </div>
            <div className="text-xs text-slate-400 space-y-1 font-mono">
              <div>Range: [62.35%, 71.76%]</div>
              <div>Seed 42: 70.00%</div>
              <div>95% CI: [63.08%, 76.61%]</div>
              <div className="text-slate-500 text-[11px] pt-1 font-sans">n = 170 clips (20 seeds)</div>
            </div>
          </div>

          {/* Card 2: Recall on Fakes (TPR) */}
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-sm">
            <div className="w-10 h-10 rounded-xl bg-blue-500/20 text-blue-400 flex items-center justify-center mb-4">
              <Database className="w-5 h-5" />
            </div>
            <div className="text-3xl font-extrabold text-white font-mono mb-1">
              67.06%
            </div>
            <div className="text-sm font-semibold text-slate-200 mb-2">
              Recall on Fakes (TPR Median)
            </div>
            <div className="text-xs text-slate-400 space-y-1 font-mono">
              <div>Range: [57.65%, 70.59%]</div>
              <div>Seed 42: 70.59%</div>
              <div>95% CI: [60.53%, 80.44%]</div>
              <div className="text-slate-500 text-[11px] pt-1 font-sans">n = 85 fake clips (20 seeds)</div>
            </div>
          </div>

          {/* Card 3: False-Positive Rate on Reals (FPR) */}
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-sm">
            <div className="w-10 h-10 rounded-xl bg-amber-500/20 text-amber-400 flex items-center justify-center mb-4">
              <Database className="w-5 h-5" />
            </div>
            <div className="text-3xl font-extrabold text-white font-mono mb-1">
              30.00%
            </div>
            <div className="text-sm font-semibold text-slate-200 mb-2">
              False-Positive Rate (Median)
            </div>
            <div className="text-xs text-slate-400 space-y-1 font-mono">
              <div>Range: [24.71%, 35.29%]</div>
              <div>Seed 42: 30.59%</div>
              <div>95% CI: [20.93%, 40.79%]</div>
              <div className="text-slate-500 text-[11px] pt-1 font-sans">n = 85 real clips (20 seeds)</div>
            </div>
          </div>

          {/* Card 4: Timing Range from timing.csv */}
          <div className="p-6 rounded-2xl bg-white/5 border border-white/10 backdrop-blur-sm">
            <div className="w-10 h-10 rounded-xl bg-purple-500/20 text-purple-400 flex items-center justify-center mb-4">
              <Clock className="w-5 h-5" />
            </div>
            <div className="text-2xl font-extrabold text-white font-mono mb-1">
              4.5s – 12.8s
            </div>
            <div className="text-sm font-semibold text-slate-200 mb-2">
              Analysis Time Range
            </div>
            <div className="text-xs text-slate-400 space-y-1 font-mono">
              <div>Min: 4.502s</div>
              <div>Max: 12.759s</div>
              <div>Pipeline: [4.498s, 12.754s]</div>
              <div className="text-slate-500 text-[11px] pt-1 font-sans">n = 10 clips (durations 4.1s–13.3s)</div>
            </div>
          </div>

        </div>

      </div>
    </section>
  );
};
