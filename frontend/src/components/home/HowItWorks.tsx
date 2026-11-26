import React from 'react';
import { UploadCloud, Cpu, PieChart, Download, ArrowRight, CheckCircle2 } from 'lucide-react';
import { Link } from 'react-router-dom';
import { Button } from '../common/Button';

export const HowItWorks: React.FC = () => {
  const steps = [
    {
      step: "01",
      icon: <UploadCloud className="w-6 h-6 text-brand-600 dark:text-cyan-400" />,
      title: "Upload Media File",
      description: "Drop an MP4 video clip into the interface. The pre-processing pipeline verifies container integrity and standardizes input to 25.00 constant frame rate (CFR) and 16 kHz audio.",
      tags: ["CFR 25fps Standard", "16kHz Mono Audio", "Local Pipeline"],
    },
    {
      step: "02",
      icon: <Cpu className="w-6 h-6 text-brand-600 dark:text-cyan-400" />,
      title: "Multi-Modal Feature Extraction",
      description: "The pipeline extracts acoustic feature vectors (MFCC spectral centroid, zero-crossing, RMS) and 3D facial landmark kinematics (mouth aspect ratio jitter and velocities).",
      tags: ["Acoustic & Kinematic Vectors", "Quality Gating", "Automated Triage"],
    },
    {
      step: "03",
      icon: <PieChart className="w-6 h-6 text-brand-600 dark:text-cyan-400" />,
      title: "Evaluate Model Decision",
      description: "Media is evaluated against the frozen 0.50 decision threshold. Output is presented strictly as 'Flagged for review', 'Not flagged', or 'Cannot assess' along with logged model reasons.",
      tags: ["0.50 Frozen Threshold", "Probability (p_fake)", "Logged Reasons"],
    },
    {
      step: "04",
      icon: <Download className="w-6 h-6 text-brand-600 dark:text-cyan-400" />,
      title: "Inspect Telemetry & JSON Output",
      description: "Review unimodal model estimates, processing time breakdowns, landmark tracking diagnostics, and inspect the complete raw JSON response directly from the model endpoint.",
      tags: ["Raw JSON Output", "Unimodal Estimates", "Execution Telemetry"],
    },
  ];

  return (
    <section className="py-20 bg-white dark:bg-dark-bg transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Section Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-3">
            <Cpu className="w-4 h-4" />
            Streamlined 4-Step Pipeline
          </div>
          <h2 className="text-3xl sm:text-5xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            How VeriSight AI Analyzes Media
          </h2>
          <p className="mt-4 text-base sm:text-lg text-slate-600 dark:text-slate-400 leading-relaxed">
            From media submission to model evaluation in four deterministic steps. Built for investigative triage without black-box opacity.
          </p>
        </div>

        {/* 4 Steps Grid (deepfakedetection.io pattern) */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-6">
          {steps.map((s, idx) => (
            <div
              key={idx}
              className="relative rounded-3xl p-6 sm:p-7 bg-slate-50 dark:bg-dark-surface border border-slate-200/80 dark:border-white/10 shadow-soft hover:shadow-soft-lg hover:-translate-y-1 transition-all duration-200 flex flex-col justify-between"
            >
              <div>
                {/* Step Number + Icon Header */}
                <div className="flex items-center justify-between mb-6">
                  <div className="w-12 h-12 rounded-2xl bg-white dark:bg-white/5 border border-slate-200/60 dark:border-white/10 flex items-center justify-center shadow-xs">
                    {s.icon}
                  </div>
                  <span className="font-display font-black text-3xl sm:text-4xl text-slate-300 dark:text-slate-700">
                    {s.step}
                  </span>
                </div>

                <h3 className="text-lg sm:text-xl font-bold font-display text-slate-900 dark:text-white mb-2.5">
                  {s.title}
                </h3>

                <p className="text-xs sm:text-sm text-slate-600 dark:text-slate-400 leading-relaxed mb-6">
                  {s.description}
                </p>
              </div>

              {/* Tags */}
              <div className="pt-4 border-t border-slate-200/60 dark:border-white/5 flex flex-wrap gap-1.5">
                {s.tags.map((tag, tIdx) => (
                  <span
                    key={tIdx}
                    className="text-[10px] font-mono font-medium px-2 py-0.5 rounded-md bg-white dark:bg-white/5 text-slate-600 dark:text-slate-300 border border-slate-200/60 dark:border-white/5"
                  >
                    {tag}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>

        {/* Action Button */}
        <div className="mt-14 text-center">
          <Link to="/detect">
            <Button
              variant="primary"
              size="lg"
              rightIcon={<ArrowRight className="w-5 h-5" />}
              className="shadow-lg shadow-brand-500/20 font-semibold"
            >
              Launch Live Forensic Scanner
            </Button>
          </Link>
        </div>

      </div>
    </section>
  );
};
