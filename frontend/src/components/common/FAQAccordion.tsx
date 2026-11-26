import React, { useState } from 'react';
import { ChevronDown, HelpCircle } from 'lucide-react';

export interface FAQItem {
  question: string;
  answer: string;
  category?: string;
}

export const defaultFAQs: FAQItem[] = [
  {
    question: "How does VeriSight AI assess media for potential synthetic manipulation?",
    answer: "VeriSight AI deploys a multimodal analysis pipeline. It evaluates acoustic harmonics (MFCC spectral flux, vocal tract resonance) and video facial kinematic markers (mouth aspect ratio jitter, lip velocity) to detect anomalies associated with generative synthesis.",
  },
  {
    question: "What types of media can I submit?",
    answer: "The local analysis pipeline evaluates MP4 video clips up to 200MB. Video streams are normalized to 25.00 constant frame rate (CFR) and 16 kHz mono audio.",
  },
  {
    question: "How long does analysis take?",
    answer: "In empirical benchmarking across 10 clips (durations 4.1s to 13.3s) from results/final/timing.csv, total analysis time ranged from 4.5s to 12.8s (pipeline processing time 4.5s to 12.8s).",
  },
  {
    question: "How are model decisions categorized?",
    answer: "The model evaluates media against a strictly frozen 0.50 decision threshold. Outputs are presented only as 'Flagged for review' (when model probability p_fake >= 0.50), 'Not flagged' (when p_fake < 0.50), or 'Cannot assess' (when quality gates fail, such as face tracking on <50% of frames or speech duration <3.0 seconds), accompanied by explicit logged reasons.",
  },
  {
    question: "What are the known limits of the detector?",
    answer: "The model requires footage containing visible speaking faces with at least 3.0 seconds of clear speech and face tracking on >= 50% of frames. Footage without visible speaking faces, unreadable audio, or image-only edits outside facial landmarks will return 'Cannot assess' with the reason specified.",
  },
  {
    question: "Is uploaded media stored or retained?",
    answer: "No. Uploaded media is processed in local memory during evaluation and is not retained or used for model training.",
  },
  {
    question: "How does the analysis endpoint work?",
    answer: "The web application sends the submitted MP4 video to the local FastAPI /predict endpoint and displays its actual JSON response, including model verdict, probability, unimodal estimates, and diagnostic timings.",
  },
];

export const FAQAccordion: React.FC<{ items?: FAQItem[]; title?: string }> = ({
  items = defaultFAQs,
  title = "Frequently Asked Questions",
}) => {
  const [openIndex, setOpenIndex] = useState<number | null>(0);

  const toggle = (idx: number) => {
    setOpenIndex(prev => (prev === idx ? null : idx));
  };

  return (
    <div className="w-full max-w-4xl mx-auto">
      <div className="text-center mb-10">
        <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-3">
          <HelpCircle className="w-4 h-4" />
          Got Questions?
        </div>
        <h2 className="text-3xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
          {title}
        </h2>
        <p className="mt-3 text-slate-600 dark:text-slate-400 text-base max-w-xl mx-auto">
          Everything you need to know about our forensic detection engine, empirical accuracy, and privacy protections.
        </p>
      </div>

      <div className="space-y-3">
        {items.map((item, index) => {
          const isOpen = openIndex === index;
          return (
            <div
              key={index}
              className={`rounded-2xl transition-all duration-200 border ${
                isOpen
                  ? 'bg-white dark:bg-dark-surface border-brand-200 dark:border-cyan-500/30 shadow-soft'
                  : 'bg-white/70 dark:bg-white/[0.02] border-slate-200/80 dark:border-white/5 hover:border-slate-300 dark:hover:border-white/10'
              }`}
            >
              <button
                type="button"
                onClick={() => toggle(index)}
                className="w-full text-left px-6 py-5 flex items-center justify-between gap-4 focus:outline-none focus:ring-2 focus:ring-brand-500 rounded-2xl"
                aria-expanded={isOpen}
              >
                <span className="font-semibold text-base sm:text-lg text-slate-900 dark:text-white">
                  {item.question}
                </span>
                <span className={`p-1.5 rounded-full bg-slate-100 dark:bg-white/5 text-slate-600 dark:text-slate-300 transition-transform duration-200 shrink-0 ${isOpen ? 'rotate-180 bg-brand-50 text-brand-600 dark:bg-cyan-950/60 dark:text-cyan-400' : ''}`}>
                  <ChevronDown className="w-4 h-4" />
                </span>
              </button>

              {isOpen && (
                <div className="px-6 pb-6 pt-1 text-slate-600 dark:text-slate-300 text-sm sm:text-base leading-relaxed border-t border-slate-100 dark:border-white/5 mt-1 animate-in fade-in duration-150">
                  {item.answer}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
