import React, { useState, useEffect } from 'react';
import { useParams, Link } from 'react-router-dom';
import { detectService } from '../services/detect';
import { RealAnalysisResult } from '../types/detection';
import { ArrowLeft, AlertCircle, CheckCircle2, AlertTriangle, FileVideo, Clock, Info } from 'lucide-react';

export const ResultsPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const [result, setResult] = useState<RealAnalysisResult | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    async function loadResult() {
      if (!id) return;
      setLoading(true);
      const res = await detectService.getResultById(id);
      setResult(res);
      setLoading(false);
    }
    loadResult();
  }, [id]);

  if (loading) {
    return (
      <div className="min-h-screen py-24 flex items-center justify-center">
        <div className="text-center space-y-3">
          <div className="w-8 h-8 border-2 border-brand-600 border-t-transparent rounded-full animate-spin mx-auto" />
          <p className="text-sm text-slate-500 font-mono">Loading analysis output...</p>
        </div>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="min-h-screen py-24 max-w-xl mx-auto px-4 text-center">
        <div className="p-8 rounded-3xl bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
          <AlertCircle className="w-12 h-12 text-slate-400 mx-auto mb-4" />
          <h2 className="text-xl font-bold text-slate-900 dark:text-white mb-2">No Analysis Output Found</h2>
          <p className="text-sm text-slate-500 dark:text-slate-400 mb-6">
            The requested assessment session is not available. Please submit an MP4 video clip for evaluation.
          </p>
          <Link
            to="/detect"
            className="inline-flex items-center gap-2 px-5 py-2.5 rounded-xl bg-brand-600 hover:bg-brand-500 text-white font-medium text-sm transition-colors"
          >
            <ArrowLeft className="w-4 h-4" /> Return to Scanner
          </Link>
        </div>
      </div>
    );
  }

  // Label configuration based strictly on allowed presentation labels
  const labelConfig = {
    'Flagged for review': {
      bg: 'bg-rose-50 dark:bg-rose-950/40',
      border: 'border-rose-200 dark:border-rose-800/50',
      text: 'text-rose-700 dark:text-rose-400',
      icon: <AlertTriangle className="w-6 h-6 text-rose-600 dark:text-rose-400" />,
    },
    'Not flagged': {
      bg: 'bg-emerald-50 dark:bg-emerald-950/40',
      border: 'border-emerald-200 dark:border-emerald-800/50',
      text: 'text-emerald-700 dark:text-emerald-400',
      icon: <CheckCircle2 className="w-6 h-6 text-emerald-600 dark:text-emerald-400" />,
    },
    'Cannot assess': {
      bg: 'bg-amber-50 dark:bg-amber-950/40',
      border: 'border-amber-200 dark:border-amber-800/50',
      text: 'text-amber-700 dark:text-amber-400',
      icon: <AlertCircle className="w-6 h-6 text-amber-600 dark:text-amber-400" />,
    },
  }[result.displayLabel];

  return (
    <div className="py-12 sm:py-16 min-h-screen bg-slate-50/60 dark:bg-dark-bg transition-colors">
      <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 space-y-8">
        
        {/* Navigation bar */}
        <div className="flex items-center justify-between">
          <Link
            to="/detect"
            className="inline-flex items-center gap-2 text-sm text-slate-500 hover:text-slate-900 dark:hover:text-white transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Submit Another Video</span>
          </Link>
        </div>

        {/* Primary Verdict Card */}
        <div className={`rounded-3xl p-6 sm:p-8 border ${labelConfig.bg} ${labelConfig.border}`}>
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 pb-6 border-b border-black/5 dark:border-white/10">
            <div className="flex items-center gap-3">
              <div className="p-3 rounded-2xl bg-white dark:bg-white/10 shadow-xs">
                {labelConfig.icon}
              </div>
              <div>
                <span className="text-xs uppercase tracking-wider font-mono font-semibold text-slate-500 dark:text-slate-400">
                  Model Decision
                </span>
                <h1 className={`text-2xl sm:text-3xl font-extrabold font-display ${labelConfig.text}`}>
                  {result.displayLabel}
                </h1>
              </div>
            </div>

            {/* If the model returned a validated probability score, display only the actual model percentage */}
            {typeof result.p_fake === 'number' && result.displayLabel !== 'Cannot assess' ? (
              <div className="text-left sm:text-right">
                <div className="text-xs font-mono uppercase text-slate-500 dark:text-slate-400">
                  Model Probability (p_fake)
                </div>
                <div className={`text-3xl font-black font-mono ${labelConfig.text}`}>
                  {(result.p_fake * 100).toFixed(1)}%
                </div>
              </div>
            ) : result.displayLabel === 'Cannot assess' ? (
              <div className="text-left sm:text-right">
                <div className="text-xs font-mono uppercase text-slate-500 dark:text-slate-400">
                  Assessment Status
                </div>
                <div className="text-sm font-bold font-mono text-amber-600 dark:text-amber-400">
                  Unvalidated (Quality Threshold Unmet)
                </div>
              </div>
            ) : null}
          </div>

          {/* Model Reasons */}
          <div className="pt-6 space-y-3">
            <h3 className="text-xs font-mono uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Reasons Logged by Model
            </h3>
            {result.reasons && result.reasons.length > 0 ? (
              <ul className="space-y-2">
                {result.reasons.map((reason, idx) => (
                  <li key={idx} className="text-sm sm:text-base text-slate-800 dark:text-slate-200 flex items-start gap-2">
                    <span className="text-slate-400 dark:text-slate-500 mt-1">•</span>
                    <span>{reason}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-slate-600 dark:text-slate-400">
                No specific exclusion reason recorded.
              </p>
            )}
          </div>
        </div>

        {/* Per-Modality Model Scores & Timings (if provided by model) */}
        {result.per_modality_scores && (
          <div className="rounded-3xl p-6 bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
              <h3 className="text-sm font-bold font-display text-slate-900 dark:text-white">
                {result.displayLabel === 'Cannot assess'
                  ? 'Unvalidated Raw Model Signals'
                  : 'Unimodal Model Estimates'}
              </h3>
              {result.displayLabel === 'Cannot assess' && (
                <span className="text-[11px] font-mono px-2.5 py-0.5 rounded-full bg-amber-100 dark:bg-amber-950/60 text-amber-700 dark:text-amber-300 border border-amber-300 dark:border-amber-800 w-fit">
                  Quality Requirements Unmet – Not a Confirmed Assessment
                </span>
              )}
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs font-mono">
              <div className="p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200/60 dark:border-white/5">
                <div className="text-slate-400 mb-1">Audio Unimodal (p_fake)</div>
                <div className="text-lg font-bold text-slate-900 dark:text-white">
                  {result.per_modality_scores.audio_p_fake !== null && result.per_modality_scores.audio_p_fake !== undefined
                    ? `${(result.per_modality_scores.audio_p_fake * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
              </div>

              <div className="p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200/60 dark:border-white/5">
                <div className="text-slate-400 mb-1">Video Unimodal (p_fake)</div>
                <div className="text-lg font-bold text-slate-900 dark:text-white">
                  {result.per_modality_scores.video_p_fake !== null && result.per_modality_scores.video_p_fake !== undefined
                    ? `${(result.per_modality_scores.video_p_fake * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
              </div>

              <div className="p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200/60 dark:border-white/5">
                <div className="text-slate-400 mb-1">Text Unimodal (p_fake)</div>
                <div className="text-lg font-bold text-slate-900 dark:text-white">
                  {result.per_modality_scores.text_p_fake !== null && result.per_modality_scores.text_p_fake !== undefined
                    ? `${(result.per_modality_scores.text_p_fake * 100).toFixed(1)}%`
                    : 'N/A'}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Input Details */}
        <div className="rounded-3xl p-6 bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
          <h3 className="text-sm font-bold font-display text-slate-900 dark:text-white mb-4 flex items-center gap-2">
            <FileVideo className="w-4 h-4 text-brand-600 dark:text-cyan-400" />
            Input File & Execution Telemetry
          </h3>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
            <div>
              <span className="text-slate-400 block">File Name</span>
              <span className="text-slate-800 dark:text-slate-200 font-semibold truncate block">
                {result.fileName}
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">File Size</span>
              <span className="text-slate-800 dark:text-slate-200 font-semibold">
                {(result.fileSize / (1024 * 1024)).toFixed(2)} MB
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">Total Pipeline Time</span>
              <span className="text-slate-800 dark:text-slate-200 font-semibold">
                {result.timings_s?.total_pipeline_s !== undefined
                  ? `${result.timings_s.total_pipeline_s}s`
                  : 'N/A'}
              </span>
            </div>
            <div>
              <span className="text-slate-400 block">Model Version</span>
              <span className="text-slate-800 dark:text-slate-200 font-semibold">
                {result.model_version || '6.0-standardized'}
              </span>
            </div>
          </div>
        </div>

        {/* Mandatory Research Scope Disclaimer */}
        <div className="p-4 rounded-2xl bg-slate-100 dark:bg-white/5 border border-slate-200 dark:border-white/10 text-xs text-slate-600 dark:text-slate-400 leading-relaxed flex items-start gap-3">
          <Info className="w-5 h-5 text-slate-500 shrink-0 mt-0.5" />
          <div>
            <div className="font-semibold text-slate-700 dark:text-slate-300 mb-1">
              Model Scope & Disclaimer
            </div>
            <div>{result.disclaimer}</div>
          </div>
        </div>

        {/* Actual Raw JSON Output from Model */}
        <div className="rounded-3xl p-6 bg-slate-950 border border-slate-800 text-white space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-xs font-mono uppercase text-slate-400 tracking-wider">
              Actual Output JSON from Local Endpoint
            </h3>
            <span className="text-[11px] font-mono text-cyan-400">/predict response</span>
          </div>
          <pre className="p-4 rounded-2xl bg-black/50 border border-white/5 text-xs font-mono text-emerald-400 overflow-x-auto max-h-96">
            {JSON.stringify(result.rawJson, null, 2)}
          </pre>
        </div>

      </div>
    </div>
  );
};
