import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { UploadDropzone } from '../components/detect/UploadDropzone';
import { detectService } from '../services/detect';
import { AlertCircle, Loader2 } from 'lucide-react';

export const DetectPage: React.FC = () => {
  const navigate = useNavigate();

  const [isLoading, setIsLoading] = useState(false);
  const [analyzingFileName, setAnalyzingFileName] = useState('');
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const handleStartAnalysis = async (file: File) => {
    setIsLoading(true);
    setAnalyzingFileName(file.name);
    setErrorMessage(null);

    try {
      const result = await detectService.analyzeFile(file);
      navigate(`/results/${result.id}`);
    } catch (err: any) {
      console.error('Analysis error:', err);
      setErrorMessage(err.message || 'An unexpected error occurred while communicating with the analysis pipeline.');
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="py-12 sm:py-16 min-h-screen bg-slate-50/60 dark:bg-dark-bg transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-10">
          <h1 className="text-3xl sm:text-5xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            Media Assessment
          </h1>
          <p className="mt-3 text-sm sm:text-base text-slate-600 dark:text-slate-400 leading-relaxed">
            Submit an MP4 video clip to the local analysis pipeline for evaluation against the frozen decision threshold.
          </p>
        </div>

        {/* Upload or Loading State */}
        {isLoading ? (
          <div className="max-w-xl mx-auto p-12 text-center rounded-3xl bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft">
            <Loader2 className="w-10 h-10 text-brand-600 dark:text-cyan-400 animate-spin mx-auto mb-4" />
            <h3 className="text-lg font-bold text-slate-900 dark:text-white mb-2">
              Evaluating Video
            </h3>
            <p className="text-xs font-mono text-slate-400 truncate max-w-sm mx-auto mb-4">
              {analyzingFileName}
            </p>
            <p className="text-xs text-slate-500 dark:text-slate-400">
              Processing acoustics, facial kinematics, and transcript via local model...
            </p>
          </div>
        ) : (
          <div>
            <UploadDropzone
              onFileSelected={handleStartAnalysis}
              isLoading={isLoading}
            />

            {errorMessage && (
              <div className="max-w-3xl mx-auto mt-6 p-4 rounded-2xl bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800/40 text-rose-800 dark:text-rose-200 text-sm flex items-start gap-3">
                <AlertCircle className="w-5 h-5 text-rose-600 dark:text-rose-400 shrink-0 mt-0.5" />
                <div>
                  <div className="font-bold mb-1">Analysis Could Not Complete</div>
                  <div className="text-xs leading-relaxed">{errorMessage}</div>
                </div>
              </div>
            )}
          </div>
        )}

      </div>
    </div>
  );
};
