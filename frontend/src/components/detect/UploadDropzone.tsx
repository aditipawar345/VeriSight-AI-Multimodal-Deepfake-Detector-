import React, { useState, useRef } from 'react';
import { UploadCloud, FileVideo, X, ArrowRight, AlertCircle } from 'lucide-react';
import { Button } from '../common/Button';

interface UploadDropzoneProps {
  onFileSelected: (file: File) => void;
  isLoading?: boolean;
}

export const UploadDropzone: React.FC<UploadDropzoneProps> = ({
  onFileSelected,
  isLoading = false,
}) => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    setError(null);

    if (!file.name.toLowerCase().endsWith('.mp4')) {
      setError('Unsupported file format. The analysis model accepts MP4 video files (.mp4).');
      return;
    }

    // 200MB limit matching local API
    if (file.size > 200 * 1024 * 1024) {
      setError('File size exceeds 200MB limit.');
      return;
    }

    setSelectedFile(file);

    try {
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
    } catch {
      setPreviewUrl(null);
    }
  };

  const handleDrag = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFiles(e.dataTransfer.files);
    }
  };

  const handleClear = () => {
    if (previewUrl) {
      try {
        URL.revokeObjectURL(previewUrl);
      } catch {
        // ignore
      }
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setError(null);
    if (inputRef.current) inputRef.current.value = '';
  };

  return (
    <div className="w-full max-w-3xl mx-auto">
      {/* File Format notice */}
      <div className="flex items-center justify-between mb-3 text-xs text-slate-500 dark:text-slate-400">
        <span className="font-medium">Model Input: MP4 video with speaking face</span>
        <span>Max file size: 200MB</span>
      </div>

      {/* Main Drag-and-Drop Area */}
      <div
        onDragEnter={handleDrag}
        onDragLeave={handleDrag}
        onDragOver={handleDrag}
        onDrop={handleDrop}
        onClick={() => !selectedFile && inputRef.current?.click()}
        className={`relative rounded-3xl border-2 border-dashed transition-all duration-200 p-8 sm:p-12 text-center ${
          dragActive
            ? 'border-brand-500 bg-brand-50/50 dark:bg-cyan-950/20 scale-[1.01]'
            : selectedFile
            ? 'border-slate-300 dark:border-white/20 bg-white dark:bg-dark-surface cursor-default'
            : 'border-slate-300 dark:border-white/10 hover:border-brand-400 dark:hover:border-cyan-500/50 bg-slate-50/60 dark:bg-dark-surface/50 cursor-pointer shadow-soft'
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept=".mp4,video/mp4"
          onChange={e => handleFiles(e.target.files)}
          className="hidden"
          disabled={isLoading}
        />

        {!selectedFile ? (
          <div className="flex flex-col items-center justify-center space-y-4">
            <div className="w-16 h-16 rounded-2xl bg-brand-50 text-brand-600 dark:bg-white/5 dark:text-cyan-400 flex items-center justify-center shadow-xs">
              <UploadCloud className="w-8 h-8" />
            </div>

            <div>
              <p className="text-base sm:text-lg font-bold text-slate-900 dark:text-white">
                Drag and drop your MP4 file here, or{' '}
                <span className="text-brand-600 dark:text-cyan-400 hover:underline">browse</span>
              </p>
              <p className="text-xs sm:text-sm text-slate-500 dark:text-slate-400 mt-1">
                Accepted format: MP4 video (.mp4 up to 200MB)
              </p>
            </div>
          </div>
        ) : (
          /* File Selected Preview State */
          <div className="space-y-4" onClick={e => e.stopPropagation()}>
            <div className="flex items-center justify-between p-4 rounded-2xl bg-slate-50 dark:bg-white/5 border border-slate-200 dark:border-white/10">
              <div className="flex items-center gap-3 overflow-hidden text-left">
                <div className="w-12 h-12 rounded-xl bg-brand-50 dark:bg-white/10 flex items-center justify-center shrink-0">
                  <FileVideo className="w-6 h-6 text-brand-600 dark:text-cyan-400" />
                </div>
                <div className="overflow-hidden">
                  <div className="text-sm font-bold text-slate-900 dark:text-white truncate">
                    {selectedFile.name}
                  </div>
                  <div className="text-xs text-slate-400">
                    {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB
                  </div>
                </div>
              </div>

              <button
                type="button"
                onClick={handleClear}
                className="p-1.5 rounded-lg text-slate-400 hover:text-slate-600 dark:hover:text-white hover:bg-slate-200 dark:hover:bg-white/10 transition-colors"
                aria-label="Remove selected file"
              >
                <X className="w-5 h-5" />
              </button>
            </div>

            {/* Video preview */}
            {previewUrl && (
              <div className="relative aspect-video rounded-2xl overflow-hidden bg-black max-h-56 mx-auto border border-slate-800">
                <video src={previewUrl} controls className="w-full h-full object-contain" />
              </div>
            )}

            <div className="pt-2 flex justify-end">
              <Button
                variant="primary"
                size="md"
                onClick={() => onFileSelected(selectedFile)}
                disabled={isLoading}
                rightIcon={<ArrowRight className="w-4 h-4" />}
                className="w-full sm:w-auto"
              >
                {isLoading ? 'Running Model Analysis...' : 'Submit to Model'}
              </Button>
            </div>
          </div>
        )}
      </div>

      {/* Error Message */}
      {error && (
        <div className="mt-4 p-3.5 rounded-xl bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800/40 text-xs sm:text-sm text-rose-700 dark:text-rose-300 flex items-start gap-2.5">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}
    </div>
  );
};
