import React, { useEffect } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Info, X } from 'lucide-react';

export interface ToastProps {
  id?: string;
  type?: 'success' | 'warning' | 'error' | 'info';
  message: string;
  subMessage?: string;
  onClose: () => void;
  duration?: number;
}

export const Toast: React.FC<ToastProps> = ({
  type = 'success',
  message,
  subMessage,
  onClose,
  duration = 4000,
}) => {
  useEffect(() => {
    if (duration > 0) {
      const timer = setTimeout(onClose, duration);
      return () => clearTimeout(timer);
    }
  }, [duration, onClose]);

  const icons = {
    success: <CheckCircle2 className="w-5 h-5 text-emerald-500 shrink-0" />,
    warning: <AlertTriangle className="w-5 h-5 text-amber-500 shrink-0" />,
    error: <XCircle className="w-5 h-5 text-rose-500 shrink-0" />,
    info: <Info className="w-5 h-5 text-brand-500 shrink-0" />,
  };

  const borders = {
    success: 'border-emerald-200 dark:border-emerald-800/40 bg-white dark:bg-slate-900',
    warning: 'border-amber-200 dark:border-amber-800/40 bg-white dark:bg-slate-900',
    error: 'border-rose-200 dark:border-rose-800/40 bg-white dark:bg-slate-900',
    info: 'border-blue-200 dark:border-blue-800/40 bg-white dark:bg-slate-900',
  };

  return (
    <div className={`fixed bottom-6 right-6 z-50 max-w-md w-full p-4 rounded-2xl shadow-soft-lg border flex items-start gap-3 animate-in fade-in slide-in-from-bottom-4 duration-200 ${borders[type]}`}>
      {icons[type]}
      <div className="flex-1">
        <h5 className="text-sm font-semibold text-slate-900 dark:text-white">
          {message}
        </h5>
        {subMessage && (
          <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
            {subMessage}
          </p>
        )}
      </div>
      <button 
        onClick={onClose} 
        className="p-1 rounded-lg text-slate-400 hover:text-slate-600 dark:hover:text-white transition-colors"
        aria-label="Close notification"
      >
        <X className="w-4 h-4" />
      </button>
    </div>
  );
};
