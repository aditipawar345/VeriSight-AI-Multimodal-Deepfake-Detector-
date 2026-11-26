import React from 'react';

interface LogoProps {
  className?: string;
  size?: 'sm' | 'md' | 'lg';
  showText?: boolean;
}

export const Logo: React.FC<LogoProps> = ({ className = '', size = 'md', showText = true }) => {
  const sizeClasses = {
    sm: 'w-7 h-7',
    md: 'w-9 h-9',
    lg: 'w-12 h-12',
  };

  const textSizes = {
    sm: 'text-lg',
    md: 'text-xl',
    lg: 'text-2xl',
  };

  return (
    <div className={`flex items-center gap-2.5 ${className}`}>
      {/* Precision Logo Icon based on VeriSight AI concept */}
      <div className={`relative ${sizeClasses[size]} rounded-xl overflow-hidden bg-slate-950 p-1 flex items-center justify-center border border-cyan-500/30 shadow-md shadow-cyan-500/10 shrink-0`}>
        <img
          src="/logo.png"
          alt="VeriSight AI Logo"
          className="w-full h-full object-contain"
        />
      </div>

      {showText && (
        <div className="flex items-center gap-1.5 font-display tracking-tight font-extrabold text-slate-900 dark:text-white">
          <span className={textSizes[size]}>VeriSight</span>
          <span className={`${textSizes[size]} text-cyan-500 font-black`}>AI</span>
        </div>
      )}
    </div>
  );
};
