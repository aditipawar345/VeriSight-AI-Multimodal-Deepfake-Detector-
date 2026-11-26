import React from 'react';
import { Newspaper, UserX, Video, ArrowRight, ShieldAlert, AlertTriangle } from 'lucide-react';
import { Link } from 'react-router-dom';

export const ThreatSection: React.FC = () => {
  const threats = [
    {
      icon: <Newspaper className="w-6 h-6 text-rose-500" />,
      badge: "Disinformation Vectors",
      title: "Content Propaganda & Election Misinformation",
      description: "Automated diffusion models and lip-sync talking heads weaponized to manufacture fabricated public speeches, political statements, and fake breaking news broadcasts.",
      impact: "Compromised institutional credibility, viral falsehoods, and election cycle volatility.",
      counterMeasure: "Temporal frame-to-frame mouth aspect ratio jitter & acoustic viseme alignment checking.",
    },
    {
      icon: <UserX className="w-6 h-6 text-amber-500" />,
      badge: "Identity Theft & Fraud",
      title: "Executive Impersonation & Voice Clones",
      description: "Generative neural audio models cloning executives and authorized personnel with brief reference audio to execute fraudulent transfers and social engineering.",
      impact: "Unauthorized transfers and brand reputation damage.",
      counterMeasure: "Acoustic spectral flux inspection, harmonic loss analysis, and breath cadence verification.",
    },
    {
      icon: <Video className="w-6 h-6 text-cyan-500" />,
      badge: "Biometric Spoofing",
      title: "Real-Time Video Face-Swaps & KYC Bypass",
      description: "Live virtual camera injection and real-time face-swap filters deployed during remote video onboarding, bank KYC checks, and customer verification video calls.",
      impact: "Fraudulent bank account creation, unauthorized access, and synthetic identity fraud.",
      counterMeasure: "468-point 3D facial mesh kinematics, corneal glint directionality, and boundary blending residuals.",
    },
  ];

  return (
    <section className="py-20 bg-slate-50 dark:bg-dark-surface/50 border-t border-slate-200/60 dark:border-white/5 transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Section Header */}
        <div className="text-center max-w-3xl mx-auto mb-16">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-rose-50 dark:bg-rose-950/40 text-rose-700 dark:text-rose-400 text-xs font-semibold mb-3 border border-rose-200 dark:border-rose-800/40">
            <ShieldAlert className="w-4 h-4" />
            Active Threat Vectors
          </div>
          <h2 className="text-3xl sm:text-5xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            The Threat Landscape of Synthetic Media
          </h2>
          <p className="mt-4 text-base sm:text-lg text-slate-600 dark:text-slate-400 leading-relaxed">
            As consumer synthetic media tools proliferate, manual human verification becomes increasingly difficult. VeriSight AI analyzes acoustic and facial kinematic patterns in media clips.
          </p>
        </div>

        {/* Threat Cards Grid (Facia pattern) */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
          {threats.map((t, idx) => (
            <div
              key={idx}
              className="rounded-3xl p-6 sm:p-8 bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft hover:shadow-soft-lg hover:-translate-y-1 transition-all duration-200 flex flex-col justify-between"
            >
              <div>
                <div className="flex items-center justify-between mb-6">
                  <div className="w-12 h-12 rounded-2xl bg-slate-100 dark:bg-white/5 flex items-center justify-center shadow-xs">
                    {t.icon}
                  </div>
                  <span className="text-xs font-mono font-semibold px-2.5 py-1 rounded-full bg-slate-100 dark:bg-white/5 text-slate-700 dark:text-slate-300">
                    {t.badge}
                  </span>
                </div>

                <h3 className="text-xl font-bold font-display text-slate-900 dark:text-white mb-3">
                  {t.title}
                </h3>

                <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed mb-4">
                  {t.description}
                </p>

                <div className="p-3.5 rounded-xl bg-slate-50 dark:bg-white/5 border border-slate-100 dark:border-white/5 text-xs text-slate-700 dark:text-slate-300 mb-6">
                  <strong className="text-rose-600 dark:text-rose-400 block mb-1">Impact:</strong>
                  {t.impact}
                </div>
              </div>

              <div className="pt-4 border-t border-slate-100 dark:border-white/5">
                <span className="text-[11px] font-mono text-slate-400 uppercase tracking-wider block mb-1">
                  Defense Engine Action
                </span>
                <p className="text-xs font-medium text-slate-800 dark:text-slate-200">
                  {t.counterMeasure}
                </p>
              </div>
            </div>
          ))}
        </div>

        {/* Bottom Banner */}
        <div className="mt-12 text-center">
          <Link
            to="/features"
            className="inline-flex items-center gap-2 text-sm font-semibold text-brand-600 dark:text-cyan-400 hover:text-brand-700 dark:hover:text-cyan-300 transition-colors"
          >
            Explore pipeline features <ArrowRight className="w-4 h-4" />
          </Link>
        </div>

      </div>
    </section>
  );
};
