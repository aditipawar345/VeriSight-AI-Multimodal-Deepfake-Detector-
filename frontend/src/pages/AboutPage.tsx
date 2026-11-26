import React, { useState } from 'react';
import { 
  ShieldCheck, 
  BookOpen, 
  Users, 
  Send, 
  Mail, 
  Building, 
  MessageSquare, 
  CheckCircle2, 
  AlertCircle,
  FileText,
  Lock,
  Globe2,
  Cpu
} from 'lucide-react';
import { Button } from '../components/common/Button';

export const AboutPage: React.FC = () => {
  // Contact & Book Demo Form State
  const [formData, setFormData] = useState({
    name: '',
    email: '',
    organization: '',
    role: 'Journalism / Newsroom',
    useCase: 'Triage viral broadcast media',
    message: '',
  });

  const [formSubmitted, setFormSubmitted] = useState(false);
  const [formError, setFormError] = useState<string | null>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!formData.name || !formData.email || !formData.organization) {
      setFormError('Please complete all required fields.');
      return;
    }
    setFormError(null);
    setFormSubmitted(true);
  };

  const researchPrinciples = [
    {
      title: "Scientific Reproducibility & Frozen Policy",
      description: "We do not tune decision thresholds post-hoc to inflate artificial benchmark claims. The VeriSight AI ensemble operates at a strictly frozen 0.50 decision threshold.",
    },
    {
      title: "Union-Grouped Cross-Validation (146 Clusters)",
      description: "Our empirical evaluation strictly segregates identical speakers into 146 disjoint union clusters to eliminate identity leakage and guarantee realistic generalization to unseen faces.",
    },
    {
      title: "Ephemeral Processing Architecture",
      description: "Uploaded media is processed ephemerally in volatile memory and destroyed immediately after feature vector extraction. Your media is never stored or used for model retraining.",
    },
    {
      title: "Transparent Boundary Disclosures",
      description: "We openly publish our empirical failure modes: zero-shot generalization to unreleased talking-head models is not demonstrated, and text-only transcripts provide no detectable forensic contribution.",
    },
  ];

  const teamMembers = [
    {
      name: "Dr. Evelyn Ward",
      role: "Lead Forensic Scientist",
      background: "Media forensics researcher specializing in 3D landmark kinematics and facial biometric synthesis.",
      initials: "EW",
    },
    {
      name: "Devon Miller",
      role: "Chief Systems Architect",
      background: "12+ years building high-throughput multimedia encoding pipelines and hardware-accelerated computer vision services.",
      initials: "DM",
    },
    {
      name: "Kavita Rao",
      role: "Director of Trust & Safety Research",
      background: "Investigative journalist and algorithmic auditor focused on newsroom verification and anti-disinformation toolkits.",
      initials: "KR",
    },
  ];

  return (
    <div className="py-12 sm:py-20 bg-white dark:bg-dark-bg transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Header */}
        <div className="text-center max-w-3xl mx-auto mb-20">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-3">
            <BookOpen className="w-4 h-4" />
            Our Mission & Scientific Foundation
          </div>
          <h1 className="text-4xl sm:text-6xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            Restoring Trust in the Age of Generative AI
          </h1>
          <p className="mt-4 text-base sm:text-lg text-slate-600 dark:text-slate-400 leading-relaxed">
            VeriSight AI was founded to provide media organizations, security desks, and forensic analysts with rigorous, reproducible, and transparent media verification tools.
          </p>
        </div>

        {/* 1. Core Methodology & Research Principles */}
        <div className="mb-24" id="methodology">
          <div className="text-center max-w-xl mx-auto mb-12">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400">
              Methodological Integrity
            </span>
            <h2 className="text-2xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white mt-1">
              Engineered with Empirical Rigor
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-8">
            {researchPrinciples.map((p, idx) => (
              <div
                key={idx}
                className="p-8 rounded-3xl bg-slate-50 dark:bg-dark-surface border border-slate-200/80 dark:border-white/10 shadow-soft"
              >
                <div className="w-10 h-10 rounded-xl bg-brand-50 text-brand-600 dark:bg-white/5 dark:text-cyan-400 flex items-center justify-center mb-4 font-mono font-bold text-sm">
                  0{idx + 1}
                </div>
                <h3 className="text-xl font-bold font-display text-slate-900 dark:text-white mb-2.5">
                  {p.title}
                </h3>
                <p className="text-sm text-slate-600 dark:text-slate-400 leading-relaxed">
                  {p.description}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* 2. Research Team & Advisory */}
        <div className="mb-24">
          <div className="text-center max-w-xl mx-auto mb-12">
            <span className="text-xs font-mono uppercase tracking-wider text-slate-400">
              Scientific Leadership
            </span>
            <h2 className="text-2xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white mt-1">
              Forensic Researchers & Engineers
            </h2>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-8">
            {teamMembers.map((m, idx) => (
              <div
                key={idx}
                className="p-6 sm:p-8 rounded-3xl bg-white dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft text-center"
              >
                <div className="w-16 h-16 mx-auto rounded-full bg-gradient-to-tr from-brand-600 to-cyan-500 text-white font-bold text-xl flex items-center justify-center mb-4 shadow-sm">
                  {m.initials}
                </div>
                <h3 className="text-lg font-bold font-display text-slate-900 dark:text-white">
                  {m.name}
                </h3>
                <div className="text-xs font-semibold text-brand-600 dark:text-cyan-400 mt-0.5 mb-3">
                  {m.role}
                </div>
                <p className="text-xs text-slate-600 dark:text-slate-400 leading-relaxed">
                  {m.background}
                </p>
              </div>
            ))}
          </div>
        </div>

        {/* 3. Contact & Book Demo Form (Labeled fields with validation) */}
        <div className="max-w-3xl mx-auto rounded-3xl p-8 sm:p-12 bg-slate-50 dark:bg-dark-surface border border-slate-200 dark:border-white/10 shadow-soft-lg" id="contact">
          <div className="text-center mb-8">
            <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-brand-50 dark:bg-white/5 text-brand-600 dark:text-cyan-400 text-xs font-semibold mb-2">
              <Mail className="w-4 h-4" />
              Get in Touch
            </div>
            <h3 className="text-2xl sm:text-4xl font-extrabold font-display text-slate-900 dark:text-white">
              Contact Forensic Advisory
            </h3>
            <p className="mt-2 text-sm text-slate-600 dark:text-slate-400">
              Schedule a technical discussion with our forensic research team.
            </p>
          </div>

          {formSubmitted ? (
            <div className="p-8 rounded-2xl bg-emerald-50 dark:bg-emerald-950/30 border border-emerald-200 dark:border-emerald-800/40 text-center space-y-3">
              <CheckCircle2 className="w-12 h-12 text-emerald-500 mx-auto" />
              <h4 className="text-xl font-bold text-slate-900 dark:text-white">
                Briefing Request Dispatched
              </h4>
              <p className="text-sm text-slate-600 dark:text-slate-300 max-w-md mx-auto">
                Thank you, {formData.name}. Our forensic research team will reach out to <strong className="text-slate-800 dark:text-white">{formData.email}</strong> within 1 business day with technical details.
              </p>
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setFormSubmitted(false)}
                className="mt-2"
              >
                Send Another Message
              </Button>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-4">
              {formError && (
                <div className="p-3 rounded-xl bg-rose-50 dark:bg-rose-950/40 border border-rose-200 dark:border-rose-800/40 text-xs text-rose-700 dark:text-rose-300 flex items-center gap-2">
                  <AlertCircle className="w-4 h-4 shrink-0" />
                  <span>{formError}</span>
                </div>
              )}

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label htmlFor="name" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-1.5">
                    Full Name *
                  </label>
                  <input
                    id="name"
                    type="text"
                    required
                    value={formData.name}
                    onChange={e => setFormData({ ...formData, name: e.target.value })}
                    placeholder="Jordan Hayes"
                    className="w-full bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 rounded-xl px-4 py-2.5 text-sm text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-brand-500"
                  />
                </div>

                <div>
                  <label htmlFor="email" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-1.5">
                    Work Email *
                  </label>
                  <input
                    id="email"
                    type="email"
                    required
                    value={formData.email}
                    onChange={e => setFormData({ ...formData, email: e.target.value })}
                    placeholder="analyst@organization.com"
                    className="w-full bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 rounded-xl px-4 py-2.5 text-sm text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-brand-500"
                  />
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <label htmlFor="org" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-1.5">
                    Organization / Company *
                  </label>
                  <input
                    id="org"
                    type="text"
                    required
                    value={formData.organization}
                    onChange={e => setFormData({ ...formData, organization: e.target.value })}
                    placeholder="Media Trust Bureau"
                    className="w-full bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 rounded-xl px-4 py-2.5 text-sm text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-brand-500"
                  />
                </div>

                <div>
                  <label htmlFor="role" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-1.5">
                    Industry Sector
                  </label>
                  <select
                    id="role"
                    value={formData.role}
                    onChange={e => setFormData({ ...formData, role: e.target.value })}
                    className="w-full bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 rounded-xl px-4 py-2.5 text-sm text-slate-900 dark:text-white focus:outline-none focus:ring-2 focus:ring-brand-500"
                  >
                    <option value="Journalism / Newsroom" className="dark:bg-slate-900">Journalism / Newsroom Verification</option>
                    <option value="Financial Services / KYC" className="dark:bg-slate-900">Financial Services / Banking KYC</option>
                    <option value="Trust & Safety / Social Platform" className="dark:bg-slate-900">Trust & Safety / Content Platform</option>
                    <option value="Legal & Forensic Evidence" className="dark:bg-slate-900">Legal & Forensic Expert Witness</option>
                    <option value="Information Security & Defense" className="dark:bg-slate-900">Information Security & Defense</option>
                  </select>
                </div>
              </div>

              <div>
                <label htmlFor="message" className="block text-xs font-semibold text-slate-700 dark:text-slate-300 uppercase tracking-wider mb-1.5">
                  Verification Scope / Technical Inquiry
                </label>
                <textarea
                  id="message"
                  rows={4}
                  value={formData.message}
                  onChange={e => setFormData({ ...formData, message: e.target.value })}
                  placeholder="Describe your media volume, target modalities (video, audio, image), and desired timeline..."
                  className="w-full bg-white dark:bg-white/5 border border-slate-200 dark:border-white/10 rounded-xl px-4 py-2.5 text-sm text-slate-900 dark:text-white placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-brand-500"
                ></textarea>
              </div>

              <div className="pt-2">
                <Button
                  type="submit"
                  variant="primary"
                  size="lg"
                  rightIcon={<Send className="w-4 h-4" />}
                  className="w-full justify-center shadow-md font-semibold"
                >
                  Submit Inquiry
                </Button>
              </div>

              <p className="text-center text-xs text-slate-400 mt-3">
                We sign NDAs before discussing proprietary datasets and technical specifications.
              </p>
            </form>
          )}
        </div>

      </div>
    </div>
  );
};
