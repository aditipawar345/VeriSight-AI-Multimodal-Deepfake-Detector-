import React from 'react';
import { Link } from 'react-router-dom';
import { ShieldCheck, Lock, ExternalLink, Github, Twitter, Linkedin, Mail, CheckCircle2 } from 'lucide-react';
import { Logo } from './Logo';

export const Footer: React.FC = () => {
  return (
    <footer className="bg-slate-900 text-slate-400 dark:bg-[#040718] dark:border-t dark:border-white/10 pt-16 pb-12 transition-colors">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        
        {/* Top Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-5 gap-10 pb-12 border-b border-slate-800 dark:border-white/10">
          
          {/* Brand Column */}
          <div className="lg:col-span-2 space-y-4">
            <Link to="/" className="flex items-center gap-2.5">
              <Logo size="md" showText={false} />
              <span className="font-display font-extrabold text-xl text-white tracking-tight">
                VeriSight <span className="text-cyan-400 font-black">AI</span>
              </span>
            </Link>
            
            <p className="text-sm text-slate-400 max-w-sm leading-relaxed">
              Multi-modal forensic analysis platform for newsrooms, trust & safety reviewers, and media analysts.
            </p>

            {/* Newsletter */}
            <div className="pt-2">
              <div className="text-xs font-semibold text-slate-300 uppercase tracking-wider mb-2">
                Stay updated on AI threat intelligence
              </div>
              <form onSubmit={(e) => { e.preventDefault(); alert('Subscribed to VeriSight AI Forensic Dispatch.'); }} className="flex gap-2 max-w-sm">
                <input
                  type="email"
                  required
                  placeholder="analyst@organization.com"
                  className="bg-slate-800 dark:bg-white/5 border border-slate-700 dark:border-white/10 rounded-xl px-3.5 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:ring-2 focus:ring-brand-500 w-full"
                />
                <button
                  type="submit"
                  className="bg-brand-600 hover:bg-brand-500 text-white text-xs font-semibold px-4 py-2 rounded-xl transition-colors shrink-0"
                >
                  Join
                </button>
              </form>
            </div>
          </div>

          {/* Forensic Tools */}
          <div>
            <h4 className="text-sm font-semibold text-white uppercase tracking-wider mb-4">
              Detection Engines
            </h4>
            <ul className="space-y-2.5 text-sm">
              <li>
                <Link to="/detect?type=video" className="hover:text-white transition-colors">
                  Video Deepfake Scanner
                </Link>
              </li>
              <li>
                <Link to="/detect?type=image" className="hover:text-white transition-colors">
                  AI Image & Portrait Checker
                </Link>
              </li>
              <li>
                <Link to="/detect?type=audio" className="hover:text-white transition-colors">
                  Voice Clone & Speech Analyzer
                </Link>
              </li>
              <li>
                <Link to="/detect" className="hover:text-white transition-colors">
                  Multi-Modal Batch Queue
                </Link>
              </li>
              <li>
                <Link to="/features#api" className="hover:text-white transition-colors">
                  REST Forensic API v1
                </Link>
              </li>
            </ul>
          </div>

          {/* Solutions & Use Cases */}
          <div>
            <h4 className="text-sm font-semibold text-white uppercase tracking-wider mb-4">
              Solutions
            </h4>
            <ul className="space-y-2.5 text-sm">
              <li>
                <Link to="/features#newsrooms" className="hover:text-white transition-colors">
                  Journalism & News Verification
                </Link>
              </li>
              <li>
                <Link to="/features#finance" className="hover:text-white transition-colors">
                  Financial KYC & Anti-Fraud
                </Link>
              </li>
              <li>
                <Link to="/features#social" className="hover:text-white transition-colors">
                  Social Platforms & Moderation
                </Link>
              </li>
              <li>
                <Link to="/features" className="hover:text-white transition-colors">
                  Synthetic Media Analysis
                </Link>
              </li>
            </ul>
          </div>

          {/* Company & Trust */}
          <div>
            <h4 className="text-sm font-semibold text-white uppercase tracking-wider mb-4">
              Trust & Rigor
            </h4>
            <ul className="space-y-2.5 text-sm">
              <li>
                <Link to="/about" className="hover:text-white transition-colors">
                  About VeriSight AI
                </Link>
              </li>
              <li>
                <Link to="/about#methodology" className="hover:text-white transition-colors">
                  Evaluation Methodology
                </Link>
              </li>
              <li>
                <Link to="/about#claims" className="hover:text-white transition-colors">
                  Claims Ledger & Limits
                </Link>
              </li>
              <li>
                <Link to="/about#privacy" className="hover:text-white transition-colors">
                  Privacy Notice
                </Link>
              </li>
              <li>
                <Link to="/contact" className="hover:text-white transition-colors">
                  Forensic Consultation
                </Link>
              </li>
            </ul>
          </div>

        </div>

        {/* Mandatory Research / Scope Disclaimer */}
        <div className="py-6 border-b border-slate-800 dark:border-white/10 text-xs text-slate-500 leading-relaxed">
          <div className="flex items-start gap-2">
            <Lock className="w-4 h-4 text-brand-500 shrink-0 mt-0.5" />
            <p>
              <strong className="text-slate-400">Forensic Scope & Standing Protocol:</strong> This platform is designed as an investigative triage aid to assist human decision makers. Output metrics indicate statistical feature similarity to known manipulation patterns and do not constitute absolute legal certification of ground truth. Unchecked modalities include image-only edits outside facial landmarks and media without visible speaking faces.
            </p>
          </div>
        </div>

        {/* Bottom Bar */}
        <div className="pt-8 flex flex-col sm:flex-row items-center justify-between gap-4 text-xs text-slate-500">
          <div>
            &copy; {new Date().getFullYear()} VeriSight AI Technologies Inc. All rights reserved.
          </div>
          
          <div className="flex items-center gap-6">
            <a href="#terms" className="hover:text-slate-400 transition-colors">Terms of Service</a>
            <a href="#privacy" className="hover:text-slate-400 transition-colors">Privacy Notice</a>
            <a href="#security" className="hover:text-slate-400 transition-colors">Security Whitepaper</a>
            <a href="#status" className="hover:text-slate-400 transition-colors flex items-center gap-1.5">
              <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse"></span>
              All Systems Operational
            </a>
          </div>

          {/* Social Icons */}
          <div className="flex items-center gap-4 text-slate-400">
            <a href="https://github.com" target="_blank" rel="noreferrer" className="hover:text-white transition-colors" aria-label="GitHub">
              <Github className="w-4 h-4" />
            </a>
            <a href="https://twitter.com" target="_blank" rel="noreferrer" className="hover:text-white transition-colors" aria-label="Twitter">
              <Twitter className="w-4 h-4" />
            </a>
            <a href="https://linkedin.com" target="_blank" rel="noreferrer" className="hover:text-white transition-colors" aria-label="LinkedIn">
              <Linkedin className="w-4 h-4" />
            </a>
          </div>
        </div>

      </div>
    </footer>
  );
};
