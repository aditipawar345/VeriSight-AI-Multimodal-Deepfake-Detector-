import React, { useState, useEffect, useRef } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { 
  ShieldCheck, 
  ChevronDown, 
  Video, 
  Image as ImageIcon, 
  Mic, 
  Sun, 
  Moon, 
  Menu, 
  X, 
  FileText, 
  CheckCircle2, 
  Zap,
  ArrowRight,
  ExternalLink,
  Lock
} from 'lucide-react';
import { useTheme } from '../../theme/ThemeContext';
import { Button } from './Button';
import { Logo } from './Logo';

interface NavbarProps {
  onOpenAuth?: (mode: 'signin' | 'signup') => void;
  onOpenDemo?: () => void;
}

export const Navbar: React.FC<NavbarProps> = ({ onOpenAuth, onOpenDemo }) => {
  const { theme, toggleTheme } = useTheme();
  const location = useLocation();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [toolsDropdownOpen, setToolsDropdownOpen] = useState(false);
  const [solutionsDropdownOpen, setSolutionsDropdownOpen] = useState(false);
  const [scrolled, setScrolled] = useState(false);

  const toolsRef = useRef<HTMLDivElement>(null);
  const solutionsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const handleScroll = () => {
      setScrolled(window.scrollY > 15);
    };
    window.addEventListener('scroll', handleScroll);
    return () => window.removeEventListener('scroll', handleScroll);
  }, []);

  // Close menus on route change
  useEffect(() => {
    setMobileMenuOpen(false);
    setToolsDropdownOpen(false);
    setSolutionsDropdownOpen(false);
  }, [location.pathname]);

  // Click outside listener for dropdowns
  useEffect(() => {
    const handleClickOutside = (e: MouseEvent) => {
      if (toolsRef.current && !toolsRef.current.contains(e.target as Node)) {
        setToolsDropdownOpen(false);
      }
      if (solutionsRef.current && !solutionsRef.current.contains(e.target as Node)) {
        setSolutionsDropdownOpen(false);
      }
    };
    document.addEventListener('mousedown', handleClickOutside);
    return () => document.removeEventListener('mousedown', handleClickOutside);
  }, []);

  const isActive = (path: string) => location.pathname === path;

  return (
    <header 
      className={`sticky top-0 z-50 w-full transition-all duration-200 ${
        scrolled 
          ? 'glass-panel shadow-soft border-b border-slate-200/80 dark:border-white/10 py-3' 
          : 'bg-white/80 dark:bg-dark-bg/80 backdrop-blur-md border-b border-transparent py-4'
      }`}
    >
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between">
          
          {/* Logo / Branding */}
          <Link to="/" className="flex items-center gap-2 group focus:outline-none focus:ring-2 focus:ring-brand-500 rounded-lg p-1">
            <Logo size="md" showText={false} />
            <div className="flex items-center gap-2">
              <span className="font-display font-black text-xl tracking-tight text-slate-900 dark:text-white">
                VeriSight <span className="text-cyan-500">AI</span>
              </span>
              <span className="text-[10px] uppercase tracking-wider font-mono font-bold px-1.5 py-0.5 rounded bg-cyan-50 text-cyan-700 dark:bg-cyan-950/80 dark:text-cyan-300 border border-cyan-200 dark:border-cyan-800/60">
                v1.0
              </span>
            </div>
          </Link>

          {/* Desktop Navigation Links & Mega Menus */}
          <nav className="hidden lg:flex items-center gap-1">
            <Link
              to="/"
              className={`px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                isActive('/') 
                  ? 'text-brand-600 dark:text-cyan-400 bg-brand-50 dark:bg-white/5' 
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white hover:bg-slate-50 dark:hover:bg-white/5'
              }`}
            >
              Home
            </Link>

            {/* Tools Mega-Menu (Facia / deepfakedetection.io style) */}
            <div className="relative" ref={toolsRef}>
              <button
                onClick={() => {
                  setToolsDropdownOpen(!toolsDropdownOpen);
                  setSolutionsDropdownOpen(false);
                }}
                className={`px-3 py-2 rounded-lg text-sm font-medium transition-colors inline-flex items-center gap-1 ${
                  toolsDropdownOpen || location.pathname.startsWith('/detect')
                    ? 'text-brand-600 dark:text-cyan-400 bg-brand-50 dark:bg-white/5'
                    : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white hover:bg-slate-50 dark:hover:bg-white/5'
                }`}
                aria-expanded={toolsDropdownOpen}
              >
                Tools
                <ChevronDown className={`w-4 h-4 transition-transform duration-200 ${toolsDropdownOpen ? 'rotate-180' : ''}`} />
              </button>

              {toolsDropdownOpen && (
                <div className="absolute top-full left-0 mt-2 w-96 rounded-2xl glass-panel shadow-soft-lg border border-slate-200 dark:border-white/10 p-3 z-50 animate-in fade-in slide-in-from-top-2 duration-150">
                  <div className="text-xs font-semibold text-slate-400 dark:text-slate-500 uppercase tracking-wider px-3 py-1">
                    Multimodal Forensic Engines
                  </div>
                  <div className="mt-1 space-y-1">
                    <Link
                      to="/detect?type=video"
                      className="flex items-start gap-3 p-3 rounded-xl hover:bg-slate-50 dark:hover:bg-white/5 transition-colors group"
                    >
                      <div className="p-2 rounded-lg bg-blue-50 text-brand-600 dark:bg-blue-950/60 dark:text-cyan-400 shrink-0 group-hover:scale-105 transition-transform">
                        <Video className="w-5 h-5" />
                      </div>
                      <div>
                        <div className="text-sm font-semibold text-slate-900 dark:text-white flex items-center gap-1.5">
                          Video Detection
                          <span className="text-[10px] bg-emerald-100 text-emerald-800 dark:bg-emerald-950/60 dark:text-emerald-300 px-1.5 py-0.2 rounded font-medium">Core</span>
                        </div>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                          Face-swap, lip-sync jitter, landmark kinematics & temporal artifact scoring.
                        </p>
                      </div>
                    </Link>

                    <Link
                      to="/detect?type=image"
                      className="flex items-start gap-3 p-3 rounded-xl hover:bg-slate-50 dark:hover:bg-white/5 transition-colors group"
                    >
                      <div className="p-2 rounded-lg bg-indigo-50 text-indigo-600 dark:bg-indigo-950/60 dark:text-indigo-400 shrink-0 group-hover:scale-105 transition-transform">
                        <ImageIcon className="w-5 h-5" />
                      </div>
                      <div>
                        <div className="text-sm font-semibold text-slate-900 dark:text-white">
                          Image & Portrait Authenticity
                        </div>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                          Diffusion generator signatures, corneal glint symmetry & boundary noise.
                        </p>
                      </div>
                    </Link>

                    <Link
                      to="/detect?type=audio"
                      className="flex items-start gap-3 p-3 rounded-xl hover:bg-slate-50 dark:hover:bg-white/5 transition-colors group"
                    >
                      <div className="p-2 rounded-lg bg-purple-50 text-purple-600 dark:bg-purple-950/60 dark:text-purple-400 shrink-0 group-hover:scale-105 transition-transform">
                        <Mic className="w-5 h-5" />
                      </div>
                      <div>
                        <div className="text-sm font-semibold text-slate-900 dark:text-white">
                          Voice Clone & Audio Forensics
                        </div>
                        <p className="text-xs text-slate-500 dark:text-slate-400 mt-0.5">
                          Acoustic MFCC spectral flux, breath cadence & synthetic harmonic gap detection.
                        </p>
                      </div>
                    </Link>
                  </div>
                  
                  <div className="mt-2 pt-2 border-t border-slate-100 dark:border-white/5 px-2 flex justify-between items-center text-xs">
                    <span className="text-slate-400">All tools operate at 0.50 frozen threshold</span>
                    <Link to="/detect" className="text-brand-600 dark:text-cyan-400 font-medium hover:underline inline-flex items-center gap-1">
                      Open Web Scanner <ArrowRight className="w-3 h-3" />
                    </Link>
                  </div>
                </div>
              )}
            </div>

            <Link
              to="/features"
              className={`px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                isActive('/features')
                  ? 'text-brand-600 dark:text-cyan-400 bg-brand-50 dark:bg-white/5'
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white hover:bg-slate-50 dark:hover:bg-white/5'
              }`}
            >
              Features
            </Link>

            <Link
              to="/about"
              className={`px-3 py-2 rounded-lg text-sm font-medium transition-colors ${
                isActive('/about')
                  ? 'text-brand-600 dark:text-cyan-400 bg-brand-50 dark:bg-white/5'
                  : 'text-slate-600 dark:text-slate-300 hover:text-slate-900 dark:hover:text-white hover:bg-slate-50 dark:hover:bg-white/5'
              }`}
            >
              About
            </Link>
          </nav>

          {/* Right Action Cluster: Theme Toggle, Sign In, Try Now */}
          <div className="hidden lg:flex items-center gap-3">
            {/* Theme Toggle */}
            <button
              onClick={toggleTheme}
              className="p-2 rounded-xl text-slate-500 hover:text-slate-800 dark:text-slate-400 dark:hover:text-white hover:bg-slate-100 dark:hover:bg-white/5 transition-colors focus:outline-none focus:ring-2 focus:ring-brand-500"
              title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="w-5 h-5 text-amber-400" /> : <Moon className="w-5 h-5 text-slate-700" />}
            </button>

            {/* Sign In */}
            <button
              onClick={() => onOpenAuth ? onOpenAuth('signin') : null}
              className="px-3 py-2 text-sm font-medium text-slate-700 dark:text-slate-200 hover:text-brand-600 dark:hover:text-cyan-400 transition-colors"
            >
              Sign In
            </button>

            {/* Primary CTA: Try Now */}
            <Link to="/detect">
              <Button
                variant="primary"
                size="sm"
                rightIcon={<ArrowRight className="w-4 h-4" />}
                className="shadow-md"
              >
                Launch Assessment
              </Button>
            </Link>
          </div>

          {/* Mobile Menu & Theme Toggle */}
          <div className="flex items-center gap-2 lg:hidden">
            <button
              onClick={toggleTheme}
              className="p-2 rounded-lg text-slate-600 dark:text-slate-300 hover:bg-slate-100 dark:hover:bg-white/5"
              aria-label="Toggle theme"
            >
              {theme === 'dark' ? <Sun className="w-5 h-5 text-amber-400" /> : <Moon className="w-5 h-5" />}
            </button>

            <button
              onClick={() => setMobileMenuOpen(!mobileMenuOpen)}
              className="p-2 rounded-lg text-slate-700 dark:text-slate-200 hover:bg-slate-100 dark:hover:bg-white/5 focus:outline-none focus:ring-2 focus:ring-brand-500"
              aria-label="Open mobile menu"
            >
              {mobileMenuOpen ? <X className="w-6 h-6" /> : <Menu className="w-6 h-6" />}
            </button>
          </div>

        </div>
      </div>

      {/* Mobile Slide-Out Drawer (Responsive for 375px) */}
      {mobileMenuOpen && (
        <div className="lg:hidden fixed inset-0 top-[65px] z-50 bg-white/95 dark:bg-dark-bg/95 backdrop-blur-xl border-t border-slate-200 dark:border-white/10 px-6 py-6 overflow-y-auto animate-in slide-in-from-right duration-200">
          <div className="flex flex-col space-y-4">
            
            <Link
              to="/"
              className={`px-3 py-2.5 rounded-xl font-medium text-base ${
                isActive('/') ? 'bg-brand-50 dark:bg-white/10 text-brand-600 dark:text-cyan-400' : 'text-slate-800 dark:text-slate-200'
              }`}
            >
              Home
            </Link>

            {/* Mobile Tools Section */}
            <div className="border-t border-b border-slate-100 dark:border-white/10 py-3 space-y-2">
              <div className="text-xs font-semibold text-slate-400 uppercase tracking-wider px-3">
                Forensic Tools
              </div>
              <Link
                to="/detect?type=video"
                className="flex items-center gap-3 px-3 py-2 rounded-xl text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-white/5"
              >
                <Video className="w-5 h-5 text-brand-600 dark:text-cyan-400" />
                <div>
                  <div className="text-sm font-medium">Video Deepfake Scanner</div>
                  <div className="text-xs text-slate-400">Lip-sync, landmarks & frame jitter</div>
                </div>
              </Link>
              <Link
                to="/detect?type=image"
                className="flex items-center gap-3 px-3 py-2 rounded-xl text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-white/5"
              >
                <ImageIcon className="w-5 h-5 text-indigo-500" />
                <div>
                  <div className="text-sm font-medium">AI Image & Face Detector</div>
                  <div className="text-xs text-slate-400">Generative diffusion & artifact detection</div>
                </div>
              </Link>
              <Link
                to="/detect?type=audio"
                className="flex items-center gap-3 px-3 py-2 rounded-xl text-slate-800 dark:text-slate-200 hover:bg-slate-50 dark:hover:bg-white/5"
              >
                <Mic className="w-5 h-5 text-purple-500" />
                <div>
                  <div className="text-sm font-medium">Voice Clone Checker</div>
                  <div className="text-xs text-slate-400">Synthetic speech & MFCC analysis</div>
                </div>
              </Link>
            </div>

            <Link
              to="/features"
              className={`px-3 py-2.5 rounded-xl font-medium text-base ${
                isActive('/features') ? 'bg-brand-50 dark:bg-white/10 text-brand-600 dark:text-cyan-400' : 'text-slate-800 dark:text-slate-200'
              }`}
            >
              Platform Features
            </Link>

            <Link
              to="/about"
              className={`px-3 py-2.5 rounded-xl font-medium text-base ${
                isActive('/about') ? 'bg-brand-50 dark:bg-white/10 text-brand-600 dark:text-cyan-400' : 'text-slate-800 dark:text-slate-200'
              }`}
            >
              About & Methodology
            </Link>

            {/* Mobile Actions */}
            <div className="pt-4 flex flex-col gap-3">
              <Link to="/detect" className="w-full">
                <Button variant="primary" size="lg" className="w-full justify-center">
                  Launch Assessment
                </Button>
              </Link>

              <button
                onClick={() => {
                  setMobileMenuOpen(false);
                  if (onOpenAuth) onOpenAuth('signin');
                }}
                className="py-3 text-center text-sm font-medium text-slate-600 dark:text-slate-300 hover:text-brand-600"
              >
                Sign In to Account
              </button>
            </div>

          </div>
        </div>
      )}
    </header>
  );
};
