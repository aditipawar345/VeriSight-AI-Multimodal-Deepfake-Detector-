import React from 'react';
import { Hero } from '../components/home/Hero';
import { ThreatSection } from '../components/home/ThreatSection';
import { HowItWorks } from '../components/home/HowItWorks';
import { DetectionTypes } from '../components/home/DetectionTypes';
import { FAQAccordion } from '../components/common/FAQAccordion';
import { Link } from 'react-router-dom';
import { ArrowRight, CheckCircle2 } from 'lucide-react';
import { Button } from '../components/common/Button';

interface HomePageProps {
  onOpenDemo?: () => void;
  onOpenAuth?: (mode: 'signin' | 'signup') => void;
}

export const HomePage: React.FC<HomePageProps> = ({ onOpenDemo, onOpenAuth }) => {
  return (
    <div className="flex flex-col min-h-screen">
      {/* 1. Hero Section */}
      <Hero />

      {/* 2. Threat Landscape */}
      <ThreatSection />

      {/* 3. How It Works Pipeline */}
      <HowItWorks />

      {/* 4. Detection Types */}
      <DetectionTypes />

      {/* 5. FAQ Accordion */}
      <section className="py-20 bg-white dark:bg-dark-bg transition-colors">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <FAQAccordion />
        </div>
      </section>

      {/* 7. Final Call to Action */}
      <section className="py-20 bg-gradient-to-b from-slate-50 to-white dark:from-dark-surface/60 dark:to-dark-bg border-t border-slate-200/80 dark:border-white/10 transition-colors">
        <div className="max-w-5xl mx-auto px-4 sm:px-6 lg:px-8 text-center">
          <h2 className="text-3xl sm:text-5xl font-extrabold font-display text-slate-900 dark:text-white tracking-tight">
            Media Assessment
          </h2>

          <p className="mt-4 text-base sm:text-lg text-slate-600 dark:text-slate-400 max-w-2xl mx-auto leading-relaxed">
            Submit video media to evaluate potential synthetic indicators through our local multimodal pipeline.
          </p>

          <div className="mt-8 flex items-center justify-center gap-4">
            <Link to="/detect" className="w-full sm:w-auto">
              <Button
                variant="primary"
                size="lg"
                rightIcon={<ArrowRight className="w-5 h-5" />}
                className="w-full sm:w-auto shadow-lg shadow-brand-500/25 text-base font-semibold"
              >
                Go to Assessment
              </Button>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
};
