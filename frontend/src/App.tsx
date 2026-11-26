import React, { useState, useEffect } from 'react';
import { BrowserRouter, Routes, Route, useLocation } from 'react-router-dom';
import { ThemeProvider } from './theme/ThemeContext';
import { Navbar } from './components/common/Navbar';
import { Footer } from './components/common/Footer';
import { AuthModal } from './components/common/AuthModal';

// Pages
import { HomePage } from './pages/HomePage';
import { DetectPage } from './pages/DetectPage';
import { ResultsPage } from './pages/ResultsPage';
import { FeaturesPage } from './pages/FeaturesPage';
import { AboutPage } from './pages/AboutPage';
import { AuthPage } from './pages/AuthPage';

// Scroll to top on navigation component
function ScrollToTop() {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return null;
}

export function App() {
  const [authModalOpen, setAuthModalOpen] = useState(false);
  const [authModalMode, setAuthModalMode] = useState<'signin' | 'signup'>('signin');

  const handleOpenAuth = (mode: 'signin' | 'signup') => {
    setAuthModalMode(mode);
    setAuthModalOpen(true);
  };

  const handleOpenDemo = () => {
    // Navigate to about contact section or open modal
    const contactElem = document.getElementById('contact');
    if (contactElem) {
      contactElem.scrollIntoView({ behavior: 'smooth' });
    } else {
      window.location.href = '/about#contact';
    }
  };

  return (
    <ThemeProvider>
      <BrowserRouter>
        <ScrollToTop />
        <div className="flex flex-col min-h-screen bg-white text-slate-900 dark:bg-dark-bg dark:text-slate-100 transition-colors">
          <Navbar 
            onOpenAuth={handleOpenAuth} 
            onOpenDemo={handleOpenDemo} 
          />

          <main className="flex-grow">
            <Routes>
              <Route path="/" element={<HomePage onOpenDemo={handleOpenDemo} onOpenAuth={handleOpenAuth} />} />
              <Route path="/detect" element={<DetectPage />} />
              <Route path="/results/:id" element={<ResultsPage />} />
              <Route path="/features" element={<FeaturesPage />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="/contact" element={<AboutPage />} />
              <Route path="/auth" element={<AuthPage />} />
              {/* Fallback route */}
              <Route path="*" element={<HomePage onOpenDemo={handleOpenDemo} onOpenAuth={handleOpenAuth} />} />
            </Routes>
          </main>

          <Footer />

          {/* Global Auth Modal */}
          <AuthModal
            isOpen={authModalOpen}
            onClose={() => setAuthModalOpen(false)}
            initialMode={authModalMode}
          />
        </div>
      </BrowserRouter>
    </ThemeProvider>
  );
}

export default App;
