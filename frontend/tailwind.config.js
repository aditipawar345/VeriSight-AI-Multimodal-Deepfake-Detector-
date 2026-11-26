/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        brand: {
          50: '#eff6ff',
          100: '#dbeafe',
          200: '#bfdbfe',
          300: '#93c5fd',
          400: '#60a5fa',
          500: '#3b82f6',
          600: '#2563eb', // Primary electric blue (deepfakedetection.io)
          700: '#1d4ed8',
          800: '#1e40af',
          900: '#1e3a8a',
        },
        cyan: {
          neon: '#00e5ff',
          glow: '#0084ff', // Cyber cyan (facia.ai)
        },
        dark: {
          bg: '#070c26',       // Deep midnight navy
          surface: '#0b1338',  // Card dark surface
          elevated: '#111d4d', // Elevated modal / popover
          border: 'rgba(255, 255, 255, 0.08)',
        },
        verdict: {
          authentic: '#16a34a',
          'authentic-bg': '#f0fdf4',
          'authentic-dark': '#22c55e',
          'authentic-dark-bg': 'rgba(34, 197, 94, 0.12)',
          
          uncertain: '#d97706',
          'uncertain-bg': '#fffbeb',
          'uncertain-dark': '#f59e0b',
          'uncertain-dark-bg': 'rgba(245, 158, 11, 0.12)',
          
          manipulated: '#dc2626',
          'manipulated-bg': '#fef2f2',
          'manipulated-dark': '#ef4444',
          'manipulated-dark-bg': 'rgba(239, 68, 68, 0.12)',
        }
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'BlinkMacSystemFont', 'Segoe UI', 'Roboto', 'sans-serif'],
        display: ['Outfit', 'Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        'soft': '0 4px 20px -2px rgba(15, 23, 42, 0.06), 0 2px 6px -1px rgba(15, 23, 42, 0.03)',
        'soft-lg': '0 12px 32px -4px rgba(15, 23, 42, 0.08), 0 4px 12px -2px rgba(15, 23, 42, 0.03)',
        'cyan-glow': '0 0 25px rgba(0, 132, 255, 0.35)',
        'dark-card': '0 10px 30px -10px rgba(0, 0, 0, 0.5), 0 0 1px 1px rgba(255, 255, 255, 0.05)',
      },
      borderRadius: {
        'xl': '12px',
        '2xl': '16px',
        '3xl': '24px',
      },
      animation: {
        'pulse-subtle': 'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'float': 'float 6s ease-in-out infinite',
      },
      keyframes: {
        float: {
          '0%, 100%': { transform: 'translateY(0)' },
          '50%': { transform: 'translateY(-6px)' },
        }
      }
    },
  },
  plugins: [],
};
