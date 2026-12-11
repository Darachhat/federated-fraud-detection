import type { Config } from 'tailwindcss'

export default {
  content: [
    './components/**/*.{js,vue,ts}',
    './layouts/**/*.vue',
    './pages/**/*.vue',
    './plugins/**/*.{js,ts}',
    './app.vue',
    './error.vue'
  ],
  theme: {
    extend: {
      // ── TYPOGRAPHY ──────────────────────────────────────────────────────
      fontFamily: {
        sans:  ['Pretendard', '"Kantumruy Pro"', '"Noto Sans Khmer"', 'Inter', '-apple-system', 'BlinkMacSystemFont', 'sans-serif'],
        serif: ['"Nanum Myeongjo"', 'Georgia', 'serif'],
        mono:  ['"JetBrains Mono"', 'Pretendard', '"Kantumruy Pro"', '"Noto Sans Khmer"', '"Fira Code"', 'Consolas', 'monospace']
      },
      fontSize: {
        // Metadata / label tier — tracked uppercase, 9-11px
        '2xs': ['0.5625rem', { lineHeight: '1', letterSpacing: '0.3em' }],
        'xs':  ['0.6875rem', { lineHeight: '1.2', letterSpacing: '0.2em' }],
        // Display tier — editorial massive scale
        'display-sm': ['clamp(2.5rem, 5vw, 4rem)',   { lineHeight: '0.92', letterSpacing: '-0.03em' }],
        'display':    ['clamp(3.5rem, 7vw, 6rem)',    { lineHeight: '0.90', letterSpacing: '-0.035em' }],
        'display-lg': ['clamp(4.5rem, 9vw, 8.5rem)', { lineHeight: '0.88', letterSpacing: '-0.04em' }],
      },
      // ── EDITORIAL PALETTE ────────────────────────────────────────────────
      colors: {
        // Monochromatic foundation (driven by CSS variables for Light/Dark)
        ink:   'rgb(var(--c-ink) / <alpha-value>)',
        paper: 'rgb(var(--c-paper) / <alpha-value>)',
        // Structural grid lines
        rule: {
          DEFAULT: 'rgb(var(--c-rule) / <alpha-value>)',
          soft:    'rgb(var(--c-rule-soft) / <alpha-value>)',
          light:   'rgb(var(--c-rule-light) / <alpha-value>)'
        },
        // Text tiers
        stone: {
          DEFAULT: 'rgb(var(--c-stone) / <alpha-value>)',
          light:   'rgb(var(--c-stone-light) / <alpha-value>)',
          dark:    'rgb(var(--c-stone-dark) / <alpha-value>)'
        },
        // Card surface
        surface: {
          DEFAULT: 'rgb(var(--c-surface) / <alpha-value>)',
          raised:  'rgb(var(--c-surface-raised) / <alpha-value>)',
          muted:   'rgb(var(--c-surface-muted) / <alpha-value>)'
        },
        // Single accent: electric cobalt (used sparingly on interactive elements only)
        cobalt: {
          DEFAULT: '#0047FF',
          hover:   '#0033CC',
          muted:   '#001F7A',
          dim:     'rgba(0, 71, 255, 0.12)',
          glow:    'rgba(0, 71, 255, 0.25)'
        },
        // Status semantics (desaturated, not neon)
        danger:  { DEFAULT: '#CC2A2A', dim: 'rgba(204, 42, 42, 0.08)', text: 'rgb(var(--c-danger-text) / <alpha-value>)', border: 'rgba(204, 42, 42, 0.25)' },
        success: { DEFAULT: '#1A7A4A', dim: 'rgba(26, 122, 74, 0.08)',  text: 'rgb(var(--c-success-text) / <alpha-value>)', border: 'rgba(26, 122, 74, 0.25)' },
        warn:    { DEFAULT: '#8A6A00', dim: 'rgba(138, 106, 0, 0.08)',  text: 'rgb(var(--c-warn-text) / <alpha-value>)', border: 'rgba(138, 106, 0, 0.25)' }
      },
      // ── SPACING ──────────────────────────────────────────────────────────
      spacing: {
        '18': '4.5rem',
        '22': '5.5rem',
        '26': '6.5rem',
        '30': '7.5rem'
      },
      // ── BORDERS ──────────────────────────────────────────────────────────
      borderWidth: { '0.5': '0.5px' },
      // ── SHADOWS ──────────────────────────────────────────────────────────
      boxShadow: {
        'none':        'none',
        'editorial':   '0 1px 0 #1E1E1E',
        'cobalt-glow': '0 0 0 1px rgba(0,71,255,0.4), 0 0 24px rgba(0,71,255,0.15)',
        'subtle':      '0 2px 8px rgba(0,0,0,0.4)',
      },
      // ── ANIMATION ────────────────────────────────────────────────────────
      animation: {
        'editorial-reveal': 'editorialReveal 0.7s cubic-bezier(0.19,1,0.22,1) both',
        'editorial-up':     'editorialUp 0.6s cubic-bezier(0.19,1,0.22,1) both',
        'status-pulse':     'statusPulse 2s ease-in-out infinite',
        'spin-slow':        'spin 1.5s linear infinite',
        'travel':           'travelRight 1.1s linear infinite',
        'stagger-1':        'editorialReveal 0.7s 0.1s cubic-bezier(0.19,1,0.22,1) both',
        'stagger-2':        'editorialReveal 0.7s 0.2s cubic-bezier(0.19,1,0.22,1) both',
        'stagger-3':        'editorialReveal 0.7s 0.35s cubic-bezier(0.19,1,0.22,1) both',
      },
      keyframes: {
        editorialReveal: {
          '0%':   { opacity: '0', transform: 'translateY(32px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' }
        },
        editorialUp: {
          '0%':   { opacity: '0', transform: 'translateY(16px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' }
        },
        statusPulse: {
          '0%, 100%': { opacity: '1' },
          '50%':       { opacity: '0.3' }
        },
        travelRight: {
          '0%':   { left: '0%',              opacity: '0' },
          '10%':  { opacity: '1' },
          '90%':  { opacity: '1' },
          '100%': { left: 'calc(100% - 8px)', opacity: '0' }
        }
      }
    }
  },
  plugins: []
} satisfies Config
