<template>
  <div class="min-h-screen w-full overflow-x-hidden bg-ink text-paper font-sans">
    <NuxtPage />
  </div>
</template>

<style>
@import 'lenis/dist/lenis.css';

/* ── RESET & BASE ────────────────────────────────────────────────────────── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  color-scheme: light;
  --c-ink: 255 255 255;
  --c-paper: 15 23 42;
  --c-surface: 248 250 252;
  --c-surface-raised: 241 245 249;
  --c-surface-muted: 244 244 245;
  --c-rule: 226 232 240;
  --c-rule-soft: 203 213 225;
  --c-rule-light: 148 163 184;
  --c-stone: 71 85 105;
  --c-stone-light: 51 65 85;
  --c-stone-dark: 100 116 139;
  --c-danger-text: 185 28 28;
  --c-success-text: 21 128 61;
  --c-warn-text: 161 98 7;
  --c-cobalt-text: 0 71 255;
}

html.dark {
  color-scheme: dark;
  --c-ink: 11 11 11;
  --c-paper: 255 255 255;
  --c-surface: 17 17 17;
  --c-surface-raised: 22 22 22;
  --c-surface-muted: 14 14 14;
  --c-rule: 30 30 30;
  --c-rule-soft: 42 42 42;
  --c-rule-light: 58 58 58;
  --c-stone: 107 107 107;
  --c-stone-light: 138 138 138;
  --c-stone-dark: 61 61 61;
  --c-danger-text: 224 80 80;
  --c-success-text: 61 184 122;
  --c-warn-text: 201 162 39;
  --c-cobalt-text: 91 141 255;
}

html {
  scroll-behavior: smooth;
  -webkit-text-size-adjust: 100%;
  overflow-x: hidden;
  width: 100%;
}

body {
  background-color: rgb(var(--c-ink));
  color: rgb(var(--c-paper));
  transition: background-color 0.25s ease, color 0.25s ease;
  font-family: 'Pretendard', 'Kantumruy Pro', 'Noto Sans Khmer', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  font-feature-settings: 'kern' 1, 'liga' 1, 'calt' 1;
  overflow-x: hidden;
  width: 100%;
  min-width: 0;
}

/* ── SCROLLBAR: editorial hairline ─────────────────────────────────────── */
::-webkit-scrollbar { width: 2px; height: 2px; }
::-webkit-scrollbar-track { background: rgb(var(--c-ink)); }
::-webkit-scrollbar-thumb { background: rgb(var(--c-rule)); }
::-webkit-scrollbar-thumb:hover { background: #0047FF; }

/* ── PAGE TRANSITION ────────────────────────────────────────────────────── */
.fade-enter-active, .fade-leave-active { transition: opacity 0.25s ease; }
.fade-enter-from, .fade-leave-to { opacity: 0; }

/* ── EDITORIAL LAYOUT PRIMITIVES ────────────────────────────────────────── */

/* Structural 1px rule borders — the grid framework */
.e-rule          { border-color: rgb(var(--c-rule)); }
.e-rule-soft     { border-color: rgb(var(--c-rule-soft)); }
.e-rule-light    { border-color: rgb(var(--c-rule-light)); }

/* Metadata label — 11px uppercase tracked */
.e-label {
  font-size: 0.6875rem;    /* 11px */
  font-weight: 500;
  letter-spacing: 0.22em;
  text-transform: uppercase;
  color: rgb(var(--c-stone));
  line-height: 1.2;
}

/* Display heading — massive editorial scale */
.e-display {
  font-size: clamp(3.25rem, 7.5vw, 7.5rem);
  font-weight: 900;
  line-height: 0.95;
  letter-spacing: -0.035em;
  text-transform: uppercase;
}

/* ── KHMER (KM) TYPOGRAPHY OVERRIDES ────────────────────────────────────── */
/* Prevents vertical clipping of stacked consonants and vowel diacritics */
html[lang="km"] {
  font-family: 'Kantumruy Pro', 'Noto Sans Khmer', 'Pretendard', sans-serif;
}

html[lang="km"] body {
  font-family: 'Kantumruy Pro', 'Noto Sans Khmer', 'Pretendard', sans-serif;
  line-height: 1.6;
}

html[lang="km"] .e-display {
  font-size: clamp(2.25rem, 5.5vw, 5.25rem);
  line-height: 1.25;
  letter-spacing: 0;
  text-transform: none;
  font-weight: 700;
}

html[lang="km"] .e-label {
  letter-spacing: 0.05em;
  line-height: 1.5;
  text-transform: none;
  font-size: 0.75rem;
}

html[lang="km"] .e-heading {
  line-height: 1.35;
  letter-spacing: 0;
}

html[lang="km"] .e-btn {
  letter-spacing: 0;
  line-height: 1.45;
  font-size: 0.875rem;
}

html[lang="km"] p,
html[lang="km"] span,
html[lang="km"] strong {
  line-height: 1.65;
}

html[lang="km"] .font-mono {
  font-family: 'JetBrains Mono', 'Kantumruy Pro', 'Noto Sans Khmer', monospace;
  letter-spacing: 0.02em;
  line-height: 1.55;
}

/* ── KOREAN (KO) TYPOGRAPHY OVERRIDES ───────────────────────────────────── */
html[lang="ko"] body {
  font-family: 'Pretendard', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

html[lang="ko"] .font-mono {
  font-family: 'JetBrains Mono', 'Pretendard', monospace;
}

html[lang="ko"] .e-display {
  font-size: clamp(2.75rem, 6.5vw, 6.5rem);
  line-height: 1.05;
  letter-spacing: -0.02em;
}

html[lang="ko"] .e-label {
  letter-spacing: 0.12em;
  line-height: 1.3;
}

/* Sub-display — section titles */
.e-heading {
  font-size: clamp(1.25rem, 2.5vw, 2rem);
  font-weight: 700;
  line-height: 1.05;
  letter-spacing: -0.02em;
}

/* Data number — large mono metric display */
.e-num-xl {
  font-family: 'JetBrains Mono', monospace;
  font-size: clamp(2.5rem, 5vw, 4.5rem);
  font-weight: 700;
  line-height: 1;
  letter-spacing: -0.04em;
}
.e-num-lg {
  font-family: 'JetBrains Mono', monospace;
  font-size: clamp(1.75rem, 3vw, 3rem);
  font-weight: 700;
  line-height: 1;
  letter-spacing: -0.03em;
}
.e-num-md {
  font-family: 'JetBrains Mono', monospace;
  font-size: 1.25rem;
  font-weight: 600;
  line-height: 1;
  letter-spacing: -0.02em;
}

/* ── EDITORIAL BUTTON SYSTEM (M3 anatomy, Korean-editorial aesthetics) ──── */

/* Container: sharp edges (2px radius), dynamic inline-flex width */
.e-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.5rem;
  padding: 0.6875rem 1.375rem;   /* 11px 22px */
  font-size: 0.8125rem;           /* 13px */
  font-weight: 500;
  letter-spacing: 0.03em;
  line-height: 1;
  border-radius: 2px;
  border: 1px solid transparent;
  cursor: pointer;
  transition: background-color 120ms ease, border-color 120ms ease, color 120ms ease, opacity 120ms ease;
  white-space: nowrap;
  user-select: none;
  position: relative;
  overflow: hidden;
  touch-action: manipulation;
  min-height: 42px;
}
.e-btn:disabled { opacity: 0.35; cursor: not-allowed; pointer-events: none; }

/* Filled — Primary action (cobalt fill) */
.e-btn-filled {
  background-color: #0047FF;
  color: #FFFFFF;
  border-color: #0047FF;
}
.e-btn-filled:not(:disabled):hover {
  background-color: #0033CC;
  border-color: #0033CC;
}

/* Tonal — Secondary action (cobalt outline, transparent fill) */
.e-btn-tonal {
  background-color: transparent;
  color: #6B6B6B;
  border-color: #2A2A2A;
}
.e-btn-tonal:not(:disabled):hover {
  border-color: #0047FF;
  color: #0047FF;
}
/* Active state — when step 1 is done and step 2 is available */
.e-btn-tonal.e-btn-tonal--active {
  border-color: #0047FF;
  color: #0047FF;
}
.e-btn-tonal.e-btn-tonal--done {
  border-color: #1A7A4A;
  color: #3DB87A;
}

/* ── EDITORIAL BUTTON HOOK ANIMATIONS ──────────────────────────────────── */

/* Primary Button Attention Hook (Pulsing cobalt aura) */
.e-btn-hook-primary {
  position: relative;
  animation: hookPulsePrimary 2.4s ease-in-out infinite;
}
@keyframes hookPulsePrimary {
  0%, 100% {
    box-shadow: 0 0 0 0 rgba(0, 71, 255, 0), 0 0 0 0 rgba(0, 71, 255, 0);
  }
  50% {
    box-shadow: 0 0 0 3px rgba(0, 71, 255, 0.4), 0 0 20px rgba(0, 71, 255, 0.35);
  }
}

/* Secondary/Federate Button Attention Hook (Active Step 2) */
.e-btn-hook-secondary {
  position: relative;
  animation: hookPulseSecondary 2.4s ease-in-out infinite;
}
@keyframes hookPulseSecondary {
  0%, 100% {
    box-shadow: 0 0 0 0 rgba(0, 71, 255, 0);
    border-color: #0047FF;
  }
  50% {
    box-shadow: 0 0 0 3px rgba(0, 71, 255, 0.35), 0 0 22px rgba(0, 71, 255, 0.35);
    background-color: rgba(0, 71, 255, 0.12);
    border-color: #0047FF;
  }
}

/* Radar Ping Beacon Ring */
.e-beacon-ring {
  position: absolute;
  inset: -3px;
  border-radius: 4px;
  border: 1.5px solid #0047FF;
  animation: beaconPing 2.4s cubic-bezier(0.1, 0.8, 0.2, 1) infinite;
  pointer-events: none;
}
@keyframes beaconPing {
  0% {
    transform: scale(0.98);
    opacity: 0.9;
  }
  70%, 100% {
    transform: scale(1.08);
    opacity: 0;
  }
}

/* Attention Prompt Arrow Bobbing */
.e-prompt-bob {
  animation: promptBob 1.6s ease-in-out infinite;
}
@keyframes promptBob {
  0%, 100% { transform: translateX(0); }
  50%       { transform: translateX(4px); }
}

/* ── STATUS ANIMATIONS ──────────────────────────────────────────────────── */
.status-dot {
  animation: statusPulse 2s ease-in-out infinite;
}
@keyframes statusPulse {
  0%, 100% { opacity: 1; }
  50%       { opacity: 0.2; }
}

/* Travel dot (federation animation) */
.travel-dot {
  position: absolute;
  animation: travelRight linear infinite;
}
@keyframes travelRight {
  0%   { left: 0%;               opacity: 0; }
  10%  { opacity: 1; }
  90%  { opacity: 1; }
  100% { left: calc(100% - 8px); opacity: 0; }
}

/* ── REVEAL TRANSITIONS ─────────────────────────────────────────────────── */
.editorial-enter-active {
  transition: opacity 0.7s cubic-bezier(0.19, 1, 0.22, 1),
              transform 0.7s cubic-bezier(0.19, 1, 0.22, 1);
}
.editorial-leave-active {
  transition: opacity 0.25s ease-in, transform 0.25s ease-in;
}
.editorial-enter-from {
  opacity: 0;
  transform: translateY(40px);
}
.editorial-leave-to {
  opacity: 0;
  transform: translateY(-12px);
}

/* Staggered children (use with CSS variable --delay) */
.stagger > * {
  animation: editorialReveal 0.7s cubic-bezier(0.19,1,0.22,1) both;
  animation-delay: calc(var(--i, 0) * 120ms);
}
@keyframes editorialReveal {
  from { opacity: 0; transform: translateY(28px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* ── EDITORIAL METRIC BAR ───────────────────────────────────────────────── */
.e-bar-track {
  height: 1px;
  background: #1E1E1E;
  position: relative;
  overflow: visible;
}
.e-bar-fill {
  position: absolute;
  top: 0;
  left: 0;
  height: 1px;
  transition: width 1.2s cubic-bezier(0.19, 1, 0.22, 1);
}

/* ── SECTION DIVIDERS ───────────────────────────────────────────────────── */
.e-section-divider {
  display: flex;
  align-items: center;
  gap: 1.5rem;
}
.e-section-divider::before,
.e-section-divider::after {
  content: '';
  flex: 1;
  height: 1px;
  background: #1E1E1E;
}

/* ── LOCOMOTIVE SCROLL STYLE ────────────────────────────────────────────── */

/**
 * Scroll-reveal: elements start hidden and slide up into position.
 * Add data-reveal to any element. Add data-delay="200" for stagger.
 * The .is-visible class is added by useScrollReveal IntersectionObserver.
 */
[data-reveal] {
  opacity: 0;
  transform: translateY(52px);
  transition:
    opacity 0.9s cubic-bezier(0.16, 1, 0.3, 1),
    transform 0.9s cubic-bezier(0.16, 1, 0.3, 1);
  will-change: transform, opacity;
}

[data-reveal].is-visible {
  opacity: 1;
  transform: translateY(0);
}

/* Reveal variant: slide from left (for labels/metadata) */
[data-reveal="left"] {
  opacity: 0;
  transform: translateX(-24px);
  transition:
    opacity 0.7s cubic-bezier(0.16, 1, 0.3, 1),
    transform 0.7s cubic-bezier(0.16, 1, 0.3, 1);
}
[data-reveal="left"].is-visible {
  opacity: 1;
  transform: translateX(0);
}

/* Reveal variant: scale up (for metric numbers) */
[data-reveal="scale"] {
  opacity: 0;
  transform: scale(0.92) translateY(20px);
  transition:
    opacity 1s cubic-bezier(0.16, 1, 0.3, 1),
    transform 1s cubic-bezier(0.16, 1, 0.3, 1);
}
[data-reveal="scale"].is-visible {
  opacity: 1;
  transform: scale(1) translateY(0);
}

/* Reveal variant: fade only (for subtle elements) */
[data-reveal="fade"] {
  opacity: 0;
  transform: none;
  transition: opacity 0.8s ease;
}
[data-reveal="fade"].is-visible {
  opacity: 1;
}

/**
 * Parallax container — children use translateY based on scroll.
 * Applied via inline :style binding in components.
 */
.parallax-slow   { will-change: transform; }
.parallax-medium { will-change: transform; }

/**
 * Marquee — infinite horizontal scroll ticker
 * (Locomotive Scroll signature: scrolling text band)
 */
.marquee-track {
  display: flex;
  overflow: hidden;
  white-space: nowrap;
  gap: 0;
}

.marquee-inner {
  display: flex;
  animation: marquee 24s linear infinite;
  flex-shrink: 0;
  gap: 0;
}

.marquee-inner--reverse {
  animation-direction: reverse;
}

@keyframes marquee {
  from { transform: translateX(0); }
  to   { transform: translateX(-50%); }
}

/**
 * Velocity skew — applied via JS on fast scroll
 * Creates the Locomotive Scroll "warp" distortion on rapid scroll
 */
.scroll-skew {
  transition: transform 0.4s cubic-bezier(0.16, 1, 0.3, 1);
  will-change: transform;
}

/**
 * Scroll progress bar — thin cobalt line at top of viewport
 */
.scroll-progress {
  position: fixed;
  top: 52px; /* below nav */
  left: 0;
  height: 1px;
  background: #0047FF;
  z-index: 100;
  transform-origin: left;
  transition: transform 0.1s linear;
  will-change: transform;
}
</style>
