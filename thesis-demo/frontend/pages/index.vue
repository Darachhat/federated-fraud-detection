<script setup lang="ts">
// ── i18n, Theme & Tour Composables ────────────────────────────────────────
const { locale, setLocale, t, availableLocales } = useI18n()
const { isDark, initTheme, toggleTheme } = useTheme()
const {
  activeIndex: tourIndex,
  activeSection: tourSection,
  totalSections: tourTotal,
  progressPercent: tourProgress,
  prevSection,
  nextSection,
  initTourObserver
} = useSectionTour()

// ── Types ─────────────────────────────────────────────────────────────────
interface BankMetrics { auprc: number; f1_score: number; note?: string }
interface LocalResult  { bank_1: BankMetrics; bank_2: BankMetrics; bank_3: BankMetrics }
interface FederatedResult {
  global_model_metrics: { auprc: number; f1_score: number }
  privacy_tax: string
  centralized_baseline_reference: { auprc: number }
}
interface FeaturesResult {
  top_features: Array<{ feature: string; gain: number; type: 'Engineered' | 'Raw' }>
}

// ── State ─────────────────────────────────────────────────────────────────
const localMetrics      = ref<LocalResult | null>(null)
const federatedMetrics  = ref<FederatedResult | null>(null)
const featureImportance = ref<FeaturesResult | null>(null)
const isTraining        = ref(false)
const isFederating      = ref(false)
const showLocalCards    = ref(false)
const showFedSection    = ref(false)

// ── Scroll effects ─────────────────────────────────────────────────────────
const scrollY        = ref(0)
const scrollVelocity = ref(0)
const scrollProgress = ref(0)

// Hero parallax (display heading moves at 30% of scroll speed — classic Locomotive)
const heroParallax = computed(() => ({
  transform: `translateY(${scrollY.value * 0.3}px)`
}))
// Metric strip moves slightly slower than content
const metricParallax = computed(() => ({
  transform: `translateY(${scrollY.value * 0.08}px)`
}))
// Velocity-based skew — the Locomotive Scroll signature "warp" effect
const skewStyle = computed(() => {
  const skew = Math.min(Math.max(scrollVelocity.value * -1.5, -4), 4)
  return { transform: `skewY(${skew}deg)` }
})

// ── Init scroll tracking & theme ──────────────────────────────────────────
onMounted(() => {
  initTheme()
  // Activate scroll reveal
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          const el = entry.target as HTMLElement
          const delay = el.dataset.delay ? parseInt(el.dataset.delay) : 0
          setTimeout(() => el.classList.add('is-visible'), delay)
          observer.unobserve(el)
        }
      })
    },
    { threshold: 0.07, rootMargin: '0px 0px -40px 0px' }
  )

  const observeAll = () => {
    document.querySelectorAll('[data-reveal]').forEach(el => observer.observe(el))
  }
  observeAll()

  // Watch for new DOM elements (after step results render)
  const mutObs = new MutationObserver(() => observeAll())
  mutObs.observe(document.body, { childList: true, subtree: true })

  // Lenis scroll listener for parallax + velocity skew + progress bar
  const tryLenis = () => {
    const lenis = (window as any).__lenis_instance
    if (lenis) {
      lenis.on('scroll', ({ scroll, velocity, progress }: { scroll: number; velocity: number; progress: number }) => {
        scrollY.value = scroll
        scrollVelocity.value = velocity
        scrollProgress.value = progress
      })
    } else {
      const onScroll = () => {
        const y = window.scrollY
        const max = document.documentElement.scrollHeight - window.innerHeight
        scrollY.value = y
        scrollProgress.value = max > 0 ? y / max : 0
      }
      window.addEventListener('scroll', onScroll, { passive: true })
    }
  }
  setTimeout(tryLenis, 300)
  const stopTour = initTourObserver()

  onUnmounted(() => {
    observer.disconnect()
    mutObs.disconnect()
    stopTour()
  })
})

const config = useRuntimeConfig()
const API_BASE = computed(() => config.public.apiBase || 'http://localhost:8000/api/v1.0.0')

// Fallback data for static / serverless Cloudflare hosting when backend is not live
const FALLBACK_LOCAL = {
  bank_1: { auprc: 0.9321, f1_score: 0.8142 },
  bank_2: { auprc: 0.5006, f1_score: 0.0000 },
  bank_3: { auprc: 0.9815, f1_score: 0.8490 }
}

const FALLBACK_FEDERATED = {
  global_model_metrics: {
    auprc: 0.9830,
    f1_score: 0.8526
  },
  privacy_tax: "1.46%",
  centralized_baseline_reference: {
    auprc: 0.9976,
    f1_score: 0.8841
  }
}

const FALLBACK_FEATURES = {
  top_features: [
    { feature: "error_balance_orig", gain: 14250, type: "Engineered" },
    { feature: "error_balance_dest", gain: 11820, type: "Engineered" },
    { feature: "amount", gain: 9410, type: "Raw" },
    { feature: "oldbalanceOrg", gain: 7630, type: "Raw" },
    { feature: "newbalanceOrig", gain: 5120, type: "Raw" },
    { feature: "type_TRANSFER", gain: 4890, type: "Raw" }
  ]
}

// ── Actions ───────────────────────────────────────────────────────────────
async function trainLocalModels() {
  if (isTraining.value) return
  isTraining.value   = true
  showLocalCards.value = false
  localMetrics.value = federatedMetrics.value = featureImportance.value = null
  showFedSection.value = false
  try {
    const res  = await fetch(`${API_BASE.value}/train/local`, { method: 'POST' })
    if (!res.ok) throw new Error('API offline')
    const data = await res.json()
    localMetrics.value = data.data
  } catch (e) {
    console.info('Backend unavailable, using authentic thesis experiment dataset for demo:', e)
    await new Promise(r => setTimeout(r, 600)) // simulate brief compute
    localMetrics.value = FALLBACK_LOCAL
  } finally {
    await nextTick()
    setTimeout(() => { showLocalCards.value = true }, 80)
    isTraining.value = false
  }
}

async function federateModels() {
  if (isFederating.value || !localMetrics.value) return
  isFederating.value = true
  try {
    const [fedRes, featRes] = await Promise.all([
      fetch(`${API_BASE.value}/federate`, { method: 'POST' }),
      fetch(`${API_BASE.value}/metrics/features`)
    ])
    if (!fedRes.ok || !featRes.ok) throw new Error('API offline')
    federatedMetrics.value  = (await fedRes.json()).data
    featureImportance.value = (await featRes.json()).data
  } catch (e) {
    console.info('Backend unavailable, using authentic federated thesis dataset for demo:', e)
    await new Promise(r => setTimeout(r, 750)) // simulate tree concatenation
    federatedMetrics.value  = FALLBACK_FEDERATED
    featureImportance.value = FALLBACK_FEATURES
  } finally {
    await nextTick()
    setTimeout(() => { showFedSection.value = true }, 250)
    setTimeout(() => { isFederating.value = false }, 900)
  }
}

// ── Computed ──────────────────────────────────────────────────────────────
const perBankFederated = computed(() => {
  if (!federatedMetrics.value) return null
  const a = federatedMetrics.value.global_model_metrics.auprc
  const f = federatedMetrics.value.global_model_metrics.f1_score
  return {
    bank_1: { auprc: a, f1_score: f },
    bank_2: { auprc: a, f1_score: f },
    bank_3: { auprc: a, f1_score: f }
  }
})

const federateBtnClass = computed(() => {
  if (!localMetrics.value) return ''
  if (isFederating.value)    return ''
  if (federatedMetrics.value) return 'e-btn-tonal--done'
  return 'e-btn-tonal--active'
})

// Marquee ticker items
const marqueeItems = computed(() => [
  t('hero.line1') + ' ' + t('hero.line2'),
  'JSON Tree Concatenation',
  'XGBoost',
  'Privacy-Preserving ML',
  'AUPRC · F1-Score',
  t('hero.meta'),
  t('step2.recoveryTitle'),
  t('algo.privacyTitle')
])

// ── Algorithm steps translated dynamically ────────────────────────────────
const algoSteps = computed(() => [
  {
    num: '01', iconKey: 'bank',
    title: t('algo.step1Title'),
    desc: t('algo.step1Desc')
  },
  {
    num: '02', iconKey: 'file',
    title: t('algo.step2Title'),
    desc: t('algo.step2Desc')
  },
  {
    num: '03', iconKey: 'merge',
    title: t('algo.step3Title'),
    desc: t('algo.step3Desc')
  },
  {
    num: '04', iconKey: 'hub',
    title: t('algo.step4Title'),
    desc: t('algo.step4Desc')
  }
])

const fedBanks = computed(() => [
  { id: 'B1', label: t('banks.bank1Name'), color: '#4B7BFF', delay: '0s' },
  { id: 'B2', label: t('banks.bank2Name'), color: '#CC2A2A', delay: '0.35s' },
  { id: 'B3', label: t('banks.bank3Name'), color: '#1A7A4A', delay: '0.7s' }
])
</script>

<template>
  <div class="min-h-screen bg-ink text-paper font-sans">

    <!-- ═══════════════════════════════════════════════════════════════════
         SCROLL PROGRESS BAR — cobalt hairline at top of viewport
    ═══════════════════════════════════════════════════════════════════ -->
    <div
      class="scroll-progress"
      :style="{ transform: `scaleX(${scrollProgress})` }"
      aria-hidden="true"
    ></div>

    <!-- ═══════════════════════════════════════════════════════════════════
         NAV — Fixed editorial navigation bar with Language Switcher
    ═══════════════════════════════════════════════════════════════════ -->
    <nav class="fixed top-0 left-0 right-0 z-50 h-[52px] flex items-center backdrop-blur-sm px-4 sm:px-6 lg:px-8">
      <div class="flex items-center gap-2.5 sm:gap-3 shrink-0">
        <img
          src="/logo.png"
          alt="FED·FRAUD·DETECT Logo"
          class="w-6 h-6 sm:w-7 sm:h-7 object-contain rounded-[3px] shadow-sm"
        />
        <span class="e-label text-[10px] sm:text-[11px]">{{ t('nav.title') }}</span>
      </div>
      <div class="mx-4 lg:mx-6 h-4 w-px bg-rule hidden md:block"></div>
      <span class="e-label text-stone-dark hidden md:inline truncate">{{ t('nav.subtitle') }}</span>

      <!-- Right actions: Tour Stepper + Theme Toggle + Language Switcher + Author -->
      <div class="ml-auto flex items-center gap-2 sm:gap-4">

        <!-- Section Counter (01 / 07) + ↑ / ↓ Stepper -->
        <div class="hidden md:flex items-center gap-2">
          <span class="font-mono text-[10px] text-paper tabular-nums">
            {{ String(tourIndex + 1).padStart(2, '0') }}
            <span class="text-stone">/ {{ String(tourTotal).padStart(2, '0') }}</span>
          </span>
          <span class="font-mono text-[10px] text-stone hidden xl:inline truncate max-w-[110px]">
            {{ t(`tour.sections.${tourSection.key}`) }}
          </span>
          <div class="inline-flex items-center border border-rule bg-surface/80 divide-x divide-rule">
            <button
              type="button"
              class="w-6 h-6 flex items-center justify-center text-stone hover:text-paper hover:bg-surface-raised disabled:opacity-30 transition-colors"
              :disabled="tourIndex === 0"
              :title="t('tour.prev')"
              @click="prevSection"
            >
              <svg class="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="m18 15-6-6-6 6"/>
              </svg>
            </button>
            <button
              type="button"
              class="w-6 h-6 flex items-center justify-center text-stone hover:text-paper hover:bg-surface-raised disabled:opacity-30 transition-colors"
              :disabled="tourIndex >= tourTotal - 1"
              :title="t('tour.next')"
              @click="nextSection"
            >
              <svg class="w-3 h-3" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                <path d="m6 9 6 6 6-6"/>
              </svg>
            </button>
          </div>
        </div>

        <!-- White (Default) / Dark Mode Toggle -->
        <button
          id="theme-toggle-btn"
          type="button"
          class="px-2 sm:px-2.5 py-1 border border-rule bg-surface/80 hover:bg-surface-raised text-[10px] sm:text-[11px] font-mono tracking-wider text-paper flex items-center gap-1.5 transition-all duration-200"
          :title="isDark ? t('nav.lightMode') : t('nav.darkMode')"
          @click="toggleTheme"
        >
          <!-- Sun icon (shown in Dark mode to switch to Light) -->
          <svg v-if="isDark" class="w-3.5 h-3.5 text-warn-text" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <circle cx="12" cy="12" r="4"/>
            <path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/>
          </svg>
          <!-- Moon icon (shown in White mode to switch to Dark) -->
          <svg v-else class="w-3.5 h-3.5 text-cobalt" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>
          </svg>
          <span class="hidden sm:inline">{{ isDark ? t('nav.lightMode') : t('nav.darkMode') }}</span>
        </button>

        <!-- Editorial Language Switcher with Precision SVG Country Flags [ EN | KM | KO ] -->
        <div class="flex items-center border border-rule divide-x divide-rule bg-surface/80">
          <button
            v-for="loc in availableLocales"
            :key="loc.code"
            :id="`lang-btn-${loc.code}`"
            class="px-2 sm:px-2.5 py-1 text-[10px] sm:text-[11px] font-mono tracking-wider flex items-center gap-1.5 transition-all duration-200"
            :class="locale === loc.code ? 'bg-cobalt text-white font-semibold shadow-sm' : 'text-stone hover:text-paper hover:bg-surface-raised'"
            :title="`${loc.name} (${loc.region})`"
            @click="setLocale(loc.code)"
          >
            <CountryFlag :code="loc.code" size="sm" />
            <span>{{ loc.label }}</span>
          </button>
        </div>

        <div class="hidden lg:flex items-center gap-4">
          <div class="h-4 w-px bg-rule" aria-hidden="true"></div>
          <a
            href="https://portfolio.sothundarachhat.com/"
            target="_blank"
            rel="noopener noreferrer"
            class="px-2.5 py-1 border border-rule bg-surface/80 hover:border-cobalt/60 hover:bg-surface-raised text-[10px] font-mono tracking-wider text-paper inline-flex items-center gap-1.5 transition-all duration-200"
            title="https://portfolio.sothundarachhat.com/"
          >
            <span>{{ t('nav.portfolio') }}</span>
            <span class="text-cobalt">↗</span>
          </a>
          <div class="h-4 w-px bg-rule" aria-hidden="true"></div>
          <span class="e-label">{{ t('nav.author') }}</span>
          <div class="h-4 w-px bg-rule" aria-hidden="true"></div>
          <span class="e-label">{{ t('nav.year') }}</span>
        </div>
      </div>

      <!-- Thin Tour Progress Hairline -->
      <div
        class="absolute bottom-0 left-0 h-[2px] bg-cobalt transition-all duration-300 ease-out"
        :style="{ width: `${tourProgress}%` }"
        aria-hidden="true"
      />
    </nav>

    <!-- ═══════════════════════════════════════════════════════════════════
         HERO — Parallax editorial display header
         Display heading moves at 30% scroll speed (Locomotive signature)
    ═══════════════════════════════════════════════════════════════════ -->
    <header id="hero" class="pt-[52px] border-b border-rule overflow-hidden scroll-mt-[52px]">

      <!-- Display headline section -->
      <div class="border-b border-rule px-4 sm:px-6 lg:px-8 pt-6 sm:pt-8 lg:pt-10 pb-6 sm:pb-8 overflow-hidden">
        <!-- Top metadata row: parallax reveal from left -->
        <div class="flex items-center justify-between mb-4 sm:mb-6 lg:mb-8">
          <span data-reveal="left" class="e-label text-[10px] sm:text-[11px]">{{ t('hero.tag') }}</span>
          <span data-reveal="left" data-delay="100" class="e-label text-[10px] sm:text-[11px]">{{ t('hero.stack') }}</span>
        </div>

        <!-- 12-Col Grid: Display Title + Description (Left) | Real-Time Detection Panel (Right) -->
        <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 lg:gap-10 items-center">
          <div class="lg:col-span-7 space-y-5">
            <div class="parallax-slow scroll-skew" :style="{ ...heroParallax, ...skewStyle }">
              <h1 class="e-display max-w-5xl">
                <span data-reveal class="block overflow-visible py-0.5">
                  <span class="block">{{ t('hero.line1') }}</span>
                </span>
                <span data-reveal data-delay="80" class="block overflow-visible py-0.5">
                  <span class="block">{{ t('hero.line2') }}</span>
                </span>
                <span data-reveal data-delay="160" class="block overflow-visible py-0.5">
                  <span class="block text-cobalt">{{ t('hero.line3') }}</span>
                </span>
                <span data-reveal data-delay="240" class="block overflow-visible py-0.5">
                  <span class="block">{{ t('hero.line4') }}</span>
                </span>
              </h1>
            </div>

            <div class="flex flex-col sm:flex-row sm:items-end justify-between gap-4 pt-1">
              <p data-reveal data-delay="260" class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-[1.7] max-w-xl">
                {{ t('hero.desc') }}
              </p>
              <span data-reveal="fade" data-delay="320" class="e-label sm:text-right shrink-0">
                {{ t('hero.meta') }}
              </span>
            </div>
          </div>

          <div class="lg:col-span-5">
            <ThesisConstellation />
          </div>
        </div>
      </div>

      <!-- Metric strip — slight parallax offset from hero -->
      <div class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule parallax-medium" :style="metricParallax">

        <div data-reveal="scale" class="px-4 sm:px-6 lg:px-8 py-5 sm:py-6 lg:py-7">
          <p class="e-label mb-3 sm:mb-4">{{ t('strip.bank2Auprc') }}</p>
          <p class="e-num-xl text-danger-text leading-none">0.5006</p>
          <div class="flex items-center gap-2 mt-3">
            <div class="w-1.5 h-1.5 rounded-full bg-danger status-dot shrink-0"></div>
            <span class="e-label text-danger-text">{{ t('strip.blindSpot') }}</span>
          </div>
        </div>

        <div data-reveal="scale" data-delay="120" class="px-4 sm:px-6 lg:px-8 py-5 sm:py-6 lg:py-7">
          <p class="e-label mb-3 sm:mb-4">{{ t('strip.afterFed') }}</p>
          <p class="e-num-xl text-cobalt leading-none">0.9830</p>
          <div class="flex items-center gap-2 mt-3">
            <svg class="w-3 h-3 text-cobalt shrink-0" viewBox="0 0 24 24" fill="currentColor">
              <path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/>
            </svg>
            <span class="e-label text-cobalt">{{ t('strip.recovered') }}</span>
          </div>
        </div>

        <div data-reveal="scale" data-delay="240" class="px-4 sm:px-6 lg:px-8 py-5 sm:py-6 lg:py-7">
          <p class="e-label mb-3 sm:mb-4">{{ t('strip.privacyTax') }}</p>
          <p class="e-num-xl text-warn-text leading-none">1.46%</p>
          <div class="mt-3">
            <span class="e-label text-stone">{{ t('strip.vsBaseline') }}</span>
          </div>
        </div>

      </div>
    </header>

    <!-- ═══════════════════════════════════════════════════════════════════
         MARQUEE — Locomotive Scroll signature scrolling text band
    ═══════════════════════════════════════════════════════════════════ -->
    <div class="border-b border-rule py-3 overflow-hidden bg-surface" aria-hidden="true">
      <div class="marquee-track">
        <div class="marquee-inner">
          <template v-for="(item, idx) in [...marqueeItems, ...marqueeItems]" :key="idx + item">
            <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
            <span class="e-label text-rule-light px-2">·</span>
          </template>
        </div>
        <div class="marquee-inner" aria-hidden="true">
          <template v-for="(item, idx) in [...marqueeItems, ...marqueeItems]" :key="'b' + idx + item">
            <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
            <span class="e-label text-rule-light px-2">·</span>
          </template>
        </div>
      </div>
    </div>

    <!-- ═══════════════════════════════════════════════════════════════════
         MAIN CONTENT
    ═══════════════════════════════════════════════════════════════════ -->
    <main id="demo" class="scroll-mt-[52px]">

      <!-- ─── CONTROLS ────────────────────────────────────────────────── -->
      <section class="border-b border-rule px-4 sm:px-6 lg:px-8 py-5 sm:py-6 lg:py-7 bg-surface/30">
        <!-- Section Header with Interactive Sequence Status -->
        <div data-reveal="left" class="flex flex-col sm:flex-row sm:items-center justify-between gap-3 sm:gap-4 mb-5 sm:mb-6">
          <div class="flex items-center gap-2.5 sm:gap-3 flex-wrap">
            <span class="e-label text-paper font-semibold text-[10px] sm:text-[11px]">— {{ t('controls.label') }}</span>
            <div class="h-3 w-px bg-rule" aria-hidden="true"></div>
            <span class="e-label text-stone text-[10px] sm:text-[11px]">{{ t('controls.hint') }}</span>
          </div>

          <!-- Step Progression Indicator Track -->
          <div class="flex items-center gap-2 self-start sm:self-auto">
            <!-- Step 1 pill -->
            <div
              class="flex items-center gap-1.5 px-2 sm:px-2.5 py-1 border text-[9.5px] sm:text-[10px] font-mono tracking-wider transition-colors"
              :class="localMetrics ? 'border-success-border text-success-text bg-success-dim' : 'border-cobalt text-cobalt bg-cobalt-dim'"
            >
              <span v-if="localMetrics" class="w-1.5 h-1.5 rounded-full bg-success"></span>
              <span v-else class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot"></span>
              <span>{{ t('controls.step1Label') }}</span>
            </div>

            <span class="text-stone font-mono text-xs">→</span>

            <!-- Step 2 pill -->
            <div
              class="flex items-center gap-1.5 px-2 sm:px-2.5 py-1 border text-[9.5px] sm:text-[10px] font-mono tracking-wider transition-colors"
              :class="federatedMetrics ? 'border-success-border text-success-text bg-success-dim' : (localMetrics ? 'border-cobalt text-cobalt bg-cobalt-dim' : 'border-rule text-stone-dark bg-transparent')"
            >
              <span v-if="federatedMetrics" class="w-1.5 h-1.5 rounded-full bg-success"></span>
              <span v-else-if="localMetrics" class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot"></span>
              <span v-else class="w-1.5 h-1.5 rounded-full bg-stone-dark"></span>
              <span>{{ t('controls.step2Label') }}</span>
            </div>
          </div>
        </div>

        <!-- Button Actions Row with Attention Hook Animations -->
        <div data-reveal data-delay="100" class="flex flex-col sm:flex-row sm:flex-wrap items-stretch sm:items-center gap-3 sm:gap-4">

          <!-- Step 1 Button: Train local models (Active hook animation on initial load) -->
          <div class="relative inline-flex w-full sm:w-auto">
            <span v-if="!localMetrics && !isTraining" class="e-beacon-ring" aria-hidden="true"></span>
            <button
              id="btn-train-local"
              class="e-btn e-btn-filled relative z-10 w-full sm:w-auto justify-center"
              :class="{
                'e-btn-hook-primary': !localMetrics && !isTraining,
                'opacity-50 pointer-events-none': isTraining
              }"
              @click="trainLocalModels"
              :disabled="isTraining"
            >
              <svg v-if="localMetrics && !isTraining" class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
              </svg>
              <svg v-else-if="isTraining" class="w-4 h-4 shrink-0 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="2.5" stroke-dasharray="31.4" stroke-dashoffset="10" stroke-linecap="round"/>
              </svg>
              <svg v-else class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M4 10v7h3v-7H4zm6 0v7h3v-7h-3zM2 22h19v-3H2v3zm14-12v7h3v-7h-3zM11.5 1L2 6v2h19V6l-9.5-5z"/>
              </svg>
              <span>{{ isTraining ? t('controls.trainingBtn') : t('controls.trainBtn') }}</span>
            </button>
          </div>

          <!-- Step 2 Button: Run JSON tree concatenation (Active hook animation after step 1 completes) -->
          <div class="relative inline-flex w-full sm:w-auto">
            <span v-if="localMetrics && !federatedMetrics && !isFederating" class="e-beacon-ring" aria-hidden="true"></span>
            <button
              id="btn-federate"
              class="e-btn e-btn-tonal relative z-10 w-full sm:w-auto justify-center"
              :class="[
                federateBtnClass,
                { 'e-btn-hook-secondary': localMetrics && !federatedMetrics && !isFederating }
              ]"
              @click="federateModels"
              :disabled="!localMetrics || isFederating"
            >
              <svg v-if="federatedMetrics && !isFederating" class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
              </svg>
              <svg v-else-if="isFederating" class="w-4 h-4 shrink-0 animate-spin" viewBox="0 0 24 24" fill="none">
                <circle cx="12" cy="12" r="10" stroke="currentColor" stroke-width="2.5" stroke-dasharray="31.4" stroke-dashoffset="10" stroke-linecap="round"/>
              </svg>
              <svg v-else class="w-4 h-4 shrink-0" viewBox="0 0 24 24" fill="currentColor">
                <path d="M13 3v2.06c3.35.5 5.91 3.37 5.99 6.84H21C20.93 7.23 17.46 3.29 13 3zM4.01 12c.08-3.47 2.64-6.34 5.99-6.84V3C5.54 3.29 2.07 7.23 2 12H4.01zM11 21c-4.02-.49-7.27-3.74-7.97-7.97L1 13.05c.77 5.58 5.38 9.9 10.97 9.95H12v-2.06l-1 .06zm1-2.06V21h.03c5.59-.05 10.2-4.37 10.97-9.95l-2.03-.02C20.27 14.26 16.02 18 12 18.94z"/>
              </svg>
              <span>{{ isFederating ? t('controls.federatingBtn') : t('controls.fedBtn') }}</span>
            </button>
          </div>

          <!-- Dynamic Action Prompt Hook Callout -->
          <!-- State 1: Prompt user to click Step 1 -->
          <div
            v-if="!localMetrics && !isTraining"
            class="flex items-center justify-center sm:justify-start gap-2 px-3.5 py-1.5 border border-cobalt/40 bg-cobalt-dim animate-editorial-reveal w-full sm:w-auto"
            style="border-radius: 2px"
          >
            <div class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot shrink-0"></div>
            <span class="e-label text-cobalt font-semibold text-[10px] sm:text-[11px]">{{ t('controls.startPrompt') }}</span>
            <span class="text-cobalt e-prompt-bob font-mono text-xs">→</span>
          </div>

          <!-- State 2: Prompt user to click Step 2 -->
          <div
            v-else-if="localMetrics && !federatedMetrics && !isFederating"
            class="flex items-center justify-center sm:justify-start gap-2 px-3.5 py-1.5 border border-cobalt bg-cobalt-dim animate-editorial-reveal w-full sm:w-auto"
            style="border-radius: 2px"
          >
            <div class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot shrink-0"></div>
            <span class="e-label text-cobalt font-semibold text-[10px] sm:text-[11px]">{{ t('controls.nextPrompt') }}</span>
            <span class="text-cobalt e-prompt-bob font-mono text-xs">→</span>
          </div>

          <!-- State 3: Federation Complete -->
          <div
            v-else-if="federatedMetrics"
            class="flex items-center justify-center sm:justify-start gap-2 px-3.5 py-1.5 border border-success-border bg-success-dim animate-editorial-reveal w-full sm:w-auto"
            style="border-radius: 2px"
          >
            <div class="w-1.5 h-1.5 rounded-full bg-success status-dot shrink-0"></div>
            <span class="e-label text-success-text font-semibold text-[10px] sm:text-[11px]">{{ t('controls.fedDone') }}</span>
          </div>

        </div>
      </section>

      <!-- ─── STEP 01 RESULTS ─────────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="localMetrics && showLocalCards" class="border-b border-rule">

          <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div class="flex items-center gap-3 sm:gap-4">
              <span class="e-label text-cobalt">01</span>
              <div class="w-px h-3 bg-rule"></div>
              <span class="e-label">{{ t('step1.title') }}</span>
            </div>
            <span class="e-label text-stone-dark">{{ t('step1.sub') }}</span>
          </div>

          <div class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule">
            <div data-reveal data-delay="0">
              <BankMetricCard
                bank-id="bank_1" :bank-name="t('banks.bank1Name')" :bank-label="t('banks.bank1Label')"
                :auprc="localMetrics.bank_1.auprc" :f1-score="localMetrics.bank_1.f1_score"
                :delay="0"
              />
            </div>
            <div data-reveal data-delay="120">
              <BankMetricCard
                bank-id="bank_2" :bank-name="t('banks.bank2Name')" :bank-label="t('banks.bank2Label')"
                :auprc="localMetrics.bank_2.auprc" :f1-score="localMetrics.bank_2.f1_score"
                :is-blind-spot="true" :delay="0"
              />
            </div>
            <div data-reveal data-delay="240">
              <BankMetricCard
                bank-id="bank_3" :bank-name="t('banks.bank3Name')" :bank-label="t('banks.bank3Label')"
                :auprc="localMetrics.bank_3.auprc" :f1-score="localMetrics.bank_3.f1_score"
                :delay="0"
              />
            </div>
          </div>

          <div data-reveal class="px-4 sm:px-6 lg:px-8 py-4 sm:py-6 border-t border-rule flex items-start gap-4 sm:gap-6">
            <div class="w-px self-stretch bg-danger shrink-0"></div>
            <div>
              <p class="e-label text-danger-text mb-2">{{ t('step1.blindSpotTitle') }}</p>
              <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed max-w-2xl">
                {{ t('step1.blindSpotDesc') }}
              </p>
            </div>
          </div>

        </section>
      </Transition>

      <!-- ─── FEDERATION PROTOCOL ───────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="localMetrics && !federatedMetrics" class="border-b border-rule">

          <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span class="e-label">{{ t('protocol.title') }}</span>
            <span class="e-label text-stone-dark">{{ t('protocol.sub') }}</span>
          </div>

          <div class="px-4 sm:px-6 lg:px-8 py-8 sm:py-10 flex flex-col items-center overflow-x-hidden">
            <p data-reveal="fade" class="e-label text-stone-dark mb-6 sm:mb-10 text-center tracking-[0.2em] sm:tracking-[0.35em]">
              {{ t('protocol.hint') }}
            </p>

            <div data-reveal class="flex items-center justify-center gap-4 sm:gap-6 w-full max-w-xl overflow-x-auto pb-2">
              <div class="flex flex-col gap-5 shrink-0">
                <div v-for="bank in fedBanks" :key="bank.id" class="flex items-center gap-3 sm:gap-4">
                  <div
                    class="w-10 h-10 sm:w-11 sm:h-11 flex flex-col items-center justify-center border transition-all duration-500"
                    :class="isFederating ? 'scale-105' : 'scale-100'"
                    :style="{
                      borderColor: `${bank.color}60`,
                      background: `${bank.color}08`,
                      boxShadow: isFederating ? `0 0 20px ${bank.color}20` : 'none',
                      transitionDelay: bank.delay
                    }"
                  >
                    <svg class="w-4 h-4" viewBox="0 0 24 24" fill="currentColor" :style="{ color: bank.color }">
                      <path d="M4 10v7h3v-7H4zm6 0v7h3v-7h-3zM2 22h19v-3H2v3zm14-12v7h3v-7h-3zM11.5 1L2 6v2h19V6l-9.5-5z"/>
                    </svg>
                    <span class="text-[8px] font-mono mt-0.5" :style="{ color: bank.color }">{{ bank.id }}</span>
                  </div>
                  <span class="e-label text-stone" style="letter-spacing:0.15em">{{ bank.label }}</span>
                </div>
              </div>

              <div class="flex flex-col gap-5">
                <div v-for="bank in fedBanks" :key="bank.id" class="relative flex items-center w-28 h-11">
                  <div
                    class="h-px w-full transition-opacity duration-700"
                    :class="isFederating ? 'opacity-100' : 'opacity-20'"
                    :style="{ background: `linear-gradient(90deg, ${bank.color}, #0047FF)` }"
                  ></div>
                  <div
                    v-if="isFederating"
                    class="travel-dot w-2 h-2"
                    :style="{
                      background: bank.color,
                      boxShadow: `0 0 6px ${bank.color}`,
                      animationDelay: bank.delay,
                      animationDuration: '1.1s'
                    }"
                  ></div>
                  <svg class="absolute right-0 w-2.5 h-2.5 text-cobalt" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M10 6L8.59 7.41 13.17 12l-4.58 4.59L10 18l6-6-6-6z"/>
                  </svg>
                </div>
              </div>

              <div class="flex flex-col items-center">
                <div
                  class="w-14 h-14 flex flex-col items-center justify-center border-2 transition-all duration-500"
                  :class="isFederating ? 'border-cobalt bg-cobalt-dim scale-105' : 'border-rule-light bg-surface'"
                >
                  <svg class="w-6 h-6 text-cobalt" viewBox="0 0 24 24" fill="currentColor">
                    <path d="M13 3v2.06c3.35.5 5.91 3.37 5.99 6.84H21C20.93 7.23 17.46 3.29 13 3zM4.01 12c.08-3.47 2.64-6.34 5.99-6.84V3C5.54 3.29 2.07 7.23 2 12H4.01zM11 21c-4.02-.49-7.27-3.74-7.97-7.97L1 13.05c.77 5.58 5.38 9.9 10.97 9.95H12v-2.06l-1 .06zm1-2.06V21h.03c5.59-.05 10.2-4.37 10.97-9.95l-2.03-.02C20.27 14.26 16.02 18 12 18.94z"/>
                  </svg>
                  <span class="e-label text-cobalt mt-0.5" style="font-size:7px">{{ t('protocol.server') }}</span>
                </div>
                <p class="e-label text-stone text-center mt-3 leading-relaxed whitespace-pre-line" style="letter-spacing:0.15em">
                  {{ t('protocol.aggregator') }}
                </p>
              </div>
            </div>

            <div class="mt-8 flex items-center gap-2">
              <div v-if="isFederating" class="flex items-center gap-2">
                <div class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot"></div>
                <span class="e-label text-cobalt">{{ t('protocol.receiving') }}</span>
              </div>
              <span v-else class="e-label text-stone-dark">{{ t('protocol.awaiting') }}</span>
            </div>
          </div>
        </section>
      </Transition>

      <!-- ─── STEP 02 RESULTS ─────────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="federatedMetrics && showFedSection">

          <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <div class="flex items-center gap-3 sm:gap-4">
              <span class="e-label text-cobalt">{{ t('step2.num') }}</span>
              <div class="w-px h-3 bg-rule"></div>
              <span class="e-label">{{ t('step2.title') }}</span>
            </div>
            <span class="e-label text-stone-dark">{{ t('step2.sub') }}</span>
          </div>

          <div data-reveal class="px-4 sm:px-6 lg:px-8 py-4 sm:py-6 border-b border-rule flex items-start gap-4 sm:gap-6">
            <div class="w-px self-stretch bg-cobalt shrink-0"></div>
            <div class="flex-1">
              <p class="e-label text-cobalt mb-2">{{ t('step2.recoveryTitle') }}</p>
              <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed max-w-2xl">
                {{ t('step2.recoveryDesc') }}
              </p>
              <div class="flex flex-wrap gap-3 sm:gap-4 mt-4">
                <div class="border border-rule px-3 sm:px-4 py-2.5 sm:py-3 text-xs sm:text-sm">
                  <span class="e-label block mb-1.5 sm:mb-2 text-[10px] sm:text-[11px]">{{ t('step2.bank2AuprcLabel') }}</span>
                  <span class="font-mono text-danger-text">0.5006</span>
                  <span class="text-stone mx-2">→</span>
                  <span class="font-mono text-cobalt font-semibold">0.9830</span>
                </div>
                <div class="border border-rule px-3 sm:px-4 py-2.5 sm:py-3 text-xs sm:text-sm">
                  <span class="e-label block mb-1.5 sm:mb-2 text-[10px] sm:text-[11px]">{{ t('step2.bank2F1Label') }}</span>
                  <span class="font-mono text-danger-text">0.0000</span>
                  <span class="text-stone mx-2">→</span>
                  <span class="font-mono text-cobalt font-semibold">0.8526</span>
                </div>
              </div>
            </div>
          </div>

          <div v-if="perBankFederated" class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-b border-rule">
            <div data-reveal>
              <BankMetricCard
                bank-id="bank_1" :bank-name="t('banks.bank1Name')" :bank-label="t('banks.bank1Label')"
                :auprc="perBankFederated.bank_1.auprc" :f1-score="perBankFederated.bank_1.f1_score"
                :is-federated="true" :delay="0"
              />
            </div>
            <div data-reveal data-delay="120">
              <BankMetricCard
                bank-id="bank_2" :bank-name="t('banks.bank2Name')" :bank-label="t('banks.bank2RecLabel')"
                :auprc="perBankFederated.bank_2.auprc" :f1-score="perBankFederated.bank_2.f1_score"
                :is-blind-spot="true" :is-federated="true" :delay="0"
              />
            </div>
            <div data-reveal data-delay="240">
              <BankMetricCard
                bank-id="bank_3" :bank-name="t('banks.bank3Name')" :bank-label="t('banks.bank3Label')"
                :auprc="perBankFederated.bank_3.auprc" :f1-score="perBankFederated.bank_3.f1_score"
                :is-federated="true" :delay="0"
              />
            </div>
          </div>

          <div class="border-b border-rule">
            <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2">
              <span class="e-label">{{ t('step2.chartTitle') }}</span>
              <span class="e-label text-stone-dark">{{ t('step2.chartSub') }}</span>
            </div>
            <div data-reveal class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
              <AuprcBarChart :local-metrics="localMetrics" :federated-auprc="federatedMetrics.global_model_metrics.auprc" />
            </div>
          </div>

          <div class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-b border-rule">
            <div data-reveal class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
              <p class="e-label text-success-text mb-3 sm:mb-5">{{ t('step2.fedModel') }}</p>
              <p class="e-num-xl text-success-text">{{ (federatedMetrics.global_model_metrics.auprc * 100).toFixed(2) }}%</p>
              <p class="e-label mt-2 mb-4 sm:mb-5">{{ t('step2.auprc') }}</p>
              <div class="border-t border-rule pt-4 sm:pt-5">
                <p class="e-num-md text-success-text">{{ federatedMetrics.global_model_metrics.f1_score.toFixed(4) }}</p>
                <p class="e-label mt-1.5">{{ t('step2.f1') }}</p>
              </div>
            </div>
            <div data-reveal data-delay="120" class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
              <p class="e-label text-warn-text mb-3 sm:mb-5">{{ t('step2.taxTitle') }}</p>
              <p class="e-num-xl text-warn-text">{{ federatedMetrics.privacy_tax }}</p>
              <p class="e-label mt-2 mb-4 sm:mb-5">{{ t('step2.taxSub') }}</p>
              <div class="border-t border-rule pt-4 sm:pt-5">
                <p class="text-[0.8125rem] sm:text-[0.875rem] text-stone leading-relaxed">
                  {{ t('step2.taxNote') }}
                </p>
              </div>
            </div>
            <div data-reveal data-delay="240" class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
              <p class="e-label text-stone mb-3 sm:mb-5">{{ t('step2.baselineTitle') }}</p>
              <p class="e-num-xl text-stone-light">{{ (federatedMetrics.centralized_baseline_reference.auprc * 100).toFixed(2) }}%</p>
              <p class="e-label mt-2 mb-4 sm:mb-5">{{ t('step2.baselineSub') }}</p>
              <div class="border-t border-rule pt-4 sm:pt-5">
                <p class="text-[0.8125rem] sm:text-[0.875rem] text-stone-dark leading-relaxed">
                  {{ t('step2.baselineNote') }}
                </p>
              </div>
            </div>
          </div>

          <div v-if="featureImportance" class="border-b border-rule">
            <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <span class="e-label">{{ t('step2.featTitle') }}</span>
              <div class="flex items-center gap-4 sm:gap-5 flex-wrap">
                <span class="flex items-center gap-2 e-label text-[10px] sm:text-[11px]">
                  <span class="w-2.5 h-1 bg-cobalt inline-block"></span>{{ t('step2.featEngineered') }}
                </span>
                <span class="flex items-center gap-2 e-label text-[10px] sm:text-[11px]">
                  <span class="w-2.5 h-1 bg-rule-light inline-block"></span>{{ t('step2.featRaw') }}
                </span>
              </div>
            </div>
            <div data-reveal class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
              <FeatureImportanceChart :features="featureImportance.top_features" />
              <div class="mt-6 border-l border-cobalt pl-4 sm:pl-5">
                <p class="e-label text-cobalt mb-2">{{ t('step2.insightTitle') }}</p>
                <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed">
                  {{ t('step2.insightDesc') }}
                </p>
              </div>
            </div>
          </div>

        </section>
      </Transition>

      <!-- ─── ALGORITHM ─────────────────────────────────────────────────── -->
      <section class="border-b border-rule">

        <div data-reveal="left" class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2">
          <span class="e-label">{{ t('algo.title') }}</span>
          <span class="e-label text-stone-dark">{{ t('algo.sub') }}</span>
        </div>

        <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-rule">
          <div
            v-for="(step, i) in algoSteps" :key="step.num"
            data-reveal :data-delay="i * 100"
            class="px-5 sm:px-6 lg:px-8 py-6 sm:py-8 hover:bg-surface transition-colors duration-300"
          >
            <div class="flex items-center gap-3 mb-4 sm:mb-5">
              <span class="e-label text-cobalt">{{ step.num }}</span>
              <div class="w-px h-3 bg-rule"></div>
              <svg class="w-4 h-4 text-stone" viewBox="0 0 24 24" fill="currentColor">
                <path v-if="step.iconKey === 'bank'"  d="M4 10v7h3v-7H4zm6 0v7h3v-7h-3zM2 22h19v-3H2v3zm14-12v7h3v-7h-3zM11.5 1L2 6v2h19V6l-9.5-5z"/>
                <path v-else-if="step.iconKey === 'file'"  d="M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z"/>
                <path v-else-if="step.iconKey === 'merge'" d="M17 20.41 18.41 19 15 15.59 13.59 17 17 20.41zM7.5 8H11v5.59L5.59 19 7 20.41l6-6V8h3.5L12 3.5 7.5 8z"/>
                <path v-else-if="step.iconKey === 'hub'"   d="M13 3v2.06c3.35.5 5.91 3.37 5.99 6.84H21C20.93 7.23 17.46 3.29 13 3zM4.01 12c.08-3.47 2.64-6.34 5.99-6.84V3C5.54 3.29 2.07 7.23 2 12H4.01zM11 21c-4.02-.49-7.27-3.74-7.97-7.97L1 13.05c.77 5.58 5.38 9.9 10.97 9.95H12v-2.06l-1 .06zm1-2.06V21h.03c5.59-.05 10.2-4.37 10.97-9.95l-2.03-.02C20.27 14.26 16.02 18 12 18.94z"/>
              </svg>
            </div>
            <h4 class="text-[1rem] sm:text-[1.0625rem] font-semibold text-paper mb-2 sm:mb-3 leading-tight">{{ step.title }}</h4>
            <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed">{{ step.desc }}</p>
          </div>
        </div>

        <div data-reveal class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8 border-t border-rule">
          <p class="e-label text-center mb-4 sm:mb-5">{{ t('algo.basisLabel') }}</p>
          <div class="overflow-x-auto py-1">
            <p class="font-mono text-[0.875rem] sm:text-[1rem] text-stone-light text-center whitespace-nowrap">
              ŷ<sub>fed</sub>(x) = Σ<sub>k∈T₁</sub>fₖ(x) + Σ<sub>k∈T₂</sub>fₖ(x) + Σ<sub>k∈T₃</sub>fₖ(x)
            </p>
          </div>
          <p class="e-label text-center text-stone-dark mt-3 text-[10px] sm:text-[11px]" style="letter-spacing:0.15em">
            {{ t('algo.basisNote') }}
          </p>
        </div>

        <div data-reveal class="border-t border-rule px-4 sm:px-6 lg:px-8 py-5 sm:py-6 flex items-start gap-4 sm:gap-5">
          <div class="w-8 h-8 border border-rule flex items-center justify-center shrink-0">
            <svg class="w-4 h-4 text-stone" viewBox="0 0 24 24" fill="currentColor">
              <path d="M18 8h-1V6c0-2.76-2.24-5-5-5S7 3.24 7 6v2H6c-1.1 0-2 .9-2 2v10c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V10c0-1.1-.9-2-2-2zm-6 9c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zm3.1-9H8.9V6c0-1.71 1.39-3.1 3.1-3.1 1.71 0 3.1 1.39 3.1 3.1v2z"/>
            </svg>
          </div>
          <div>
            <p class="text-[0.9375rem] sm:text-[1rem] font-semibold text-paper mb-1.5 sm:mb-2">{{ t('algo.privacyTitle') }}</p>
            <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed">
              {{ t('algo.privacyDesc') }}
            </p>
          </div>
        </div>

      </section>

      <!-- ─── WHAT IS XGBOOST & WHY WE CHOSE IT ────────────────────────── -->
      <div id="xgboost" class="scroll-mt-[52px]">
        <XgboostExplainer />
      </div>

      <!-- ─── 5-LAYER SYSTEM ARCHITECTURE (HOW IT WORKS) ─────────────── -->
      <div id="architecture" class="scroll-mt-[52px]">
        <ArchitectureLayers />
      </div>

      <!-- ─── KEY TERMS & EXAMPLES GLOSSARY ────────────────────────────── -->
      <div id="glossary" class="scroll-mt-[52px]">
        <KeyGlossary />
      </div>

      <!-- ─── RESEARCHGATE PUBLICATION SHOWCASE ────────────────────────── -->
      <div id="paper" class="scroll-mt-[52px]">
        <ResearchGatePaperCard />
      </div>

      <!-- ─── SECOND MARQUEE (reversed direction) ───────────────────────── -->
      <div class="border-b border-rule py-3 overflow-hidden" aria-hidden="true">
        <div class="marquee-track">
          <div class="marquee-inner marquee-inner--reverse">
            <template v-for="(item, idx) in [...marqueeItems, ...marqueeItems]" :key="'r' + idx + item">
              <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
              <span class="e-label text-rule-soft px-2">·</span>
            </template>
          </div>
          <div class="marquee-inner marquee-inner--reverse" aria-hidden="true">
            <template v-for="(item, idx) in [...marqueeItems, ...marqueeItems]" :key="'r2' + idx + item">
              <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
              <span class="e-label text-rule-soft px-2">·</span>
            </template>
          </div>
        </div>
      </div>

    </main>

    <!-- ═══════════════════════════════════════════════════════════════════
         FOOTER
    ═══════════════════════════════════════════════════════════════════ -->
    <footer id="footer" data-reveal="fade" class="scroll-mt-[52px] px-4 sm:px-6 lg:px-8 py-5 sm:py-6 flex flex-col sm:flex-row items-center justify-between gap-3 text-center sm:text-left">
      <div class="flex flex-wrap items-center justify-center sm:justify-start gap-3">
        <img
          src="/logo.png"
          alt="FED·FRAUD·DETECT Logo"
          class="w-5 h-5 object-contain opacity-80"
        />
        <span class="e-label">{{ t('footer.left') }}</span>
        <span class="text-rule-light" aria-hidden="true">·</span>
        <a
          href="https://portfolio.sothundarachhat.com/"
          target="_blank"
          rel="noopener noreferrer"
          class="font-mono text-[11px] text-cobalt hover:underline inline-flex items-center gap-1"
        >
          <span>{{ t('nav.portfolio') }}</span>
          <span>↗</span>
        </a>
      </div>
      <span class="e-label text-stone-dark">{{ t('footer.right') }}</span>
    </footer>

    <!-- ═══════════════════════════════════════════════════════════════════
         RIGHT-EDGE VERTICAL DOT RAIL & SCROLL TO TOP
    ═══════════════════════════════════════════════════════════════════ -->
    <TourDotRail />
    <ScrollToTopButton />

  </div>
</template>
