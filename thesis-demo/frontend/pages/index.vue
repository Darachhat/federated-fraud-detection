<script setup lang="ts">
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

// Hero parallax (display heading moves at 40% of scroll speed — classic Locomotive)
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

// ── Init scroll tracking ──────────────────────────────────────────────────
onMounted(() => {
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
    // Try to get lenis from the plugin's window-exposed instance
    const lenis = (window as any).__lenis_instance
    if (lenis) {
      lenis.on('scroll', ({ scroll, velocity, progress }: { scroll: number; velocity: number; progress: number }) => {
        scrollY.value = scroll
        scrollVelocity.value = velocity
        scrollProgress.value = progress
      })
    } else {
      // Fallback: native scroll events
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

  onUnmounted(() => {
    observer.disconnect()
    mutObs.disconnect()
  })
})

const API_BASE = 'http://localhost:8000/api/v1.0.0'

// ── Actions ───────────────────────────────────────────────────────────────
async function trainLocalModels() {
  if (isTraining.value) return
  isTraining.value   = true
  showLocalCards.value = false
  localMetrics.value = federatedMetrics.value = featureImportance.value = null
  showFedSection.value = false
  try {
    const res  = await fetch(`${API_BASE}/train/local`, { method: 'POST' })
    const data = await res.json()
    localMetrics.value = data.data
    await nextTick()
    setTimeout(() => { showLocalCards.value = true }, 80)
  } catch (e) { console.error('Train error:', e) }
  finally { isTraining.value = false }
}

async function federateModels() {
  if (isFederating.value || !localMetrics.value) return
  isFederating.value = true
  try {
    const [fedRes, featRes] = await Promise.all([
      fetch(`${API_BASE}/federate`, { method: 'POST' }),
      fetch(`${API_BASE}/metrics/features`)
    ])
    federatedMetrics.value  = (await fedRes.json()).data
    featureImportance.value = (await featRes.json()).data
    await nextTick()
    setTimeout(() => { showFedSection.value = true }, 250)
  } catch (e) { console.error('Federate error:', e) }
  finally { setTimeout(() => { isFederating.value = false }, 900) }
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

// Marquee ticker items (Locomotive Scroll signature element)
const marqueeItems = [
  'Federated Learning',
  'JSON Tree Concatenation',
  'XGBoost',
  'Privacy-Preserving ML',
  'AUPRC · F1-Score',
  'PaySim · 6.35M Records',
  'Blind Spot Recovery',
  'Zero Raw Data Transfer',
]

// ── Algorithm steps ───────────────────────────────────────────────────────
const algoSteps = [
  {
    num: '01', iconKey: 'bank',
    title: 'Local XGBoost training',
    desc: 'Each bank trains on its own private transaction data exclusively. Zero cross-institution data sharing occurs at this stage.'
  },
  {
    num: '02', iconKey: 'file',
    title: 'JSON model serialization',
    desc: "XGBoost's save_model() serializes each trained model into a JSON file encoding split features, thresholds, and leaf scores."
  },
  {
    num: '03', iconKey: 'merge',
    title: 'Tree array concatenation',
    desc: 'Server concatenates tree arrays: trees_fed = T₁ ⊕ T₂ ⊕ T₃. Not averaging — pure structural concatenation of decision trees.'
  },
  {
    num: '04', iconKey: 'hub',
    title: 'Global model redistribution',
    desc: 'The federated model is redistributed to all banks. Bank 2 receives fraud-detection trees it could never learn locally.'
  }
]

const fedBanks = [
  { id: 'B1', label: 'Bank 1', color: '#4B7BFF', delay: '0s' },
  { id: 'B2', label: 'Bank 2', color: '#CC2A2A', delay: '0.35s' },
  { id: 'B3', label: 'Bank 3', color: '#1A7A4A', delay: '0.7s' }
]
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
         NAV — Fixed editorial navigation bar
    ═══════════════════════════════════════════════════════════════════ -->
    <nav class="fixed top-0 left-0 right-0 z-50 h-[52px] flex items-center border-b border-rule bg-ink/96 backdrop-blur-sm px-8">
      <div class="flex items-center gap-3">
        <div class="w-[18px] h-[18px] bg-cobalt shrink-0" aria-hidden="true"></div>
        <span class="e-label">FED·FRAUD·DETECT</span>
      </div>
      <div class="mx-6 h-4 w-px bg-rule"></div>
      <span class="e-label text-stone-dark">JSON Tree Concatenation Demo</span>
      <div class="ml-auto flex items-center gap-8">
        <span class="e-label">Sothun Darachhat</span>
        <div class="h-4 w-px bg-rule" aria-hidden="true"></div>
        <span class="e-label">2026</span>
      </div>
    </nav>

    <!-- ═══════════════════════════════════════════════════════════════════
         HERO — Parallax editorial display header
         Display heading moves at 30% scroll speed (Locomotive signature)
    ═══════════════════════════════════════════════════════════════════ -->
    <header class="pt-[52px] border-b border-rule overflow-hidden">

      <!-- Display headline section -->
      <div class="border-b border-rule px-8 pt-14 pb-12 overflow-hidden">
        <!-- Top metadata row: parallax reveal from left -->
        <div class="flex items-center justify-between mb-12">
          <span data-reveal="left" class="e-label">Bachelor's Thesis · Interactive Demo</span>
          <span data-reveal="left" data-delay="100" class="e-label">XGBoost + Federated Learning</span>
        </div>

        <!-- Display title — parallax at 30% scroll speed -->
        <div class="parallax-slow scroll-skew" :style="{ ...heroParallax, ...skewStyle }">
          <h1 class="e-display max-w-5xl">
            <span data-reveal class="block overflow-hidden">
              <span class="block">Federated</span>
            </span>
            <span data-reveal data-delay="80" class="block overflow-hidden">
              <span class="block">Learning for</span>
            </span>
            <span data-reveal data-delay="160" class="block overflow-hidden">
              <span class="block text-cobalt">Fraud</span>
            </span>
            <span data-reveal data-delay="240" class="block overflow-hidden">
              <span class="block">Detection</span>
            </span>
          </h1>
        </div>

        <!-- Bottom row: description + author -->
        <div class="mt-10 flex items-end justify-between gap-8">
          <p data-reveal data-delay="300" class="text-[0.9375rem] text-stone leading-[1.75] max-w-md">
            A novel, privacy-preserving algorithm that leverages the additive nature
            of XGBoost decision trees — enabling federated model sharing via pure
            JSON file concatenation, with zero raw data transfer.
          </p>
          <span data-reveal="fade" data-delay="400" class="e-label text-right shrink-0">
            PaySim · 6.35M Records<br>
            <span class="text-stone-light mt-1 block">Sothun Darachhat · 2026</span>
          </span>
        </div>
      </div>

      <!-- Metric strip — slight parallax offset from hero -->
      <div class="grid grid-cols-3 divide-x divide-rule parallax-medium" :style="metricParallax">

        <div data-reveal="scale" class="px-8 py-7">
          <p class="e-label mb-4">Bank 2 local AUPRC</p>
          <p class="e-num-xl text-danger-text leading-none">0.5006</p>
          <div class="flex items-center gap-2 mt-3">
            <div class="w-1.5 h-1.5 rounded-full bg-danger status-dot shrink-0"></div>
            <span class="e-label text-danger-text">Blind spot detected</span>
          </div>
        </div>

        <div data-reveal="scale" data-delay="120" class="px-8 py-7">
          <p class="e-label mb-4">After federation</p>
          <p class="e-num-xl text-cobalt leading-none">0.9830</p>
          <div class="flex items-center gap-2 mt-3">
            <svg class="w-3 h-3 text-cobalt shrink-0" viewBox="0 0 24 24" fill="currentColor">
              <path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/>
            </svg>
            <span class="e-label text-cobalt">Recovered via JSON trees</span>
          </div>
        </div>

        <div data-reveal="scale" data-delay="240" class="px-8 py-7">
          <p class="e-label mb-4">Privacy tax</p>
          <p class="e-num-xl text-warn-text leading-none">1.46%</p>
          <div class="mt-3">
            <span class="e-label text-stone">vs. centralized baseline</span>
          </div>
        </div>

      </div>
    </header>

    <!-- ═══════════════════════════════════════════════════════════════════
         MARQUEE — Locomotive Scroll signature scrolling text band
    ═══════════════════════════════════════════════════════════════════ -->
    <div class="border-b border-rule py-3 overflow-hidden bg-surface" aria-hidden="true">
      <div class="marquee-track">
        <!-- Two copies = seamless loop -->
        <div class="marquee-inner">
          <template v-for="item in [...marqueeItems, ...marqueeItems]" :key="item + Math.random()">
            <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
            <span class="e-label text-rule-light px-2">·</span>
          </template>
        </div>
        <div class="marquee-inner" aria-hidden="true">
          <template v-for="item in [...marqueeItems, ...marqueeItems]" :key="'b' + item">
            <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
            <span class="e-label text-rule-light px-2">·</span>
          </template>
        </div>
      </div>
    </div>

    <!-- ═══════════════════════════════════════════════════════════════════
         MAIN CONTENT
    ═══════════════════════════════════════════════════════════════════ -->
    <main>

      <!-- ─── CONTROLS ────────────────────────────────────────────────── -->
      <section class="border-b border-rule px-8 py-7">
        <div data-reveal="left" class="flex items-center gap-3 mb-6">
          <span class="e-label">— Demo pipeline controls</span>
          <span class="e-label text-stone-dark">Follow steps in order</span>
        </div>

        <div data-reveal data-delay="100" class="flex flex-wrap items-center gap-3">

          <button
            id="btn-train-local"
            class="e-btn e-btn-filled"
            :class="{ 'opacity-40 pointer-events-none': isTraining }"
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
            <span>{{ isTraining ? 'Training local models…' : 'Train local models' }}</span>
          </button>

          <button
            id="btn-federate"
            class="e-btn e-btn-tonal"
            :class="federateBtnClass"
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
            <span>{{ isFederating ? 'Running concatenation…' : 'Run JSON tree concatenation' }}</span>
          </button>

          <div v-if="localMetrics && !federatedMetrics && !isFederating" class="ml-2 flex items-center gap-2">
            <div class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot"></div>
            <span class="e-label text-cobalt">Step 01 complete — proceed to step 02</span>
          </div>
          <div v-if="federatedMetrics" class="ml-2 flex items-center gap-2">
            <div class="w-1.5 h-1.5 rounded-full bg-success status-dot"></div>
            <span class="e-label text-success-text">Federation complete</span>
          </div>
        </div>
      </section>

      <!-- ─── STEP 01 RESULTS ─────────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="localMetrics && showLocalCards" class="border-b border-rule">

          <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
            <div class="flex items-center gap-4">
              <span class="e-label text-cobalt">01</span>
              <div class="w-px h-3 bg-rule"></div>
              <span class="e-label">Local training results</span>
            </div>
            <span class="e-label text-stone-dark">AUPRC + F1-Score per bank</span>
          </div>

          <div class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule">
            <div data-reveal data-delay="0">
              <BankMetricCard
                bank-id="bank_1" bank-name="Bank 1" bank-label="High-risk profile"
                :auprc="localMetrics.bank_1.auprc" :f1-score="localMetrics.bank_1.f1_score"
                :delay="0"
              />
            </div>
            <div data-reveal data-delay="120">
              <BankMetricCard
                bank-id="bank_2" bank-name="Bank 2" bank-label="Retail / Blind spot"
                :auprc="localMetrics.bank_2.auprc" :f1-score="localMetrics.bank_2.f1_score"
                :is-blind-spot="true" :delay="0"
              />
            </div>
            <div data-reveal data-delay="240">
              <BankMetricCard
                bank-id="bank_3" bank-name="Bank 3" bank-label="Mixed profile"
                :auprc="localMetrics.bank_3.auprc" :f1-score="localMetrics.bank_3.f1_score"
                :delay="0"
              />
            </div>
          </div>

          <div data-reveal class="px-8 py-6 border-t border-rule flex items-start gap-6">
            <div class="w-px self-stretch bg-danger shrink-0"></div>
            <div>
              <p class="e-label text-danger-text mb-2">The blind spot problem</p>
              <p class="text-[0.9375rem] text-stone leading-relaxed max-w-2xl">
                Bank 2 has <strong class="text-paper">2,272,208 legitimate transactions</strong> but
                <strong class="text-danger-text">zero fraud labels</strong> — it cannot learn fraud patterns in isolation.
                Its AUPRC of <strong class="font-mono text-danger-text">0.5006</strong> is statistically
                equivalent to a random classifier.
              </p>
            </div>
          </div>

        </section>
      </Transition>

      <!-- ─── FEDERATION PROTOCOL ───────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="localMetrics && !federatedMetrics" class="border-b border-rule">

          <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
            <span class="e-label">JSON tree concatenation protocol</span>
            <span class="e-label text-stone-dark">No raw transaction records transmitted</span>
          </div>

          <div class="px-8 py-10 flex flex-col items-center">
            <p data-reveal="fade" class="e-label text-stone-dark mb-10 text-center tracking-[0.35em]">
              JSON model files only · banks → global aggregator
            </p>

            <div data-reveal class="flex items-center justify-center gap-6 w-full max-w-xl">
              <div class="flex flex-col gap-5">
                <div v-for="bank in fedBanks" :key="bank.id" class="flex items-center gap-4">
                  <div
                    class="w-11 h-11 flex flex-col items-center justify-center border transition-all duration-500"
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
                  <span class="e-label text-cobalt mt-0.5" style="font-size:7px">SERVER</span>
                </div>
                <p class="e-label text-stone text-center mt-3 leading-relaxed" style="letter-spacing:0.15em">
                  Global<br>aggregator
                </p>
              </div>
            </div>

            <div class="mt-8 flex items-center gap-2">
              <div v-if="isFederating" class="flex items-center gap-2">
                <div class="w-1.5 h-1.5 rounded-full bg-cobalt status-dot"></div>
                <span class="e-label text-cobalt">Receiving JSON model files…</span>
              </div>
              <span v-else class="e-label text-stone-dark">Awaiting federation trigger</span>
            </div>
          </div>
        </section>
      </Transition>

      <!-- ─── STEP 02 RESULTS ─────────────────────────────────────────── -->
      <Transition name="editorial">
        <section v-if="federatedMetrics && showFedSection">

          <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
            <div class="flex items-center gap-4">
              <span class="e-label text-cobalt">02</span>
              <div class="w-px h-3 bg-rule"></div>
              <span class="e-label">Post-federation results</span>
            </div>
            <span class="e-label text-stone-dark">After JSON tree concatenation</span>
          </div>

          <div data-reveal class="px-8 py-6 border-b border-rule flex items-start gap-6">
            <div class="w-px self-stretch bg-cobalt shrink-0"></div>
            <div class="flex-1">
              <p class="e-label text-cobalt mb-2">Blind spot eliminated</p>
              <p class="text-[0.9375rem] text-stone leading-relaxed max-w-2xl">
                The JSON Tree Concatenation Algorithm transferred fraud-detection intelligence from
                Bank 1 and Bank 3 to Bank 2 with <strong class="text-paper">zero raw transaction records</strong> exchanged.
              </p>
              <div class="flex flex-wrap gap-4 mt-4">
                <div class="border border-rule px-4 py-3 text-sm">
                  <span class="e-label block mb-2">Bank 2 AUPRC</span>
                  <span class="font-mono text-danger-text">0.5006</span>
                  <span class="text-stone mx-2">→</span>
                  <span class="font-mono text-cobalt font-semibold">0.9830</span>
                </div>
                <div class="border border-rule px-4 py-3 text-sm">
                  <span class="e-label block mb-2">Bank 2 F1-Score</span>
                  <span class="font-mono text-danger-text">0.0000</span>
                  <span class="text-stone mx-2">→</span>
                  <span class="font-mono text-cobalt font-semibold">0.8526</span>
                </div>
              </div>
            </div>
          </div>

          <div v-if="perBankFederated" class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-b border-rule">
            <div data-reveal><BankMetricCard bank-id="bank_1" bank-name="Bank 1" bank-label="High-risk profile" :auprc="perBankFederated.bank_1.auprc" :f1-score="perBankFederated.bank_1.f1_score" :is-federated="true" :delay="0" /></div>
            <div data-reveal data-delay="120"><BankMetricCard bank-id="bank_2" bank-name="Bank 2" bank-label="Retail / Recovered" :auprc="perBankFederated.bank_2.auprc" :f1-score="perBankFederated.bank_2.f1_score" :is-blind-spot="true" :is-federated="true" :delay="0" /></div>
            <div data-reveal data-delay="240"><BankMetricCard bank-id="bank_3" bank-name="Bank 3" bank-label="Mixed profile" :auprc="perBankFederated.bank_3.auprc" :f1-score="perBankFederated.bank_3.f1_score" :is-federated="true" :delay="0" /></div>
          </div>

          <div class="border-b border-rule">
            <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
              <span class="e-label">AUPRC comparison — local vs. federated</span>
              <span class="e-label text-stone-dark">Round 5 federation</span>
            </div>
            <div data-reveal class="px-8 py-8">
              <AuprcBarChart :local-metrics="localMetrics" :federated-auprc="federatedMetrics.global_model_metrics.auprc" />
            </div>
          </div>

          <div class="grid grid-cols-1 md:grid-cols-3 divide-y md:divide-y-0 md:divide-x divide-rule border-b border-rule">
            <div data-reveal class="px-8 py-8">
              <p class="e-label text-success-text mb-5">Federated global model</p>
              <p class="e-num-xl text-success-text">{{ (federatedMetrics.global_model_metrics.auprc * 100).toFixed(2) }}%</p>
              <p class="e-label mt-2 mb-5">AUPRC</p>
              <div class="border-t border-rule pt-5">
                <p class="e-num-md text-success-text">{{ federatedMetrics.global_model_metrics.f1_score.toFixed(4) }}</p>
                <p class="e-label mt-1.5">F1-Score</p>
              </div>
            </div>
            <div data-reveal data-delay="120" class="px-8 py-8">
              <p class="e-label text-warn-text mb-5">Privacy tax</p>
              <p class="e-num-xl text-warn-text">{{ federatedMetrics.privacy_tax }}</p>
              <p class="e-label mt-2 mb-5">AUPRC gap vs. centralized baseline</p>
              <div class="border-t border-rule pt-5">
                <p class="text-[0.875rem] text-stone leading-relaxed">
                  At only 1.46%, the trade-off strongly favours federation over centralized data pooling.
                </p>
              </div>
            </div>
            <div data-reveal data-delay="240" class="px-8 py-8">
              <p class="e-label text-stone mb-5">Centralized baseline</p>
              <p class="e-num-xl text-stone-light">{{ (federatedMetrics.centralized_baseline_reference.auprc * 100).toFixed(2) }}%</p>
              <p class="e-label mt-2 mb-5">AUPRC (raw data pooled — privacy violation)</p>
              <div class="border-t border-rule pt-5">
                <p class="text-[0.875rem] text-stone-dark leading-relaxed">
                  Reference upper bound. Requires all raw transaction data centralized — not permissible in regulated banking.
                </p>
              </div>
            </div>
          </div>

          <div v-if="featureImportance" class="border-b border-rule">
            <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
              <span class="e-label">Feature importance — global model (Round 5)</span>
              <div class="flex items-center gap-5">
                <span class="flex items-center gap-2 e-label">
                  <span class="w-2.5 h-1 bg-cobalt inline-block"></span>Engineered
                </span>
                <span class="flex items-center gap-2 e-label">
                  <span class="w-2.5 h-1 bg-rule-light inline-block"></span>Raw
                </span>
              </div>
            </div>
            <div data-reveal class="px-8 py-8">
              <FeatureImportanceChart :features="featureImportance.top_features" />
              <div class="mt-6 border-l border-cobalt pl-5">
                <p class="e-label text-cobalt mb-2">Key insight</p>
                <p class="text-[0.9375rem] text-stone leading-relaxed">
                  <strong class="text-paper">errorBalanceOrig</strong> (gain: 45,200) and
                  <strong class="text-paper">errorBalanceDest</strong> (gain: 21,500) are balance-anomaly
                  engineered features accounting for over <strong class="text-cobalt">77%</strong> of total model gain.
                </p>
              </div>
            </div>
          </div>

        </section>
      </Transition>

      <!-- ─── ALGORITHM ─────────────────────────────────────────────────── -->
      <section class="border-b border-rule">

        <div data-reveal="left" class="px-8 py-5 border-b border-rule flex items-center justify-between">
          <span class="e-label">JSON tree concatenation algorithm</span>
          <span class="e-label text-stone-dark">No gradient sharing · No FedAvg</span>
        </div>

        <div class="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-4 divide-y md:divide-y-0 md:divide-x divide-rule">
          <div
            v-for="(step, i) in algoSteps" :key="step.num"
            data-reveal :data-delay="i * 100"
            class="px-8 py-8 hover:bg-surface transition-colors duration-300"
          >
            <div class="flex items-center gap-3 mb-5">
              <span class="e-label text-cobalt">{{ step.num }}</span>
              <div class="w-px h-3 bg-rule"></div>
              <svg class="w-4 h-4 text-stone" viewBox="0 0 24 24" fill="currentColor">
                <path v-if="step.iconKey === 'bank'"  d="M4 10v7h3v-7H4zm6 0v7h3v-7h-3zM2 22h19v-3H2v3zm14-12v7h3v-7h-3zM11.5 1L2 6v2h19V6l-9.5-5z"/>
                <path v-else-if="step.iconKey === 'file'"  d="M14 2H6c-1.1 0-1.99.9-1.99 2L4 20c0 1.1.89 2 1.99 2H18c1.1 0 2-.9 2-2V8l-6-6zm2 16H8v-2h8v2zm0-4H8v-2h8v2zm-3-5V3.5L18.5 9H13z"/>
                <path v-else-if="step.iconKey === 'merge'" d="M17 20.41 18.41 19 15 15.59 13.59 17 17 20.41zM7.5 8H11v5.59L5.59 19 7 20.41l6-6V8h3.5L12 3.5 7.5 8z"/>
                <path v-else-if="step.iconKey === 'hub'"   d="M13 3v2.06c3.35.5 5.91 3.37 5.99 6.84H21C20.93 7.23 17.46 3.29 13 3zM4.01 12c.08-3.47 2.64-6.34 5.99-6.84V3C5.54 3.29 2.07 7.23 2 12H4.01zM11 21c-4.02-.49-7.27-3.74-7.97-7.97L1 13.05c.77 5.58 5.38 9.9 10.97 9.95H12v-2.06l-1 .06zm1-2.06V21h.03c5.59-.05 10.2-4.37 10.97-9.95l-2.03-.02C20.27 14.26 16.02 18 12 18.94z"/>
              </svg>
            </div>
            <h4 class="text-[1.0625rem] font-semibold text-paper mb-3 leading-tight">{{ step.title }}</h4>
            <p class="text-[0.9375rem] text-stone leading-relaxed">{{ step.desc }}</p>
          </div>
        </div>

        <div data-reveal class="px-8 py-8 border-t border-rule">
          <p class="e-label text-center mb-5">Theoretical basis — XGBoost additive scoring</p>
          <p class="font-mono text-[1rem] text-stone-light text-center">
            ŷ<sub>fed</sub>(x) = Σ<sub>k∈T₁</sub>fₖ(x) + Σ<sub>k∈T₂</sub>fₖ(x) + Σ<sub>k∈T₃</sub>fₖ(x)
          </p>
          <p class="e-label text-center text-stone-dark mt-3" style="letter-spacing:0.15em">
            Tree arrays from K₁ + K₂ + K₃ estimators are structurally identical in JSON schema — concatenation is lossless
          </p>
        </div>

        <div data-reveal class="border-t border-rule px-8 py-6 flex items-start gap-5">
          <div class="w-8 h-8 border border-rule flex items-center justify-center shrink-0">
            <svg class="w-4 h-4 text-stone" viewBox="0 0 24 24" fill="currentColor">
              <path d="M18 8h-1V6c0-2.76-2.24-5-5-5S7 3.24 7 6v2H6c-1.1 0-2 .9-2 2v10c0 1.1.9 2 2 2h12c1.1 0 2-.9 2-2V10c0-1.1-.9-2-2-2zm-6 9c-1.1 0-2-.9-2-2s.9-2 2-2 2 .9 2 2-.9 2-2 2zm3.1-9H8.9V6c0-1.71 1.39-3.1 3.1-3.1 1.71 0 3.1 1.39 3.1 3.1v2z"/>
            </svg>
          </div>
          <div>
            <p class="text-[1rem] font-semibold text-paper mb-2">Raw-data isolation guarantee</p>
            <p class="text-[0.9375rem] text-stone leading-relaxed">
              At no stage are raw transaction records, customer identifiers, or account balances transmitted.
              Only structural model artifacts — split features, thresholds, leaf scores — are exchanged between institutions.
            </p>
          </div>
        </div>

      </section>

      <!-- ─── SECOND MARQUEE (reversed direction) ───────────────────────── -->
      <div class="border-b border-rule py-3 overflow-hidden" aria-hidden="true">
        <div class="marquee-track">
          <div class="marquee-inner marquee-inner--reverse">
            <template v-for="item in [...marqueeItems, ...marqueeItems]" :key="'r' + item">
              <span class="e-label text-stone-dark px-8" style="letter-spacing:0.18em">{{ item }}</span>
              <span class="e-label text-rule-soft px-2">·</span>
            </template>
          </div>
          <div class="marquee-inner marquee-inner--reverse" aria-hidden="true">
            <template v-for="item in [...marqueeItems, ...marqueeItems]" :key="'r2' + item">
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
    <footer data-reveal="fade" class="px-8 py-6 flex items-center justify-between">
      <span class="e-label">Sothun Darachhat · Bachelor's Thesis · 2026</span>
      <span class="e-label text-stone-dark">Dataset: PaySim Synthetic Financial Transactions · 6.35M Records</span>
    </footer>

  </div>
</template>
