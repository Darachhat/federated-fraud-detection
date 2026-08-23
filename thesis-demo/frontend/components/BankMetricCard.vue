<script setup lang="ts">
const { t } = useI18n()

// ── Props ──────────────────────────────────────────────────────────────────
interface Props {
  bankId:      'bank_1' | 'bank_2' | 'bank_3'
  bankName:    string
  bankLabel:   string
  auprc:       number
  f1Score:     number
  isBlindSpot?: boolean
  isFederated?: boolean
  note?:        string
  delay?:       number
}

const props = withDefaults(defineProps<Props>(), {
  isBlindSpot: false,
  isFederated: false,
  note: '',
  delay: 0
})

// ── Editorial color palette (desaturated, monochromatic foundation)
// Bank 1: cobalt accent
// Bank 2: danger red when blind spot, success green when recovered
// Bank 3: neutral (stone → paper gradient based on performance)
const theme = computed(() => {
  if (props.bankId === 'bank_2') {
    if (props.isFederated) {
      return {
        numColor:    'text-success-text',
        barColor:    'bg-success',
        barHex:      '#1A7A4A',
        dimBg:       'bg-success-dim',
        borderAccent:'border-success-border'
      }
    }
    return {
      numColor:    'text-danger-text',
      barColor:    'bg-danger',
      barHex:      '#CC2A2A',
      dimBg:       'bg-danger-dim',
      borderAccent:'border-danger-border'
    }
  }
  if (props.bankId === 'bank_1') {
    return {
      numColor:    'text-cobalt',
      barColor:    'bg-cobalt',
      barHex:      '#0047FF',
      dimBg:       'bg-cobalt-dim',
      borderAccent:'border-cobalt/30'
    }
  }
  // bank_3: neutral but becomes cobalt in federated state
  return {
    numColor:    props.isFederated ? 'text-cobalt' : 'text-stone-light',
    barColor:    props.isFederated ? 'bg-cobalt' : 'bg-rule-light',
    barHex:      props.isFederated ? '#0047FF' : '#3A3A3A',
    dimBg:       'bg-surface',
    borderAccent:'border-rule'
  }
})

// ── Computed ───────────────────────────────────────────────────────────────
const auprcPercent = computed(() => (props.auprc * 100).toFixed(2))
const f1Display    = computed(() => props.f1Score.toFixed(4))
const auprcWidth   = computed(() => `${Math.min(props.auprc * 100, 100)}%`)
const f1Width      = computed(() => `${Math.min(props.f1Score * 100, 100)}%`)

const animStyle = computed(() => ({
  animationDelay: `${props.delay}ms`
}))
</script>

<template>
  <!-- Editorial card: sharp edges, shared 1px borders, no standalone card radius -->
  <div
    class="px-4 sm:px-6 lg:px-8 py-5 sm:py-6 lg:py-8 animate-editorial-reveal"
    :style="animStyle"
  >

    <!-- ── Header row ──────────────────────────────────────────────────── -->
    <div class="flex items-start justify-between mb-5 sm:mb-7 gap-2">
      <!-- Bank identifier block -->
      <div>
        <p class="e-label mb-1.5 sm:mb-2 text-[10px] sm:text-[11px]">{{ bankId.replace('_', ' ').toUpperCase() }}</p>
        <h3 class="text-[1rem] sm:text-[1.125rem] font-semibold text-paper leading-tight">{{ bankName }}</h3>
        <p class="text-[0.8125rem] sm:text-[0.875rem] text-stone mt-0.5">{{ bankLabel }}</p>
      </div>

      <!-- Status chip: thin border, uppercase tracked label -->
      <div
        v-if="isBlindSpot && !isFederated"
        class="border border-danger-border px-2.5 py-1 flex items-center gap-1.5"
        style="border-radius:2px"
      >
        <svg class="w-2.5 h-2.5 text-danger-text shrink-0" viewBox="0 0 24 24" fill="currentColor">
          <path d="M1 21h22L12 2 1 21zm12-3h-2v-2h2v2zm0-4h-2v-4h2v4z"/>
        </svg>
        <span class="e-label text-danger-text" style="letter-spacing:0.2em">{{ t('card.blindSpotChip') }}</span>
      </div>

      <div
        v-else-if="isFederated && bankId === 'bank_2'"
        class="border border-success-border px-2.5 py-1 flex items-center gap-1.5"
        style="border-radius:2px"
      >
        <svg class="w-2.5 h-2.5 text-success-text shrink-0" viewBox="0 0 24 24" fill="currentColor">
          <path d="M12 2C6.48 2 2 6.48 2 12s4.48 10 10 10 10-4.48 10-10S17.52 2 12 2zm-2 15l-5-5 1.41-1.41L10 14.17l7.59-7.59L19 8l-9 9z"/>
        </svg>
        <span class="e-label text-success-text" style="letter-spacing:0.2em">{{ t('card.recoveredChip') }}</span>
      </div>
    </div>

    <!-- ── AUPRC ──────────────────────────────────────────────────────── -->
    <div class="mb-6">
      <div class="flex items-baseline justify-between mb-3">
        <span class="e-label">{{ t('card.auprc') }}</span>
        <span class="e-num-lg" :class="theme.numColor">{{ auprcPercent }}%</span>
      </div>
      <!-- Hairline progress bar — editorial 1px track -->
      <div class="e-bar-track">
        <div class="e-bar-fill" :class="theme.barColor" :style="{ width: auprcWidth }"></div>
      </div>
    </div>

    <!-- ── F1-Score ───────────────────────────────────────────────────── -->
    <div>
      <div class="flex items-baseline justify-between mb-3">
        <span class="e-label">{{ t('card.f1') }}</span>
        <span
          class="e-num-md"
          :class="f1Score === 0 && !isFederated ? 'text-danger-text' : theme.numColor"
        >{{ f1Display }}</span>
      </div>
      <div class="e-bar-track">
        <div
          class="e-bar-fill"
          :class="f1Score === 0 && !isFederated ? 'bg-danger/40' : theme.barColor"
          :style="{ width: f1Score === 0 && !isFederated ? '1px' : f1Width }"
        ></div>
      </div>
      <p
        v-if="f1Score === 0 && isBlindSpot && !isFederated"
        class="e-label text-danger-text mt-3"
        style="letter-spacing:0.18em"
      >
        {{ t('card.zeroFraudNote') }}
      </p>
    </div>

    <!-- ── Recovery note for Bank 2 post-federation ───────────────────── -->
    <div v-if="isFederated && bankId === 'bank_2'" class="mt-6 border-t border-rule pt-5">
      <div class="flex items-center gap-2 mb-2">
        <svg class="w-3.5 h-3.5 text-success-text shrink-0" viewBox="0 0 24 24" fill="currentColor">
          <path d="M16 6l2.29 2.29-4.88 4.88-4-4L2 16.59 3.41 18l6-6 4 4 6.3-6.29L22 12V6z"/>
        </svg>
        <span class="e-label text-success-text">{{ t('card.recoveryLabel') }}</span>
      </div>
      <p class="text-[0.875rem] text-stone">
        {{ t('card.recoveryDetail') }}
      </p>
    </div>

  </div>
</template>
