<script setup lang="ts">
const { t } = useI18n()

const activePhase = ref(0)
let timer: ReturnType<typeof setInterval> | null = null

const phaseKeys = ['step1', 'step2', 'step3', 'step4'] as const

onMounted(() => {
  timer = setInterval(() => {
    activePhase.value = (activePhase.value + 1) % 4
  }, 1400)
})

onUnmounted(() => {
  if (timer) clearInterval(timer)
})
</script>

<template>
  <div
    data-reveal
    data-delay="150"
    class="border border-rule bg-surface/60 backdrop-blur-sm overflow-hidden"
  >
    <!-- Top Status Bar -->
    <div class="px-4 py-2.5 border-b border-rule flex items-center justify-between gap-2 bg-surface/90">
      <div class="flex items-center gap-2 min-w-0">
        <span class="w-2 h-2 rounded-full bg-cobalt animate-pulse shrink-0" />
        <span class="font-mono text-[10px] tracking-[0.14em] text-paper uppercase truncate">
          {{ t('fraudFlow.headerTitle') }}
        </span>
      </div>
      <span class="font-mono text-[10px] px-2 py-0.5 border border-cobalt/40 text-cobalt bg-cobalt/10 shrink-0">
        {{ t('fraudFlow.treesBadge') }}
      </span>
    </div>

    <!-- Clean 2-Track Flow (Zero SVG text collision, responsive in EN/KM/KO) -->
    <div class="p-4 sm:p-5 space-y-4 bg-ink/50">
      <!-- Track 1: Normal Payment ($45) -->
      <div class="border border-rule/80 bg-surface/50 p-3 space-y-2.5">
        <div class="flex items-center justify-between gap-2">
          <span class="font-mono text-[11px] text-stone-light truncate">
            {{ t('fraudFlow.normalTxn') }}
          </span>
          <span class="font-mono text-[10px] px-2 py-0.5 border border-success/40 text-success-text bg-success/10 shrink-0">
            ✓ {{ t('fraudFlow.approved') }}
          </span>
        </div>
        <p class="font-mono text-[10px] text-stone">
          {{ t('fraudFlow.normalCheck') }}
        </p>

        <!-- Smooth animated track -->
        <div class="relative h-1.5 w-full bg-rule/70 overflow-hidden">
          <div class="track-pulse-normal absolute inset-y-0 w-1/3 bg-success" />
        </div>
      </div>

      <!-- Track 2: Fraud Transfer ($1,000) -->
      <div
        class="border p-3 space-y-2.5 transition-colors duration-300"
        :class="activePhase >= 2 ? 'border-danger/60 bg-danger/5' : 'border-rule/80 bg-surface/50'"
      >
        <div class="flex items-center justify-between gap-2">
          <span class="font-mono text-[11px] text-danger-text font-semibold truncate">
            {{ t('fraudFlow.fraudStart') }}
          </span>
          <span
            class="font-mono text-[10px] px-2 py-0.5 border shrink-0 transition-all duration-300"
            :class="activePhase === 3
              ? 'border-danger bg-danger text-white font-semibold'
              : 'border-danger/40 text-danger-text bg-danger/10'"
          >
            ✕ {{ t('fraudFlow.detected') }}
          </span>
        </div>
        <p
          class="font-mono text-[10px] transition-colors duration-300"
          :class="activePhase >= 1 ? 'text-danger-text' : 'text-stone'"
        >
          {{ t('fraudFlow.fraudCheck') }}
        </p>

        <!-- Model Evaluation Gate Progress Bar -->
        <div class="relative h-1.5 w-full bg-rule/70 overflow-hidden">
          <div
            class="h-full transition-all duration-500 ease-out"
            :class="activePhase === 3 ? 'bg-danger w-full' : activePhase === 2 ? 'bg-cobalt w-3/4' : activePhase === 1 ? 'bg-danger w-1/2' : 'bg-danger w-1/4'"
          />
        </div>

        <!-- Model Gate Pill -->
        <div class="flex items-center justify-between gap-2 pt-0.5">
          <span class="font-mono text-[10px] text-cobalt font-medium">
            {{ t('fraudFlow.gate') }}
          </span>
          <span class="font-mono text-[10px] text-stone">
            {{ phaseKeys[activePhase] ? t(`fraudFlow.${phaseKeys[activePhase]}`) : '' }}
          </span>
        </div>
      </div>
    </div>

    <!-- Thin 4-Segment Progress Bar (non-clickable indicator, not tab-like) -->
    <div class="grid grid-cols-4 gap-px bg-rule border-t border-rule">
      <div
        v-for="(key, idx) in phaseKeys"
        :key="key"
        class="h-1 transition-colors duration-300"
        :class="idx <= activePhase ? 'bg-cobalt' : 'bg-surface'"
      />
    </div>

    <!-- Plain-Language Caption -->
    <div class="px-4 py-3 bg-surface/40">
      <p class="text-[0.75rem] text-stone leading-relaxed">
        {{ t('fraudFlow.caption') }}
      </p>
    </div>
  </div>
</template>

<style scoped>
@keyframes glideRight {
  0% {
    transform: translateX(-100%);
  }
  100% {
    transform: translateX(350%);
  }
}

.track-pulse-normal {
  animation: glideRight 2.8s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}
</style>
