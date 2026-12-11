<script setup lang="ts">
const { t } = useI18n()

const isTechMode = ref(false)
const activeIndex = ref(0)

const layerKeys = ['layer1', 'layer2', 'layer3', 'layer4', 'layer5'] as const

const progressPercent = computed(() => ((activeIndex.value + 1) / layerKeys.length) * 100)
</script>

<template>
  <section class="border-b border-rule">
    <!-- Section Header + Simple/Technical Toggle -->
    <div
      data-reveal="left"
      class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col md:flex-row md:items-center justify-between gap-3"
    >
      <div class="flex flex-col sm:flex-row sm:items-center gap-1.5 sm:gap-4">
        <span class="e-label">{{ t('architecture.title') }}</span>
        <span class="e-label text-stone-dark">{{ t('architecture.sub') }}</span>
      </div>

      <!-- Mode Toggle -->
      <div class="inline-flex items-center border border-rule bg-surface/50 p-0.5 self-start md:self-auto">
        <button
          type="button"
          class="px-3 py-1.5 text-[11px] font-mono uppercase tracking-wider transition-all duration-300"
          :class="!isTechMode ? 'bg-cobalt text-white' : 'text-stone hover:text-paper'"
          @click="isTechMode = false"
        >
          {{ t('architecture.simpleMode') }}
        </button>
        <button
          type="button"
          class="px-3 py-1.5 text-[11px] font-mono uppercase tracking-wider transition-all duration-300"
          :class="isTechMode ? 'bg-cobalt text-white' : 'text-stone hover:text-paper'"
          @click="isTechMode = true"
        >
          {{ t('architecture.techMode') }}
        </button>
      </div>
    </div>

    <!-- Connected 5-Layer Pipeline -->
    <div class="relative px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
      <!-- Vertical Rail + Animated Progress -->
      <div
        class="hidden sm:block absolute left-9 lg:left-11 top-10 bottom-10 w-px bg-rule"
        aria-hidden="true"
      >
        <div
          class="w-full bg-cobalt transition-all duration-500 ease-out"
          :style="{ height: `${progressPercent}%` }"
        />
      </div>

      <div class="space-y-4">
        <template v-for="(key, i) in layerKeys" :key="key">
          <!-- Privacy Boundary Divider between Layer 03 (Local) and Layer 04 (Server) -->
          <div
            v-if="i === 3"
            data-reveal
            class="relative sm:pl-10 py-2"
          >
            <div class="border border-dashed border-cobalt/60 bg-cobalt/5 px-4 py-2.5 flex items-center justify-between gap-3 overflow-hidden relative">
              <div class="flex items-center gap-2.5 z-10">
                <span class="w-2 h-2 rounded-full bg-cobalt animate-ping-slow shrink-0" />
                <span class="font-mono text-[10px] sm:text-[11px] tracking-[0.14em] text-cobalt uppercase">
                  {{ t('architecture.privacyBoundary') }}
                </span>
              </div>
              <div class="hidden md:flex items-center gap-1.5 z-10 shrink-0">
                <span class="w-1.5 h-1.5 rounded-full bg-cobalt/40 flow-dot flow-dot-1" />
                <span class="w-1.5 h-1.5 rounded-full bg-cobalt/70 flow-dot flow-dot-2" />
                <span class="w-1.5 h-1.5 rounded-full bg-cobalt flow-dot flow-dot-3" />
              </div>
            </div>
          </div>

          <!-- Layer Card -->
          <div
            data-reveal
            :data-delay="i * 90"
            class="relative sm:pl-10 group cursor-pointer"
            @click="activeIndex = i"
            @mouseenter="activeIndex = i"
          >
            <!-- Rail Node Dot -->
            <div
              class="hidden sm:flex absolute left-[13px] lg:left-[13px] top-6 w-3 h-3 rounded-full border transition-all duration-300 items-center justify-center"
              :class="activeIndex === i
                ? 'border-cobalt bg-cobalt scale-110 shadow-[0_0_12px_rgba(59,130,246,0.55)]'
                : 'border-rule bg-surface group-hover:border-cobalt/60'"
            />

            <div
              class="border transition-all duration-300 p-4 sm:p-5 lg:p-6"
              :class="activeIndex === i
                ? 'border-cobalt/60 bg-surface/60'
                : 'border-rule bg-surface/20 hover:bg-surface/40'"
            >
              <!-- Card Top Row -->
              <div class="flex flex-wrap items-center justify-between gap-2 mb-3">
                <div class="flex items-center gap-3">
                  <span class="font-mono text-xs text-cobalt font-semibold">
                    {{ t(`architecture.${key}.num`) }}
                  </span>
                  <div class="w-px h-3 bg-rule" />
                  <span class="e-label text-stone-dark">
                    {{ t(`architecture.${key}.tag`) }}
                  </span>
                </div>

                <span
                  v-if="isTechMode"
                  class="font-mono text-[11px] text-stone-light border border-rule px-2 py-0.5 bg-surface/70"
                >
                  {{ t(`architecture.${key}.module`) }}
                </span>
              </div>

              <!-- Title -->
              <h3 class="text-[1rem] sm:text-[1.125rem] font-semibold text-paper mb-2 leading-snug">
                {{ t(`architecture.${key}.title`) }}
              </h3>

              <!-- Animated Simple vs Technical Description -->
              <Transition name="fade-slide" mode="out-in">
                <p
                  :key="isTechMode ? `${key}-tech` : `${key}-simple`"
                  class="text-[0.875rem] sm:text-[0.9375rem] leading-relaxed mb-4"
                  :class="isTechMode ? 'font-mono text-[0.8125rem] text-stone-light' : 'text-stone'"
                >
                  {{ isTechMode ? t(`architecture.${key}.tech`) : t(`architecture.${key}.simple`) }}
                </p>
              </Transition>

              <!-- Layer 05 Animated Recovery Comparison Bar -->
              <div
                v-if="key === 'layer5'"
                class="mb-4 p-3 border border-rule/80 bg-surface/40 space-y-2.5"
              >
                <div>
                  <div class="flex justify-between text-[11px] font-mono text-stone mb-1">
                    <span>{{ t('architecture.beforeLabel') }}</span>
                    <span>0.5006 AUPRC</span>
                  </div>
                  <div class="h-1.5 w-full bg-rule/50 overflow-hidden">
                    <div
                      class="h-full bg-stone-dark transition-all duration-700 ease-out"
                      :style="{ width: activeIndex === 4 ? '50.06%' : '12%' }"
                    />
                  </div>
                </div>

                <div>
                  <div class="flex justify-between text-[11px] font-mono text-paper mb-1">
                    <span>{{ t('architecture.afterLabel') }}</span>
                    <span class="text-cobalt font-semibold">0.9830 AUPRC</span>
                  </div>
                  <div class="h-1.5 w-full bg-rule/50 overflow-hidden">
                    <div
                      class="h-full bg-cobalt transition-all duration-700 ease-out"
                      :style="{ width: activeIndex === 4 ? '98.30%' : '24%' }"
                    />
                  </div>
                </div>
              </div>

              <!-- Badges -->
              <div class="flex flex-wrap gap-2">
                <span
                  v-for="b in ['badge1', 'badge2', 'badge3']"
                  :key="b"
                  class="font-mono text-[11px] px-2.5 py-1 border border-rule text-stone-light bg-surface/50"
                >
                  {{ t(`architecture.${key}.${b}`) }}
                </span>
              </div>
            </div>
          </div>
        </template>
      </div>
    </div>
  </section>
</template>

<style scoped>
.fade-slide-enter-active,
.fade-slide-leave-active {
  transition: opacity 0.22s ease, transform 0.22s ease;
}
.fade-slide-enter-from {
  opacity: 0;
  transform: translateY(4px);
}
.fade-slide-leave-to {
  opacity: 0;
  transform: translateY(-4px);
}

@keyframes pingSlow {
  0%, 100% {
    transform: scale(1);
    opacity: 0.9;
  }
  50% {
    transform: scale(1.45);
    opacity: 0.4;
  }
}
.animate-ping-slow {
  animation: pingSlow 2.2s cubic-bezier(0.4, 0, 0.6, 1) infinite;
}

@keyframes flowPulse {
  0%, 100% {
    opacity: 0.25;
    transform: translateX(0);
  }
  50% {
    opacity: 1;
    transform: translateX(4px);
  }
}
.flow-dot {
  animation: flowPulse 1.5s ease-in-out infinite;
}
.flow-dot-2 {
  animation-delay: 0.25s;
}
.flow-dot-3 {
  animation-delay: 0.5s;
}
</style>
