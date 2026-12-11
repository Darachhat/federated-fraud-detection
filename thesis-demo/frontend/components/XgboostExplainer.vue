<script setup lang="ts">
const { t } = useI18n()

const reasonKeys = ['r1', 'r2', 'r3', 'r4'] as const
</script>

<template>
  <section class="border-b border-rule">
    <!-- Section Header -->
    <div
      data-reveal="left"
      class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col sm:flex-row sm:items-center justify-between gap-2"
    >
      <span class="e-label">{{ t('xgboostSection.title') }}</span>
      <span class="e-label text-stone-dark">{{ t('xgboostSection.sub') }}</span>
    </div>

    <!-- Part 1: What is XGBoost? -->
    <div class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8 border-b border-rule bg-surface/25">
      <div class="grid grid-cols-1 lg:grid-cols-12 gap-6 items-center">
        <div data-reveal class="lg:col-span-7">
          <p class="font-mono text-[10px] tracking-[0.18em] text-cobalt uppercase mb-2">
            {{ t('xgboostSection.whatTag') }}
          </p>
          <h3 class="text-[1.125rem] sm:text-[1.375rem] font-semibold text-paper mb-3 leading-snug">
            {{ t('xgboostSection.whatTitle') }}
          </h3>
          <p class="text-[0.875rem] sm:text-[0.9375rem] text-stone leading-relaxed">
            {{ t('xgboostSection.whatDesc') }}
          </p>
        </div>

        <!-- Additive Tree Equation Card -->
        <div
          data-reveal
          data-delay="100"
          class="lg:col-span-5 border border-rule bg-ink p-4 sm:p-5"
        >
          <div class="flex items-center justify-between gap-2 mb-3">
            <span class="font-mono text-[10px] tracking-[0.16em] text-stone-dark uppercase">
              ADDITIVE ENSEMBLE
            </span>
            <span class="font-mono text-[10px] text-cobalt">
              K = 100 TREES
            </span>
          </div>
          <p class="font-mono text-[0.9375rem] sm:text-[1.0625rem] text-paper text-center py-2 border-y border-rule/70">
            ŷᵢ = Σ<sub>k=1..100</sub> f<sub>k</sub>(xᵢ), &nbsp; f<sub>k</sub> ∈ ℱ
          </p>
          <p class="text-[0.75rem] text-stone mt-3 leading-relaxed text-center">
            {{ t('xgboostSection.whatFormulaNote') }}
          </p>
        </div>
      </div>
    </div>

    <!-- Part 2: 4 Reasons We Chose XGBoost -->
    <div class="px-4 sm:px-6 lg:px-8 pt-5 pb-3 border-b border-rule bg-surface/10">
      <span class="font-mono text-[10px] tracking-[0.18em] text-stone-dark uppercase">
        {{ t('xgboostSection.whyLabel') }}
      </span>
    </div>

    <div class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 divide-y sm:divide-y-0 sm:divide-x divide-rule">
      <article
        v-for="(key, i) in reasonKeys"
        :key="key"
        data-reveal
        :data-delay="i * 80"
        class="px-5 sm:px-6 lg:px-8 py-6 sm:py-7 hover:bg-surface/50 transition-colors duration-300"
      >
        <div class="flex items-center gap-3 mb-4">
          <span class="font-mono text-xs text-cobalt font-semibold">
            {{ t(`xgboostSection.reasons.${key}.num`) }}
          </span>
          <div class="w-px h-3 bg-rule" />
          <span class="font-mono text-[10px] tracking-[0.14em] text-stone-dark uppercase">
            {{ t(`xgboostSection.reasons.${key}.tag`) }}
          </span>
        </div>
        <h4 class="text-[0.9375rem] sm:text-[1rem] font-semibold text-paper mb-2 leading-snug">
          {{ t(`xgboostSection.reasons.${key}.title`) }}
        </h4>
        <p class="text-[0.8125rem] sm:text-[0.875rem] text-stone leading-relaxed">
          {{ t(`xgboostSection.reasons.${key}.desc`) }}
        </p>
      </article>
    </div>
  </section>
</template>
