<script setup lang="ts">
const { t } = useI18n()
const { sections, activeIndex, goToSection } = useSectionTour()
</script>

<template>
  <nav
    class="hidden xl:flex fixed right-4 top-1/2 -translate-y-1/2 z-40 flex-col items-end gap-2.5"
    aria-label="Section Tour Navigation"
  >
    <button
      v-for="(sec, idx) in sections"
      :key="sec.id"
      type="button"
      class="group flex items-center gap-2.5 py-0.5 focus:outline-none"
      :aria-label="t(`tour.sections.${sec.key}`)"
      @click="goToSection(sec.id)"
    >
      <!-- Hover Section Label -->
      <span
        class="font-mono text-[10px] tracking-wider px-2 py-0.5 border border-rule bg-surface/95 text-paper opacity-0 group-hover:opacity-100 transition-opacity duration-200 pointer-events-none whitespace-nowrap"
      >
        {{ t(`tour.sections.${sec.key}`) }}
      </span>

      <!-- Active ✦ Star or Inactive Dot -->
      <span
        v-if="activeIndex === idx"
        class="text-cobalt text-xs leading-none w-3.5 text-center transition-transform duration-300 scale-125"
      >
        ✦
      </span>
      <span
        v-else
        class="w-1.5 h-1.5 rounded-full bg-rule-light group-hover:bg-cobalt transition-all duration-200 mx-1"
      />
    </button>
  </nav>
</template>
