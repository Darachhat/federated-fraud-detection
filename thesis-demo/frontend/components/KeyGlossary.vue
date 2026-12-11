<script setup lang="ts">
const { t } = useI18n()

type Category = 'all' | 'metrics' | 'algorithm' | 'data'

const activeTab = ref<Category>('all')
const query = ref('')

const tabs: Category[] = ['all', 'metrics', 'algorithm', 'data']
const itemKeys = [
  'auprc',
  'f1',
  'concat',
  'blindSpot',
  'nonIid',
  'privacyTax',
  'xgboost',
  'balanceError',
  'fedVsCentral'
] as const

const filteredKeys = computed(() => {
  const q = query.value.trim().toLowerCase()
  return itemKeys.filter((key) => {
    const cat = t(`glossary.items.${key}.cat`)
    const matchesTab = activeTab.value === 'all' || cat === activeTab.value
    if (!matchesTab) return false
    if (!q) return true
    const term = t(`glossary.items.${key}.term`).toLowerCase()
    const meaning = t(`glossary.items.${key}.meaning`).toLowerCase()
    const example = t(`glossary.items.${key}.example`).toLowerCase()
    return term.includes(q) || meaning.includes(q) || example.includes(q)
  })
})
</script>

<template>
  <section class="border-b border-rule">
    <!-- Section Header + Filter Tabs + Search -->
    <div
      data-reveal="left"
      class="px-4 sm:px-6 lg:px-8 py-4 sm:py-5 border-b border-rule flex flex-col lg:flex-row lg:items-center justify-between gap-4"
    >
      <div class="flex flex-col sm:flex-row sm:items-center gap-1.5 sm:gap-4">
        <span class="e-label">{{ t('glossary.title') }}</span>
        <span class="e-label text-stone-dark">{{ t('glossary.sub') }}</span>
      </div>

      <div class="flex flex-col sm:flex-row sm:items-center gap-3">
        <!-- Category Filter Tabs -->
        <div class="inline-flex flex-wrap items-center border border-rule bg-surface/50 p-0.5">
          <button
            v-for="tab in tabs"
            :key="tab"
            type="button"
            class="px-2.5 sm:px-3 py-1.5 text-[11px] font-mono uppercase tracking-wider transition-all duration-300"
            :class="activeTab === tab ? 'bg-cobalt text-white' : 'text-stone hover:text-paper'"
            @click="activeTab = tab"
          >
            {{ t(`glossary.tabs.${tab}`) }}
          </button>
        </div>

        <!-- Search Input -->
        <input
          v-model="query"
          type="search"
          :placeholder="t('glossary.searchPlaceholder')"
          class="bg-surface/50 border border-rule px-3 py-1.5 text-xs font-mono text-paper placeholder:text-stone-dark focus:outline-none focus:border-cobalt transition-colors w-full sm:w-56"
        />
      </div>
    </div>

    <!-- Cards Grid with Smooth Reflow -->
    <div class="px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
      <TransitionGroup
        v-if="filteredKeys.length > 0"
        name="glossary-grid"
        tag="div"
        class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4"
      >
        <article
          v-for="(key, i) in filteredKeys"
          :key="key"
          data-reveal
          :data-delay="i * 60"
          class="border border-rule bg-surface/20 hover:bg-surface/45 hover:border-cobalt/50 transition-all duration-300 p-4 sm:p-5 flex flex-col justify-between gap-4"
        >
          <div>
            <!-- Tag & Index -->
            <div class="flex items-center justify-between gap-2 mb-3">
              <span class="font-mono text-[10px] tracking-[0.16em] text-cobalt uppercase">
                {{ t(`glossary.items.${key}.tag`) }}
              </span>
              <span class="font-mono text-[10px] text-stone-dark">
                0{{ itemKeys.indexOf(key) + 1 }}
              </span>
            </div>

            <!-- Term Title -->
            <h3 class="text-[1rem] sm:text-[1.0625rem] font-semibold text-paper mb-2 leading-snug">
              {{ t(`glossary.items.${key}.term`) }}
            </h3>

            <!-- Plain-Language Meaning -->
            <p class="text-[0.875rem] text-stone leading-relaxed">
              {{ t(`glossary.items.${key}.meaning`) }}
            </p>
          </div>

          <!-- Concrete Example Box -->
          <div class="border-l-2 border-cobalt bg-cobalt/5 px-3 py-2.5">
            <p class="font-mono text-[10px] tracking-[0.14em] text-cobalt uppercase mb-1">
              {{ t('glossary.exampleLabel') }}
            </p>
            <p class="text-[0.8125rem] text-stone-light leading-relaxed">
              {{ t(`glossary.items.${key}.example`) }}
            </p>
          </div>
        </article>
      </TransitionGroup>

      <p
        v-else
        class="text-center font-mono text-xs text-stone-dark py-8"
      >
        {{ t('glossary.emptyState') }}
      </p>
    </div>
  </section>
</template>

<style scoped>
.glossary-grid-move,
.glossary-grid-enter-active,
.glossary-grid-leave-active {
  transition: all 0.28s ease;
}
.glossary-grid-enter-from,
.glossary-grid-leave-to {
  opacity: 0;
  transform: translateY(8px);
}
.glossary-grid-leave-active {
  position: absolute;
}
</style>
