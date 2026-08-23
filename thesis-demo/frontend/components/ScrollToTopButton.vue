<script setup lang="ts">
const { t } = useI18n()

interface Props {
  threshold?: number
}

const props = withDefaults(defineProps<Props>(), {
  threshold: 280
})

const isVisible = ref(false)

function checkScroll() {
  const y = window.scrollY || document.documentElement.scrollTop
  isVisible.value = y > props.threshold
}

onMounted(() => {
  // Check on mount
  checkScroll()

  // Native scroll listener
  window.addEventListener('scroll', checkScroll, { passive: true })

  // Hook into Lenis if available
  const tryLenis = () => {
    const lenis = (window as any).__lenis_instance
    if (lenis) {
      lenis.on('scroll', ({ scroll }: { scroll: number }) => {
        isVisible.value = scroll > props.threshold
      })
    }
  }
  setTimeout(tryLenis, 300)

  onUnmounted(() => {
    window.removeEventListener('scroll', checkScroll)
  })
})

function scrollToTop() {
  const lenis = (window as any).__lenis_instance
  if (lenis) {
    lenis.scrollTo(0, {
      duration: 1.2,
      easing: (t: number) => Math.min(1, 1.001 - Math.pow(2, -10 * t))
    })
  } else {
    window.scrollTo({
      top: 0,
      behavior: 'smooth'
    })
  }
}
</script>

<template>
  <Transition name="scroll-top-fade">
    <button
      v-show="isVisible"
      id="scroll-to-top"
      type="button"
      :aria-label="t('nav.scrollToTop')"
      :title="t('nav.scrollToTop')"
      class="fixed bottom-6 right-6 sm:bottom-8 sm:right-8 z-40 group flex items-center gap-2 px-3 py-2.5 sm:px-3.5 sm:py-2.5 bg-ink/90 backdrop-blur-md border border-rule hover:border-cobalt text-stone hover:text-paper shadow-2xl transition-all duration-300 hover:scale-105 active:scale-95 cursor-pointer select-none"
      style="border-radius: 2px;"
      @click="scrollToTop"
    >
      <!-- Upward chevron icon with hover bounce -->
      <svg
        class="w-4 h-4 text-stone group-hover:text-cobalt transition-all duration-300 group-hover:-translate-y-0.5 shrink-0"
        viewBox="0 0 24 24"
        fill="none"
        stroke="currentColor"
        stroke-width="2.2"
        stroke-linecap="round"
        stroke-linejoin="round"
        aria-hidden="true"
      >
        <path d="M18 15l-6-6-6 6"/>
      </svg>
      <span class="e-label text-[10px] sm:text-[10.5px] text-stone-light group-hover:text-paper tracking-widest font-mono">
        TOP
      </span>
    </button>
  </Transition>
</template>

<style scoped>
.scroll-top-fade-enter-active,
.scroll-top-fade-leave-active {
  transition: opacity 0.3s cubic-bezier(0.16, 1, 0.3, 1), transform 0.3s cubic-bezier(0.16, 1, 0.3, 1);
}

.scroll-top-fade-enter-from,
.scroll-top-fade-leave-to {
  opacity: 0;
  transform: translateY(14px) scale(0.92);
}
</style>
