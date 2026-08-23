/**
 * useScrollReveal — Scroll-triggered reveal composable
 *
 * Observes all [data-reveal] elements and adds 'is-visible'
 * when they enter the viewport. Supports stagger groups via
 * [data-reveal-group] with [data-stagger] delay index.
 */
export function useScrollReveal() {
  onMounted(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const el = entry.target as HTMLElement
            // Stagger delay from data attribute
            const delay = el.dataset.delay ? parseInt(el.dataset.delay) : 0
            setTimeout(() => {
              el.classList.add('is-visible')
            }, delay)
            observer.unobserve(el)
          }
        })
      },
      {
        threshold: 0.08,
        rootMargin: '0px 0px -60px 0px'
      }
    )

    // Observe all reveal targets
    document.querySelectorAll('[data-reveal]').forEach((el) => {
      observer.observe(el)
    })

    return () => observer.disconnect()
  })
}

/**
 * useParallax — Scroll parallax composable
 *
 * Tracks Lenis scroll position and provides a reactive value
 * for use in parallax transforms. Elements at different
 * parallax speeds create the Locomotive Scroll depth feel.
 */
export function useParallax() {
  const scrollY    = ref(0)
  const scrollVelocity = ref(0)

  onMounted(() => {
    // Fallback: use native scroll if Lenis not yet ready
    const onScroll = () => { scrollY.value = window.scrollY }

    // Try to hook into Lenis for velocity access
    const tryLenis = () => {
      const lenis = (window as any).__lenis
      if (lenis) {
        lenis.on('scroll', ({ scroll, velocity }: { scroll: number; velocity: number }) => {
          scrollY.value = scroll
          scrollVelocity.value = velocity
        })
      } else {
        window.addEventListener('scroll', onScroll, { passive: true })
      }
    }

    // Small delay to ensure Lenis plugin has initialized
    setTimeout(tryLenis, 200)

    onUnmounted(() => {
      window.removeEventListener('scroll', onScroll)
    })
  })

  return { scrollY, scrollVelocity }
}
