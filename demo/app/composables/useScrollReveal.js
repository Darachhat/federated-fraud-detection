/**
 * useScrollReveal — IntersectionObserver-based scroll animation
 *
 * Usage:
 *   const el = useScrollReveal()
 *   <div :ref="el" class="reveal"> ... </div>
 *
 * Adds `.revealed` class when the element enters the viewport.
 * CSS must define the `.reveal` and `.revealed` styles (in main.css).
 */
export const useScrollReveal = (threshold = 0.15) => {
  let observer = null

  onMounted(() => {
    observer = new IntersectionObserver(
      (entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            entry.target.classList.add('revealed')
            observer.unobserve(entry.target)
          }
        })
      },
      { threshold }
    )
  })

  onUnmounted(() => {
    observer?.disconnect()
  })

  /**
   * Attach this to a :ref on any element.
   * Works as a function ref (el => ...).
   */
  function reveal(el) {
    if (el && observer) {
      observer.observe(el)
    }
  }

  return reveal
}
