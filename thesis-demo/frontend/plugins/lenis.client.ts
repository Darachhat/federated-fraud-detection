/**
 * Lenis Smooth Scroll — Client Plugin
 *
 * Initializes the Lenis inertia scroll engine.
 * The core of the Locomotive Scroll style — buttery momentum with
 * physics-based easing (exponential decay curve).
 */
import Lenis from 'lenis'

export default defineNuxtPlugin(() => {
  // Only run in the browser
  if (import.meta.server) return

  const lenis = new Lenis({
    // Duration controls inertia feel — 1.4 = silky-smooth premium
    duration: 1.4,
    // Exponential decay easing — creates Locomotive Scroll's signature "gravity" feel
    easing: (t: number) => Math.min(1, 1.001 - Math.pow(2, -10 * t)),
    orientation: 'vertical',
    gestureOrientation: 'vertical',
    smoothWheel: true,
    wheelMultiplier: 1.0,
    touchMultiplier: 2.0,
    infinite: false,
  })

  // Expose on window for index.vue's parallax/velocity composable
  ;(window as any).__lenis_instance = lenis

  // RAF loop — feeds lenis the current timestamp every frame
  function raf(time: number) {
    lenis.raf(time)
    requestAnimationFrame(raf)
  }
  requestAnimationFrame(raf)

  // Single provide — no duplicate key
  return {
    provide: { lenis }
  }
})
