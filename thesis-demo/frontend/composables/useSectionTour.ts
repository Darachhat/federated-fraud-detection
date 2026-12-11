export interface TourSection {
  id: string
  key: 'hero' | 'demo' | 'xgboost' | 'architecture' | 'glossary' | 'paper' | 'footer'
}

export const TOUR_SECTIONS: TourSection[] = [
  { id: 'hero', key: 'hero' },
  { id: 'demo', key: 'demo' },
  { id: 'xgboost', key: 'xgboost' },
  { id: 'architecture', key: 'architecture' },
  { id: 'glossary', key: 'glossary' },
  { id: 'paper', key: 'paper' },
  { id: 'footer', key: 'footer' }
]

export const useSectionTour = () => {
  const activeIndex = useState<number>('tour-active-index', () => 0)
  const totalSections = TOUR_SECTIONS.length

  const activeSection = computed(() => TOUR_SECTIONS[activeIndex.value] ?? TOUR_SECTIONS[0])
  const progressPercent = computed(() => ((activeIndex.value + 1) / totalSections) * 100)

  const goToSection = (idOrIndex: string | number) => {
    if (!import.meta.client) return
    const idx = typeof idOrIndex === 'number'
      ? Math.max(0, Math.min(totalSections - 1, idOrIndex))
      : TOUR_SECTIONS.findIndex(s => s.id === idOrIndex)

    if (idx < 0) return
    const target = document.getElementById(TOUR_SECTIONS[idx]!.id)
    if (target) {
      activeIndex.value = idx
      target.scrollIntoView({ behavior: 'smooth', block: 'start' })
    }
  }

  const nextSection = () => {
    if (activeIndex.value < totalSections - 1) {
      goToSection(activeIndex.value + 1)
    }
  }

  const prevSection = () => {
    if (activeIndex.value > 0) {
      goToSection(activeIndex.value - 1)
    }
  }

  const initTourObserver = () => {
    if (!import.meta.client) return () => {}

    const observer = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const idx = TOUR_SECTIONS.findIndex(s => s.id === entry.target.id)
            if (idx !== -1) {
              activeIndex.value = idx
            }
          }
        })
      },
      { rootMargin: '-35% 0px -45% 0px', threshold: 0 }
    )

    TOUR_SECTIONS.forEach((s) => {
      const el = document.getElementById(s.id)
      if (el) observer.observe(el)
    })

    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName?.toLowerCase()
      if (tag === 'input' || tag === 'textarea' || tag === 'select') return
      if (e.key === 'ArrowDown') {
        e.preventDefault()
        nextSection()
      } else if (e.key === 'ArrowUp') {
        e.preventDefault()
        prevSection()
      }
    }

    window.addEventListener('keydown', onKeyDown)

    return () => {
      observer.disconnect()
      window.removeEventListener('keydown', onKeyDown)
    }
  }

  return {
    sections: TOUR_SECTIONS,
    activeIndex,
    activeSection,
    totalSections,
    progressPercent,
    goToSection,
    nextSection,
    prevSection,
    initTourObserver
  }
}
