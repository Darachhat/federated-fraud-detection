<script setup lang="ts">
const { t } = useI18n()
const { goToSection } = useSectionTour()

const hoveredId = ref<string | null>(null)
const time = ref(0)
let rafId: number | null = null

interface ConstellationNode {
  id: string
  target: string
  labelKey: string
  baseX: number
  baseY: number
  ampX: number
  ampY: number
  speedX: number
  speedY: number
  phase: number
  primary?: boolean
  labelPos?: 'top' | 'bottom'
}

const baseNodes: ConstellationNode[] = [
  { id: 'bank1', target: 'demo', labelKey: 'bank1', baseX: 110, baseY: 72, ampX: 8, ampY: 6, speedX: 0.7, speedY: 0.9, phase: 0.4, labelPos: 'top' },
  { id: 'bank2', target: 'demo', labelKey: 'bank2', baseX: 98, baseY: 160, ampX: 9, ampY: 7, speedX: 0.6, speedY: 0.8, phase: 1.7, labelPos: 'bottom' },
  { id: 'bank3', target: 'demo', labelKey: 'bank3', baseX: 132, baseY: 245, ampX: 7, ampY: 8, speedX: 0.8, speedY: 0.65, phase: 2.9, labelPos: 'bottom' },
  { id: 'hub', target: 'xgboost', labelKey: 'hub', baseX: 320, baseY: 155, ampX: 5, ampY: 5, speedX: 0.5, speedY: 0.55, phase: 1.1, primary: true, labelPos: 'bottom' },
  { id: 'arch', target: 'architecture', labelKey: 'arch', baseX: 515, baseY: 76, ampX: 8, ampY: 7, speedX: 0.75, speedY: 0.6, phase: 3.8, labelPos: 'top' },
  { id: 'glossary', target: 'glossary', labelKey: 'glossary', baseX: 540, baseY: 165, ampX: 7, ampY: 8, speedX: 0.65, speedY: 0.85, phase: 4.9, labelPos: 'bottom' },
  { id: 'paper', target: 'paper', labelKey: 'paper', baseX: 500, baseY: 248, ampX: 9, ampY: 6, speedX: 0.55, speedY: 0.75, phase: 5.6, labelPos: 'bottom' }
]

const ambientStars = [
  { x: 52, y: 36, r: 1.1, dur: '3.2s' },
  { x: 218, y: 42, r: 1.3, dur: '4.1s' },
  { x: 410, y: 34, r: 1.0, dur: '2.8s' },
  { x: 595, y: 48, r: 1.2, dur: '3.7s' },
  { x: 255, y: 268, r: 1.1, dur: '4.5s' },
  { x: 425, y: 274, r: 1.3, dur: '3.4s' },
  { x: 48, y: 276, r: 1.0, dur: '3.9s' },
  { x: 598, y: 268, r: 1.1, dur: '4.2s' }
]

const edges: Array<[string, string]> = [
  ['bank1', 'hub'],
  ['bank2', 'hub'],
  ['bank3', 'hub'],
  ['hub', 'arch'],
  ['hub', 'glossary'],
  ['hub', 'paper'],
  ['arch', 'glossary'],
  ['glossary', 'paper']
]

onMounted(() => {
  let last = performance.now()
  const tick = (now: number) => {
    const dt = (now - last) / 1000
    last = now
    if (!hoveredId.value) {
      time.value += dt
    }
    rafId = requestAnimationFrame(tick)
  }
  rafId = requestAnimationFrame(tick)
})

onUnmounted(() => {
  if (rafId !== null) cancelAnimationFrame(rafId)
})

const liveNodes = computed(() =>
  baseNodes.map(n => ({
    ...n,
    x: n.baseX + Math.sin(time.value * n.speedX + n.phase) * n.ampX,
    y: n.baseY + Math.cos(time.value * n.speedY + n.phase) * n.ampY
  }))
)

const nodeMap = computed(() => {
  const map: Record<string, (typeof liveNodes.value)[number]> = {}
  liveNodes.value.forEach((n) => { map[n.id] = n })
  return map
})

const isEdgeHighlighted = (a: string, b: string) =>
  hoveredId.value === a || hoveredId.value === b
</script>

<template>
  <div
    data-reveal
    data-delay="150"
    class="relative border border-rule bg-surface/50 backdrop-blur-sm overflow-hidden"
  >
    <!-- Corner Reticles (┌ ┐ └ ┘) -->
    <span class="absolute top-0 left-0 w-2.5 h-2.5 border-t border-l border-cobalt z-10 pointer-events-none" aria-hidden="true" />
    <span class="absolute top-0 right-0 w-2.5 h-2.5 border-t border-r border-cobalt z-10 pointer-events-none" aria-hidden="true" />
    <span class="absolute bottom-0 left-0 w-2.5 h-2.5 border-b border-l border-cobalt z-10 pointer-events-none" aria-hidden="true" />
    <span class="absolute bottom-0 right-0 w-2.5 h-2.5 border-b border-r border-cobalt z-10 pointer-events-none" aria-hidden="true" />

    <!-- Top Header Bar -->
    <div class="px-4 py-2.5 border-b border-rule flex items-center justify-between gap-2 bg-surface/90">
      <div class="flex items-center gap-2 min-w-0">
        <span class="text-cobalt text-xs leading-none">✦</span>
        <span class="font-mono text-[10px] tracking-[0.14em] text-paper uppercase truncate">
          {{ t('tour.eyebrow') }}
        </span>
      </div>
      <span class="font-mono text-[10px] text-cobalt shrink-0">
        7 NODES
      </span>
    </div>

    <!-- Live Floating Space Constellation SVG -->
    <div class="p-2 sm:p-3 bg-ink/40">
      <svg
        viewBox="0 0 640 305"
        class="w-full h-auto block"
        xmlns="http://www.w3.org/2000/svg"
      >
        <defs>
          <radialGradient id="heroHubGlow" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#0047FF" stop-opacity="0.45" />
            <stop offset="100%" stop-color="#0047FF" stop-opacity="0" />
          </radialGradient>
        </defs>

        <!-- Ambient Background Dust Stars -->
        <circle
          v-for="(star, idx) in ambientStars"
          :key="`star-${idx}`"
          :cx="star.x"
          :cy="star.y"
          :r="star.r"
          fill="rgb(var(--c-stone))"
        >
          <animate
            attributeName="opacity"
            values="0.18;0.75;0.18"
            :dur="star.dur"
            repeatCount="indefinite"
          />
        </circle>

        <!-- Dynamic Constellation Edges following floating nodes -->
        <line
          v-for="([a, b], idx) in edges"
          :key="idx"
          :x1="nodeMap[a]?.x"
          :y1="nodeMap[a]?.y"
          :x2="nodeMap[b]?.x"
          :y2="nodeMap[b]?.y"
          :stroke="isEdgeHighlighted(a, b) ? '#0047FF' : 'rgb(var(--c-rule-light))'"
          :stroke-opacity="isEdgeHighlighted(a, b) ? 0.9 : 0.45"
          :stroke-width="isEdgeHighlighted(a, b) ? 1.6 : 1"
        />

        <!-- Live Floating Star Nodes -->
        <g
          v-for="node in liveNodes"
          :key="node.id"
          class="cursor-pointer"
          @mouseenter="hoveredId = node.id"
          @mouseleave="hoveredId = null"
          @click="goToSection(node.target)"
        >
          <!-- Ambient Halo -->
          <circle
            :cx="node.x"
            :cy="node.y"
            :r="node.primary ? 32 : 16"
            :fill="node.primary ? 'url(#heroHubGlow)' : 'transparent'"
          />

          <!-- Hit Target -->
          <circle :cx="node.x" :cy="node.y" r="22" fill="transparent" />

          <!-- Outer Ring -->
          <circle
            :cx="node.x"
            :cy="node.y"
            :r="node.primary ? 11 : 7.5"
            fill="rgb(var(--c-ink))"
            :stroke="hoveredId === node.id || node.primary ? '#0047FF' : 'rgb(var(--c-rule-light))'"
            :stroke-width="node.primary ? 1.75 : 1.25"
          />

          <!-- Inner Star Core -->
          <circle
            :cx="node.x"
            :cy="node.y"
            :r="node.primary ? 4.2 : 2.8"
            :fill="hoveredId === node.id || node.primary ? '#0047FF' : 'rgb(var(--c-paper))'"
          />

          <!-- Label with halo so edges never cut through text -->
          <text
            :x="node.x"
            :y="node.labelPos === 'top' ? node.y - 16 : node.y + (node.primary ? 26 : 20)"
            text-anchor="middle"
            :fill="hoveredId === node.id || node.primary ? 'rgb(var(--c-cobalt-text))' : 'rgb(var(--c-paper))'"
            stroke="rgb(var(--c-ink))"
            stroke-width="5"
            stroke-linejoin="round"
            style="paint-order: stroke;"
            font-size="10.5"
            class="font-mono"
            :font-weight="node.primary || hoveredId === node.id ? '600' : '400'"
          >
            {{ t(`tour.nodes.${node.labelKey}`) }}
          </text>
        </g>
      </svg>
    </div>

    <!-- Footer Hint -->
    <div class="px-4 py-2.5 border-t border-rule bg-surface/40 flex items-center justify-between gap-2">
      <p class="font-mono text-[10px] text-stone">
        {{ t('tour.sub') }}
      </p>
    </div>
  </div>
</template>
