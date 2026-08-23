<script setup lang="ts">
import { Bar } from 'vue-chartjs'
import {
  Chart as ChartJS,
  Title,
  Tooltip,
  Legend,
  BarElement,
  CategoryScale,
  LinearScale
} from 'chart.js'

ChartJS.register(Title, Tooltip, Legend, BarElement, CategoryScale, LinearScale)

interface Feature {
  feature: string
  gain: number
  type: 'Engineered' | 'Raw'
}

interface Props {
  features: Feature[]
}

const props = defineProps<Props>()

const chartData = computed(() => {
  const sorted = [...props.features].sort((a, b) => b.gain - a.gain)
  return {
    labels: sorted.map(f => f.feature),
    datasets: [
      {
        label: 'Feature Importance (Gain)',
        data: sorted.map(f => f.gain),
        // Editorial: cobalt for engineered features, stone for raw
        backgroundColor: sorted.map(f =>
          f.type === 'Engineered'
            ? 'rgba(0, 71, 255, 0.55)'
            : 'rgba(58, 58, 58, 0.70)'
        ),
        borderColor: sorted.map(f =>
          f.type === 'Engineered'
            ? 'rgba(0, 71, 255, 0.9)'
            : 'rgba(90, 90, 90, 0.8)'
        ),
        borderWidth: 1,
        borderRadius: 0,
        borderSkipped: false
      }
    ]
  }
})

const chartOptions = computed(() => ({
  indexAxis: 'y' as const,
  responsive: true,
  maintainAspectRatio: false,
  animation: {
    duration: 1000,
    easing: 'easeOutQuart' as const
  },
  plugins: {
    legend: { display: false },
    tooltip: {
      backgroundColor: '#111111',
      titleColor: '#FFFFFF',
      bodyColor: '#6B6B6B',
      borderColor: '#1E1E1E',
      borderWidth: 1,
      cornerRadius: 0,
      padding: 12,
      callbacks: {
        label: (ctx: any) => ` Gain: ${ctx.raw.toLocaleString()}`
      }
    }
  },
  scales: {
    x: {
      ticks: {
        color: '#3D3D3D',
        font: { family: 'JetBrains Mono', size: 9 },
        callback: (value: any) => value >= 1000 ? `${(value/1000).toFixed(0)}K` : value
      },
      grid: { color: '#1E1E1E', lineWidth: 0.5 },
      border: { color: '#1E1E1E' }
    },
    y: {
      ticks: {
        color: '#6B6B6B',
        font: { family: 'JetBrains Mono', size: 10 }
      },
      grid: { display: false },
      border: { color: '#1E1E1E' }
    }
  }
}))
</script>

<template>
  <div class="relative w-full h-64 sm:h-72 lg:h-80">
    <Bar :data="chartData" :options="chartOptions" />
  </div>
</template>
