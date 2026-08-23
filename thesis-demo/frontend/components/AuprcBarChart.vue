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

interface BankMetrics {
  auprc: number
  f1_score: number
}

interface Props {
  localMetrics: {
    bank_1: BankMetrics
    bank_2: BankMetrics
    bank_3: BankMetrics
  }
  federatedAuprc?: number
}

const props = defineProps<Props>()

const chartData = computed(() => ({
  labels: ['Bank 1 (High-Risk)', 'Bank 2 (Retail/Blind Spot)', 'Bank 3 (Mixed)'],
  datasets: [
    {
      label: 'Local Only (Pre-Federation)',
      data: [
        props.localMetrics.bank_1.auprc,
        props.localMetrics.bank_2.auprc,
        props.localMetrics.bank_3.auprc
      ],
      // Editorial palette: cobalt (B1), danger-dim (B2), stone (B3)
      backgroundColor: [
        'rgba(0, 71, 255, 0.28)',
        'rgba(204, 42, 42, 0.28)',
        'rgba(58, 58, 58, 0.60)'
      ],
      borderColor: [
        'rgba(0, 71, 255, 0.8)',
        'rgba(204, 42, 42, 0.8)',
        'rgba(90, 90, 90, 0.8)'
      ],
      borderWidth: 1,
      borderRadius: 0,
      borderSkipped: false
    },
    ...(props.federatedAuprc !== undefined ? [{
      label: 'After JSON Tree Concatenation',
      data: [
        props.federatedAuprc,
        props.federatedAuprc,
        props.federatedAuprc
      ],
      backgroundColor: [
        'rgba(0, 71, 255, 0.70)',
        'rgba(0, 71, 255, 0.70)',
        'rgba(0, 71, 255, 0.70)'
      ],
      borderColor: [
        'rgba(0, 71, 255, 1)',
        'rgba(0, 71, 255, 1)',
        'rgba(0, 71, 255, 1)'
      ],
      borderWidth: 1,
      borderRadius: 0,
      borderSkipped: false
    }] : [])
  ]
}))

const chartOptions = computed(() => ({
  responsive: true,
  maintainAspectRatio: false,
  animation: {
    duration: 900,
    easing: 'easeInOutQuart' as const
  },
  plugins: {
    legend: {
      position: 'top' as const,
      labels: {
        color: '#6B6B6B',
        font: { family: 'Pretendard', size: 10, weight: '500' },
        padding: 20,
        usePointStyle: true,
        pointStyleWidth: 8,
        boxHeight: 1
      }
    },
    tooltip: {
      backgroundColor: '#111111',
      titleColor: '#FFFFFF',
      bodyColor: '#6B6B6B',
      borderColor: '#1E1E1E',
      borderWidth: 1,
      padding: 12,
      cornerRadius: 0,
      callbacks: {
        label: (ctx: any) => ` ${ctx.dataset.label}: ${(ctx.raw * 100).toFixed(2)}%`
      }
    }
  },
  scales: {
    x: {
      ticks: {
        color: '#3D3D3D',
        font: { family: 'Pretendard', size: 10, weight: '500' }
      },
      grid: { color: '#1E1E1E', lineWidth: 0.5 },
      border: { color: '#1E1E1E' }
    },
    y: {
      min: 0,
      max: 1,
      ticks: {
        color: '#3D3D3D',
        font: { family: 'JetBrains Mono', size: 9 },
        callback: (value: any) => `${(value * 100).toFixed(0)}%`
      },
      grid: { color: '#1E1E1E', lineWidth: 0.5 },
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
