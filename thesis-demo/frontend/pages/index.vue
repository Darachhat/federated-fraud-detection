<script setup lang="ts">
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts'

const localMetrics = ref<any>(null)
const federatedMetrics = ref<any>(null)
const featureImportance = ref<any>(null)
const isTraining = ref(false)
const isFederating = ref(false)

const API_BASE = 'http://localhost:8000/api/v1.0.0'

async function trainLocalModels() {
  isTraining.value = true
  try {
    const res = await fetch(`${API_BASE}/api/v1/train/local`, { method: 'POST' })
    const data = await res.json()
    localMetrics.value = data.data
  } catch (e) {
    console.error(e)
  } finally {
    isTraining.value = false
  }
}

async function federateModels() {
  isFederating.value = true
  try {
    const res = await fetch(`${API_BASE}/api/v1/federate`, { method: 'POST' })
    const data = await res.json()
    federatedMetrics.value = data.data

    const featuresRes = await fetch(`${API_BASE}/api/v1/metrics/features`)
    const featuresData = await featuresRes.json()
    featureImportance.value = featuresData.data
  } catch (e) {
    console.error(e)
  } finally {
    isFederating.value = false
  }
}

const getChartData = () => {
  if (!localMetrics.value) return []
  return [
    {
      name: 'Bank 1',
      local: localMetrics.value.bank_1.auprc,
      federated: federatedMetrics.value?.global_model_metrics.auprc || 0
    },
    {
      name: 'Bank 2',
      local: localMetrics.value.bank_2.auprc,
      federated: federatedMetrics.value?.global_model_metrics.auprc || 0
    },
    {
      name: 'Bank 3',
      local: localMetrics.value.bank_3.auprc,
      federated: federatedMetrics.value?.global_model_metrics.auprc || 0
    }
  ]
}

const getFeatureChartData = () => {
  if (!featureImportance.value) return []
  return featureImportance.value.top_features.map((f: any) => ({
    name: f.feature,
    gain: f.gain,
    type: f.type
  }))
}
</script>

<template>
  <div class="min-h-screen bg-gradient-to-br from-slate-50 to-slate-100 py-10 px-4">
    <div class="max-w-7xl mx-auto">
      <div class="text-center mb-10">
        <h1 class="text-4xl font-bold text-slate-900 mb-3">
          Federated Fraud Detection Demo
        </h1>
        <p class="text-lg text-slate-600">
          A JSON Tree Concatenation Approach for Balancing Performance & Privacy
        </p>
      </div>

      <div class="grid grid-cols-1 md:grid-cols-2 gap-6 mb-8">
        <button
          @click="trainLocalModels"
          :disabled="isTraining"
          class="bg-blue-600 hover:bg-blue-700 disabled:bg-blue-400 text-white font-semibold py-4 px-8 rounded-xl shadow-lg transition-all duration-300"
        >
          {{ isTraining ? 'Training...' : 'Train Local Models' }}
        </button>
        <button
          @click="federateModels"
          :disabled="!localMetrics || isFederating"
          class="bg-emerald-600 hover:bg-emerald-700 disabled:bg-emerald-400 text-white font-semibold py-4 px-8 rounded-xl shadow-lg transition-all duration-300"
        >
          {{ isFederating ? 'Federating...' : 'Run JSON Tree Concatenation' }}
        </button>
      </div>

      <div v-if="localMetrics" class="bg-white rounded-2xl shadow-xl p-8 mb-8">
        <h2 class="text-2xl font-bold text-slate-800 mb-6">Local Model Performance</h2>
        <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div class="p-6 bg-gradient-to-br from-blue-50 to-blue-100 rounded-xl">
            <h3 class="text-xl font-semibold text-blue-800 mb-2">Bank 1</h3>
            <p class="text-3xl font-bold text-blue-900">{{ (localMetrics.bank_1.auprc * 100).toFixed(2) }}%</p>
            <p class="text-sm text-blue-700 mt-1">AUPRC</p>
            <p class="text-lg font-medium text-blue-800 mt-2">F1: {{ localMetrics.bank_1.f1_score.toFixed(4) }}</p>
          </div>
          <div class="p-6 bg-gradient-to-br from-red-50 to-red-100 rounded-xl">
            <h3 class="text-xl font-semibold text-red-800 mb-2">Bank 2 (Blind Spot)</h3>
            <p class="text-3xl font-bold text-red-900">{{ (localMetrics.bank_2.auprc * 100).toFixed(2) }}%</p>
            <p class="text-sm text-red-700 mt-1">AUPRC</p>
            <p class="text-lg font-medium text-red-800 mt-2">F1: {{ localMetrics.bank_2.f1_score.toFixed(4) }}</p>
          </div>
          <div class="p-6 bg-gradient-to-br from-emerald-50 to-emerald-100 rounded-xl">
            <h3 class="text-xl font-semibold text-emerald-800 mb-2">Bank 3</h3>
            <p class="text-3xl font-bold text-emerald-900">{{ (localMetrics.bank_3.auprc * 100).toFixed(2) }}%</p>
            <p class="text-sm text-emerald-700 mt-1">AUPRC</p>
            <p class="text-lg font-medium text-emerald-800 mt-2">F1: {{ localMetrics.bank_3.f1_score.toFixed(4) }}</p>
          </div>
        </div>
      </div>

      <div v-if="federatedMetrics" class="bg-white rounded-2xl shadow-xl p-8 mb-8">
        <h2 class="text-2xl font-bold text-slate-800 mb-6">After JSON Tree Concatenation</h2>
        <div class="mb-8">
          <h3 class="text-xl font-semibold text-slate-700 mb-4">AUPRC Comparison</h3>
          <div class="h-80">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={getChartData()}>
                <CartesianGrid strokeDasharray="3 3" />
                <XAxis dataKey="name" />
                <YAxis domain={[0, 1]} tickFormatter={(value) => (value * 100).toFixed(0) + '%'} />
                <Tooltip formatter={(value) => [(value * 100).toFixed(2) + '%', '']} />
                <Legend />
                <Bar dataKey="local" name="Local Only" fill="#3b82f6" />
                <Bar dataKey="federated" name="After Federation" fill="#10b981" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div class="grid grid-cols-1 md:grid-cols-3 gap-6">
          <div class="p-6 bg-gradient-to-br from-emerald-50 to-emerald-100 rounded-xl">
            <h3 class="text-xl font-semibold text-emerald-800 mb-2">Global Model AUPRC</h3>
            <p class="text-4xl font-bold text-emerald-900">{{ (federatedMetrics.global_model_metrics.auprc * 100).toFixed(2) }}%</p>
            <p class="text-lg font-medium text-emerald-800 mt-2">F1: {{ federatedMetrics.global_model_metrics.f1_score.toFixed(4) }}</p>
          </div>
          <div class="p-6 bg-gradient-to-br from-amber-50 to-amber-100 rounded-xl">
            <h3 class="text-xl font-semibold text-amber-800 mb-2">Privacy Tax</h3>
            <p class="text-4xl font-bold text-amber-900">{{ federatedMetrics.privacy_tax }}</p>
            <p class="text-sm text-amber-700 mt-1">vs Centralized Baseline</p>
          </div>
          <div class="p-6 bg-gradient-to-br from-slate-50 to-slate-100 rounded-xl">
            <h3 class="text-xl font-semibold text-slate-800 mb-2">Centralized Baseline</h3>
            <p class="text-4xl font-bold text-slate-900">{{ (federatedMetrics.centralized_baseline_reference.auprc * 100).toFixed(2) }}%</p>
            <p class="text-sm text-slate-600 mt-1">AUPRC</p>
          </div>
        </div>
      </div>

      <div v-if="featureImportance" class="bg-white rounded-2xl shadow-xl p-8">
        <h2 class="text-2xl font-bold text-slate-800 mb-6">Feature Importance</h2>
        <div class="h-72">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={getFeatureChartData()}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="name" />
              <YAxis />
              <Tooltip />
              <Legend />
              <Bar dataKey="gain" name="Gain" fill="#8b5cf6" />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  </div>
</template>
