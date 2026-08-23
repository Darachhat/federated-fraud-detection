<template>
  <div class="page-content">
    <div class="container">
      <h1 class="h2 animate-slide-in">Experimental Results</h1>
      <p class="muted animate-fade-in" style="margin-bottom:40px">
        All experiments run with <code class="mono">--rounds 5 --seed 42</code>.
        Metrics: AUPRC and F1-Score only — Accuracy is intentionally excluded
        (misleading under 0.13% class imbalance).
      </p>

      <!-- SUMMARY CARDS -->
      <div class="summary-grid stagger" style="margin-bottom:48px">
        <div class="sum-card card animate-slide-in" v-for="c in summaryCards" :key="c.label"
             :style="{ borderColor: c.color }">
          <div class="sum-value" :style="{ color: c.color }">{{ c.value }}</div>
          <div class="sum-label muted">{{ c.label }}</div>
          <div class="sum-note faint">{{ c.note }}</div>
        </div>
      </div>

      <!-- AUPRC TRAJECTORY -->
      <div class="section">
        <h2 class="h3 section-sub">AUPRC Trajectory — 5 Rounds</h2>
        <p class="muted" style="margin-bottom:20px; font-size:0.9rem">
          Bank 2 recovers from near-random (0.5006) to
          <strong style="color:var(--success)">0.9830</strong> in a single round.
          The vertical line marks the blind spot resolution.
        </p>
        <ClientOnly>
          <div class="chart-wrap card">
            <canvas ref="auprcChart" height="280" />
          </div>
        </ClientOnly>
      </div>

      <!-- F1 TRAJECTORY -->
      <div class="section">
        <h2 class="h3 section-sub">F1-Score Trajectory — 5 Rounds</h2>
        <p class="muted" style="margin-bottom:20px; font-size:0.9rem">
          All banks converge to F1 = 0.8526 from Round 2 onward.
        </p>
        <ClientOnly>
          <div class="chart-wrap card">
            <canvas ref="f1Chart" height="280" />
          </div>
        </ClientOnly>
      </div>

      <!-- PERFORMANCE COMPARISON BAR CHART -->
      <div class="section">
        <h2 class="h3 section-sub">Performance Comparison</h2>
        <p class="muted" style="margin-bottom:20px; font-size:0.9rem">
          AUPRC by bank: Local-Only baseline vs Federated Round 5 vs Centralized upper bound.
        </p>
        <ClientOnly>
          <div class="chart-wrap card">
            <canvas ref="barChart" height="260" />
          </div>
        </ClientOnly>
      </div>

      <!-- FEATURE IMPORTANCE -->
      <div class="section">
        <h2 class="h3 section-sub">Feature Importance (XGBoost — F-score)</h2>
        <p class="muted" style="margin-bottom:20px; font-size:0.9rem">
          The two <strong style="color:var(--gold)">engineered features</strong>
          <code class="mono">errorBalanceOrig</code> and <code class="mono">errorBalanceDest</code>
          dominate — confirming the thesis hypothesis.
        </p>
        <ClientOnly>
          <div class="chart-wrap card" style="height:260px">
            <canvas ref="featChart" />
          </div>
        </ClientOnly>
      </div>

      <!-- COMPARISON TABLE -->
      <div class="section">
        <h2 class="h3 section-sub">Full Comparison Table</h2>
        <div class="table-wrap card">
          <table class="results-table">
            <thead>
              <tr>
                <th>Condition</th>
                <th>Bank 1</th>
                <th>Bank 2</th>
                <th>Bank 3</th>
                <th>F1 (all)</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in tableRows" :key="row.cond" :class="row.cls">
                <td><strong>{{ row.cond }}</strong></td>
                <td class="mono">{{ row.b1 }}</td>
                <td class="mono" :class="row.b2class">{{ row.b2 }}</td>
                <td class="mono">{{ row.b3 }}</td>
                <td class="mono">{{ row.f1 }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      <!-- PRIVACY TAX -->
      <div class="section">
        <h2 class="h3 section-sub">Privacy-Performance Trade-off</h2>
        <div class="privacy-grid">
          <div class="priv-card card priv-central">
            <div class="priv-label label muted">Centralized (privacy-violated)</div>
            <div class="priv-value">0.9976</div>
            <div class="priv-metric label muted">AUPRC</div>
          </div>
          <div class="priv-arrow">
            <div class="priv-tax-badge">
              <div class="priv-tax-val" style="color:var(--gold)">−0.0146</div>
              <div class="label muted">Privacy Tax</div>
              <div style="color:var(--gold); font-weight:700">1.46%</div>
            </div>
            <!-- Visual gauge -->
            <div class="priv-gauge">
              <div class="priv-gauge-track">
                <div class="priv-gauge-fill" style="width:98.54%" />
                <div class="priv-gauge-mark" style="left:100%" />
              </div>
              <div class="priv-gauge-labels">
                <span class="faint" style="font-size:0.7rem">Federated 0.9830</span>
                <span class="faint" style="font-size:0.7rem">Central 0.9976</span>
              </div>
            </div>
          </div>
          <div class="priv-card card priv-federated">
            <div class="priv-label label muted">Federated Round 5 (private)</div>
            <div class="priv-value" style="color:var(--success)">0.9830</div>
            <div class="priv-metric label muted">AUPRC</div>
          </div>
        </div>
        <div class="callout callout-gold" style="margin-top:20px">
          <strong style="color:var(--gold)">Key Finding:</strong> A privacy tax of only 1.46% AUPRC
          is operationally negligible — federated learning effectively matches the
          privacy-violating centralized baseline while preserving full data privacy.
        </div>
      </div>

      <!-- ACCURACY NOTE -->
      <div class="callout callout-red animate-slide-in">
        <AppIcon name="x-circle" :size="15" style="color:var(--bank2-light); vertical-align:middle" />
        <strong style="color:var(--bank2-light)">Accuracy Excluded</strong> —
        A degenerate classifier that predicts "legitimate" for every transaction
        achieves <strong>99.87% accuracy</strong> while detecting
        <strong>zero fraud cases</strong>. Accuracy is architecturally excluded
        from all evaluations in this thesis.
      </div>
    </div>
  </div>
</template>

<script setup>
import { FL, CENTRALIZED, LOCAL } from '~/utils/data'

useSeoMeta({ title: 'Results — Federated Fraud Detection Demo' })

const summaryCards = [
  { value: '0.9830', label: 'Federated AUPRC (Round 5)', color: '#42A5F5', note: 'All 3 banks' },
  { value: '0.8526', label: 'Federated F1-Score',         color: '#66BB6A', note: 'Round 2–5 stable' },
  { value: '−1.46%', label: 'Privacy Tax',                 color: '#FFD54F', note: 'vs Centralized' },
  { value: '0.5006→0.9830', label: 'Bank 2 Recovery',     color: '#EF5350', note: 'Blind spot resolved' },
]

const tableRows = [
  { cond: 'Local-Only (Round 0)',      b1: '0.9343', b2: '0.5006', b3: '0.9932', f1: '0.0541 / 0.0000 / 0.6556', b2class: 'cell-warn', cls: '' },
  { cond: 'FL Round 1',                b1: '0.9830', b2: '0.9830', b3: '0.9830', f1: '0.8430',                    b2class: 'cell-ok',   cls: '' },
  { cond: 'FL Round 5',                b1: '0.9830', b2: '0.9830', b3: '0.9830', f1: '0.8526',                    b2class: 'cell-ok',   cls: 'row-highlight' },
  { cond: 'Centralized (upper bound)', b1: '0.9976', b2: '0.9976', b3: '0.9976', f1: '0.9516',                    b2class: '',          cls: 'row-central' },
]

// ── Chart refs ────────────────────────────────────────────
const auprcChart = ref(null)
const f1Chart    = ref(null)
const barChart   = ref(null)
const featChart  = ref(null)

const LABELS = ['Round 0\n(Local)', 'Round 1', 'Round 2', 'Round 3', 'Round 4', 'Round 5']

const COLORS = {
  bank1:   { border: '#1565C0', bg: 'rgba(21,101,192,0.12)' },
  bank2:   { border: '#C62828', bg: 'rgba(198,40,40,0.12)' },
  bank3:   { border: '#2E7D32', bg: 'rgba(46,125,50,0.12)' },
  central: { border: '#546E7A', bg: 'transparent' },
}

function makeDatasets(metric) {
  return [
    { label: 'Bank 1 (High-Risk)',      data: FL.bank1[metric], ...COLORS.bank1, tension: 0.3, pointRadius: 5, pointHoverRadius: 7 },
    { label: 'Bank 2 (Retail / Blind)', data: FL.bank2[metric], ...COLORS.bank2, tension: 0.3, pointRadius: 5, pointHoverRadius: 7 },
    { label: 'Bank 3 (Mixed)',          data: FL.bank3[metric], ...COLORS.bank3, tension: 0.3, pointRadius: 5, pointHoverRadius: 7 },
    {
      label: `Centralized (${metric === 'auprc' ? CENTRALIZED.auprc : CENTRALIZED.f1})`,
      data: Array(6).fill(metric === 'auprc' ? CENTRALIZED.auprc : CENTRALIZED.f1),
      ...COLORS.central, borderDash: [6, 4], pointRadius: 0, tension: 0,
    },
  ]
}

// ── Inline Chart.js annotation plugin for a vertical line ─
function makeAnnotationPlugin(xIndex, label, color) {
  return {
    id: 'verticalAnnotation',
    afterDraw(chart) {
      const { ctx, chartArea, scales } = chart
      if (!scales.x) return
      const x = scales.x.getPixelForValue(xIndex)
      ctx.save()
      ctx.beginPath()
      ctx.moveTo(x, chartArea.top)
      ctx.lineTo(x, chartArea.bottom)
      ctx.strokeStyle = color
      ctx.lineWidth   = 1.5
      ctx.setLineDash([4, 4])
      ctx.stroke()
      // label
      ctx.setLineDash([])
      ctx.fillStyle = color
      ctx.font = 'bold 10px Inter, sans-serif'
      ctx.textAlign = 'center'
      ctx.fillText(label, x, chartArea.top - 6)
      ctx.restore()
    },
  }
}

const CHART_OPTS = (yMin) => ({
  responsive: true,
  maintainAspectRatio: false,
  plugins: {
    legend: { labels: { color: '#90A4AE', font: { family: 'Inter', size: 11 } } },
    tooltip: { mode: 'index', intersect: false },
  },
  scales: {
    x: { ticks: { color: '#546E7A', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
    y: { min: yMin, max: 1.05, ticks: { color: '#546E7A', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
  },
  animation: { duration: 900, easing: 'easeInOutQuart' },
})

onMounted(async () => {
  const { Chart, registerables } = await import('chart.js')
  Chart.register(...registerables)
  Chart.defaults.color = '#90A4AE'

  const annotPlugin = makeAnnotationPlugin(1, '✓ Blind Spot Resolved', '#00E676')

  // AUPRC line chart
  new Chart(auprcChart.value, {
    type: 'line',
    data: { labels: LABELS, datasets: makeDatasets('auprc') },
    options: CHART_OPTS(0.35),
    plugins: [annotPlugin],
  })

  // F1 line chart
  new Chart(f1Chart.value, {
    type: 'line',
    data: { labels: LABELS, datasets: makeDatasets('f1') },
    options: CHART_OPTS(-0.05),
  })

  // Grouped bar chart — Local vs FL-R5 vs Centralized
  new Chart(barChart.value, {
    type: 'bar',
    data: {
      labels: ['Bank 1\n(High-Risk)', 'Bank 2\n(Retail)', 'Bank 3\n(Mixed)'],
      datasets: [
        {
          label: 'Local-Only (Round 0)',
          data: [LOCAL.bank1.auprc, LOCAL.bank2.auprc, LOCAL.bank3.auprc],
          backgroundColor: ['rgba(21,101,192,0.45)', 'rgba(198,40,40,0.45)', 'rgba(46,125,50,0.45)'],
          borderColor:     ['#1565C0', '#C62828', '#2E7D32'],
          borderWidth: 1,
        },
        {
          label: 'Federated Round 5',
          data: [FL.bank1.auprc[5], FL.bank2.auprc[5], FL.bank3.auprc[5]],
          backgroundColor: ['rgba(21,101,192,0.85)', 'rgba(198,40,40,0.85)', 'rgba(46,125,50,0.85)'],
          borderColor:     ['#42A5F5', '#EF5350', '#66BB6A'],
          borderWidth: 1,
        },
        {
          label: 'Centralized (upper bound)',
          data: [CENTRALIZED.auprc, CENTRALIZED.auprc, CENTRALIZED.auprc],
          backgroundColor: 'rgba(84,110,122,0.35)',
          borderColor: '#546E7A',
          borderWidth: 1,
          borderDash: [4, 4],
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: '#90A4AE', font: { family: 'Inter', size: 11 } } },
        tooltip: { mode: 'index', intersect: false },
      },
      scales: {
        x: { ticks: { color: '#546E7A', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { min: 0.3, max: 1.05, ticks: { color: '#546E7A', font: { family: 'Inter', size: 10 } }, grid: { color: 'rgba(255,255,255,0.04)' } },
      },
      animation: { duration: 900, easing: 'easeInOutQuart' },
    },
  })

  // Feature importance horizontal bar chart
  const features = [
    { label: 'errorBalanceOrig ★', value: 0.447, color: '#FFD54F' },
    { label: 'errorBalanceDest ★', value: 0.312, color: '#FFD54F' },
    { label: 'amount',             value: 0.119, color: '#42A5F5' },
    { label: 'oldbalanceOrg',      value: 0.082, color: '#66BB6A' },
    { label: 'newbalanceDest',     value: 0.040, color: '#90A4AE' },
  ]
  new Chart(featChart.value, {
    type: 'bar',
    data: {
      labels: features.map(f => f.label),
      datasets: [{
        label: 'Feature Importance (F-score)',
        data: features.map(f => f.value),
        backgroundColor: features.map(f => f.color + '99'),
        borderColor:     features.map(f => f.color),
        borderWidth: 1,
        borderRadius: 4,
      }],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: ctx => ` ${(ctx.raw * 100).toFixed(1)}%`,
          },
        },
      },
      scales: {
        x: { min: 0, max: 0.55, ticks: { color: '#546E7A', callback: v => `${(v*100).toFixed(0)}%` }, grid: { color: 'rgba(255,255,255,0.04)' } },
        y: { ticks: { color: '#90A4AE', font: { family: 'Source Code Pro', size: 11 } }, grid: { display: false } },
      },
      animation: { duration: 900, easing: 'easeInOutQuart' },
    },
  })
})
</script>

<style scoped>
.section-sub { margin-bottom: 10px; }
.chart-wrap  { padding: 20px; height: 320px; position: relative; }

/* Summary */
.summary-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 16px;
}
.sum-card {
  border-left: 3px solid;
  text-align: center;
  padding: 20px 16px;
}
.sum-value { font-size: 1.8rem; font-weight: 800; line-height: 1; margin-bottom: 6px; }
.sum-label { font-size: 0.8rem; margin-bottom: 4px; }
.sum-note  { font-size: 0.72rem; }

/* Table */
.table-wrap { overflow-x: auto; padding: 0; }
.results-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
}
.results-table th,
.results-table td {
  padding: 12px 16px;
  border-bottom: 1px solid var(--border);
  text-align: left;
}
.results-table th { color: var(--text-muted); font-weight: 600; background: var(--surface2); }
.results-table tr:last-child td { border-bottom: none; }
.results-table tr:hover td { background: rgba(255,255,255,0.02); }
.row-highlight td { background: rgba(0,230,118,0.04); }
.row-central td   { color: var(--text-faint); font-style: italic; }
.cell-warn { color: var(--bank2-light) !important; }
.cell-ok   { color: var(--bank3-light) !important; }

/* Privacy trade-off */
.privacy-grid {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}
.priv-card {
  flex: 1;
  min-width: 180px;
  text-align: center;
  padding: 28px;
}
.priv-central   { border-color: rgba(84,110,122,0.4); }
.priv-federated { border-color: rgba(0,230,118,0.3);  }
.priv-label  { margin-bottom: 8px; }
.priv-value  { font-size: 2.2rem; font-weight: 800; margin-bottom: 4px; }

.priv-arrow {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
}
.priv-tax-badge {
  background: var(--gold-dim);
  border: 1px solid rgba(255,213,79,0.3);
  border-radius: var(--radius-sm);
  padding: 12px 20px;
  text-align: center;
}
.priv-tax-val { font-size: 1.5rem; font-weight: 800; }

/* Privacy gauge */
.priv-gauge { width: 200px; }
.priv-gauge-track {
  position: relative;
  height: 8px;
  background: rgba(255,255,255,0.06);
  border-radius: 4px;
  overflow: hidden;
  margin-bottom: 6px;
}
.priv-gauge-fill {
  height: 100%;
  background: linear-gradient(90deg, #00E676, #42A5F5);
  border-radius: 4px;
  animation: slide-in 0.9s ease both;
}
.priv-gauge-labels {
  display: flex;
  justify-content: space-between;
}
</style>
