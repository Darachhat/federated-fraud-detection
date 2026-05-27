<template>
  <div class="page-content">
    <!-- ─── HERO ─── -->
    <section class="hero">
      <div class="container">
        <div class="hero-badges stagger animate-fade-in">
          <span class="badge badge-blue">XGBoost</span>
          <span class="badge badge-muted">Federated Learning</span>
          <span class="badge badge-gold">Thesis Defence 2026</span>
        </div>
        <h1 class="h1 hero-title animate-slide-in">
          Federated<br>
          <span class="grad-text">Fraud Detection</span>
        </h1>
        <p class="hero-sub animate-slide-in" style="animation-delay:0.1s">
          Privacy-preserving machine learning across multiple banks using<br>
          the novel <strong>JSON Tree Concatenation Algorithm</strong>
        </p>
        <div class="hero-meta animate-fade-in" style="animation-delay:0.2s">
          <span class="faint">Sothun Darachhat &nbsp;·&nbsp; Royal University of Phnom Penh &nbsp;·&nbsp; Supervisor: Mr. Chhim Bunchhun</span>
        </div>
        <div class="hero-cta animate-slide-in" style="animation-delay:0.25s">
          <NuxtLink to="/simulate" class="btn btn-primary btn-lg">
          <AppIcon name="play" :size="16" />&ensp;Launch Simulation
          </NuxtLink>
          <NuxtLink to="/results" class="btn btn-ghost">
            View Results <AppIcon name="arrow-right" :size="14" />
          </NuxtLink>
        </div>
      </div>
    </section>

    <!-- ─── STATS ─── -->
    <section class="stats-band">
      <div class="container">
        <div class="stats-grid stagger">
          <div class="stat-card animate-slide-in" v-for="s in stats" :key="s.value">
            <div class="stat-value" :style="{ color: s.color }">{{ s.value }}</div>
            <div class="stat-label muted">{{ s.label }}</div>
          </div>
        </div>
      </div>
    </section>

    <!-- ─── PROBLEM / SOLUTION ─── -->
    <section class="section container">
      <div class="ps-grid">
        <!-- Problem -->
        <div class="ps-card card">
          <div class="ps-header">
            <span class="ps-icon ps-icon-red"><AppIcon name="warning" :size="18" /></span>
            <h2 class="h3">The Problem</h2>
          </div>
          <p class="muted" style="margin-bottom:16px">
            Bank 2 serves only retail customers — PAYMENT and CASH_IN transactions
            that carry <strong>zero historical fraud</strong>. A local XGBoost model
            trained on this data completely fails at fraud detection:
          </p>
          <div class="callout callout-red">
            <div class="label" style="color:var(--bank2-light); margin-bottom:6px">Bank 2 — Local-Only Baseline</div>
            <div class="metric-row">
              <span class="mono" style="color:var(--bank2-light)">AUPRC  = 0.5006</span>
              <span class="badge badge-red">~ Random</span>
            </div>
            <div class="metric-row" style="margin-top:6px">
              <span class="mono" style="color:var(--bank2-light)">F1     = 0.0000</span>
              <span class="badge badge-red">Zero Detection</span>
            </div>
          </div>
          <p class="faint" style="margin-top:12px; font-size:0.85rem">
            Data isolation condemns retail banks to the <strong>blind spot problem</strong>.
          </p>
        </div>

        <!-- Solution -->
        <div class="ps-card card">
          <div class="ps-header">
            <span class="ps-icon ps-icon-green"><AppIcon name="check" :size="18" /></span>
            <h2 class="h3">The Solution</h2>
          </div>
          <p class="muted" style="margin-bottom:16px">
            The <strong>JSON Tree Concatenation Algorithm</strong> lets all three banks
            collaboratively train without sharing any raw transaction data.
            Only serialized XGBoost JSON model files are exchanged:
          </p>
          <div class="callout callout-green">
            <div class="label" style="color:var(--bank3-light); margin-bottom:6px">Bank 2 — After Round 1</div>
            <div class="metric-row">
              <span class="mono" style="color:var(--bank3-light)">AUPRC  = 0.9830</span>
              <span class="badge badge-green"><AppIcon name="check" :size="11" /> Resolved</span>
            </div>
            <div class="metric-row" style="margin-top:6px">
              <span class="mono" style="color:var(--bank3-light)">F1     = 0.8430</span>
              <span class="badge badge-green">Operational</span>
            </div>
          </div>
          <p class="faint" style="margin-top:12px; font-size:0.85rem">
            Privacy Tax: only <strong>−1.46%</strong> AUPRC versus the
            privacy-violating centralized baseline.
          </p>
        </div>
      </div>
    </section>

    <!-- ─── HOW IT WORKS ─── -->
    <section class="section container">
      <h2 class="h2 section-title">How It Works</h2>
      <div class="steps-grid stagger">
        <div class="step-card animate-slide-in" v-for="step in steps" :key="step.n">
          <div class="step-num">{{ step.n }}</div>
          <div class="step-icon"><AppIcon :name="step.icon" :size="28" /></div>
          <h3 class="h4" style="margin-bottom:8px">{{ step.title }}</h3>
          <p class="muted" style="font-size:0.88rem">{{ step.desc }}</p>
        </div>
      </div>
    </section>

    <!-- ─── CTA FOOTER ─── -->
    <section class="cta-footer container">
      <div class="card" style="text-align:center; padding:48px 24px;">
        <h2 class="h2" style="margin-bottom:12px">See It In Action</h2>
        <p class="muted" style="margin-bottom:28px">
          Watch Bank 2 recover from total blind spot to operational fraud detector
          in a single federation round.
        </p>
        <NuxtLink to="/simulate" class="btn btn-primary btn-lg">
          <AppIcon name="play" :size="16" />&ensp;Run the Simulation
        </NuxtLink>
      </div>
    </section>
  </div>
</template>

<script setup>
useSeoMeta({
  title: 'Federated Fraud Detection — Demo',
  description: 'Interactive thesis demo: federated XGBoost fraud detection with JSON Tree Concatenation Algorithm',
})

const stats = [
  { value: '6.36M',  label: 'PaySim transactions',    color: '#42A5F5' },
  { value: '0.13%',  label: 'Fraud prevalence',        color: '#EF5350' },
  { value: '773:1',  label: 'Class imbalance ratio',   color: '#FFD54F' },
  { value: '3 Banks',label: 'Federated institutions',  color: '#66BB6A' },
  { value: '5',      label: 'Communication rounds',    color: '#CE93D8' },
  { value: '−1.46%', label: 'Privacy Tax (AUPRC)',     color: '#80DEEA' },
]

const steps = [
  { n:'1', icon:'train',    title:'Local Training',          desc:'Each bank trains an XGBoost model on its own private transaction data. No raw data is ever shared.' },
  { n:'2', icon:'upload',   title:'Transmit JSON Trees',     desc:'Each bank serializes its XGBoost model to JSON and sends only the tree structure to the Global Server.' },
  { n:'3', icon:'cog',      title:'JSON Tree Concatenation', desc:'The server concatenates all client trees into a single unified tree ensemble — the federated global model.' },
  { n:'4', icon:'download', title:'Distribute & Evaluate',   desc:'The global model is sent back to all banks. Each evaluates on a shared held-out test set using AUPRC + F1.' },
]
</script>

<style scoped>
/* Hero */
.hero {
  min-height: calc(100vh - var(--nav-h));
  display: flex;
  align-items: center;
  background: radial-gradient(ellipse 80% 60% at 50% 0%, rgba(21,101,192,0.12) 0%, transparent 70%);
  padding: 80px 0 60px;
}
.hero-badges { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 28px; }
.hero-title  { margin-bottom: 20px; }
.hero-sub    { font-size: clamp(1rem, 2vw, 1.2rem); color: var(--text-muted); margin-bottom: 12px; line-height: 1.7; }
.hero-meta   { margin-bottom: 36px; font-size: 0.85rem; }
.hero-cta    { display: flex; gap: 12px; flex-wrap: wrap; }
.btn-lg      { padding: 14px 30px; font-size: 1rem; border-radius: 10px; }

/* Stats */
.stats-band {
  background: var(--surface);
  border-top: 1px solid var(--border);
  border-bottom: 1px solid var(--border);
  padding: 40px 0;
}
.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 32px;
  text-align: center;
}
.stat-value { font-size: 2rem; font-weight: 800; line-height: 1; margin-bottom: 6px; }
.stat-label { font-size: 0.8rem; }

/* Problem/Solution */
.ps-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
}
@media (max-width: 700px) { .ps-grid { grid-template-columns: 1fr; } }
.ps-card { }
.ps-header { display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }
.ps-icon {
  width: 36px; height: 36px;
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem;
}
.ps-icon-red   { background: rgba(198,40,40,0.18); }
.ps-icon-green { background: rgba(46,125,50,0.18); }
.metric-row    { display: flex; align-items: center; gap: 10px; }

/* Steps */
.section-title { margin-bottom: 32px; }
.steps-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 20px;
}
.step-card {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 24px;
  position: relative;
  transition: border-color var(--trans), transform var(--trans);
}
.step-card:hover { border-color: var(--border-hover); transform: translateY(-3px); }
.step-num {
  position: absolute;
  top: 16px; right: 16px;
  font-size: 2.5rem;
  font-weight: 800;
  color: rgba(255,255,255,0.04);
  line-height: 1;
}
.step-icon { font-size: 1.8rem; margin-bottom: 12px; }

/* CTA footer */
.cta-footer { margin-top: 0; }
</style>
