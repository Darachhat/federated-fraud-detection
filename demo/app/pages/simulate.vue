<template>
  <div class="sim-page">

    <!-- ── TOP BAR: title + controls ── -->
    <div class="top-bar">
      <div class="top-bar-left">
        <h1 class="page-title">
          Federated Learning Simulation
          <span class="title-sub">No raw data ever shared — only JSON models</span>
        </h1>
      </div>

      <div class="top-bar-center">
        <!-- Phase progress pills -->
        <div class="phase-bar">
          <div
            v-for="(p, i) in phaseSteps"
            :key="p"
            class="phase-step"
            :class="{
              'phase-step-done':   phaseIndex > i + 1,
              'phase-step-active': phaseIndex === i + 1,
            }"
          >
            <div class="phase-step-dot" />
            <span class="phase-step-label">{{ p }}</span>
          </div>
        </div>
      </div>

      <div class="top-bar-right">
        <!-- Round indicator -->
        <div class="round-badge">
          <span class="label muted">Round</span>
          <span class="round-num">{{ round }}</span>
          <span class="label muted">/ 5</span>
          <div class="round-dots">
            <span
              v-for="r in 5" :key="r"
              class="round-dot"
              :class="{
                'dot-done':    r < round,
                'dot-current': r === round && phase !== 'idle',
              }"
            />
          </div>
        </div>

        <!-- Controls -->
        <div class="controls">
          <div class="speed-group">
            <span class="label muted">Speed</span>
            <button
              v-for="s in [0.5, 1, 2]" :key="s"
              class="btn btn-ghost btn-speed"
              :class="{ 'btn-speed-active': speed === s }"
              @click="speed = s"
              :disabled="phase !== 'idle'"
            >{{ s }}×</button>
          </div>
          <button class="btn btn-ghost btn-sm" @click="reset" :disabled="phase !== 'idle'">
            <AppIcon name="reset" :size="13" /> Reset
          </button>
          <button class="btn btn-ghost btn-sm" @click="step" :disabled="phase !== 'idle' || isComplete">
            Step <AppIcon name="arrow-right" :size="13" />
          </button>
          <button
            class="btn btn-sm"
            :class="playing ? 'btn-ghost' : 'btn-success'"
            @click="playing ? stop() : playAll()"
            :disabled="isComplete && !playing"
          >
            <span v-if="playing"><AppIcon name="pause" :size="13" /> Pause</span>
            <span v-else><AppIcon name="play" :size="13" /> Play All</span>
          </button>
        </div>
      </div>
    </div>

    <!-- ── MAIN DASHBOARD: 3 columns ── -->
    <div class="dashboard">

      <!-- COL 1: Bank cards -->
      <div class="banks-col">
        <div
          v-for="bank in BANKS"
          :key="bank.id"
          class="bank-card"
          :class="{
            'bank-active':     activeBank === bank.id,
            'bank-idle-phase': phase !== 'idle' && activeBank !== bank.id,
            'bank-recovered':  bank.id === 'bank2' && bank2Recovered,
          }"
          :style="{ '--bcolor': bank.color, '--blight': bank.lightColor }"
        >
          <div class="bank-header">
            <div class="bank-header-left">
              <div class="bank-name" :style="{ color: bank.lightColor }">{{ bank.label }}</div>
              <div class="bank-profile label muted">{{ bank.profile }}</div>
            </div>
            <div class="bank-status">
              <span v-if="bank.id === 'bank2' && round === 0" class="badge badge-red blink">
                <AppIcon name="warning" :size="10" /> BLIND SPOT
              </span>
              <span v-else-if="bank.id === 'bank2' && bank2Recovered" class="badge badge-green">
                <AppIcon name="check" :size="10" /> RESOLVED
              </span>
              <span v-if="activeBank === bank.id" class="bank-active-indicator">
                <span class="spinner" /> <span class="label" :style="{ color: bank.lightColor }">{{ bankPhaseLabel }}</span>
              </span>
            </div>
          </div>

          <div class="bank-metrics">
            <!-- AUPRC -->
            <div class="metric-row-wrap">
              <div class="metric-row-header">
                <span class="metric-label">AUPRC</span>
                <span class="metric-value-group">
                  <span class="metric-value" :style="{ color: bank.lightColor }">
                    {{ metrics[bank.id].auprc.toFixed(4) }}
                  </span>
                  <span
                    v-if="auprcDelta(bank.id) !== null"
                    class="delta-badge"
                    :class="auprcDelta(bank.id) >= 0 ? 'delta-pos' : 'delta-neg'"
                  >{{ auprcDelta(bank.id) >= 0 ? '+' : '' }}{{ auprcDelta(bank.id).toFixed(4) }}</span>
                </span>
              </div>
              <div class="metric-track">
                <div class="metric-fill" :style="{
                  width: (metrics[bank.id].auprc * 100) + '%',
                  background: `linear-gradient(90deg, ${bank.color}, ${bank.lightColor})`,
                }" />
              </div>
            </div>
            <!-- F1 -->
            <div class="metric-row-wrap">
              <div class="metric-row-header">
                <span class="metric-label">F1-Score</span>
                <span class="metric-value" :style="{ color: bank.lightColor }">
                  {{ metrics[bank.id].f1.toFixed(4) }}
                </span>
              </div>
              <div class="metric-track">
                <div class="metric-fill" :style="{
                  width: (metrics[bank.id].f1 * 100) + '%',
                  background: `linear-gradient(90deg, ${bank.color}, ${bank.lightColor})`,
                }" />
              </div>
            </div>
          </div>
        </div>

        <!-- Completion banner inside banks col -->
        <Transition name="fade">
          <div v-if="isComplete && phase === 'idle'" class="complete-card">
            <span class="complete-icon"><AppIcon name="sparkles" :size="22" /></span>
            <div>
              <div style="font-weight:700; font-size:0.9rem; margin-bottom:3px">Federation Complete — 5 Rounds</div>
              <div class="faint" style="font-size:0.78rem">
                Bank 2: 0.5006 → <strong style="color:var(--success)">0.9830</strong>
                · Privacy Tax <strong style="color:var(--gold)">−1.46%</strong>
              </div>
            </div>
            <NuxtLink to="/results" class="btn btn-primary btn-sm">Results <AppIcon name="arrow-right" :size="12" /></NuxtLink>
          </div>
        </Transition>
      </div>

      <!-- COL 2: Server + arrows -->
      <div class="server-col">
        <!-- Phase status badge (centered) -->
        <div class="phase-label-wrap">
          <span class="phase-indicator" :class="phaseClass">{{ phaseLabel }}</span>
        </div>

        <!-- Arrows bank → server -->
        <div class="arrows-section arrows-to-server">
          <div class="arrow-track" v-for="bank in BANKS" :key="'to-'+bank.id">
            <div
              class="arrow-dot"
              :class="{ 'arrow-animate-right': phase === 'transmitting' && activeBank === bank.id }"
              :style="{ background: bank.lightColor }"
            />
            <span class="arrow-label faint">JSON trees</span>
          </div>
        </div>

        <!-- Global Server node -->
        <div
          class="server-node"
          :class="{
            'server-aggregating':  phase === 'aggregating',
            'server-distributing': phase === 'distributing',
          }"
        >
          <AppIcon name="server" :size="28" class="server-icon" />
          <div class="server-title">Global Server</div>
          <div class="server-subtitle label muted">JSON Tree Concatenation</div>
          <div class="server-status" v-if="phase === 'aggregating'">
            <span class="spinner" /> Merging trees…
          </div>
          <div class="server-tree-count" v-if="round > 0 && phase === 'idle'">
            <span class="label muted">Trees:</span>
            <span style="color:var(--gold); font-weight:700">{{ round * 3 * 100 }}</span>
          </div>
        </div>

        <!-- Arrows server → bank -->
        <div class="arrows-section arrows-to-banks">
          <div class="arrow-track reverse" v-for="bank in BANKS" :key="'from-'+bank.id">
            <div
              class="arrow-dot"
              :class="{ 'arrow-animate-left': phase === 'distributing' && activeBank === bank.id }"
              :style="{ background: bank.lightColor }"
            />
            <span class="arrow-label faint">global model</span>
          </div>
        </div>
      </div>

      <!-- COL 3: Live event log -->
      <div class="log-col">
        <div class="log-header">
          <span class="h4" style="font-size:0.88rem">Live Event Log</span>
          <span class="badge badge-muted">{{ eventLog.length }}</span>
        </div>
        <div class="log-body">
          <div v-if="eventLog.length === 0" class="log-empty faint">
            Press <strong>Step</strong> or <strong>Play All</strong> to begin…
          </div>
          <TransitionGroup name="log-item" tag="div">
            <div
              v-for="(entry, i) in eventLog"
              :key="i"
              class="log-entry"
              :class="`log-${entry.type}`"
            >
              <span class="log-time mono">{{ entry.time }}</span>
              <span class="log-msg">{{ entry.msg }}</span>
            </div>
          </TransitionGroup>
        </div>
      </div>

    </div>
  </div>
</template>

<script setup>
import { FL } from '~/utils/data'
import { BANKS } from '~/utils/data'

useSeoMeta({ title: 'Simulation — Federated Fraud Detection Demo' })

const {
  round, phase, playing, isComplete,
  metrics, bank2Recovered,
  phaseLabel, phaseIndex,
  activeBank, eventLog, speed,
  step, playAll, stop, reset,
} = useSimulation()

const phaseSteps = ['Training', 'Transmit', 'Aggregate', 'Distribute', 'Evaluate']

const phaseClass = computed(() => ({
  'phase-idle':        phase.value === 'idle',
  'phase-training':    phase.value === 'training',
  'phase-transmit':    phase.value === 'transmitting',
  'phase-aggregate':   phase.value === 'aggregating',
  'phase-distribute':  phase.value === 'distributing',
  'phase-evaluate':    phase.value === 'evaluating',
}))

const bankPhaseLabel = computed(() => ({
  training:     'Training…',
  transmitting: 'Sending trees…',
  distributing: 'Receiving model…',
  evaluating:   'Evaluating…',
}[phase.value] ?? ''))

function auprcDelta(bankId) {
  if (round.value === 0) return null
  return FL[bankId].auprc[round.value] - FL[bankId].auprc[round.value - 1]
}
</script>

<style scoped>
/* ─── Full-viewport layout ─── */
.sim-page {
  height: 100vh;
  display: flex;
  flex-direction: column;
  overflow: hidden;
  padding-top: var(--nav-h);
  background: var(--bg);
}

/* ─── Top bar ─── */
.top-bar {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 10px 20px;
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
  background: var(--bg2);
}

.top-bar-left  { min-width: 260px; }
.top-bar-center { flex: 1; display: flex; justify-content: center; }
.top-bar-right { display: flex; align-items: center; gap: 12px; flex-shrink: 0; }

.page-title {
  font-size: 1rem;
  font-weight: 700;
  line-height: 1.2;
  display: flex;
  flex-direction: column;
  gap: 2px;
}
.title-sub {
  font-size: 0.72rem;
  font-weight: 400;
  color: var(--text-faint);
}

/* Phase bar in top bar */
.phase-bar {
  display: flex;
  gap: 0;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.phase-step {
  padding: 5px 14px;
  display: flex;
  align-items: center;
  gap: 5px;
  border-right: 1px solid var(--border);
  font-size: 0.74rem;
  color: var(--text-faint);
  transition: background var(--trans);
}
.phase-step:last-child { border-right: none; }
.phase-step-dot {
  width: 5px; height: 5px; border-radius: 50%;
  background: var(--surface3);
  transition: background var(--trans);
  flex-shrink: 0;
}
.phase-step-active { background: rgba(255,213,79,0.08); color: var(--gold); }
.phase-step-active .phase-step-dot { background: var(--gold); animation: glow-pulse 1s ease infinite; }
.phase-step-done   { color: var(--bank3-light); }
.phase-step-done   .phase-step-dot { background: var(--bank3); }

/* Round badge */
.round-badge {
  display: flex;
  align-items: center;
  gap: 5px;
}
.round-num { font-size: 1.8rem; font-weight: 800; color: var(--gold); line-height: 1; }
.round-dots { display: flex; gap: 4px; margin-left: 4px; }
.round-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--surface3);
  transition: background var(--trans-slow), transform var(--trans);
}
.dot-done    { background: var(--bank3); }
.dot-current { background: var(--gold); transform: scale(1.3); animation: glow-pulse 1s ease infinite; }

/* Controls */
.controls { display: flex; align-items: center; gap: 6px; }
.speed-group { display: flex; align-items: center; gap: 3px; }
.btn-sm { padding: 6px 12px; font-size: 0.8rem; }
.btn-speed { padding: 4px 8px; font-size: 0.75rem; border-radius: 5px; }
.btn-speed-active {
  background: var(--gold-dim);
  border-color: rgba(255,213,79,0.4);
  color: var(--gold);
}

/* ─── Main dashboard ─── */
.dashboard {
  flex: 1;
  display: grid;
  grid-template-columns: 1fr 180px 1fr;
  gap: 0;
  min-height: 0; /* critical for flex children to shrink */
  overflow: hidden;
}

/* ─── Banks column ─── */
.banks-col {
  display: flex;
  flex-direction: column;
  gap: 6px;
  padding: 10px 14px;
  overflow: hidden;
  border-right: 1px solid var(--border);
}

.bank-card {
  flex: 1;
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--bcolor, var(--border));
  border-radius: var(--radius);
  padding: 10px 14px;
  min-height: 0;
  transition: all var(--trans);
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.bank-card:hover { border-color: var(--border-hover); }
.bank-active {
  border-color: var(--blight) !important;
  box-shadow: 0 0 0 1px var(--blight), 0 2px 16px var(--bcolor, rgba(0,0,0,0.3));
  transform: translateX(3px);
}
.bank-idle-phase { opacity: 0.5; }
.bank-recovered  { border-color: var(--bank3) !important; }

.bank-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 8px;
}
.bank-header-left { min-width: 0; }
.bank-name    { font-size: 0.95rem; font-weight: 700; }
.bank-profile { font-size: 0.68rem; }
.bank-status  { display: flex; align-items: center; gap: 6px; flex-shrink: 0; }
.bank-active-indicator { display: flex; align-items: center; gap: 4px; font-size: 0.72rem; }

.bank-metrics { flex: 1; display: flex; flex-direction: column; justify-content: center; gap: 6px; }

.metric-row-wrap { }
.metric-row-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 4px;
}
.metric-label { font-size: 0.75rem; color: var(--text-muted); }
.metric-value-group { display: flex; align-items: center; gap: 5px; }
.metric-value { font-size: 0.82rem; font-weight: 700; }
.metric-track {
  height: 5px;
  background: rgba(255,255,255,0.06);
  border-radius: 3px;
  overflow: hidden;
}
.metric-fill {
  height: 100%;
  border-radius: 3px;
  transition: width var(--trans-slow);
}

.delta-badge {
  font-size: 0.66rem;
  font-weight: 700;
  padding: 1px 5px;
  border-radius: 99px;
  font-family: 'Source Code Pro', monospace;
}
.delta-pos { background: rgba(0,230,118,0.15); color: var(--success); border: 1px solid rgba(0,230,118,0.3); }
.delta-neg { background: rgba(198,40,40,0.15);  color: var(--bank2-light); border: 1px solid rgba(198,40,40,0.3); }

/* Completion card inside banks col */
.complete-card {
  background: linear-gradient(135deg, rgba(0,230,118,0.06), rgba(21,101,192,0.06));
  border: 1px solid rgba(0,230,118,0.25);
  border-radius: var(--radius);
  padding: 10px 14px;
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
  flex-shrink: 0;
}
.complete-icon { color: var(--success); flex-shrink: 0; }

/* ─── Server column ─── */
.server-col {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 12px 8px;
  gap: 8px;
  border-right: 1px solid var(--border);
}

.phase-label-wrap {
  display: flex;
  justify-content: center;
  margin-bottom: 4px;
}
.phase-indicator {
  padding: 4px 10px;
  border-radius: 99px;
  font-size: 0.72rem;
  font-weight: 600;
  background: var(--surface2);
  color: var(--text-muted);
  transition: all var(--trans);
  text-align: center;
  white-space: nowrap;
}
.phase-training   { background: rgba(21,101,192,0.2);  color: var(--bank1-light); }
.phase-transmit   { background: rgba(255,213,79,0.15); color: var(--gold); }
.phase-aggregate  { background: rgba(55,71,79,0.4);    color: #B0BEC5; }
.phase-distribute { background: rgba(46,125,50,0.2);   color: var(--bank3-light); }
.phase-evaluate   { background: rgba(0,230,118,0.15);  color: var(--success); }

.arrows-section { display: flex; flex-direction: column; gap: 4px; width: 100%; }

.arrow-track {
  height: 20px;
  background: rgba(255,255,255,0.03);
  border-radius: 3px;
  overflow: hidden;
  position: relative;
  display: flex;
  align-items: center;
}
.arrow-label {
  font-size: 0.58rem;
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  white-space: nowrap;
}
.arrow-dot {
  width: 8px; height: 8px;
  border-radius: 50%;
  position: absolute;
  left: -8px;
  top: 50%;
  transform: translateY(-50%);
  opacity: 0;
}
.arrow-animate-right { animation: flow-right 1.2s ease infinite; }
.arrow-animate-left  { animation: flow-left  1.2s ease infinite; }

.server-node {
  background: var(--surface2);
  border: 2px solid var(--server-light);
  border-radius: var(--radius);
  padding: 14px 10px;
  text-align: center;
  transition: all var(--trans);
  width: 148px;
  flex-shrink: 0;
}
.server-aggregating {
  border-color: var(--gold);
  box-shadow: 0 0 20px rgba(255,213,79,0.3);
  animation: glow-pulse 0.8s ease infinite;
}
.server-distributing {
  border-color: var(--bank3-light);
  box-shadow: 0 0 16px var(--bank3-glow);
}
.server-icon { color: var(--server-light); margin-bottom: 4px; }
.server-title { font-weight: 700; font-size: 0.82rem; margin-bottom: 2px; }
.server-subtitle { font-size: 0.65rem; color: var(--text-faint); margin-bottom: 6px; }
.server-status { display: flex; align-items: center; justify-content: center; gap: 5px; font-size: 0.72rem; color: var(--gold); }
.server-tree-count { font-size: 0.72rem; margin-top: 4px; }

/* ─── Log column ─── */
.log-col {
  display: flex;
  flex-direction: column;
  min-height: 0;
  overflow: hidden;
}
.log-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 10px 16px;
  border-bottom: 1px solid var(--border);
  flex-shrink: 0;
  background: var(--surface);
}
.log-body {
  flex: 1;
  overflow-y: auto;
  min-height: 0;
}
.log-empty {
  padding: 40px 20px;
  text-align: center;
  font-size: 0.82rem;
}
.log-entry {
  display: flex;
  gap: 10px;
  padding: 4px 16px;
  font-size: 0.78rem;
  line-height: 1.5;
  border-bottom: 1px solid rgba(255,255,255,0.025);
}
.log-entry:hover { background: rgba(255,255,255,0.02); }
.log-time {
  color: var(--text-faint);
  font-size: 0.7rem;
  flex-shrink: 0;
  padding-top: 1px;
}
.log-msg { flex: 1; }

/* Log type colours */
.log-round    { color: var(--text-faint); font-style: italic; }
.log-info     .log-msg { color: var(--text-muted); }
.log-warn     .log-msg { color: var(--bank2-light); }
.log-upload   .log-msg { color: var(--gold); }
.log-server   .log-msg { color: #B0BEC5; }
.log-download .log-msg { color: var(--bank3-light); }
.log-eval     .log-msg { color: var(--bank1-light); }
.log-success  .log-msg { color: var(--success); font-weight: 600; }

/* Animations */
.log-item-enter-active { transition: all 0.2s ease; }
.log-item-enter-from   { opacity: 0; transform: translateY(-6px); }

.fade-enter-active { transition: opacity 0.35s, transform 0.35s; }
.fade-enter-from   { opacity: 0; transform: translateY(8px); }

/* Spinner */
.spinner {
  display: inline-block;
  width: 8px; height: 8px;
  border: 1.5px solid rgba(255,255,255,0.2);
  border-top-color: currentColor;
  border-radius: 50%;
  animation: spin 0.6s linear infinite;
}
.blink { animation: blink-badge 1.2s ease infinite; }
@keyframes blink-badge {
  0%,100% { opacity: 1; }
  50% { opacity: 0.5; }
}
</style>
