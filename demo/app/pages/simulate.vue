<template>
  <div class="page-content">
    <div class="container">
      <h1 class="h2 page-title animate-slide-in">Federated Learning Simulation</h1>
      <p class="muted animate-fade-in" style="margin-bottom:32px">
        Watch 3 banks collaboratively train a fraud detection model across 5 federation rounds.
        No raw data is ever shared — only JSON model files.
      </p>

      <!-- ROUND + PHASE HEADER -->
      <div class="round-header card animate-slide-in">
        <div class="round-info">
          <div class="round-badge">
            <span class="label muted">Round</span>
            <span class="round-num">{{ round }}</span>
            <span class="label muted">/ 5</span>
          </div>
          <div class="round-dots">
            <span
              v-for="r in 5" :key="r"
              class="round-dot"
              :class="{
                'dot-done':    r < round,
                'dot-current': r === round && phase !== 'idle',
                'dot-future':  r > round,
              }"
            />
          </div>
        </div>
        <div class="phase-status">
          <span
            class="phase-indicator"
            :class="phaseClass"
          >{{ phaseLabel }}</span>
        </div>
        <div class="controls">
          <button class="btn btn-ghost" @click="reset" :disabled="phase !== 'idle'"><AppIcon name="reset" :size="15" /> Reset</button>
          <button class="btn btn-ghost" @click="step"  :disabled="phase !== 'idle' || isComplete">Step <AppIcon name="arrow-right" :size="15" /></button>
          <button
            class="btn"
            :class="playing ? 'btn-ghost' : 'btn-success'"
            @click="playing ? stop() : playAll()"
            :disabled="isComplete && !playing"
          >
            <span v-if="playing"><AppIcon name="pause" :size="14" /> Pause</span>
            <span v-else><AppIcon name="play" :size="14" /> Play All</span>
          </button>
        </div>
      </div>

      <!-- PHASE PROGRESS BAR -->
      <div class="phase-bar">
        <div
          v-for="(p, i) in phaseSteps"
          :key="p"
          class="phase-step"
          :class="{
            'phase-step-done':    phaseIndex > i + 1,
            'phase-step-active':  phaseIndex === i + 1,
          }"
        >
          <div class="phase-step-dot" />
          <span class="phase-step-label">{{ p }}</span>
        </div>
      </div>

      <!-- SIMULATION ARENA -->
      <div class="arena animate-slide-in" style="animation-delay:0.15s">

        <!-- BANKS COLUMN -->
        <div class="banks-col">
          <div
            v-for="bank in BANKS"
            :key="bank.id"
            class="bank-card card"
            :class="{
              'bank-active':    isActiveBank(bank.id),
              'bank-recovered': bank.id === 'bank2' && bank2Recovered,
            }"
            :style="{ '--bcolor': bank.color, '--blight': bank.lightColor }"
          >
            <!-- Header -->
            <div class="bank-header">
              <div>
                <div class="h4" :style="{ color: bank.lightColor }">{{ bank.label }}</div>
                <div class="label muted">{{ bank.profile }}</div>
              </div>
              <div class="bank-badge-wrap">
                <span
                  v-if="bank.id === 'bank2' && round === 0"
                  class="badge badge-red blink"
                ><AppIcon name="warning" :size="11" /> BLIND SPOT</span>
                <span
                  v-else-if="bank.id === 'bank2' && bank2Recovered"
                  class="badge badge-green"
                ><AppIcon name="check" :size="11" /> RESOLVED</span>
              </div>
            </div>

            <!-- Metrics -->
            <div class="bank-metrics">
              <div class="metric-bar-wrap">
                <div class="metric-bar-header">
                  <span class="metric-bar-label">AUPRC</span>
                  <span class="metric-bar-value" :style="{ color: bank.lightColor }">
                    {{ metrics[bank.id].auprc.toFixed(4) }}
                  </span>
                </div>
                <div class="metric-bar-track">
                  <div
                    class="metric-bar-fill"
                    :style="{
                      width: (metrics[bank.id].auprc * 100) + '%',
                      background: `linear-gradient(90deg, ${bank.color}, ${bank.lightColor})`,
                    }"
                  />
                </div>
              </div>

              <div class="metric-bar-wrap">
                <div class="metric-bar-header">
                  <span class="metric-bar-label">F1-Score</span>
                  <span class="metric-bar-value" :style="{ color: bank.lightColor }">
                    {{ metrics[bank.id].f1.toFixed(4) }}
                  </span>
                </div>
                <div class="metric-bar-track">
                  <div
                    class="metric-bar-fill"
                    :style="{
                      width: (metrics[bank.id].f1 * 100) + '%',
                      background: `linear-gradient(90deg, ${bank.color}, ${bank.lightColor})`,
                    }"
                  />
                </div>
              </div>
            </div>

            <!-- Phase indicator inside card -->
            <div class="bank-phase-label" v-if="isActiveBank(bank.id)">
              <span class="spinner" />
              <span class="label" :style="{ color: bank.lightColor }">{{ bankPhaseLabel }}</span>
            </div>
          </div>
        </div>

        <!-- ARROWS + SERVER COLUMN -->
        <div class="server-col">
          <!-- Arrows bank→server -->
          <div class="arrows-to-server">
            <div class="arrow-track" v-for="bank in BANKS" :key="'to-'+bank.id">
              <div
                class="arrow-dot"
                :class="{ 'arrow-animate-right': phase === 'transmitting' }"
                :style="{ background: bank.lightColor }"
              />
              <span class="arrow-label faint">JSON trees</span>
            </div>
          </div>

          <!-- SERVER NODE -->
          <div
            class="server-node"
            :class="{
              'server-aggregating': phase === 'aggregating',
              'server-distributing': phase === 'distributing',
            }"
          >
            <AppIcon name="server" :size="32" class="server-icon" />
            <div class="server-title">Global Server</div>
            <div class="server-subtitle label muted">JSON Tree Concatenation</div>
            <div class="server-status" v-if="phase === 'aggregating'">
              <span class="spinner" /> Merging trees…
            </div>
            <div class="server-tree-count" v-if="round > 0 && phase === 'idle'">
              <span class="label muted">Total trees:</span>
              <span style="color:var(--gold); font-weight:700">
                {{ round * 3 * 100 }}
              </span>
            </div>
          </div>

          <!-- Arrows server→bank -->
          <div class="arrows-to-banks">
            <div class="arrow-track reverse" v-for="bank in BANKS" :key="'from-'+bank.id">
              <div
                class="arrow-dot"
                :class="{ 'arrow-animate-left': phase === 'distributing' }"
                :style="{ background: bank.lightColor }"
              />
              <span class="arrow-label faint">global model</span>
            </div>
          </div>
        </div>
      </div>

      <!-- COMPLETION MESSAGE -->
      <Transition name="fade">
        <div v-if="isComplete && phase === 'idle'" class="complete-banner card animate-slide-in">
          <div class="complete-icon"><AppIcon name="sparkles" :size="40" /></div>
          <div>
            <h2 class="h3" style="margin-bottom:6px">Federation Complete — 5 Rounds</h2>
            <p class="muted">
              Bank 2 recovered from AUPRC 0.5006 <AppIcon name="arrow-right" :size="14" /> <strong style="color:var(--success)">0.9830</strong>.
              Privacy Tax: <strong style="color:var(--gold)">−1.46%</strong> vs centralized baseline.
            </p>
          </div>
          <NuxtLink to="/results" class="btn btn-primary">View Full Results <AppIcon name="arrow-right" :size="14" /></NuxtLink>
        </div>
      </Transition>

    </div>
  </div>
</template>

<script setup>
import { BANKS } from '~/utils/data'

useSeoMeta({ title: 'Simulation — Federated Fraud Detection Demo' })

const {
  round, phase, playing, isComplete,
  metrics, bank2Recovered,
  phaseLabel, phaseIndex,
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

function isActiveBank(bankId) {
  return ['training','transmitting','distributing','evaluating'].includes(phase.value)
}

const bankPhaseLabel = computed(() => ({
  training:     'Training locally…',
  transmitting: 'Sending JSON trees…',
  distributing: 'Receiving global model…',
  evaluating:   'Evaluating…',
}[phase.value] ?? ''))
</script>

<style scoped>
.page-title { margin-bottom: 8px; }

/* Round header */
.round-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  flex-wrap: wrap;
  margin-bottom: 16px;
}
.round-info  { display: flex; align-items: center; gap: 16px; }
.round-badge { display: flex; align-items: baseline; gap: 6px; }
.round-num   { font-size: 2.8rem; font-weight: 800; line-height: 1; color: var(--gold); }

.round-dots  { display: flex; gap: 6px; }
.round-dot   {
  width: 10px; height: 10px; border-radius: 50%;
  background: var(--surface3);
  transition: background var(--trans-slow), transform var(--trans);
}
.dot-done    { background: var(--bank3); }
.dot-current { background: var(--gold); transform: scale(1.3); animation: glow-pulse 1s ease infinite; }

.controls { display: flex; gap: 8px; flex-wrap: wrap; }

/* Phase bar */
.phase-bar {
  display: flex;
  gap: 0;
  margin-bottom: 28px;
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.phase-step {
  flex: 1;
  padding: 8px 12px;
  display: flex;
  align-items: center;
  gap: 6px;
  border-right: 1px solid var(--border);
  transition: background var(--trans);
  font-size: 0.78rem;
  color: var(--text-faint);
}
.phase-step:last-child { border-right: none; }
.phase-step-dot {
  width: 6px; height: 6px; border-radius: 50%;
  background: var(--surface3);
  transition: background var(--trans);
  flex-shrink: 0;
}
.phase-step-active { background: rgba(255,213,79,0.08); color: var(--gold); }
.phase-step-active .phase-step-dot { background: var(--gold); animation: glow-pulse 1s ease infinite; }
.phase-step-done   { color: var(--bank3-light); }
.phase-step-done   .phase-step-dot { background: var(--bank3); }
.phase-step-label  { white-space: nowrap; }

/* Phase indicator badge */
.phase-indicator {
  padding: 5px 14px;
  border-radius: 99px;
  font-size: 0.82rem;
  font-weight: 600;
  background: var(--surface2);
  color: var(--text-muted);
  transition: all var(--trans);
}
.phase-training   { background: rgba(21,101,192,0.2);  color: var(--bank1-light); }
.phase-transmit   { background: rgba(255,213,79,0.15); color: var(--gold); }
.phase-aggregate  { background: rgba(55,71,79,0.4);    color: #B0BEC5; }
.phase-distribute { background: rgba(46,125,50,0.2);   color: var(--bank3-light); }
.phase-evaluate   { background: rgba(0,230,118,0.15);  color: var(--success); }

/* Arena */
.arena {
  display: grid;
  grid-template-columns: 1fr auto 1fr;
  gap: 24px;
  align-items: center;
  margin-bottom: 32px;
}

/* Banks column */
.banks-col { display: flex; flex-direction: column; gap: 16px; }

.bank-card {
  border-left: 3px solid var(--bcolor, var(--border));
  transition: all var(--trans);
}
.bank-active {
  border-color: var(--blight) !important;
  box-shadow: 0 0 0 1px var(--blight), 0 4px 24px var(--bcolor, rgba(0,0,0,0.3));
}
.bank-recovered { border-color: var(--bank3) !important; }

.bank-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  margin-bottom: 14px;
}
.bank-badge-wrap { flex-shrink: 0; }
.bank-metrics { display: flex; flex-direction: column; gap: 8px; }

.bank-phase-label {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 10px;
  padding-top: 10px;
  border-top: 1px solid var(--border);
}

/* Server column */
.server-col {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 12px;
  min-width: 160px;
}

.server-node {
  background: var(--surface2);
  border: 2px solid var(--server-light);
  border-radius: var(--radius);
  padding: 20px;
  text-align: center;
  transition: all var(--trans);
  width: 160px;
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
.server-icon     { font-size: 2rem; margin-bottom: 6px; color: var(--server-light); }
.server-title    { font-weight: 700; font-size: 0.9rem; margin-bottom: 2px; }
.server-subtitle { margin-bottom: 8px; }
.server-status   { display: flex; align-items: center; gap: 6px; font-size: 0.8rem; color: var(--gold); }
.server-tree-count { font-size: 0.8rem; margin-top: 4px; }

/* Arrow tracks */
.arrows-to-server,
.arrows-to-banks {
  display: flex;
  flex-direction: column;
  gap: 8px;
  width: 100%;
}
.arrow-track {
  height: 24px;
  background: rgba(255,255,255,0.03);
  border-radius: 4px;
  overflow: hidden;
  position: relative;
  display: flex;
  align-items: center;
  padding: 0 8px;
}
.arrow-label {
  font-size: 0.65rem;
  position: absolute;
  left: 50%;
  transform: translateX(-50%);
  white-space: nowrap;
}
.arrow-dot {
  width: 10px;
  height: 10px;
  border-radius: 50%;
  position: absolute;
  left: -10px;
  top: 50%;
  transform: translateY(-50%);
  opacity: 0;
}
.arrow-animate-right {
  animation: flow-right 1.6s ease infinite;
}
.arrow-animate-left {
  animation: flow-left 1.6s ease infinite;
}

/* Spinner */
.spinner {
  display: inline-block;
  width: 10px; height: 10px;
  border: 2px solid rgba(255,255,255,0.2);
  border-top-color: currentColor;
  border-radius: 50%;
  animation: spin 0.6s linear infinite;
}

/* Blink */
@keyframes blink-badge {
  0%,100% { opacity: 1; }
  50% { opacity: 0.5; }
}
.blink { animation: blink-badge 1.2s ease infinite; }

/* Complete banner */
.complete-banner {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
  background: linear-gradient(135deg, rgba(0,230,118,0.06), rgba(21,101,192,0.06));
  border-color: rgba(0,230,118,0.25);
}
.complete-icon { font-size: 2.5rem; flex-shrink: 0; }

/* Transition */
.fade-enter-active, .fade-leave-active { transition: opacity 0.4s, transform 0.4s; }
.fade-enter-from, .fade-leave-to { opacity: 0; transform: translateY(12px); }

/* Phase status */
.phase-status { flex: 1; display: flex; justify-content: center; }

@media (max-width: 900px) {
  .arena {
    grid-template-columns: 1fr;
  }
  .server-col {
    flex-direction: row;
    justify-content: center;
    flex-wrap: wrap;
  }
  .arrows-to-server, .arrows-to-banks { display: none; }
}
</style>
