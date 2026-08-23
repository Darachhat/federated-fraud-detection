/**
 * useSimulation — round-by-round state machine for the FL demo
 *
 * Phases per round (per-bank cycling):
 *   training → transmitting → aggregating → distributing → evaluating
 *
 * Exports:
 *   round, phase, activeBank, playing, isComplete
 *   metrics, bank2Recovered
 *   phaseLabel, phaseIndex
 *   eventLog, speed
 *   step, playAll, stop, reset
 */
import { FL } from '~/utils/data'

const PHASE_MS = {
  training:     1400,
  transmitting: 1600,
  aggregating:  1000,
  distributing: 1400,
  evaluating:   1000,
}

const BANK_LABELS = {
  bank1: 'Bank 1',
  bank2: 'Bank 2',
  bank3: 'Bank 3',
}

export const useSimulation = () => {
  const round      = useState('sim_round',       () => 0)
  const phase      = useState('sim_phase',       () => 'idle')
  const playing    = useState('sim_playing',     () => false)
  const activeBank = useState('sim_active_bank', () => null)
  const eventLog   = useState('sim_event_log',   () => [])
  const speed      = useState('sim_speed',       () => 1)

  const isComplete = computed(() => round.value >= 5)

  const metrics = computed(() => ({
    bank1: { auprc: FL.bank1.auprc[round.value], f1: FL.bank1.f1[round.value] },
    bank2: { auprc: FL.bank2.auprc[round.value], f1: FL.bank2.f1[round.value] },
    bank3: { auprc: FL.bank3.auprc[round.value], f1: FL.bank3.f1[round.value] },
  }))

  const bank2Recovered = computed(
    () => round.value >= 1 && FL.bank2.auprc[round.value] > 0.9
  )

  // ── Helpers ─────────────────────────────────────────────
  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms / speed.value))
  }

  function addLog(msg, type = 'info') {
    const now  = new Date()
    const time = now.toLocaleTimeString('en-US', {
      hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit',
    })
    eventLog.value.unshift({ time, msg, type })
    if (eventLog.value.length > 50) eventLog.value.pop()
  }

  // ── Core phase runner ────────────────────────────────────
  async function runPhases(r) {
    const bankList = ['bank1', 'bank2', 'bank3']

    // ① Training
    phase.value = 'training'
    for (const b of bankList) {
      activeBank.value = b
      await delay(PHASE_MS.training / 3)
      const prevAuprc = FL[b].auprc[0]
      if (b === 'bank2' && r === 1) {
        addLog(`${BANK_LABELS[b]}: Local model trained — AUPRC ${prevAuprc.toFixed(4)} ⚠ Blind Spot`, 'warn')
      } else {
        addLog(`${BANK_LABELS[b]}: Local model trained — AUPRC ${prevAuprc.toFixed(4)}`, 'info')
      }
    }
    activeBank.value = null

    // ② Transmitting
    phase.value = 'transmitting'
    for (const b of bankList) {
      activeBank.value = b
      await delay(PHASE_MS.transmitting / 3)
      addLog(`${BANK_LABELS[b]}: JSON trees → Server`, 'upload')
    }
    activeBank.value = null

    // ③ Aggregating
    phase.value = 'aggregating'
    await delay(PHASE_MS.aggregating)
    const totalTrees = r * 3 * 100
    addLog(`Global Server: Concatenation complete — ${totalTrees} total trees`, 'server')

    // ④ Distributing
    phase.value = 'distributing'
    for (const b of bankList) {
      activeBank.value = b
      await delay(PHASE_MS.distributing / 3)
      addLog(`${BANK_LABELS[b]}: Global model received ← Server`, 'download')
    }
    activeBank.value = null

    // ⑤ Evaluating
    phase.value = 'evaluating'
    for (const b of bankList) {
      activeBank.value = b
      await delay(PHASE_MS.evaluating / 3)
      const auprc = FL[b].auprc[r]
      const f1    = FL[b].f1[r]
      const prev  = FL[b].auprc[r - 1]
      const delta = auprc - prev
      const sign  = delta >= 0 ? '+' : ''
      if (b === 'bank2' && r === 1) {
        addLog(
          `${BANK_LABELS[b]}: AUPRC ${auprc.toFixed(4)} (${sign}${delta.toFixed(4)}) · F1 ${f1.toFixed(4)} ✓ BLIND SPOT RESOLVED`,
          'success'
        )
      } else {
        addLog(
          `${BANK_LABELS[b]}: AUPRC ${auprc.toFixed(4)} (${sign}${delta.toFixed(4)}) · F1 ${f1.toFixed(4)}`,
          'eval'
        )
      }
    }
    activeBank.value = null

    phase.value = 'idle'
  }

  // ── Public actions ───────────────────────────────────────
  async function step() {
    if (isComplete.value || phase.value !== 'idle') return
    round.value++
    addLog(`─── Round ${round.value} / 5 started ───`, 'round')
    await runPhases(round.value)
    addLog(`─── Round ${round.value} complete ───`, 'round')
  }

  async function playAll() {
    if (isComplete.value) return
    playing.value = true
    while (round.value < 5 && playing.value) {
      round.value++
      addLog(`─── Round ${round.value} / 5 started ───`, 'round')
      await runPhases(round.value)
      addLog(`─── Round ${round.value} complete ───`, 'round')
    }
    playing.value = false
  }

  function stop()  { playing.value = false }

  function reset() {
    playing.value    = false
    phase.value      = 'idle'
    round.value      = 0
    activeBank.value = null
    eventLog.value   = []
  }

  // ── Labels ───────────────────────────────────────────────
  const phaseLabel = computed(() => ({
    idle:         round.value === 0 ? 'Local-Only Baseline' : `Round ${round.value} Complete`,
    training:     'Local Training',
    transmitting: 'Sending JSON Trees → Server',
    aggregating:  'Concatenating Trees…',
    distributing: 'Distributing Global Model ← Server',
    evaluating:   'Evaluating Performance',
  }[phase.value] ?? ''))

  const phaseIndex = computed(() =>
    ['idle', 'training', 'transmitting', 'aggregating', 'distributing', 'evaluating']
      .indexOf(phase.value)
  )

  return {
    round, phase, playing, isComplete,
    metrics, bank2Recovered,
    phaseLabel, phaseIndex,
    activeBank, eventLog, speed,
    step, playAll, stop, reset,
  }
}
