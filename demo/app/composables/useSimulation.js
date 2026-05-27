/**
 * useSimulation — round-by-round state machine for the FL demo
 *
 * Phases per round:
 *   training → transmitting → aggregating → distributing → evaluating
 */
import { FL, LOCAL } from '~/utils/data'

const PHASE_DURATION = {
  training:     1400,
  transmitting: 1600,
  aggregating:  1200,
  distributing: 1600,
  evaluating:   1000,
}

export const useSimulation = () => {
  const round   = useState('sim_round',   () => 0)
  const phase   = useState('sim_phase',   () => 'idle')
  const playing = useState('sim_playing', () => false)

  const isComplete = computed(() => round.value >= 5)

  const metrics = computed(() => ({
    bank1: { auprc: FL.bank1.auprc[round.value], f1: FL.bank1.f1[round.value] },
    bank2: { auprc: FL.bank2.auprc[round.value], f1: FL.bank2.f1[round.value] },
    bank3: { auprc: FL.bank3.auprc[round.value], f1: FL.bank3.f1[round.value] },
  }))

  const bank2Recovered = computed(
    () => round.value >= 1 && FL.bank2.auprc[round.value] > 0.9
  )

  function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms))
  }

  async function runPhases() {
    for (const [p, ms] of Object.entries(PHASE_DURATION)) {
      if (!playing.value && p !== 'evaluating') {
        // still finish evaluating even if stopped
      }
      phase.value = p
      await delay(ms)
    }
    phase.value = 'idle'
  }

  async function step() {
    if (isComplete.value || phase.value !== 'idle') return
    round.value++
    await runPhases()
  }

  async function playAll() {
    if (isComplete.value) return
    playing.value = true
    while (round.value < 5 && playing.value) {
      round.value++
      await runPhases()
    }
    playing.value = false
  }

  function stop()  { playing.value = false }

  function reset() {
    playing.value = false
    phase.value   = 'idle'
    round.value   = 0
  }

  const phaseLabel = computed(() => ({
    idle:         round.value === 0 ? 'Local-Only Baseline' : `Round ${round.value} Complete`,
    training:     'Local Training',
    transmitting: 'Sending JSON Trees → Server',
    aggregating:  'Concatenating Trees…',
    distributing: 'Distributing Global Model ← Server',
    evaluating:   'Evaluating Performance',
  }[phase.value] ?? ''))

  const phaseIndex = computed(() =>
    ['idle','training','transmitting','aggregating','distributing','evaluating']
      .indexOf(phase.value)
  )

  return {
    round, phase, playing, isComplete,
    metrics, bank2Recovered,
    phaseLabel, phaseIndex,
    step, playAll, stop, reset,
  }
}
