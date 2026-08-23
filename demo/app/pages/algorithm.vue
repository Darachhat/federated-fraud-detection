<template>
  <div class="page-content">
    <div class="container">
      <h1 class="h2 animate-slide-in">JSON Tree Concatenation Algorithm</h1>
      <p class="muted animate-fade-in" style="margin-bottom: 40px">
        The core technical contribution of this thesis. XGBoost models from multiple
        banks are aggregated by directly manipulating their serialized JSON tree structures
        — no raw data sharing required.
      </p>

      <!-- PRIVACY GUARANTEE -->
      <div class="callout callout-gold animate-slide-in" style="margin-bottom:40px">
        <AppIcon name="lock" :size="16" style="color:var(--gold); vertical-align:middle" />
        <strong style="color:var(--gold)">Privacy Guarantee</strong> — Only serialized
        XGBoost JSON model files are transmitted. Raw transaction data never leaves any
        institution at any point in the protocol.
      </div>

      <!-- STEP HINT -->
      <p class="faint" style="font-size:0.82rem; margin-bottom:20px">
        💡 Click any step to expand it
      </p>

      <!-- 4-STEP WALKTHROUGH -->
      <div class="steps">
        <div
          class="algo-step animate-slide-in"
          v-for="(s, i) in algoSteps"
          :key="i"
          :style="{ animationDelay: `${i * 0.1}s`, '--step-color': s.color }"
          :class="{
            'step-expanded': activeStep === i,
            'step-dimmed':   activeStep !== null && activeStep !== i,
          }"
          @click="toggleStep(i)"
        >
          <div class="algo-step-header">
            <div class="algo-step-left">
              <div class="algo-step-num label" :style="{ color: s.color }">Step {{ i + 1 }}</div>
              <div class="algo-step-title-row">
                <AppIcon :name="s.icon" :size="22" :style="{ color: s.color }" />
                <h2 class="h3">{{ s.title }}</h2>
              </div>
              <p class="muted algo-step-desc">{{ s.desc }}</p>
            </div>
            <button class="step-toggle-btn" :aria-label="activeStep === i ? 'Collapse' : 'Expand'">
              <span class="step-toggle-icon" :class="{ rotated: activeStep === i }">▾</span>
            </button>
          </div>

          <Transition name="expand">
            <div v-if="s.code && activeStep === i" class="code-block">
              <div class="code-block-header">
                <span class="label muted">Python</span>
                <button
                  class="copy-btn"
                  :class="{ 'copy-success': copiedStep === i }"
                  @click.stop="copyCode(i, s.code)"
                >
                  <span v-if="copiedStep === i">✓ Copied</span>
                  <span v-else>Copy</span>
                </button>
              </div>
              <pre><code>{{ s.code }}</code></pre>
            </div>
          </Transition>
        </div>
      </div>

      <!-- MATHEMATICAL BASIS -->
      <div class="section card math-card animate-slide-in">
        <h2 class="h3" style="margin-bottom:16px">Mathematical Basis</h2>
        <p class="muted" style="margin-bottom:20px">
          XGBoost prediction is an additive ensemble — the sum of scores from all
          trees <em>f<sub>k</sub></em>. Concatenating trees from multiple clients
          preserves this additive semantics:
        </p>
        <div class="math-formula">
          <div class="formula-line">
            <span class="formula-label">Local model prediction:</span>
            <span class="mono formula-expr">ŷᵢ = Σ fₖ(xᵢ) &nbsp; for k ∈ {client trees}</span>
          </div>
          <div class="formula-line">
            <span class="formula-label">Federated model prediction:</span>
            <span class="mono formula-expr">ŷᵢ = Σ fₖ(xᵢ) &nbsp; for k ∈ {ALL client trees}</span>
          </div>
          <div class="formula-line" style="border-color:var(--gold)">
            <span class="formula-label" style="color:var(--gold)">Key insight:</span>
            <span class="mono formula-expr" style="color:var(--gold)">concatenate(trees₁, trees₂, trees₃) ≡ union of learned patterns</span>
          </div>
        </div>
      </div>

      <!-- METADATA FIELDS -->
      <div class="section animate-slide-in">
        <h2 class="h3" style="margin-bottom:16px">XGBoost JSON Metadata Updated</h2>
        <p class="muted" style="margin-bottom:20px">
          Three internal fields must be updated after concatenation to produce
          a valid, loadable XGBoost model:
        </p>
        <div class="meta-grid">
          <div class="meta-card card" v-for="m in metaFields" :key="m.field">
            <div class="mono meta-field" :style="{ color: m.color }">{{ m.field }}</div>
            <div class="meta-value">{{ m.value }}</div>
            <div class="muted meta-desc" style="font-size:0.83rem">{{ m.desc }}</div>
          </div>
        </div>
      </div>

      <!-- RESULTS PREVIEW -->
      <div class="callout callout-green animate-slide-in">
        <AppIcon name="check" :size="14" style="color:var(--bank3-light); vertical-align:middle" />
        <strong style="color:var(--bank3-light)">Result</strong> —
        Bank 2 AUPRC recovered from
        <strong style="color:var(--bank2-light)">0.5006</strong> (near-random) to
        <strong style="color:var(--bank3-light)">0.9830</strong> in Round 1.
        Privacy Tax vs centralized baseline: only <strong style="color:var(--gold)">−1.46%</strong>.
        <span style="margin-left:12px">
          <NuxtLink to="/results" style="color:var(--bank1-light); font-weight:600">See full results <AppIcon name="arrow-right" :size="13" /></NuxtLink>
        </span>
      </div>
    </div>
  </div>
</template>

<script setup>
useSeoMeta({ title: 'Algorithm — Federated Fraud Detection Demo' })

const activeStep  = ref(null)
const copiedStep  = ref(null)

function toggleStep(i) {
  activeStep.value = activeStep.value === i ? null : i
}

async function copyCode(i, code) {
  try {
    await navigator.clipboard.writeText(code)
    copiedStep.value = i
    setTimeout(() => { copiedStep.value = null }, 2000)
  } catch {}
}

const algoSteps = [
  {
    icon: 'train',
    title: 'Local Training',
    color: '#42A5F5',
    desc: 'Each bank trains an independent XGBoost classifier on its private transaction data. Bank 2 produces a near-random model (AUPRC ≈ 0.50) due to zero fraud labels.',
    code:
`# Each bank independently:
model = XGBClassifier(
    n_estimators=100,
    scale_pos_weight=773,   # handle 0.13% fraud
    eval_metric="aucpr",
    random_state=42,
)
model.fit(X_local, y_local)
model.save_model("local_model.json")`,
  },
  {
    icon: 'upload',
    title: 'Serialize & Transmit JSON Trees',
    color: '#FFD54F',
    desc: 'Each bank exports its model as a JSON file containing the full tree structure. Only this file is transmitted to the Global Server — raw transaction data stays private.',
    code:
`# Extract tree list from XGBoost JSON:
with open("local_model.json") as f:
    model_json = json.load(f)

trees = (
    model_json["learner"]
              ["gradient_booster"]
              ["model"]
              ["trees"]
)
# → List of tree dicts, e.g. 100 trees`,
  },
  {
    icon: 'cog',
    title: 'JSON Tree Concatenation (Server)',
    color: '#78909C',
    desc: 'The Global Server concatenates all client tree lists into a single unified list, re-indexes tree IDs sequentially, and updates three metadata fields to produce a valid XGBoost model.',
    code:
`# Server concatenates trees from all clients:
all_trees = []
for client_trees in [bank1_trees, bank2_trees, bank3_trees]:
    for tree in client_trees:
        tree["id"] = len(all_trees)   # re-index
        all_trees.append(tree)

# Update XGBoost metadata:
federated["learner"]["gradient_booster"]["model"]["trees"]            = all_trees
federated["learner"]["gradient_booster"]["model"]["num_trees"]        = str(len(all_trees))
federated["learner"]["gradient_booster"]["model"]["tree_info"]        = [0] * len(all_trees)
federated["learner"]["gradient_booster"]["model"]["iteration_indptr"] = list(range(len(all_trees) + 1))`,
  },
  {
    icon: 'download',
    title: 'Distribute & Evaluate',
    color: '#66BB6A',
    desc: 'The federated global model is distributed back to all banks. Each bank loads the model natively with XGBoost and evaluates on a shared held-out test set using AUPRC and F1-Score.',
    code:
`# Each bank loads and evaluates:
fed_model = XGBClassifier()
fed_model.load_model("federated_global.json")

probs  = fed_model.predict_proba(X_test)[:, 1]
auprc  = auprc_score(y_test, probs)        # → 0.9830
f1     = f1_score(y_test, probs > 0.5)    # → 0.8526

# Accuracy intentionally NOT computed
# (misleading under 0.13% class imbalance)`,
  },
]

const metaFields = [
  {
    field: 'num_trees',
    value: `"${3 * 100}"  (str)`,
    color: '#42A5F5',
    desc: 'Total tree count across all clients. Must be a string in XGBoost JSON format.',
  },
  {
    field: 'tree_info',
    value: '[0] × num_trees',
    color: '#FFD54F',
    desc: 'Output group index per tree. All zeros for binary classification (single output).',
  },
  {
    field: 'iteration_indptr',
    value: 'range(num_trees + 1)',
    color: '#66BB6A',
    desc: 'Cumulative tree indices per boosting iteration. Assumes 1 tree per iteration (binary classification default).',
  },
]
</script>

<style scoped>
.steps { display: flex; flex-direction: column; gap: 16px; margin-bottom: 40px; }

.algo-step {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid var(--step-color, var(--border));
  border-radius: var(--radius);
  padding: 20px 24px;
  cursor: pointer;
  transition: all var(--trans);
}
.algo-step:hover { border-color: var(--step-color); background: var(--surface2); }
.step-expanded {
  border-color: var(--step-color) !important;
  background: var(--surface2);
  box-shadow: 0 4px 24px rgba(0,0,0,0.3);
}
.step-dimmed { opacity: 0.45; }

.algo-step-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-start;
  gap: 12px;
}
.algo-step-left  { flex: 1; }
.algo-step-num   { margin-bottom: 4px; }
.algo-step-title-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 8px;
}
.algo-step-desc { margin: 0; font-size: 0.88rem; }

.step-toggle-btn {
  background: none;
  border: none;
  cursor: pointer;
  color: var(--text-faint);
  font-size: 1.1rem;
  padding: 4px;
  flex-shrink: 0;
  transition: color var(--trans);
}
.step-toggle-btn:hover { color: var(--text-muted); }
.step-toggle-icon {
  display: inline-block;
  transition: transform var(--trans);
}
.step-toggle-icon.rotated { transform: rotate(180deg); }

/* Code block */
.code-block {
  margin-top: 16px;
  background: #0D1117;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow: hidden;
}
.code-block-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 8px 16px;
  border-bottom: 1px solid var(--border);
  background: rgba(255,255,255,0.02);
}
.copy-btn {
  background: var(--surface3);
  border: 1px solid var(--border);
  border-radius: 6px;
  color: var(--text-muted);
  font-size: 0.75rem;
  font-weight: 600;
  padding: 3px 10px;
  cursor: pointer;
  transition: all var(--trans);
}
.copy-btn:hover    { border-color: var(--border-hover); color: var(--text); }
.copy-success      { background: rgba(0,230,118,0.15); border-color: rgba(0,230,118,0.4); color: var(--success); }
.code-block pre    {
  padding: 16px 20px;
  font-size: 0.82rem;
  line-height: 1.7;
  color: #C9D1D9;
  overflow-x: auto;
}

/* Expand transition */
.expand-enter-active { transition: opacity 0.25s ease, transform 0.25s ease; }
.expand-enter-from   { opacity: 0; transform: translateY(-6px); }
.expand-leave-active { transition: opacity 0.15s ease; }
.expand-leave-to     { opacity: 0; }

/* Math card */
.math-card { margin-bottom: 40px; }
.formula-line {
  display: flex;
  flex-direction: column;
  gap: 4px;
  padding: 12px 16px;
  border-left: 2px solid var(--border);
  margin-bottom: 12px;
}
.formula-label { font-size: 0.78rem; color: var(--text-muted); }
.formula-expr  { font-size: 0.95rem; color: var(--text); }

/* Meta grid */
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 16px;
}
.meta-card   { display: flex; flex-direction: column; gap: 6px; }
.meta-field  { font-size: 0.9rem; font-weight: 600; }
.meta-value  { font-size: 0.85rem; color: var(--text-muted); }
</style>
