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

      <!-- 4-STEP WALKTHROUGH -->
      <div class="steps">
        <div
          class="algo-step animate-slide-in"
          v-for="(s, i) in algoSteps"
          :key="i"
          :style="{ animationDelay: `${i * 0.1}s`, borderColor: s.color }"
        >
          <div class="algo-step-num label" :style="{ color: s.color }">Step {{ i + 1 }}</div>
          <div class="algo-step-header">
            <AppIcon :name="s.icon" :size="26" />
            <h2 class="h3">{{ s.title }}</h2>
          </div>
          <p class="muted algo-step-desc">{{ s.desc }}</p>
          <div v-if="s.code" class="code-block">
            <pre><code>{{ s.code }}</code></pre>
          </div>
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
federated["learner"]["gradient_booster"]["model"]["trees"]         = all_trees
federated["learner"]["gradient_booster"]["model"]["num_trees"]     = str(len(all_trees))
federated["learner"]["gradient_booster"]["model"]["tree_info"]     = [0] * len(all_trees)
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
.steps { display: flex; flex-direction: column; gap: 24px; margin-bottom: 40px; }

.algo-step {
  background: var(--surface);
  border: 1px solid var(--border);
  border-left: 3px solid;
  border-radius: var(--radius);
  padding: 24px;
  transition: transform var(--trans);
}
.algo-step:hover { transform: translateX(4px); }
.algo-step-num   { margin-bottom: 6px; }
.algo-step-header { display: flex; align-items: center; gap: 10px; margin-bottom: 10px; }
.algo-step-icon   { font-size: 1.5rem; }
.algo-step-desc   { margin-bottom: 16px; }

.code-block {
  background: #0D1117;
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  overflow-x: auto;
}
.code-block pre {
  padding: 16px 20px;
  font-size: 0.82rem;
  line-height: 1.7;
  color: #C9D1D9;
}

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
