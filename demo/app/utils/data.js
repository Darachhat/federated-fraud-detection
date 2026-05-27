/**
 * Confirmed experimental values — seed=42
 * Source: scripts/generate_figures.py
 */
export const LOCAL = {
  bank1: { auprc: 0.9343, f1: 0.0541, prec: 0.0278, rec: 0.9976 },
  bank2: { auprc: 0.5006, f1: 0.0000, prec: 0.0000, rec: 0.0000 },
  bank3: { auprc: 0.9932, f1: 0.6556, prec: 0.4884, rec: 0.9970 },
}

export const FL_ROUNDS = [0, 1, 2, 3, 4, 5]

export const FL = {
  bank1: {
    auprc: [0.9343, 0.9830, 0.9830, 0.9830, 0.9830, 0.9830],
    f1:    [0.0541, 0.8430, 0.8526, 0.8526, 0.8526, 0.8526],
  },
  bank2: {
    auprc: [0.5006, 0.9830, 0.9830, 0.9830, 0.9830, 0.9830],
    f1:    [0.0000, 0.8430, 0.8526, 0.8526, 0.8526, 0.8526],
  },
  bank3: {
    auprc: [0.9932, 0.9830, 0.9830, 0.9830, 0.9830, 0.9830],
    f1:    [0.6556, 0.8430, 0.8526, 0.8526, 0.8526, 0.8526],
  },
}

export const CENTRALIZED = { auprc: 0.9976, f1: 0.9516, prec: 0.9091, rec: 0.9982 }
export const PRIVACY_TAX = { auprc: 0.0146, pct: 1.46 }

export const BANKS = [
  { id: 'bank1', label: 'Bank 1', profile: 'High-Risk', cssVar: '--bank1', color: '#1565C0', lightColor: '#42A5F5' },
  { id: 'bank2', label: 'Bank 2', profile: 'Retail / Blind Spot', cssVar: '--bank2', color: '#C62828', lightColor: '#EF5350' },
  { id: 'bank3', label: 'Bank 3', profile: 'Mixed', cssVar: '--bank3', color: '#2E7D32', lightColor: '#66BB6A' },
]
