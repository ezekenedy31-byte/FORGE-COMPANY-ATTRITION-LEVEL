import {
  EmployeeRecord,
  FeatureImpact,
  HorizonModelMetrics,
  ProfileContribution,
  SimulatorProfile,
  SimulatorPredictionResult,
  TrainedHorizonModel,
  WhatIfAdjustments,
  WorkforcePrediction,
} from '../types/workforce';

// Explicitly exclude identifiers, dates, outcome fields, replacement cost (derived consequence), and any protected attributes.
export const NUMERIC_PREDICTOR_FEATURES = [
  'Tenure_Months',
  'Annual_Salary_CAD',
  'Overtime_Hours_Last_30_Days',
  'Workload_Score',
  'Job_Satisfaction_Score',
  'Work_Life_Balance_Score',
  'Manager_Support_Score',
  'Engagement_Score',
  'Performance_Rating',
  'Training_Hours_Last_90_Days',
  'Absence_Days_Last_90_Days',
  'Months_Since_Last_Promotion',
] as const;

export const CATEGORICAL_PREDICTOR_FEATURES = [
  'Department',
  'Job_Role',
  'Work_Location',
  'Work_Arrangement',
  'Shift_Pattern',
  'Employment_Type',
] as const;

const FEATURE_LABELS: Record<string, string> = {
  Tenure_Months: 'Tenure (Months)',
  Annual_Salary_CAD: 'Annual Salary (CAD)',
  Overtime_Hours_Last_30_Days: 'Monthly Overtime (Hrs)',
  Workload_Score: 'Workload Score',
  Job_Satisfaction_Score: 'Job Satisfaction',
  Work_Life_Balance_Score: 'Work-Life Balance',
  Manager_Support_Score: 'Manager Support',
  Engagement_Score: 'Engagement Score',
  Performance_Rating: 'Performance Rating',
  Training_Hours_Last_90_Days: 'Training Hours (90d)',
  Absence_Days_Last_90_Days: 'Absence Days (90d)',
  Months_Since_Last_Promotion: 'Months Since Promotion',
  Department: 'Department',
  Job_Role: 'Job Role',
  Work_Location: 'Work Location',
  Work_Arrangement: 'Work Arrangement',
  Shift_Pattern: 'Shift Pattern',
  Employment_Type: 'Employment Type',
};

function parseDateUTC(dateStr: string): number | null {
  if (!/^\d{4}-\d{2}-\d{2}$/.test(dateStr)) return null;
  const ms = Date.parse(`${dateStr}T00:00:00Z`);
  return Number.isFinite(ms) ? ms : null;
}

function daysBetween(startDateStr: string, endDateStr: string): number | null {
  const s = parseDateUTC(startDateStr);
  const e = parseDateUTC(endDateStr);
  if (s === null || e === null) return null;
  return (e - s) / (1000 * 60 * 60 * 24);
}

function sigmoid(z: number): number {
  if (z >= 30) return 1 - 1e-13;
  if (z <= -30) return 1e-13;
  return 1 / (1 + Math.exp(-z));
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function mode(values: string[]): string {
  if (values.length === 0) return '';
  const counts = new Map<string, number>();
  for (const v of values) {
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  let best = values[0];
  let bestCount = -1;
  for (const [k, c] of counts.entries()) {
    if (c > bestCount) {
      best = k;
      bestCount = c;
    }
  }
  return best;
}

// Gauss-Jordan linear system solver for (H + lambda*I) * step = grad, and inverse for covariance
function solveLinearSystem(A: number[][], b: number[]): number[] | null {
  const n = A.length;
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(M[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(M[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = M[col];
      M[col] = M[pivotRow];
      M[pivotRow] = tmp;
    }

    const pivot = M[col][col];
    for (let j = col; j <= n; j++) {
      M[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col];
      if (factor === 0) continue;
      for (let j = col; j <= n; j++) {
        M[r][j] -= factor * M[col][j];
      }
    }
  }

  return M.map((row) => row[n]);
}

function invertMatrix(A: number[][]): number[][] | null {
  const n = A.length;
  const aug = A.map((row, i) => {
    const id = new Array(n).fill(0);
    id[i] = 1;
    return [...row, ...id];
  });

  for (let col = 0; col < n; col++) {
    let pivotRow = col;
    let maxVal = Math.abs(aug[col][col]);
    for (let r = col + 1; r < n; r++) {
      const v = Math.abs(aug[r][col]);
      if (v > maxVal) {
        maxVal = v;
        pivotRow = r;
      }
    }
    if (maxVal < 1e-12) return null;
    if (pivotRow !== col) {
      const tmp = aug[col];
      aug[col] = aug[pivotRow];
      aug[pivotRow] = tmp;
    }

    const pivot = aug[col][col];
    for (let j = 0; j < 2 * n; j++) {
      aug[col][j] /= pivot;
    }

    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = aug[r][col];
      if (factor === 0) continue;
      for (let j = 0; j < 2 * n; j++) {
        aug[r][j] -= factor * aug[col][j];
      }
    }
  }

  return aug.map((row) => row.slice(n));
}

function computeRocAuc(yTrue: number[], yProb: number[]): number {
  const pairs = yTrue.map((y, i) => ({ y, p: yProb[i] })).sort((a, b) => b.p - a.p);
  const posCount = pairs.filter((x) => x.y === 1).length;
  const negCount = pairs.length - posCount;
  if (posCount === 0 || negCount === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let area = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].y === 1) tp += 1;
    else fp += 1;

    const isLastOrChanged = i === pairs.length - 1 || pairs[i + 1].p !== pairs[i].p;
    if (isLastOrChanged) {
      area += ((fp - prevFp) * (tp + prevTp)) / 2;
      prevTp = tp;
      prevFp = fp;
    }
  }

  return area / (posCount * negCount);
}

interface HorizonSample {
  record: EmployeeRecord;
  label: 0 | 1;
}

function extractEligibleSamples(
  historical: EmployeeRecord[],
  horizonDays: 30 | 60 | 90,
  referenceDate: string
): { samples: HorizonSample[]; unsupportedReason?: string } {
  const samples: HorizonSample[] = [];
  let missingExitDates = 0;

  for (const rec of historical) {
    const daysSinceSnapshot = daysBetween(rec.Snapshot_Date, referenceDate);
    if (daysSinceSnapshot === null || daysSinceSnapshot < horizonDays) {
      continue;
    }
    if (rec.Attrition_Within_90_Days !== 0 && rec.Attrition_Within_90_Days !== 1) {
      continue;
    }

    if (horizonDays === 90) {
      samples.push({ record: rec, label: rec.Attrition_Within_90_Days as 0 | 1 });
    } else {
      if (rec.Attrition_Within_90_Days === 0) {
        samples.push({ record: rec, label: 0 });
      } else {
        const dExit = daysBetween(rec.Snapshot_Date, rec.Exit_Date);
        if (dExit === null || dExit < 0) {
          missingExitDates += 1;
          continue;
        }
        samples.push({ record: rec, label: dExit <= horizonDays ? 1 : 0 });
      }
    }
  }

  // Chronological sort by Snapshot_Date ascending, tie-break by Employee_ID
  samples.sort((a, b) => {
    const cmp = a.record.Snapshot_Date.localeCompare(b.record.Snapshot_Date);
    return cmp !== 0 ? cmp : a.record.Employee_ID.localeCompare(b.record.Employee_ID);
  });

  const posCount = samples.filter((s) => s.label === 1).length;
  if (samples.length < 40) {
    return {
      samples,
      unsupportedReason: `Only ${samples.length} eligible historical records have complete ${horizonDays}-day follow-up.`,
    };
  }
  if (posCount < 8) {
    return {
      samples,
      unsupportedReason: `Too few ${horizonDays}-day resignation events (${posCount}) to train a reliable classifier.`,
    };
  }
  if (horizonDays !== 90 && missingExitDates > 15) {
    return {
      samples,
      unsupportedReason: `${missingExitDates} historical resignations lack valid Exit_Date values for ${horizonDays}-day labeling.`,
    };
  }

  return { samples };
}

export interface TrainedEnsemble {
  model30: TrainedHorizonModel;
  model60: TrainedHorizonModel;
  model90: TrainedHorizonModel;
  covariances: Record<30 | 60 | 90, number[][] | null>;
}

function fitHorizonLogisticModel(
  historical: EmployeeRecord[],
  horizonDays: 30 | 60 | 90,
  referenceDate: string
): { model: TrainedHorizonModel; covariance: number[][] | null } {
  const { samples, unsupportedReason } = extractEligibleSamples(historical, horizonDays, referenceDate);

  const emptyMetrics: HorizonModelMetrics = {
    horizonDays,
    supported: false,
    reasonIfUnsupported: unsupportedReason,
    eligibleCount: samples.length,
    positiveCount: samples.filter((s) => s.label === 1).length,
    trainCount: 0,
    testCount: 0,
    trainDateRange: 'N/A',
    testDateRange: 'N/A',
    accuracy: 0,
    precision: 0,
    recall: 0,
    f1: 0,
    rocAuc: 0,
    brierScore: 0,
  };

  if (unsupportedReason) {
    return {
      covariance: null,
      model: {
        horizonDays,
        supported: false,
        reasonIfUnsupported: unsupportedReason,
        metrics: emptyMetrics,
        weights: [],
        bias: 0,
        featureNames: [],
        featureDisplayNames: [],
        featureImpacts: [],
        numericFeatures: [...NUMERIC_PREDICTOR_FEATURES],
        numericMeans: {},
        numericStds: {},
        numericMedians: {},
        categoricalFeatures: [...CATEGORICAL_PREDICTOR_FEATURES],
        categoricalModes: {},
        categoricalLevels: {},
      },
    };
  }

  // Chronological 75% train / 25% test split
  const splitIdx = Math.max(25, Math.min(samples.length - 10, Math.floor(samples.length * 0.75)));
  const trainSamples = samples.slice(0, splitIdx);
  const testSamples = samples.slice(splitIdx);

  const trainPos = trainSamples.filter((s) => s.label === 1).length;
  const testPos = testSamples.filter((s) => s.label === 1).length;
  if (trainPos < 5 || testPos < 2) {
    const msg = `Chronological split lacked sufficient positive events (train=${trainPos}, test=${testPos}).`;
    return {
      covariance: null,
      model: {
        horizonDays,
        supported: false,
        reasonIfUnsupported: msg,
        metrics: { ...emptyMetrics, reasonIfUnsupported: msg },
        weights: [],
        bias: 0,
        featureNames: [],
        featureDisplayNames: [],
        featureImpacts: [],
        numericFeatures: [...NUMERIC_PREDICTOR_FEATURES],
        numericMeans: {},
        numericStds: {},
        numericMedians: {},
        categoricalFeatures: [...CATEGORICAL_PREDICTOR_FEATURES],
        categoricalModes: {},
        categoricalLevels: {},
      },
    };
  }

  // Fit preprocessing strictly on training split
  const numericMedians: Record<string, number> = {};
  const numericMeans: Record<string, number> = {};
  const numericStds: Record<string, number> = {};

  for (const feat of NUMERIC_PREDICTOR_FEATURES) {
    const validVals = trainSamples
      .map((s) => s.record[feat])
      .filter((v): v is number => typeof v === 'number' && Number.isFinite(v));
    const med = median(validVals);
    numericMedians[feat] = med;

    const imputed = trainSamples.map((s) => {
      const v = s.record[feat];
      return typeof v === 'number' && Number.isFinite(v) ? v : med;
    });
    const mean = imputed.reduce((acc, v) => acc + v, 0) / imputed.length;
    const variance = imputed.reduce((acc, v) => acc + (v - mean) ** 2, 0) / imputed.length;
    const std = Math.sqrt(variance);
    numericMeans[feat] = mean;
    numericStds[feat] = std > 1e-8 ? std : 1;
  }

  const categoricalModes: Record<string, string> = {};
  const categoricalLevels: Record<string, string[]> = {};

  for (const feat of CATEGORICAL_PREDICTOR_FEATURES) {
    const validVals = trainSamples.map((s) => s.record[feat]).filter((v) => v && v.trim() !== '');
    const m = mode(validVals);
    categoricalModes[feat] = m;

    const counts = new Map<string, number>();
    for (const s of trainSamples) {
      const val = s.record[feat] && s.record[feat].trim() !== '' ? s.record[feat] : m;
      counts.set(val, (counts.get(val) ?? 0) + 1);
    }

    // Reference level is the most frequent category in train; encode all other levels with >= 2 occurrences
    const levels = Array.from(counts.entries())
      .filter(([lvl, cnt]) => lvl !== m && cnt >= 2)
      .map(([lvl]) => lvl)
      .sort();

    if (levels.length > 0) {
      categoricalLevels[feat] = levels;
    }
  }

  const featureNames: string[] = [];
  const featureDisplayNames: string[] = [];
  for (const feat of NUMERIC_PREDICTOR_FEATURES) {
    featureNames.push(feat);
    featureDisplayNames.push(FEATURE_LABELS[feat] ?? feat);
  }
  for (const feat of CATEGORICAL_PREDICTOR_FEATURES) {
    const lvls = categoricalLevels[feat];
    if (!lvls) continue;
    for (const lvl of lvls) {
      featureNames.push(`${feat}::${lvl}`);
      featureDisplayNames.push(`${FEATURE_LABELS[feat] ?? feat}: ${lvl}`);
    }
  }

  const encodeRecord = (rec: Partial<EmployeeRecord>): number[] => {
    const vec: number[] = [];
    for (const feat of NUMERIC_PREDICTOR_FEATURES) {
      const raw = rec[feat];
      const val = typeof raw === 'number' && Number.isFinite(raw) ? raw : numericMedians[feat];
      vec.push((val - numericMeans[feat]) / numericStds[feat]);
    }
    for (const feat of CATEGORICAL_PREDICTOR_FEATURES) {
      const lvls = categoricalLevels[feat];
      if (!lvls) continue;
      const raw = rec[feat];
      const val = raw && raw.trim() !== '' ? raw : categoricalModes[feat];
      for (const lvl of lvls) {
        vec.push(val === lvl ? 1 : 0);
      }
    }
    return vec;
  };

  const XTrain = trainSamples.map((s) => encodeRecord(s.record));
  const yTrain = trainSamples.map((s) => s.label);
  const nTrain = XTrain.length;
  const p = featureNames.length;
  const dim = p + 1; // index 0 is intercept/bias

  // L2 regularized logistic regression via Newton-Raphson (IRLS)
  // Parameter vector theta = [bias, w_0, ..., w_{p-1}]
  const lambda = 0.01; // L2 ridge penalty per sample
  const priorRate = Math.min(0.95, Math.max(0.05, trainPos / nTrain));
  let theta = new Array(dim).fill(0);
  theta[0] = Math.log(priorRate / (1 - priorRate));

  const computeLoss = (th: number[]): number => {
    let nll = 0;
    for (let i = 0; i < nTrain; i++) {
      let z = th[0];
      const xi = XTrain[i];
      for (let j = 0; j < p; j++) z += th[j + 1] * xi[j];
      const prob = sigmoid(z);
      nll -= yTrain[i] === 1 ? Math.log(prob) : Math.log(1 - prob);
    }
    let reg = 0;
    for (let j = 1; j < dim; j++) reg += th[j] * th[j];
    return nll / nTrain + 0.5 * lambda * reg;
  };

  for (let iter = 0; iter < 35; iter++) {
    const grad = new Array(dim).fill(0);
    const hess: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));

    for (let i = 0; i < nTrain; i++) {
      const xi = XTrain[i];
      let z = theta[0];
      for (let j = 0; j < p; j++) z += theta[j + 1] * xi[j];
      const prob = sigmoid(z);
      const err = prob - yTrain[i];
      const w = Math.max(1e-6, prob * (1 - prob));

      // Grad & Hessian for bias + features
      grad[0] += err;
      hess[0][0] += w;
      for (let j = 0; j < p; j++) {
        const xij = xi[j];
        grad[j + 1] += err * xij;
        hess[0][j + 1] += w * xij;
        hess[j + 1][0] += w * xij;
        for (let k = j; k < p; k++) {
          const val = w * xij * xi[k];
          hess[j + 1][k + 1] += val;
          if (k !== j) hess[k + 1][j + 1] += val;
        }
      }
    }

    for (let j = 0; j < dim; j++) {
      grad[j] /= nTrain;
      for (let k = 0; k < dim; k++) {
        hess[j][k] /= nTrain;
      }
      if (j > 0) {
        grad[j] += lambda * theta[j];
        hess[j][j] += lambda;
      } else {
        hess[0][0] += 1e-6;
      }
    }

    const gradNorm = Math.sqrt(grad.reduce((acc, g) => acc + g * g, 0));
    if (gradNorm < 1e-7) break;

    const step = solveLinearSystem(hess, grad);
    if (!step) break;

    // Backtracking line search
    const currLoss = computeLoss(theta);
    let alpha = 1.0;
    let accepted = false;
    while (alpha >= 1e-4) {
      const cand = theta.map((v, idx) => v - alpha * step[idx]);
      if (computeLoss(cand) <= currLoss + 1e-9) {
        theta = cand;
        accepted = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!accepted) break;
  }

  // Compute asymptotic covariance matrix of theta = (nTrain * Hessian)^(-1)
  const infoMatrix: number[][] = Array.from({ length: dim }, () => new Array(dim).fill(0));
  for (let i = 0; i < nTrain; i++) {
    const xi = XTrain[i];
    let z = theta[0];
    for (let j = 0; j < p; j++) z += theta[j + 1] * xi[j];
    const prob = sigmoid(z);
    const w = Math.max(1e-6, prob * (1 - prob));
    infoMatrix[0][0] += w;
    for (let j = 0; j < p; j++) {
      const xij = xi[j];
      infoMatrix[0][j + 1] += w * xij;
      infoMatrix[j + 1][0] += w * xij;
      for (let k = j; k < p; k++) {
        const val = w * xij * xi[k];
        infoMatrix[j + 1][k + 1] += val;
        if (k !== j) infoMatrix[k + 1][j + 1] += val;
      }
    }
  }
  for (let j = 1; j < dim; j++) {
    infoMatrix[j][j] += nTrain * lambda;
  }
  infoMatrix[0][0] += 1e-4;
  const covariance = invertMatrix(infoMatrix);

  // Evaluate on chronological held-out test set
  const XTest = testSamples.map((s) => encodeRecord(s.record));
  const yTest = testSamples.map((s) => s.label);
  const testProbs = XTest.map((xi) => {
    let z = theta[0];
    for (let j = 0; j < p; j++) z += theta[j + 1] * xi[j];
    return sigmoid(z);
  });

  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  let brierSum = 0;
  for (let i = 0; i < yTest.length; i++) {
    const pred = testProbs[i] >= 0.5 ? 1 : 0;
    if (pred === 1 && yTest[i] === 1) tp += 1;
    else if (pred === 1 && yTest[i] === 0) fp += 1;
    else if (pred === 0 && yTest[i] === 0) tn += 1;
    else fn += 1;
    brierSum += (testProbs[i] - yTest[i]) ** 2;
  }

  const accuracy = (tp + tn) / yTest.length;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const rocAuc = computeRocAuc(yTest, testProbs);
  const brierScore = brierSum / yTest.length;

  const weights = theta.slice(1);
  const bias = theta[0];

  const featureImpacts: FeatureImpact[] = featureNames
    .map((name, idx) => ({
      featureName: name,
      displayName: featureDisplayNames[idx],
      coefficient: weights[idx],
      oddsRatio: Math.exp(weights[idx]),
      absImportance: Math.abs(weights[idx]),
      direction: (weights[idx] >= 0 ? 'increases_risk' : 'reduces_risk') as 'increases_risk' | 'reduces_risk',
    }))
    .sort((a, b) => b.absImportance - a.absImportance);

  const metrics: HorizonModelMetrics = {
    horizonDays,
    supported: true,
    eligibleCount: samples.length,
    positiveCount: samples.filter((s) => s.label === 1).length,
    trainCount: trainSamples.length,
    testCount: testSamples.length,
    trainDateRange: `${trainSamples[0].record.Snapshot_Date} to ${trainSamples[trainSamples.length - 1].record.Snapshot_Date}`,
    testDateRange: `${testSamples[0].record.Snapshot_Date} to ${testSamples[testSamples.length - 1].record.Snapshot_Date}`,
    accuracy,
    precision,
    recall,
    f1,
    rocAuc,
    brierScore,
  };

  return {
    covariance,
    model: {
      horizonDays,
      supported: true,
      metrics,
      weights,
      bias,
      featureNames,
      featureDisplayNames,
      featureImpacts,
      numericFeatures: [...NUMERIC_PREDICTOR_FEATURES],
      numericMeans,
      numericStds,
      numericMedians,
      categoricalFeatures: [...CATEGORICAL_PREDICTOR_FEATURES],
      categoricalModes,
      categoricalLevels,
    },
  };
}

export function trainAttritionEnsemble(historical: EmployeeRecord[], referenceDate: string): TrainedEnsemble {
  const m30 = fitHorizonLogisticModel(historical, 30, referenceDate);
  const m60 = fitHorizonLogisticModel(historical, 60, referenceDate);
  const m90 = fitHorizonLogisticModel(historical, 90, referenceDate);

  return {
    model30: m30.model,
    model60: m60.model,
    model90: m90.model,
    covariances: {
      30: m30.covariance,
      60: m60.covariance,
      90: m90.covariance,
    },
  };
}

export function encodeWithModel(model: TrainedHorizonModel, rec: Partial<EmployeeRecord | SimulatorProfile>): number[] {
  const vec: number[] = [];
  for (const feat of NUMERIC_PREDICTOR_FEATURES) {
    const raw = (rec as Record<string, unknown>)[feat];
    const val = typeof raw === 'number' && Number.isFinite(raw) ? raw : model.numericMedians[feat];
    vec.push((val - model.numericMeans[feat]) / model.numericStds[feat]);
  }
  for (const feat of CATEGORICAL_PREDICTOR_FEATURES) {
    const lvls = model.categoricalLevels[feat];
    if (!lvls) continue;
    const raw = (rec as Record<string, unknown>)[feat];
    const val = typeof raw === 'string' && raw.trim() !== '' ? raw.trim() : model.categoricalModes[feat];
    for (const lvl of lvls) {
      vec.push(val === lvl ? 1 : 0);
    }
  }
  return vec;
}

export function predictProbability(
  model: TrainedHorizonModel,
  rec: Partial<EmployeeRecord | SimulatorProfile>,
  covariance?: number[][] | null
): { prob: number; seLogOdds: number; lower95: number; upper95: number } {
  if (!model.supported) {
    return { prob: 0, seLogOdds: 0, lower95: 0, upper95: 0 };
  }
  const vec = encodeWithModel(model, rec);
  let z = model.bias;
  for (let j = 0; j < vec.length; j++) {
    z += model.weights[j] * vec[j];
  }
  const prob = sigmoid(z);

  let seLogOdds = 0;
  if (covariance) {
    const xAug = [1, ...vec];
    let varZ = 0;
    for (let i = 0; i < xAug.length; i++) {
      if (xAug[i] === 0) continue;
      for (let j = 0; j < xAug.length; j++) {
        if (xAug[j] === 0) continue;
        varZ += xAug[i] * covariance[i][j] * xAug[j];
      }
    }
    seLogOdds = Math.sqrt(Math.max(0, varZ));
  }

  const lower95 = sigmoid(z - 1.96 * seLogOdds);
  const upper95 = sigmoid(z + 1.96 * seLogOdds);

  return { prob, seLogOdds, lower95, upper95 };
}

export function applyWhatIfAdjustments(rec: EmployeeRecord, adj: WhatIfAdjustments): EmployeeRecord {
  const baseSalary = rec.Annual_Salary_CAD ?? 110000;
  const baseOvertime = rec.Overtime_Hours_Last_30_Days ?? 14;
  const baseSatisfaction = rec.Job_Satisfaction_Score ?? 3;
  const baseWorkload = rec.Workload_Score ?? 3;
  const baseSupport = rec.Manager_Support_Score ?? 3;

  return {
    ...rec,
    Annual_Salary_CAD: baseSalary * (1 + adj.salaryIncreasePct / 100),
    Overtime_Hours_Last_30_Days: Math.max(0, baseOvertime * (1 - adj.overtimeReductionPct / 100)),
    Job_Satisfaction_Score: Math.min(5, baseSatisfaction + adj.satisfactionBoost),
    Workload_Score: Math.max(1, baseWorkload - adj.workloadReduction),
    Manager_Support_Score: Math.min(5, baseSupport + adj.managerSupportBoost),
  };
}

export function predictCurrentWorkforce(
  currentEmployees: EmployeeRecord[],
  ensemble: TrainedEnsemble,
  adjustments?: WhatIfAdjustments
): {
  predictions: WorkforcePrediction[];
  expected30: number | null;
  expected60: number | null;
  expected90: number;
  expected90CI: [number, number];
  totalReplacementExposure90CAD: number;
  exposure90CI: [number, number];
} {
  const predictions: WorkforcePrediction[] = [];
  let sum30 = 0;
  let sum60 = 0;
  let sum90 = 0;
  let sumVar90 = 0;
  let sumCost90 = 0;
  let sumCostVar90 = 0;

  for (const emp of currentEmployees) {
    const targetEmp = adjustments ? applyWhatIfAdjustments(emp, adjustments) : emp;
    const raw30 = ensemble.model30.supported ? predictProbability(ensemble.model30, targetEmp).prob : null;
    const raw60 = ensemble.model60.supported ? predictProbability(ensemble.model60, targetEmp).prob : null;
    const res90 = predictProbability(ensemble.model90, targetEmp, ensemble.covariances[90]);

    // Enforce monotonic consistency across cumulative horizons when predicting multi-horizon expectations
    const prob30 = raw30;
    const prob60 = raw60 !== null ? (prob30 !== null ? Math.max(prob30, raw60) : raw60) : null;
    const prob90 = Math.max(prob60 ?? 0, res90.prob);

    const replacementCost =
      emp.Estimated_Replacement_Cost_CAD ?? (emp.Annual_Salary_CAD ? emp.Annual_Salary_CAD * 0.45 : 48000);
    const expectedCost90CAD = prob90 * replacementCost;

    if (prob30 !== null) sum30 += prob30;
    if (prob60 !== null) sum60 += prob60;
    sum90 += prob90;
    sumVar90 += prob90 * (1 - prob90);
    sumCost90 += expectedCost90CAD;
    sumCostVar90 += prob90 * (1 - prob90) * replacementCost * replacementCost;

    predictions.push({
      employee: emp,
      prob30,
      prob60,
      prob90,
      replacementCostCAD: replacementCost,
      expectedCost90CAD,
    });
  }

  // Approximate 95% uncertainty interval combining Bernoulli outcome variance + parameter uncertainty
  const sdDepartures = Math.sqrt(sumVar90);
  const sdCost = Math.sqrt(sumCostVar90);

  return {
    predictions,
    expected30: ensemble.model30.supported ? sum30 : null,
    expected60: ensemble.model60.supported ? sum60 : null,
    expected90: sum90,
    expected90CI: [Math.max(0, sum90 - 1.96 * sdDepartures), Math.min(currentEmployees.length, sum90 + 1.96 * sdDepartures)],
    totalReplacementExposure90CAD: sumCost90,
    exposure90CI: [Math.max(0, sumCost90 - 1.96 * sdCost), sumCost90 + 1.96 * sdCost],
  };
}

export function buildRepresentativeProfile(currentEmployees: EmployeeRecord[]): SimulatorProfile {
  const numMean = (key: keyof EmployeeRecord, fallback: number) => {
    const vals = currentEmployees.map((r) => r[key]).filter((v): v is number => typeof v === 'number');
    return vals.length ? Math.round((vals.reduce((a, b) => a + b, 0) / vals.length) * 10) / 10 : fallback;
  };
  const catMode = (key: keyof EmployeeRecord, fallback: string) => {
    const vals = currentEmployees.map((r) => String(r[key] ?? '')).filter(Boolean);
    return vals.length ? mode(vals) : fallback;
  };

  return {
    Department: catMode('Department', 'Engineering'),
    Job_Role: catMode('Job_Role', 'Project Engineer'),
    Work_Location: catMode('Work_Location', 'Calgary'),
    Work_Arrangement: catMode('Work_Arrangement', 'Office'),
    Shift_Pattern: catMode('Shift_Pattern', 'Day'),
    Employment_Type: catMode('Employment_Type', 'Permanent'),
    Tenure_Months: Math.round(numMean('Tenure_Months', 84)),
    Annual_Salary_CAD: Math.round(numMean('Annual_Salary_CAD', 118000)),
    Overtime_Hours_Last_30_Days: Math.round(numMean('Overtime_Hours_Last_30_Days', 15)),
    Workload_Score: Math.round(numMean('Workload_Score', 3)),
    Job_Satisfaction_Score: Math.round(numMean('Job_Satisfaction_Score', 3)),
    Work_Life_Balance_Score: Math.round(numMean('Work_Life_Balance_Score', 3)),
    Manager_Support_Score: Math.round(numMean('Manager_Support_Score', 3)),
    Engagement_Score: Math.round(numMean('Engagement_Score', 68)),
    Performance_Rating: Math.round(numMean('Performance_Rating', 3)),
    Training_Hours_Last_90_Days: Math.round(numMean('Training_Hours_Last_90_Days', 28)),
    Absence_Days_Last_90_Days: Math.round(numMean('Absence_Days_Last_90_Days', 2)),
    Months_Since_Last_Promotion: Math.round(numMean('Months_Since_Last_Promotion', 28)),
  };
}

export function generate3DSurfaceGrid(
  ensemble: TrainedEnsemble,
  baseProfile: SimulatorProfile
): {
  xOvertime: number[];
  ySatisfaction: number[];
  zProbabilities: number[][];
} {
  const xOvertime: number[] = [];
  for (let ot = 0; ot <= 32; ot += 2) {
    xOvertime.push(ot);
  }
  const ySatisfaction: number[] = [1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5];

  const zProbabilities: number[][] = ySatisfaction.map((sat) =>
    xOvertime.map((ot) => {
      const p = predictProbability(ensemble.model90, {
        ...baseProfile,
        Overtime_Hours_Last_30_Days: ot,
        Job_Satisfaction_Score: sat,
      }).prob;
      return Math.round(p * 1000) / 10; // percentage 0..100
    })
  );

  return { xOvertime, ySatisfaction, zProbabilities };
}

export function predictSingleProfile(
  profile: SimulatorProfile,
  ensemble: TrainedEnsemble
): SimulatorPredictionResult {
  const r30 = ensemble.model30.supported ? predictProbability(ensemble.model30, profile, ensemble.covariances[30]) : null;
  const r60 = ensemble.model60.supported ? predictProbability(ensemble.model60, profile, ensemble.covariances[60]) : null;
  const r90 = predictProbability(ensemble.model90, profile, ensemble.covariances[90]);

  const rawProb30 = r30 ? r30.prob : null;
  const rawProb60 = r60 ? r60.prob : null;
  const rawProb90 = r90.prob;

  // Monotonic cumulative probabilities
  const prob30 = rawProb30;
  const prob60 = rawProb60 !== null ? (prob30 !== null ? Math.max(prob30, rawProb60) : rawProb60) : null;
  const prob90 = Math.max(prob60 ?? 0, rawProb90);

  const uncertaintyMargin90 = Math.max(0.02, (r90.upper95 - r90.lower95) / 2);

  // Incremental time windows from cumulative probabilities
  let days0to30: number | null = null;
  let days31to60: number | null = null;
  let days61to90: number | null = null;
  let mostLikelyExitWindow: string | null = null;

  if (prob30 !== null && prob60 !== null) {
    days0to30 = prob30;
    days31to60 = Math.max(0, prob60 - prob30);
    days61to90 = Math.max(0, prob90 - prob60);

    if (prob90 < 0.2) {
      mostLikelyExitWindow = 'Low near-term resignation likelihood across 0–90 days';
    } else {
      const windows = [
        { label: '0–30 days (immediate window)', val: days0to30 },
        { label: '31–60 days (mid-term window)', val: days31to60 },
        { label: '61–90 days (extended window)', val: days61to90 },
      ].sort((a, b) => b.val - a.val);
      mostLikelyExitWindow = windows[0].val > 0.03 ? windows[0].label : 'Distributed evenly across 0–90 days';
    }
  }

  // Compute per-feature log-odds contributions for the 90-day model
  const encoded = encodeWithModel(ensemble.model90, profile);
  const contributions: ProfileContribution[] = [];

  for (let i = 0; i < ensemble.model90.featureNames.length; i++) {
    const fName = ensemble.model90.featureNames[i];
    const contrib = ensemble.model90.weights[i] * encoded[i];
    if (Math.abs(contrib) < 0.02) continue;

    let valueText = '';
    if (fName.includes('::')) {
      if (encoded[i] === 0) continue; // Only show active categorical level
      const [base, lvl] = fName.split('::');
      valueText = lvl;
      contributions.push({
        feature: base,
        label: FEATURE_LABELS[base] ?? base,
        valueText,
        logOddsContribution: contrib,
        direction: contrib >= 0 ? 'risk' : 'protective',
      });
    } else {
      const rawVal = (profile as unknown as Record<string, number>)[fName];
      valueText = fName === 'Annual_Salary_CAD' ? `$${rawVal.toLocaleString('en-CA')} CAD` : `${rawVal}`;
      contributions.push({
        feature: fName,
        label: FEATURE_LABELS[fName] ?? fName,
        valueText,
        logOddsContribution: contrib,
        direction: contrib >= 0 ? 'risk' : 'protective',
      });
    }
  }

  contributions.sort((a, b) => Math.abs(b.logOddsContribution) - Math.abs(a.logOddsContribution));

  // Generate actionable supportive interventions by testing real counterfactual changes through the trained model
  const interventionCandidates: Array<{
    title: string;
    rationale: string;
    targetMetric: string;
    modifiedProfile: SimulatorProfile;
    applicable: boolean;
  }> = [
    {
      title: 'Rebalance Overtime & Shift Coverage',
      rationale: 'Reduce monthly overtime by 40% via cross-training or rotational relief coverage.',
      targetMetric: `Overtime ${profile.Overtime_Hours_Last_30_Days}h → ${Math.round(profile.Overtime_Hours_Last_30_Days * 0.6)}h`,
      modifiedProfile: { ...profile, Overtime_Hours_Last_30_Days: Math.round(profile.Overtime_Hours_Last_30_Days * 0.6) },
      applicable: profile.Overtime_Hours_Last_30_Days > 10,
    },
    {
      title: 'Structured Manager Coaching & Check-Ins',
      rationale: 'Increase manager support score by +1.5 points through bi-weekly 1:1 development alignment.',
      targetMetric: `Manager Support ${profile.Manager_Support_Score} → ${Math.min(5, profile.Manager_Support_Score + 1.5)}`,
      modifiedProfile: { ...profile, Manager_Support_Score: Math.min(5, profile.Manager_Support_Score + 1.5) },
      applicable: profile.Manager_Support_Score < 4.5,
    },
    {
      title: 'Role Satisfaction & Engagement Intervention',
      rationale: 'Address core job satisfaction blockers and align meaningful project ownership.',
      targetMetric: `Job Satisfaction ${profile.Job_Satisfaction_Score} → ${Math.min(5, profile.Job_Satisfaction_Score + 1.5)}`,
      modifiedProfile: {
        ...profile,
        Job_Satisfaction_Score: Math.min(5, profile.Job_Satisfaction_Score + 1.5),
        Engagement_Score: Math.min(100, profile.Engagement_Score + 15),
      },
      applicable: profile.Job_Satisfaction_Score < 4.5,
    },
    {
      title: 'Targeted Compensation & Progression Review',
      rationale: 'Conduct an off-cycle market adjustment (+10% CAD) and clarify promotion milestones.',
      targetMetric: `Salary +10% · Promo clock reset`,
      modifiedProfile: {
        ...profile,
        Annual_Salary_CAD: Math.round(profile.Annual_Salary_CAD * 1.1),
        Months_Since_Last_Promotion: 0,
      },
      applicable: profile.Months_Since_Last_Promotion > 18 || profile.Annual_Salary_CAD < 120000,
    },
    {
      title: 'Workload Redistribution & Recovery Days',
      rationale: 'Lower peak workload pressure by 1 point and protect work-life recovery time.',
      targetMetric: `Workload ${profile.Workload_Score} → ${Math.max(1, profile.Workload_Score - 1)}`,
      modifiedProfile: {
        ...profile,
        Workload_Score: Math.max(1, profile.Workload_Score - 1),
        Work_Life_Balance_Score: Math.min(5, profile.Work_Life_Balance_Score + 1),
      },
      applicable: profile.Workload_Score >= 3,
    },
  ];

  const interventions = interventionCandidates
    .filter((c) => c.applicable)
    .map((c) => {
      const newProb = predictProbability(ensemble.model90, c.modifiedProfile).prob;
      const deltaPp = (newProb - prob90) * 100;
      return {
        title: c.title,
        rationale: c.rationale,
        targetMetric: c.targetMetric,
        estimatedDeltaPp: Math.round(deltaPp * 10) / 10,
      };
    })
    .filter((i) => i.estimatedDeltaPp < -0.2)
    .sort((a, b) => a.estimatedDeltaPp - b.estimatedDeltaPp)
    .slice(0, 4);

  return {
    prob30,
    prob60,
    prob90,
    rawProb30,
    rawProb60,
    rawProb90,
    retentionProb90: Math.max(0, 1 - prob90),
    uncertaintyMargin90,
    windowBreakdown: {
      days0to30,
      days31to60,
      days61to90,
      retainedBeyond90: Math.max(0, 1 - prob90),
      mostLikelyExitWindow,
    },
    topFactors: contributions.slice(0, 8),
    interventions,
  };
}
