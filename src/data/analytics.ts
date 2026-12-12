import { DashboardFilters, EmployeeRecord, ParsedDataset } from '../types/workforce';
import { TrainedEnsemble, predictCurrentWorkforce } from '../ml/logisticModel';

export function applyFilters(records: EmployeeRecord[], filters: DashboardFilters): EmployeeRecord[] {
  return records.filter((r) => {
    if (filters.department !== 'All' && r.Department !== filters.department) return false;
    if (filters.jobRole !== 'All' && r.Job_Role !== filters.jobRole) return false;
    if (filters.workLocation !== 'All' && r.Work_Location !== filters.workLocation) return false;
    if (filters.shiftPattern !== 'All' && r.Shift_Pattern !== filters.shiftPattern) return false;
    return true;
  });
}

function avg(nums: Array<number | null>): number {
  const valid = nums.filter((n): n is number => typeof n === 'number' && Number.isFinite(n));
  if (valid.length === 0) return 0;
  return valid.reduce((a, b) => a + b, 0) / valid.length;
}

export interface DashboardAnalytics {
  activeCount: number;
  recentResignationsCount: number;
  historicalEligibleCount: number;
  historicalAttritionRate90d: number;
  historicalResignationsCount: number;
  avgSatisfactionCurrent: number;
  avgOvertimeCurrent: number;
  expectedDepartures90d: number;
  expectedDepartures90CI: [number, number];
  estimatedReplacementCost90dCAD: number;
  estimatedReplacementCostCI: [number, number];

  // Chart datasets
  historicalTrends: Array<{
    period: string;
    observations: number;
    resignations: number;
    attritionRatePct: number;
  }>;
  attritionByDepartment: Array<{
    department: string;
    observations: number;
    resignations: number;
    attritionRatePct: number;
  }>;
  satisfactionVsAttrition: Array<{
    score: string;
    observations: number;
    resignations: number;
    attritionRatePct: number;
  }>;
  overtimeWorkload: Array<{
    bucket: string;
    avgWorkload: number;
    observations: number;
    attritionRatePct: number;
  }>;
  retentionFactors: Array<{
    metric: string;
    retainedAvg: number;
    resignedAvg: number;
    difference: number;
  }>;
  departmentalWorkforce: Array<{
    department: string;
    activeEmployees: number;
    sharePct: number;
    avgSalaryCAD: number;
    avgOvertime: number;
    avgSatisfaction: number;
  }>;
  correlationMatrix: {
    labels: string[];
    matrix: number[][];
  };
}

function pearsonCorrelation(xs: number[], ys: number[]): number {
  const n = xs.length;
  if (n < 3) return 0;
  const meanX = xs.reduce((a, b) => a + b, 0) / n;
  const meanY = ys.reduce((a, b) => a + b, 0) / n;
  let num = 0;
  let denX = 0;
  let denY = 0;
  for (let i = 0; i < n; i++) {
    const dx = xs[i] - meanX;
    const dy = ys[i] - meanY;
    num += dx * dy;
    denX += dx * dx;
    denY += dy * dy;
  }
  const den = Math.sqrt(denX * denY);
  return den > 1e-9 ? num / den : 0;
}

export function computeDashboardAnalytics(
  dataset: ParsedDataset,
  filters: DashboardFilters,
  ensemble: TrainedEnsemble
): DashboardAnalytics {
  const filteredCurrent = applyFilters(dataset.current, filters);
  const filteredHistorical = applyFilters(dataset.historical, filters);
  const filteredRecentExits = applyFilters(dataset.recentExits, filters);

  const eligibleHistorical = filteredHistorical.filter(
    (r) => r.Attrition_Within_90_Days === 0 || r.Attrition_Within_90_Days === 1
  );
  const historicalResignations = eligibleHistorical.filter((r) => r.Attrition_Within_90_Days === 1);
  const historicalAttritionRate90d =
    eligibleHistorical.length > 0 ? (historicalResignations.length / eligibleHistorical.length) * 100 : 0;

  const forecast = predictCurrentWorkforce(filteredCurrent, ensemble);

  // 1. Historical Attrition Trends by Snapshot Quarter (avoiding treating snapshot counts as monthly headcounts)
  const quarterMap = new Map<string, { obs: number; res: number }>();
  for (const r of eligibleHistorical) {
    if (!/^\d{4}-\d{2}/.test(r.Snapshot_Date)) continue;
    const [yr, mo] = r.Snapshot_Date.split('-');
    const q = Math.ceil(Number(mo) / 3);
    const key = `${yr} Q${q}`;
    const entry = quarterMap.get(key) ?? { obs: 0, res: 0 };
    entry.obs += 1;
    if (r.Attrition_Within_90_Days === 1) entry.res += 1;
    quarterMap.set(key, entry);
  }
  const historicalTrends = Array.from(quarterMap.entries())
    .sort(([a], [b]) => a.localeCompare(b))
    .map(([period, val]) => ({
      period,
      observations: val.obs,
      resignations: val.res,
      attritionRatePct: val.obs > 0 ? Math.round((val.res / val.obs) * 1000) / 10 : 0,
    }));

  // 2. Attrition Rate by Department
  const deptHistMap = new Map<string, { obs: number; res: number }>();
  for (const r of eligibleHistorical) {
    const entry = deptHistMap.get(r.Department) ?? { obs: 0, res: 0 };
    entry.obs += 1;
    if (r.Attrition_Within_90_Days === 1) entry.res += 1;
    deptHistMap.set(r.Department, entry);
  }
  const attritionByDepartment = Array.from(deptHistMap.entries())
    .map(([department, val]) => ({
      department,
      observations: val.obs,
      resignations: val.res,
      attritionRatePct: val.obs > 0 ? Math.round((val.res / val.obs) * 1000) / 10 : 0,
    }))
    .sort((a, b) => b.attritionRatePct - a.attritionRatePct);

  // 3. Job Satisfaction vs Historical Attrition
  const satisfactionVsAttrition = [1, 2, 3, 4, 5].map((score) => {
    const subset = eligibleHistorical.filter((r) => Math.round(r.Job_Satisfaction_Score ?? 0) === score);
    const res = subset.filter((r) => r.Attrition_Within_90_Days === 1).length;
    return {
      score: `Level ${score}`,
      observations: subset.length,
      resignations: res,
      attritionRatePct: subset.length > 0 ? Math.round((res / subset.length) * 1000) / 10 : 0,
    };
  });

  // 4. Overtime and Workload Analysis
  const otBuckets = [
    { label: '0–7 hrs', min: 0, max: 7 },
    { label: '8–15 hrs', min: 8, max: 15 },
    { label: '16–23 hrs', min: 16, max: 23 },
    { label: '24+ hrs', min: 24, max: 999 },
  ];
  const overtimeWorkload = otBuckets.map((b) => {
    const subset = eligibleHistorical.filter((r) => {
      const ot = r.Overtime_Hours_Last_30_Days ?? -1;
      return ot >= b.min && ot <= b.max;
    });
    const res = subset.filter((r) => r.Attrition_Within_90_Days === 1).length;
    return {
      bucket: b.label,
      avgWorkload: Math.round(avg(subset.map((r) => r.Workload_Score)) * 100) / 100,
      observations: subset.length,
      attritionRatePct: subset.length > 0 ? Math.round((res / subset.length) * 1000) / 10 : 0,
    };
  });

  // 5. Employee Retention Factors (Retained vs Resigned comparison on key 1-5 or scaled drivers)
  const retainedHist = eligibleHistorical.filter((r) => r.Attrition_Within_90_Days === 0);
  const resignedHist = eligibleHistorical.filter((r) => r.Attrition_Within_90_Days === 1);
  const factorDefs: Array<{ label: string; key: keyof EmployeeRecord }> = [
    { label: 'Job Satisfaction (1–5)', key: 'Job_Satisfaction_Score' },
    { label: 'Manager Support (1–5)', key: 'Manager_Support_Score' },
    { label: 'Work-Life Balance (1–5)', key: 'Work_Life_Balance_Score' },
    { label: 'Workload Pressure (1–5)', key: 'Workload_Score' },
    { label: 'Engagement (÷20 scale)', key: 'Engagement_Score' },
  ];
  const retentionFactors = factorDefs.map((f) => {
    const div = f.key === 'Engagement_Score' ? 20 : 1;
    const retVal = avg(retainedHist.map((r) => r[f.key] as number | null)) / div;
    const resVal = avg(resignedHist.map((r) => r[f.key] as number | null)) / div;
    return {
      metric: f.label,
      retainedAvg: Math.round(retVal * 100) / 100,
      resignedAvg: Math.round(resVal * 100) / 100,
      difference: Math.round((retVal - resVal) * 100) / 100,
    };
  });

  // 6. Departmental Workforce Distribution (Current active employees)
  const deptCurrMap = new Map<string, EmployeeRecord[]>();
  for (const r of filteredCurrent) {
    const arr = deptCurrMap.get(r.Department) ?? [];
    arr.push(r);
    deptCurrMap.set(r.Department, arr);
  }
  const departmentalWorkforce = Array.from(deptCurrMap.entries())
    .map(([department, rows]) => ({
      department,
      activeEmployees: rows.length,
      sharePct: filteredCurrent.length > 0 ? Math.round((rows.length / filteredCurrent.length) * 1000) / 10 : 0,
      avgSalaryCAD: Math.round(avg(rows.map((r) => r.Annual_Salary_CAD))),
      avgOvertime: Math.round(avg(rows.map((r) => r.Overtime_Hours_Last_30_Days)) * 10) / 10,
      avgSatisfaction: Math.round(avg(rows.map((r) => r.Job_Satisfaction_Score)) * 100) / 100,
    }))
    .sort((a, b) => b.activeEmployees - a.activeEmployees);

  // 7. Correlation Heat Map
  const corrFields: Array<{ label: string; getter: (r: EmployeeRecord) => number | null }> = [
    { label: '90d Attrition', getter: (r) => r.Attrition_Within_90_Days },
    { label: 'Job Satisfaction', getter: (r) => r.Job_Satisfaction_Score },
    { label: 'Overtime Hrs', getter: (r) => r.Overtime_Hours_Last_30_Days },
    { label: 'Workload', getter: (r) => r.Workload_Score },
    { label: 'Engagement', getter: (r) => r.Engagement_Score },
    { label: 'Mgr Support', getter: (r) => r.Manager_Support_Score },
    { label: 'Work-Life Bal', getter: (r) => r.Work_Life_Balance_Score },
    { label: 'Salary (CAD)', getter: (r) => r.Annual_Salary_CAD },
  ];

  const corrMatrix = corrFields.map((rowF) =>
    corrFields.map((colF) => {
      const xs: number[] = [];
      const ys: number[] = [];
      for (const r of eligibleHistorical) {
        const xv = rowF.getter(r);
        const yv = colF.getter(r);
        if (xv !== null && yv !== null && Number.isFinite(xv) && Number.isFinite(yv)) {
          xs.push(xv);
          ys.push(yv);
        }
      }
      return Math.round(pearsonCorrelation(xs, ys) * 100) / 100;
    })
  );

  return {
    activeCount: filteredCurrent.length,
    recentResignationsCount: filteredRecentExits.length,
    historicalEligibleCount: eligibleHistorical.length,
    historicalAttritionRate90d: Math.round(historicalAttritionRate90d * 10) / 10,
    historicalResignationsCount: historicalResignations.length,
    avgSatisfactionCurrent: Math.round(avg(filteredCurrent.map((r) => r.Job_Satisfaction_Score)) * 100) / 100,
    avgOvertimeCurrent: Math.round(avg(filteredCurrent.map((r) => r.Overtime_Hours_Last_30_Days)) * 10) / 10,
    expectedDepartures90d: Math.round(forecast.expected90 * 10) / 10,
    expectedDepartures90CI: [
      Math.round(forecast.expected90CI[0] * 10) / 10,
      Math.round(forecast.expected90CI[1] * 10) / 10,
    ],
    estimatedReplacementCost90dCAD: Math.round(forecast.totalReplacementExposure90CAD),
    estimatedReplacementCostCI: [
      Math.round(forecast.exposure90CI[0]),
      Math.round(forecast.exposure90CI[1]),
    ],
    historicalTrends,
    attritionByDepartment,
    satisfactionVsAttrition,
    overtimeWorkload,
    retentionFactors,
    departmentalWorkforce,
    correlationMatrix: {
      labels: corrFields.map((f) => f.label),
      matrix: corrMatrix,
    },
  };
}
