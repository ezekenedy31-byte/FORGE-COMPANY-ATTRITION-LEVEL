export type RecordType = 'Historical' | 'Current' | 'Recent Exit';

export interface EmployeeRecord {
  Employee_ID: string;
  Record_Type: RecordType;
  Snapshot_Date: string;
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Work_Arrangement: string;
  Shift_Pattern: string;
  Employment_Type: string;
  Hire_Date: string;
  Tenure_Months: number | null;
  Annual_Salary_CAD: number | null;
  Overtime_Hours_Last_30_Days: number | null;
  Workload_Score: number | null;
  Job_Satisfaction_Score: number | null;
  Work_Life_Balance_Score: number | null;
  Manager_Support_Score: number | null;
  Engagement_Score: number | null;
  Performance_Rating: number | null;
  Training_Hours_Last_90_Days: number | null;
  Absence_Days_Last_90_Days: number | null;
  Months_Since_Last_Promotion: number | null;
  Estimated_Replacement_Cost_CAD: number | null;
  Attrition_Within_90_Days: number | null;
  Exit_Date: string;
  Employment_Status: string;
}

export interface ParsedDataset {
  records: EmployeeRecord[];
  historical: EmployeeRecord[];
  current: EmployeeRecord[];
  recentExits: EmployeeRecord[];
  referenceDate: string; // '2026-12-01'
  fileName: string;
  loadedAt: string;
  validationWarnings: string[];
  departments: string[];
  jobRoles: string[];
  workLocations: string[];
  shiftPatterns: string[];
  workArrangements: string[];
  employmentTypes: string[];
}

export interface DashboardFilters {
  department: string;
  jobRole: string;
  workLocation: string;
  shiftPattern: string;
}

export interface HorizonModelMetrics {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  reasonIfUnsupported?: string;
  eligibleCount: number;
  positiveCount: number;
  trainCount: number;
  testCount: number;
  trainDateRange: string;
  testDateRange: string;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  rocAuc: number;
  brierScore: number;
}

export interface FeatureImpact {
  featureName: string;
  displayName: string;
  coefficient: number;
  oddsRatio: number;
  absImportance: number;
  direction: 'increases_risk' | 'reduces_risk';
}

export interface TrainedHorizonModel {
  horizonDays: 30 | 60 | 90;
  supported: boolean;
  reasonIfUnsupported?: string;
  metrics: HorizonModelMetrics;
  weights: number[]; // length = featureCount
  bias: number;
  featureNames: string[];
  featureDisplayNames: string[];
  featureImpacts: FeatureImpact[];
  numericFeatures: string[];
  numericMeans: Record<string, number>;
  numericStds: Record<string, number>;
  numericMedians: Record<string, number>;
  categoricalFeatures: string[];
  categoricalModes: Record<string, string>;
  categoricalLevels: Record<string, string[]>; // one-hot encoded levels (excluding reference level)
}

export interface WorkforcePrediction {
  employee: EmployeeRecord;
  prob30: number | null;
  prob60: number | null;
  prob90: number;
  replacementCostCAD: number;
  expectedCost90CAD: number;
}

export interface WhatIfAdjustments {
  salaryIncreasePct: number; // 0 to 25%
  overtimeReductionPct: number; // 0 to 100%
  satisfactionBoost: number; // 0 to 2.0 points (capped at 5)
  workloadReduction: number; // 0 to 2.0 points (floored at 1)
  managerSupportBoost: number; // 0 to 2.0 points (capped at 5)
}

export interface SimulatorProfile {
  Department: string;
  Job_Role: string;
  Work_Location: string;
  Work_Arrangement: string;
  Shift_Pattern: string;
  Employment_Type: string;
  Tenure_Months: number;
  Annual_Salary_CAD: number;
  Overtime_Hours_Last_30_Days: number;
  Workload_Score: number;
  Job_Satisfaction_Score: number;
  Work_Life_Balance_Score: number;
  Manager_Support_Score: number;
  Engagement_Score: number;
  Performance_Rating: number;
  Training_Hours_Last_90_Days: number;
  Absence_Days_Last_90_Days: number;
  Months_Since_Last_Promotion: number;
}

export interface ProfileContribution {
  feature: string;
  label: string;
  valueText: string;
  logOddsContribution: number;
  direction: 'risk' | 'protective';
}

export interface SimulatorPredictionResult {
  prob30: number | null;
  prob60: number | null;
  prob90: number;
  rawProb30: number | null;
  rawProb60: number | null;
  rawProb90: number;
  retentionProb90: number;
  uncertaintyMargin90: number; // +/- standard error estimate via bootstrap/Fisher info
  windowBreakdown: {
    days0to30: number | null;
    days31to60: number | null;
    days61to90: number | null;
    retainedBeyond90: number;
    mostLikelyExitWindow: string | null;
  };
  topFactors: ProfileContribution[];
  interventions: Array<{
    title: string;
    rationale: string;
    targetMetric: string;
    estimatedDeltaPp: number;
  }>;
}
