import Papa from 'papaparse';
import { EmployeeRecord, ParsedDataset, RecordType } from '../types/workforce';

export const DEFAULT_CSV_PATH = '/assets/aistudio/Forge_Oil_and_Gas_Employee_Attrition_c10d79eb.csv';
export const DEFAULT_REFERENCE_DATE = '2026-12-01';

const REQUIRED_COLUMNS = [
  'Employee_ID',
  'Record_Type',
  'Snapshot_Date',
  'Department',
  'Job_Role',
  'Work_Location',
  'Shift_Pattern',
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
  'Estimated_Replacement_Cost_CAD',
  'Attrition_Within_90_Days',
  'Exit_Date',
  'Employment_Status',
] as const;

function parseNullableNumber(val: unknown): number | null {
  if (val === null || val === undefined) return null;
  const s = String(val).trim();
  if (s === '' || s.toLowerCase() === 'na' || s.toLowerCase() === 'null') return null;
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

function cleanString(val: unknown, fallback = ''): string {
  if (val === null || val === undefined) return fallback;
  return String(val).trim();
}

function normalizeRecordType(raw: string): RecordType | null {
  const lower = raw.trim().toLowerCase();
  if (lower === 'historical') return 'Historical';
  if (lower === 'current') return 'Current';
  if (lower === 'recent exit' || lower === 'recent_exit' || lower === 'recentexit') return 'Recent Exit';
  return null;
}

export function parseWorkforceCSV(csvText: string, fileName = 'Forge_Oil_and_Gas_Employee_Attrition.csv'): ParsedDataset {
  const parsed = Papa.parse<Record<string, unknown>>(csvText, {
    header: true,
    skipEmptyLines: true,
    transformHeader: (h) => h.trim(),
  });

  if (parsed.errors.length > 0 && parsed.data.length === 0) {
    throw new Error(`CSV parsing failed: ${parsed.errors[0]?.message ?? 'Invalid CSV format'}`);
  }

  const headers = parsed.meta.fields ?? [];
  const missingColumns = REQUIRED_COLUMNS.filter((col) => !headers.includes(col));
  if (missingColumns.length > 0) {
    throw new Error(`Missing required CSV columns: ${missingColumns.join(', ')}`);
  }

  const warnings: string[] = [];
  if (parsed.errors.length > 0) {
    warnings.push(`${parsed.errors.length} row(s) had minor CSV formatting notices during import.`);
  }

  const records: EmployeeRecord[] = [];
  let skippedInvalidType = 0;

  for (const row of parsed.data) {
    const id = cleanString(row['Employee_ID']);
    const recType = normalizeRecordType(cleanString(row['Record_Type']));
    if (!id || !recType) {
      skippedInvalidType += 1;
      continue;
    }

    const salary = parseNullableNumber(row['Annual_Salary_CAD']);
    const replacementCostRaw = parseNullableNumber(row['Estimated_Replacement_Cost_CAD']);

    records.push({
      Employee_ID: id,
      Record_Type: recType,
      Snapshot_Date: cleanString(row['Snapshot_Date']),
      Department: cleanString(row['Department'], 'Unassigned'),
      Job_Role: cleanString(row['Job_Role'], 'Unassigned'),
      Work_Location: cleanString(row['Work_Location'], 'Calgary'),
      Work_Arrangement: cleanString(row['Work_Arrangement'], 'Office'),
      Shift_Pattern: cleanString(row['Shift_Pattern'], 'Day'),
      Employment_Type: cleanString(row['Employment_Type'], 'Permanent'),
      Hire_Date: cleanString(row['Hire_Date']),
      Tenure_Months: parseNullableNumber(row['Tenure_Months']),
      Annual_Salary_CAD: salary,
      Overtime_Hours_Last_30_Days: parseNullableNumber(row['Overtime_Hours_Last_30_Days']),
      Workload_Score: parseNullableNumber(row['Workload_Score']),
      Job_Satisfaction_Score: parseNullableNumber(row['Job_Satisfaction_Score']),
      Work_Life_Balance_Score: parseNullableNumber(row['Work_Life_Balance_Score']),
      Manager_Support_Score: parseNullableNumber(row['Manager_Support_Score']),
      Engagement_Score: parseNullableNumber(row['Engagement_Score']),
      Performance_Rating: parseNullableNumber(row['Performance_Rating']),
      Training_Hours_Last_90_Days: parseNullableNumber(row['Training_Hours_Last_90_Days']),
      Absence_Days_Last_90_Days: parseNullableNumber(row['Absence_Days_Last_90_Days']),
      Months_Since_Last_Promotion: parseNullableNumber(row['Months_Since_Last_Promotion']),
      Estimated_Replacement_Cost_CAD: replacementCostRaw,
      Attrition_Within_90_Days: parseNullableNumber(row['Attrition_Within_90_Days']),
      Exit_Date: cleanString(row['Exit_Date']),
      Employment_Status: cleanString(row['Employment_Status']),
    });
  }

  if (skippedInvalidType > 0) {
    warnings.push(`Skipped ${skippedInvalidType} row(s) missing valid Employee_ID or Record_Type.`);
  }

  const historical = records.filter((r) => r.Record_Type === 'Historical');
  const current = records.filter((r) => r.Record_Type === 'Current');
  const recentExits = records.filter((r) => r.Record_Type === 'Recent Exit');

  if (historical.length < 20) {
    throw new Error(`Insufficient Historical records (${historical.length}) to train attrition models. At least 20 historical records are required.`);
  }
  if (current.length === 0) {
    throw new Error('No Current employee records found in the CSV. Cannot generate active workforce forecasts.');
  }

  const uniqueSorted = (arr: string[]) => Array.from(new Set(arr.filter(Boolean))).sort();

  // Reference date: always 2026-12-01 for primary snapshot, or latest Current Snapshot_Date if valid
  const currentDates = current.map((r) => r.Snapshot_Date).filter((d) => /^\d{4}-\d{2}-\d{2}$/.test(d)).sort();
  const referenceDate = currentDates.length > 0 ? currentDates[currentDates.length - 1] : DEFAULT_REFERENCE_DATE;

  return {
    records,
    historical,
    current,
    recentExits,
    referenceDate,
    fileName,
    loadedAt: new Date().toISOString(),
    validationWarnings: warnings,
    departments: uniqueSorted(records.map((r) => r.Department)),
    jobRoles: uniqueSorted(records.map((r) => r.Job_Role)),
    workLocations: uniqueSorted(records.map((r) => r.Work_Location)),
    shiftPatterns: uniqueSorted(records.map((r) => r.Shift_Pattern)),
    workArrangements: uniqueSorted(records.map((r) => r.Work_Arrangement)),
    employmentTypes: uniqueSorted(records.map((r) => r.Employment_Type)),
  };
}

export async function fetchDefaultDataset(): Promise<ParsedDataset> {
  const res = await fetch(DEFAULT_CSV_PATH);
  if (!res.ok) {
    throw new Error(`Failed to load default dataset (${res.status} ${res.statusText}).`);
  }
  const text = await res.text();
  return parseWorkforceCSV(text, 'Forge_Oil_and_Gas_Employee_Attrition_c10d79eb.csv');
}
