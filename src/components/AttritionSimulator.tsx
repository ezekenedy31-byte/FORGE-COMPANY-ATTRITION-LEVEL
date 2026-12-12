import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Brain,
  CheckCircle2,
  RefreshCw,
  ShieldAlert,
  Sliders,
  Sparkles,
  TrendingDown,
  UserCheck,
} from 'lucide-react';
import { ParsedDataset, SimulatorPredictionResult, SimulatorProfile } from '../types/workforce';
import { TrainedEnsemble, predictSingleProfile } from '../ml/logisticModel';

interface AttritionSimulatorProps {
  dataset: ParsedDataset;
  ensemble: TrainedEnsemble;
}

interface SimulatorAIExplanation {
  summary: string;
  driverExplanation: string;
  supportiveNextSteps: string[];
  caveat: string;
}

const SAMPLE_PROFILES: Array<{
  id: string;
  label: string;
  subtitle: string;
  profile: SimulatorProfile;
}> = [
  {
    id: 'high-risk-field',
    label: 'High-Strain Field Technician',
    subtitle: 'Night shift · 28h overtime · Low satisfaction',
    profile: {
      Department: 'Maintenance',
      Job_Role: 'Maintenance Technician',
      Work_Location: 'Fort McMurray',
      Work_Arrangement: 'Field',
      Shift_Pattern: 'Night',
      Employment_Type: 'Permanent',
      Tenure_Months: 34,
      Annual_Salary_CAD: 88000,
      Overtime_Hours_Last_30_Days: 28,
      Workload_Score: 5,
      Job_Satisfaction_Score: 1,
      Work_Life_Balance_Score: 1,
      Manager_Support_Score: 2,
      Engagement_Score: 36,
      Performance_Rating: 3,
      Training_Hours_Last_90_Days: 10,
      Absence_Days_Last_90_Days: 4,
      Months_Since_Last_Promotion: 30,
    },
  },
  {
    id: 'moderate-analyst',
    label: 'Mid-Tenure Calgary Analyst',
    subtitle: 'Day shift · 16h overtime · Moderate satisfaction',
    profile: {
      Department: 'Finance',
      Job_Role: 'Financial Analyst',
      Work_Location: 'Calgary',
      Work_Arrangement: 'Office',
      Shift_Pattern: 'Day',
      Employment_Type: 'Permanent',
      Tenure_Months: 62,
      Annual_Salary_CAD: 112000,
      Overtime_Hours_Last_30_Days: 16,
      Workload_Score: 3,
      Job_Satisfaction_Score: 3,
      Work_Life_Balance_Score: 3,
      Manager_Support_Score: 3,
      Engagement_Score: 62,
      Performance_Rating: 4,
      Training_Hours_Last_90_Days: 24,
      Absence_Days_Last_90_Days: 2,
      Months_Since_Last_Promotion: 36,
    },
  },
  {
    id: 'low-risk-engineer',
    label: 'Engaged Senior Engineer',
    subtitle: 'Day shift · 4h overtime · High support',
    profile: {
      Department: 'Engineering',
      Job_Role: 'Project Engineer',
      Work_Location: 'Calgary',
      Work_Arrangement: 'Office',
      Shift_Pattern: 'Day',
      Employment_Type: 'Permanent',
      Tenure_Months: 118,
      Annual_Salary_CAD: 148000,
      Overtime_Hours_Last_30_Days: 4,
      Workload_Score: 2,
      Job_Satisfaction_Score: 5,
      Work_Life_Balance_Score: 4,
      Manager_Support_Score: 5,
      Engagement_Score: 92,
      Performance_Rating: 5,
      Training_Hours_Last_90_Days: 42,
      Absence_Days_Last_90_Days: 1,
      Months_Since_Last_Promotion: 14,
    },
  },
];

export const AttritionSimulator: React.FC<AttritionSimulatorProps> = ({ dataset, ensemble }) => {
  const [selectedPreset, setSelectedPreset] = useState<string>(SAMPLE_PROFILES[0].id);
  const [profile, setProfile] = useState<SimulatorProfile>(SAMPLE_PROFILES[0].profile);
  const [result, setResult] = useState<SimulatorPredictionResult | null>(() =>
    predictSingleProfile(SAMPLE_PROFILES[0].profile, ensemble)
  );
  const [validationError, setValidationError] = useState<string | null>(null);
  const [showAdvancedDefaults, setShowAdvancedDefaults] = useState(false);

  const [aiExplanation, setAiExplanation] = useState<SimulatorAIExplanation | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  // Sync valid dropdown choices if a custom CSV was uploaded
  const departmentOptions = useMemo(() => dataset.departments, [dataset.departments]);
  const roleOptions = useMemo(() => dataset.jobRoles, [dataset.jobRoles]);
  const locationOptions = useMemo(() => dataset.workLocations, [dataset.workLocations]);
  const shiftOptions = useMemo(() => dataset.shiftPatterns, [dataset.shiftPatterns]);
  const arrangementOptions = useMemo(
    () => (dataset.workArrangements.length > 0 ? dataset.workArrangements : ['Office', 'Field']),
    [dataset.workArrangements]
  );
  const employmentTypeOptions = useMemo(
    () => (dataset.employmentTypes.length > 0 ? dataset.employmentTypes : ['Permanent']),
    [dataset.employmentTypes]
  );

  const validateProfile = (p: SimulatorProfile): string | null => {
    if (!Number.isFinite(p.Annual_Salary_CAD) || p.Annual_Salary_CAD < 30000 || p.Annual_Salary_CAD > 500000) {
      return 'Annual Salary must be between $30,000 and $500,000 CAD.';
    }
    if (!Number.isFinite(p.Tenure_Months) || p.Tenure_Months < 0 || p.Tenure_Months > 600) {
      return 'Employee tenure must be between 0 and 600 months.';
    }
    if (
      !Number.isFinite(p.Overtime_Hours_Last_30_Days) ||
      p.Overtime_Hours_Last_30_Days < 0 ||
      p.Overtime_Hours_Last_30_Days > 160
    ) {
      return 'Monthly overtime must be between 0 and 160 hours.';
    }
    if (p.Engagement_Score < 0 || p.Engagement_Score > 100) {
      return 'Engagement score must be between 0 and 100.';
    }
    return null;
  };

  const fetchAIExplanation = useCallback(
    async (targetProfile: SimulatorProfile, predResult: SimulatorPredictionResult) => {
      setAiLoading(true);
      setAiError(null);
      try {
        const res = await fetch('/api/insights/simulator', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            hypotheticalProfile: targetProfile,
            predictions: {
              prob30Pct: predResult.prob30 !== null ? Math.round(predResult.prob30 * 1000) / 10 : null,
              prob60Pct: predResult.prob60 !== null ? Math.round(predResult.prob60 * 1000) / 10 : null,
              prob90Pct: Math.round(predResult.prob90 * 1000) / 10,
              retentionProb90Pct: Math.round(predResult.retentionProb90 * 1000) / 10,
              uncertaintyMarginPct: Math.round(predResult.uncertaintyMargin90 * 1000) / 10,
              mostLikelyExitWindow: predResult.windowBreakdown.mostLikelyExitWindow,
            },
            topFactors: predResult.topFactors.slice(0, 6),
            interventions: predResult.interventions,
          }),
        });
        const json = await res.json();
        if (!res.ok) {
          throw new Error(json?.error || `Explanation request failed (${res.status})`);
        }
        setAiExplanation(json as SimulatorAIExplanation);
      } catch (err: unknown) {
        setAiError(err instanceof Error ? err.message : 'Unable to generate AI explanation.');
      } finally {
        setAiLoading(false);
      }
    },
    []
  );

  // Run initial AI explanation on first mount
  useEffect(() => {
    if (result) {
      fetchAIExplanation(profile, result);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handlePredict = () => {
    const err = validateProfile(profile);
    if (err) {
      setValidationError(err);
      return;
    }
    setValidationError(null);
    const pred = predictSingleProfile(profile, ensemble);
    setResult(pred);
    fetchAIExplanation(profile, pred);
  };

  const loadPreset = (presetId: string) => {
    const found = SAMPLE_PROFILES.find((s) => s.id === presetId);
    if (!found) return;
    setSelectedPreset(presetId);
    setProfile(found.profile);
    setValidationError(null);
    const pred = predictSingleProfile(found.profile, ensemble);
    setResult(pred);
    fetchAIExplanation(found.profile, pred);
  };

  // Animated circular gauge SVG parameters
  const gaugeRadius = 64;
  const gaugeCircumference = 2 * Math.PI * gaugeRadius;
  const prob90Pct = result ? Math.round(result.prob90 * 1000) / 10 : 0;
  const retention90Pct = result ? Math.round(result.retentionProb90 * 1000) / 10 : 100;
  const dashOffset = gaugeCircumference * (1 - (result ? result.prob90 : 0));

  const riskColor =
    prob90Pct >= 45 ? '#DC2626' : prob90Pct >= 22 ? '#FF6B00' : '#10B981';
  const riskLabel =
    prob90Pct >= 45 ? 'Elevated Attrition Risk' : prob90Pct >= 22 ? 'Moderate Attrition Risk' : 'Strong Retention Outlook';

  return (
    <div className="space-y-6">
      {/* Page Title & Ethical Boundary Notice */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium tracking-wide text-[#FF6B00]">
            Hypothetical Profile Sandbox · Supportive Retention Planning
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#171717] dark:text-zinc-50 sm:text-3xl">
            Employee Attrition Simulator
          </h1>
        </div>
        <div className="flex items-center gap-2 rounded-lg border border-zinc-200 bg-white px-3.5 py-2 text-xs text-zinc-600 dark:border-zinc-800 dark:bg-[#171717] dark:text-zinc-400">
          <ShieldAlert className="h-4 w-4 shrink-0 text-[#FF6B00]" />
          <span>
            Restricted to hypothetical scenarios and educational demonstration — never use for individual ranking or
            adverse decisions.
          </span>
        </div>
      </div>

      {/* Three Preloaded Sample Profiles */}
      <section className="grid grid-cols-1 gap-3 md:grid-cols-3">
        {SAMPLE_PROFILES.map((sample) => {
          const active = selectedPreset === sample.id;
          return (
            <button
              key={sample.id}
              type="button"
              onClick={() => loadPreset(sample.id)}
              className={`rounded-xl border p-4 text-left transition-all ${
                active
                  ? 'border-[#FF6B00] bg-[#FFF0E5]/50 dark:bg-[#FF6B00]/10'
                  : 'border-zinc-200 bg-white hover:border-zinc-300 dark:border-zinc-800 dark:bg-[#171717] dark:hover:border-zinc-700'
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="text-sm font-semibold text-[#171717] dark:text-white">{sample.label}</span>
                <span className="text-xs font-medium text-[#FF6B00] whitespace-nowrap shrink-0">
                  {active ? 'Loaded' : 'Load Profile'}
                </span>
              </div>
              <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">{sample.subtitle}</p>
            </button>
          );
        })}
      </section>

      {/* Main Split: Left Profile Form | Right Prediction Results */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Form Panel */}
        <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717] xl:col-span-5">
          <div className="flex items-center justify-between border-b border-zinc-100 pb-3 dark:border-zinc-800">
            <div className="flex items-center gap-2">
              <Sliders className="h-4 w-4 text-[#FF6B00]" />
              <h2 className="text-base font-semibold text-[#171717] dark:text-white">
                Hypothetical Employee Profile
              </h2>
            </div>
          </div>

          <div className="mt-4 space-y-4">
            {/* Categorical Dropdowns */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">Department</span>
                <select
                  value={profile.Department}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Department: e.target.value });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 text-sm text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                >
                  {departmentOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">Job Role</span>
                <select
                  value={profile.Job_Role}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Job_Role: e.target.value });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 text-sm text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                >
                  {roleOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">Work Location</span>
                <select
                  value={profile.Work_Location}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Work_Location: e.target.value });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 text-sm text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                >
                  {locationOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">Shift Pattern</span>
                <select
                  value={profile.Shift_Pattern}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Shift_Pattern: e.target.value });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 text-sm text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                >
                  {shiftOptions.map((opt) => (
                    <option key={opt} value={opt}>
                      {opt}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            {/* Numeric Inputs: Salary, Tenure, Overtime */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Salary (CAD)
                </span>
                <input
                  type="number"
                  min={30000}
                  max={500000}
                  step={1000}
                  value={profile.Annual_Salary_CAD}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Annual_Salary_CAD: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Tenure (Months)
                </span>
                <input
                  type="number"
                  min={0}
                  max={600}
                  value={profile.Tenure_Months}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Tenure_Months: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Overtime (Hrs/Mo)
                </span>
                <input
                  type="number"
                  min={0}
                  max={160}
                  value={profile.Overtime_Hours_Last_30_Days}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Overtime_Hours_Last_30_Days: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>
            </div>

            {/* 1–5 Rating Sliders */}
            <div className="space-y-3 pt-1">
              {[
                { key: 'Job_Satisfaction_Score' as const, label: 'Job Satisfaction Score', min: 1, max: 5, step: 1 },
                { key: 'Workload_Score' as const, label: 'Workload Pressure Score', min: 1, max: 5, step: 1 },
                { key: 'Work_Life_Balance_Score' as const, label: 'Work-Life Balance Score', min: 1, max: 5, step: 1 },
                { key: 'Manager_Support_Score' as const, label: 'Management Support Score', min: 1, max: 5, step: 1 },
              ].map((s) => (
                <div key={s.key}>
                  <div className="mb-1 flex justify-between text-xs font-medium">
                    <span className="text-zinc-700 dark:text-zinc-300">{s.label}</span>
                    <span className="font-mono text-[#FF6B00] tabular-nums">{profile[s.key]} / 5</span>
                  </div>
                  <input
                    type="range"
                    min={s.min}
                    max={s.max}
                    step={s.step}
                    value={profile[s.key]}
                    onChange={(e) => {
                      setSelectedPreset('custom');
                      setProfile({ ...profile, [s.key]: Number(e.target.value) });
                    }}
                    className="forge-slider w-full"
                  />
                </div>
              ))}
            </div>

            {/* Engagement, Performance, Training, Promotion */}
            <div className="grid grid-cols-2 gap-3">
              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Engagement (0–100)
                </span>
                <input
                  type="number"
                  min={0}
                  max={100}
                  value={profile.Engagement_Score}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Engagement_Score: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Performance Rating (1–5)
                </span>
                <input
                  type="number"
                  min={1}
                  max={5}
                  value={profile.Performance_Rating}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Performance_Rating: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Training Hrs (90d)
                </span>
                <input
                  type="number"
                  min={0}
                  max={300}
                  value={profile.Training_Hours_Last_90_Days}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Training_Hours_Last_90_Days: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>

              <label className="block">
                <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                  Months Since Promo
                </span>
                <input
                  type="number"
                  min={0}
                  max={300}
                  value={profile.Months_Since_Last_Promotion}
                  onChange={(e) => {
                    setSelectedPreset('custom');
                    setProfile({ ...profile, Months_Since_Last_Promotion: Number(e.target.value) });
                  }}
                  className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 font-mono text-sm tabular-nums text-[#171717] outline-none focus:border-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                />
              </label>
            </div>

            {/* Transparent Editable Defaults for Additional Model Features */}
            <div className="border-t border-zinc-100 pt-2 dark:border-zinc-800">
              <button
                type="button"
                onClick={() => setShowAdvancedDefaults((prev) => !prev)}
                className="text-xs font-medium text-zinc-500 hover:text-[#FF6B00] dark:text-zinc-400"
              >
                {showAdvancedDefaults ? 'Hide' : 'Edit'} transparent model defaults (Arrangement:{' '}
                {profile.Work_Arrangement} · Type: {profile.Employment_Type} · Absence:{' '}
                {profile.Absence_Days_Last_90_Days}d)
              </button>

              {showAdvancedDefaults && (
                <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <label className="block">
                    <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                      Work Arrangement
                    </span>
                    <select
                      value={profile.Work_Arrangement}
                      onChange={(e) => setProfile({ ...profile, Work_Arrangement: e.target.value })}
                      className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-2.5 py-1.5 text-xs dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                    >
                      {arrangementOptions.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block">
                    <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                      Employment Type
                    </span>
                    <select
                      value={profile.Employment_Type}
                      onChange={(e) => setProfile({ ...profile, Employment_Type: e.target.value })}
                      className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-2.5 py-1.5 text-xs dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                    >
                      {employmentTypeOptions.map((opt) => (
                        <option key={opt} value={opt}>
                          {opt}
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block">
                    <span className="mb-1 block text-xs font-medium text-zinc-600 dark:text-zinc-400">
                      Absence Days (90d)
                    </span>
                    <input
                      type="number"
                      min={0}
                      max={90}
                      value={profile.Absence_Days_Last_90_Days}
                      onChange={(e) =>
                        setProfile({ ...profile, Absence_Days_Last_90_Days: Number(e.target.value) })
                      }
                      className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-2.5 py-1.5 font-mono text-xs tabular-nums dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
                    />
                  </label>
                </div>
              )}
            </div>

            {validationError && (
              <div className="flex items-center gap-2 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-800 dark:border-red-900/50 dark:bg-red-950/30 dark:text-red-300">
                <AlertCircle className="h-4 w-4 shrink-0" />
                <span>{validationError}</span>
              </div>
            )}

            <button
              type="button"
              onClick={handlePredict}
              className="w-full rounded-xl bg-[#FF6B00] px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-[#FF8C42] active:scale-[0.99] transition-all cursor-pointer"
            >
              Predict Employee Attrition
            </button>
          </div>
        </section>

        {/* Prediction Results & AI Insights */}
        <section className="space-y-6 xl:col-span-7">
          {result && (
            <>
              {/* Animated Circular Gauge + Cumulative Horizons */}
              <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
                <div className="grid grid-cols-1 items-center gap-6 md:grid-cols-12">
                  {/* Circular Gauge */}
                  <div className="flex flex-col items-center justify-center md:col-span-5">
                    <div className="relative flex h-44 w-44 items-center justify-center">
                      <svg className="h-44 w-44 -rotate-90 transform" viewBox="0 0 160 160">
                        <circle
                          cx="80"
                          cy="80"
                          r={gaugeRadius}
                          stroke="currentColor"
                          strokeWidth="12"
                          fill="transparent"
                          className="text-zinc-100 dark:text-zinc-800"
                        />
                        <circle
                          cx="80"
                          cy="80"
                          r={gaugeRadius}
                          stroke={riskColor}
                          strokeWidth="12"
                          strokeLinecap="round"
                          fill="transparent"
                          strokeDasharray={gaugeCircumference}
                          strokeDashoffset={dashOffset}
                          style={{ transition: 'stroke-dashoffset 650ms cubic-bezier(0.16, 1, 0.3, 1)' }}
                        />
                      </svg>
                      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                        <span className="font-mono text-3xl font-bold tabular-nums text-[#171717] dark:text-white">
                          {prob90Pct.toFixed(1)}%
                        </span>
                        <span className="mt-0.5 text-xs font-medium text-zinc-500 dark:text-zinc-400">
                          90-Day Exit Risk
                        </span>
                        <span className="font-mono text-[11px] text-zinc-400 tabular-nums">
                          ±{(result.uncertaintyMargin90 * 100).toFixed(1)}%
                        </span>
                      </div>
                    </div>

                    <div className="mt-2 text-center">
                      <p className="text-sm font-semibold" style={{ color: riskColor }}>
                        {riskLabel}
                      </p>
                      <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
                        Estimated 90d Retention Probability:{' '}
                        <span className="font-mono font-semibold text-emerald-600 dark:text-emerald-400">
                          {retention90Pct.toFixed(1)}%
                        </span>
                      </p>
                    </div>
                  </div>

                  {/* Forecast Timeline & Window Breakdown */}
                  <div className="space-y-4 md:col-span-7">
                    <div>
                      <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                        Cumulative Resignation &amp; Retention Timeline
                      </h3>
                      <p className="text-xs text-zinc-500 dark:text-zinc-400">
                        Consistent horizon probabilities from trained 30d, 60d, and 90d models
                      </p>
                    </div>

                    <div className="grid grid-cols-3 gap-2.5">
                      {[
                        { label: 'Within 30 Days', val: result.prob30, supported: ensemble.model30.supported },
                        { label: 'Within 60 Days', val: result.prob60, supported: ensemble.model60.supported },
                        { label: 'Within 90 Days', val: result.prob90, supported: ensemble.model90.supported },
                      ].map((h) => (
                        <div
                          key={h.label}
                          className="rounded-lg border border-zinc-200 bg-[#F8F9FC] p-3 dark:border-zinc-800 dark:bg-zinc-900"
                        >
                          <div className="text-xs text-zinc-500 dark:text-zinc-400">{h.label}</div>
                          <div className="mt-1 font-mono text-xl font-semibold tabular-nums text-[#171717] dark:text-white">
                            {h.supported && h.val !== null ? `${(h.val * 100).toFixed(1)}%` : 'N/A'}
                          </div>
                          <div className="text-[11px] text-zinc-500 dark:text-zinc-400 tabular-nums">
                            {h.supported && h.val !== null
                              ? `${((1 - h.val) * 100).toFixed(1)}% remain`
                              : 'Insufficient data'}
                          </div>
                        </div>
                      ))}
                    </div>

                    {/* Visual Summary Bar of Retention Outlook */}
                    {result.windowBreakdown.days0to30 !== null &&
                      result.windowBreakdown.days31to60 !== null &&
                      result.windowBreakdown.days61to90 !== null && (
                        <div>
                          <div className="mb-1.5 flex items-center justify-between text-xs">
                            <span className="font-medium text-zinc-700 dark:text-zinc-300">
                              Horizon Distribution Summary
                            </span>
                            <span className="text-zinc-500 dark:text-zinc-400">
                              {result.windowBreakdown.mostLikelyExitWindow}
                            </span>
                          </div>
                          <div className="flex h-3.5 w-full overflow-hidden rounded-md bg-zinc-100 dark:bg-zinc-800">
                            <div
                              style={{ width: `${result.windowBreakdown.days0to30 * 100}%` }}
                              className="bg-red-600 transition-all duration-500"
                              title={`0–30d: ${(result.windowBreakdown.days0to30 * 100).toFixed(1)}%`}
                            />
                            <div
                              style={{ width: `${result.windowBreakdown.days31to60 * 100}%` }}
                              className="bg-[#FF6B00] transition-all duration-500"
                              title={`31–60d: ${(result.windowBreakdown.days31to60 * 100).toFixed(1)}%`}
                            />
                            <div
                              style={{ width: `${result.windowBreakdown.days61to90 * 100}%` }}
                              className="bg-amber-400 transition-all duration-500"
                              title={`61–90d: ${(result.windowBreakdown.days61to90 * 100).toFixed(1)}%`}
                            />
                            <div
                              style={{ width: `${result.windowBreakdown.retainedBeyond90 * 100}%` }}
                              className="bg-emerald-500 transition-all duration-500"
                              title={`Retained >90d: ${(result.windowBreakdown.retainedBeyond90 * 100).toFixed(1)}%`}
                            />
                          </div>
                          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-zinc-500 dark:text-zinc-400 tabular-nums">
                            <span className="flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-xs bg-red-600" />
                              0–30d ({(result.windowBreakdown.days0to30 * 100).toFixed(1)}%)
                            </span>
                            <span className="flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-xs bg-[#FF6B00]" />
                              31–60d ({(result.windowBreakdown.days31to60 * 100).toFixed(1)}%)
                            </span>
                            <span className="flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-xs bg-amber-400" />
                              61–90d ({(result.windowBreakdown.days61to90 * 100).toFixed(1)}%)
                            </span>
                            <span className="flex items-center gap-1.5">
                              <span className="h-2 w-2 rounded-xs bg-emerald-500" />
                              Retained &gt;90d ({(result.windowBreakdown.retainedBeyond90 * 100).toFixed(1)}%)
                            </span>
                          </div>
                        </div>
                      )}
                  </div>
                </div>
              </div>

              {/* Plain-Business-Language Gemini Explanation */}
              <div className="rounded-xl border border-[#FF6B00]/25 bg-white p-5 dark:border-[#FF6B00]/30 dark:bg-[#171717]">
                <div className="flex items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FFF0E5] text-[#FF6B00] dark:bg-[#FF6B00]/15">
                      <Brain className="h-4 w-4" />
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                        AI Plain-Language Interpretation
                      </h3>
                      <p className="text-xs text-zinc-500 dark:text-zinc-400">
                        Business summary of model outputs and supportive retention options
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => fetchAIExplanation(profile, result)}
                    disabled={aiLoading}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-[#F8F9FC] px-2.5 py-1 text-xs font-medium text-[#171717] hover:border-[#FF6B00] hover:text-[#FF6B00] disabled:opacity-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 transition-colors whitespace-nowrap shrink-0"
                  >
                    <RefreshCw className={`h-3 w-3 ${aiLoading ? 'animate-spin' : ''}`} />
                    {aiLoading ? 'Interpreting...' : 'Refresh'}
                  </button>
                </div>

                <div className="mt-3">
                  {aiLoading && !aiExplanation && (
                    <div className="space-y-2 animate-pulse">
                      <div className="h-3.5 w-5/6 rounded bg-zinc-200 dark:bg-zinc-800" />
                      <div className="h-3.5 w-full rounded bg-zinc-100 dark:bg-zinc-800/70" />
                    </div>
                  )}

                  {aiError && (
                    <div className="flex items-start gap-2 rounded-lg border border-amber-200 bg-amber-50 p-3 text-xs text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/30 dark:text-amber-200">
                      <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                      <span>{aiError}</span>
                    </div>
                  )}

                  {aiExplanation && !aiError && (
                    <div className="space-y-3 text-sm text-zinc-700 dark:text-zinc-300">
                      <p className="font-medium text-[#171717] dark:text-zinc-100">{aiExplanation.summary}</p>
                      <p className="text-xs leading-relaxed text-zinc-600 dark:text-zinc-400">
                        {aiExplanation.driverExplanation}
                      </p>
                      <div className="rounded-lg bg-[#F8F9FC] p-3 dark:bg-zinc-900/80">
                        <div className="text-xs font-semibold text-[#171717] dark:text-zinc-200">
                          Recommended Supportive Actions
                        </div>
                        <ul className="mt-1.5 space-y-1 text-xs text-zinc-600 dark:text-zinc-300">
                          {aiExplanation.supportiveNextSteps.map((step, idx) => (
                            <li key={idx} className="flex gap-2">
                              <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-500" />
                              <span>{step}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                      <p className="text-[11px] text-zinc-500 dark:text-zinc-400">{aiExplanation.caveat}</p>
                    </div>
                  )}
                </div>
              </div>

              {/* Main Drivers & Supportive Interventions Grid */}
              <div className="grid grid-cols-1 gap-6 md:grid-cols-2">
                <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
                  <div className="mb-3 flex items-center gap-2">
                    <TrendingDown className="h-4 w-4 text-[#FF6B00]" />
                    <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                      Main Factors Influencing Prediction
                    </h3>
                  </div>
                  <div className="space-y-2.5">
                    {result.topFactors.map((f) => {
                      const isRisk = f.direction === 'risk';
                      const barPct = Math.min(100, Math.abs(f.logOddsContribution) * 65);
                      return (
                        <div key={f.feature + f.valueText} className="text-xs">
                          <div className="flex items-center justify-between">
                            <span className="font-medium text-[#171717] dark:text-zinc-200">
                              {f.label}{' '}
                              <span className="font-normal text-zinc-500 dark:text-zinc-400">({f.valueText})</span>
                            </span>
                            <span
                              className={`font-mono font-semibold tabular-nums ${
                                isRisk ? 'text-[#FF6B00]' : 'text-emerald-600 dark:text-emerald-400'
                              }`}
                            >
                              {f.logOddsContribution >= 0 ? '+' : ''}
                              {f.logOddsContribution.toFixed(2)} log-odds
                            </span>
                          </div>
                          <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-zinc-100 dark:bg-zinc-800">
                            <div
                              style={{ width: `${barPct}%` }}
                              className={`h-full rounded-full ${isRisk ? 'bg-[#FF6B00]' : 'bg-emerald-500'}`}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
                  <div className="mb-3 flex items-center gap-2">
                    <UserCheck className="h-4 w-4 text-emerald-500" />
                    <h3 className="text-sm font-semibold text-[#171717] dark:text-white">
                      Model-Simulated Supportive Interventions
                    </h3>
                  </div>

                  {result.interventions.length > 0 ? (
                    <div className="space-y-3">
                      {result.interventions.map((inv) => (
                        <div
                          key={inv.title}
                          className="rounded-lg border border-zinc-100 bg-[#F8F9FC] p-3 dark:border-zinc-800 dark:bg-zinc-900"
                        >
                          <div className="flex items-start justify-between gap-2">
                            <span className="text-xs font-semibold text-[#171717] dark:text-zinc-100">
                              {inv.title}
                            </span>
                            <span className="font-mono text-xs font-semibold text-emerald-600 dark:text-emerald-400 whitespace-nowrap shrink-0 tabular-nums">
                              {inv.estimatedDeltaPp.toFixed(1)} pp
                            </span>
                          </div>
                          <p className="mt-1 text-xs text-zinc-600 dark:text-zinc-400">{inv.rationale}</p>
                          <p className="mt-1 font-mono text-[11px] text-zinc-500 dark:text-zinc-400">
                            {inv.targetMetric}
                          </p>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div className="flex items-center gap-2 rounded-lg bg-[#F8F9FC] p-4 text-xs text-zinc-600 dark:bg-zinc-900 dark:text-zinc-400">
                      <Sparkles className="h-4 w-4 text-emerald-500 shrink-0" />
                      <span>
                        This profile already reflects strong protective factors across satisfaction, workload, and
                        support metrics.
                      </span>
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
};
