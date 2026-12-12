import React, { useMemo, useState } from 'react';
import {
  Activity,
  ChevronDown,
  ChevronUp,
  Cuboid,
  DollarSign,
  Grid,
  Info,
  RotateCcw,
  Sliders,
  TrendingDown,
  Users,
} from 'lucide-react';
import type { Data, Layout } from 'plotly.js';
import { ParsedDataset, WhatIfAdjustments } from '../types/workforce';
import {
  TrainedEnsemble,
  buildRepresentativeProfile,
  generate3DSurfaceGrid,
  predictCurrentWorkforce,
} from '../ml/logisticModel';
import { PlotlyChart } from './PlotlyChart';

interface PredictiveAnalyticsProps {
  dataset: ParsedDataset;
  ensemble: TrainedEnsemble;
  isDark: boolean;
}

const DEFAULT_WHAT_IF: WhatIfAdjustments = {
  salaryIncreasePct: 0,
  overtimeReductionPct: 0,
  satisfactionBoost: 0,
  workloadReduction: 0,
  managerSupportBoost: 0,
};

function formatCAD(val: number): string {
  return new Intl.NumberFormat('en-CA', {
    style: 'currency',
    currency: 'CAD',
    maximumFractionDigits: 0,
  }).format(val);
}

export const PredictiveAnalytics: React.FC<PredictiveAnalyticsProps> = ({
  dataset,
  ensemble,
  isDark,
}) => {
  const [surfaceViewMode, setSurfaceViewMode] = useState<'3d' | '2d'>('3d');
  const [showPerformance, setShowPerformance] = useState(false);
  const [whatIf, setWhatIf] = useState<WhatIfAdjustments>(DEFAULT_WHAT_IF);

  const baselineForecast = useMemo(
    () => predictCurrentWorkforce(dataset.current, ensemble),
    [dataset.current, ensemble]
  );

  const simulatedForecast = useMemo(
    () => predictCurrentWorkforce(dataset.current, ensemble, whatIf),
    [dataset.current, ensemble, whatIf]
  );

  const hasWhatIfChanges =
    whatIf.salaryIncreasePct !== 0 ||
    whatIf.overtimeReductionPct !== 0 ||
    whatIf.satisfactionBoost !== 0 ||
    whatIf.workloadReduction !== 0 ||
    whatIf.managerSupportBoost !== 0;

  // Departmental forecast breakdown (Baseline vs Simulated)
  const deptForecast = useMemo(() => {
    const map = new Map<
      string,
      {
        department: string;
        headcount: number;
        baseExpected90: number;
        baseExposureCAD: number;
        simExpected90: number;
        simExposureCAD: number;
      }
    >();

    baselineForecast.predictions.forEach((pred, idx) => {
      const simPred = simulatedForecast.predictions[idx];
      const dept = pred.employee.Department;
      const entry = map.get(dept) ?? {
        department: dept,
        headcount: 0,
        baseExpected90: 0,
        baseExposureCAD: 0,
        simExpected90: 0,
        simExposureCAD: 0,
      };
      entry.headcount += 1;
      entry.baseExpected90 += pred.prob90;
      entry.baseExposureCAD += pred.expectedCost90CAD;
      entry.simExpected90 += simPred.prob90;
      entry.simExposureCAD += simPred.expectedCost90CAD;
      map.set(dept, entry);
    });

    return Array.from(map.values()).sort((a, b) => b.baseExposureCAD - a.baseExposureCAD);
  }, [baselineForecast.predictions, simulatedForecast.predictions]);

  // Representative profile & 3D surface grid
  const representativeProfile = useMemo(
    () => buildRepresentativeProfile(dataset.current),
    [dataset.current]
  );

  const surfaceGrid = useMemo(
    () => generate3DSurfaceGrid(ensemble, representativeProfile),
    [ensemble, representativeProfile]
  );

  const axisColor = isDark ? '#A1A1AA' : '#52525B';
  const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(23,23,23,0.07)';
  const fontColor = isDark ? '#E4E4E7' : '#171717';

  // Top 10 Key Factors chart
  const topFactors = useMemo(() => ensemble.model90.featureImpacts.slice(0, 10).reverse(), [ensemble.model90]);

  const factorsData: Data[] = useMemo(
    () => [
      {
        x: topFactors.map((f) => Math.round(f.coefficient * 1000) / 1000),
        y: topFactors.map((f) => f.displayName),
        type: 'bar',
        orientation: 'h',
        marker: {
          color: topFactors.map((f) => (f.coefficient >= 0 ? '#FF6B00' : '#10B981')),
        },
        customdata: topFactors.map((f) => [f.oddsRatio.toFixed(2)]),
        hovertemplate:
          '<b>%{y}</b><br>Std. Log-Odds Coeff: %{x:+.3f}<br>Odds Ratio: %{customdata[0]}x<extra></extra>',
      },
    ],
    [topFactors]
  );

  const factorsLayout: Partial<Layout> = useMemo(
    () => ({
      font: { family: 'Plus Jakarta Sans, sans-serif', color: fontColor, size: 12 },
      margin: { t: 16, r: 24, b: 44, l: 175 },
      xaxis: {
        title: { text: 'Standardized Log-Odds Coefficient (90d Model)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
        zeroline: true,
        zerolinecolor: axisColor,
      },
      yaxis: { tickfont: { color: fontColor, size: 11 } },
      hoverlabel: { bgcolor: '#171717', font: { color: '#FFFFFF', size: 12 } },
    }),
    [axisColor, fontColor, gridColor]
  );

  // Departmental exposure bar chart (Baseline vs Simulated)
  const deptChartData: Data[] = useMemo(() => {
    const traces: Data[] = [
      {
        x: deptForecast.map((d) => d.department),
        y: deptForecast.map((d) => Math.round(d.baseExposureCAD)),
        type: 'bar',
        name: 'Baseline 90d Exposure (CAD)',
        marker: { color: '#FF6B00' },
        customdata: deptForecast.map((d) => [d.baseExpected90.toFixed(1), d.headcount]),
        hovertemplate:
          '<b>%{x}</b><br>Baseline Exposure: $%{y:,.0f} CAD<br>Expected Exits: %{customdata[0]} / %{customdata[1]}<extra></extra>',
      },
    ];
    if (hasWhatIfChanges) {
      traces.push({
        x: deptForecast.map((d) => d.department),
        y: deptForecast.map((d) => Math.round(d.simExposureCAD)),
        type: 'bar',
        name: 'Simulated 90d Exposure (CAD)',
        marker: { color: '#10B981' },
        customdata: deptForecast.map((d) => [d.simExpected90.toFixed(1), d.headcount]),
        hovertemplate:
          '<b>%{x}</b><br>Simulated Exposure: $%{y:,.0f} CAD<br>Expected Exits: %{customdata[0]} / %{customdata[1]}<extra></extra>',
      });
    }
    return traces;
  }, [deptForecast, hasWhatIfChanges]);

  const deptChartLayout: Partial<Layout> = useMemo(
    () => ({
      barmode: 'group',
      font: { family: 'Plus Jakarta Sans, sans-serif', color: fontColor, size: 12 },
      margin: { t: 20, r: 20, b: 68, l: 64 },
      xaxis: { tickfont: { color: axisColor, size: 11 }, tickangle: -20 },
      yaxis: {
        title: { text: 'Expected Cost (CAD)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
      },
      legend: { orientation: 'h', y: -0.28, font: { size: 11, color: axisColor } },
      hoverlabel: { bgcolor: '#171717', font: { color: '#FFFFFF', size: 12 } },
    }),
    [axisColor, fontColor, gridColor]
  );

  // 3D Surface & 2D Alternative data/layout
  const riskColorscale: Array<[number, string]> = [
    [0.0, '#10B981'],
    [0.35, '#FACC15'],
    [0.68, '#FF6B00'],
    [1.0, '#DC2626'],
  ];

  const surfaceData: Data[] = useMemo(() => {
    if (surfaceViewMode === '3d') {
      return [
        {
          type: 'surface',
          x: surfaceGrid.xOvertime,
          y: surfaceGrid.ySatisfaction,
          z: surfaceGrid.zProbabilities,
          colorscale: riskColorscale,
          cmin: 0,
          cmax: Math.max(55, ...surfaceGrid.zProbabilities.flat()),
          colorbar: {
            title: { text: '90d Risk %', font: { size: 11, color: fontColor } },
            tickfont: { color: axisColor, size: 10 },
            thickness: 14,
          },
          hovertemplate:
            'Overtime: %{x} hrs<br>Job Satisfaction: %{y}/5<br>90d Attrition Prob: %{z:.1f}%<extra></extra>',
        } as Data,
      ];
    }
    return [
      {
        type: 'contour',
        x: surfaceGrid.xOvertime,
        y: surfaceGrid.ySatisfaction,
        z: surfaceGrid.zProbabilities,
        colorscale: riskColorscale,
        zmin: 0,
        zmax: Math.max(55, ...surfaceGrid.zProbabilities.flat()),
        contours: {
          coloring: 'heatmap',
          showlabels: true,
          labelfont: { size: 11, color: '#FFFFFF' },
        },
        colorbar: {
          title: { text: '90d Risk %', font: { size: 11, color: fontColor } },
          tickfont: { color: axisColor, size: 10 },
          thickness: 14,
        },
        hovertemplate:
          'Overtime: %{x} hrs<br>Job Satisfaction: %{y}/5<br>90d Attrition Prob: %{z:.1f}%<extra></extra>',
      } as Data,
    ];
  }, [axisColor, fontColor, surfaceGrid, surfaceViewMode]);

  const surfaceLayout: Partial<Layout> = useMemo(() => {
    if (surfaceViewMode === '3d') {
      return {
        font: { family: 'Plus Jakarta Sans, sans-serif', color: fontColor, size: 11 },
        margin: { t: 10, r: 10, b: 10, l: 10 },
        scene: {
          xaxis: {
            title: { text: 'Monthly Overtime (hrs)' },
            gridcolor: gridColor,
            color: axisColor,
          },
          yaxis: {
            title: { text: 'Job Satisfaction (1–5)' },
            gridcolor: gridColor,
            color: axisColor,
          },
          zaxis: {
            title: { text: '90d Attrition Prob (%)' },
            gridcolor: gridColor,
            color: axisColor,
            rangemode: 'tozero',
          },
          camera: { eye: { x: 1.45, y: -1.55, z: 0.95 } },
        },
        hoverlabel: { bgcolor: '#171717', font: { color: '#FFFFFF', size: 12 } },
      };
    }
    return {
      font: { family: 'Plus Jakarta Sans, sans-serif', color: fontColor, size: 12 },
      margin: { t: 20, r: 24, b: 52, l: 64 },
      xaxis: {
        title: { text: 'Monthly Overtime Hours (Last 30 Days)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
      },
      yaxis: {
        title: { text: 'Job Satisfaction Score (1–5)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
      },
      hoverlabel: { bgcolor: '#171717', font: { color: '#FFFFFF', size: 12 } },
    };
  }, [axisColor, fontColor, gridColor, surfaceViewMode]);

  const deltaDepartures = simulatedForecast.expected90 - baselineForecast.expected90;
  const deltaExposureCAD =
    simulatedForecast.totalReplacementExposure90CAD - baselineForecast.totalReplacementExposure90CAD;

  const horizonModels = [ensemble.model30, ensemble.model60, ensemble.model90];

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium tracking-wide text-[#FF6B00]">
            L2 Logistic Regression · Chronological Out-of-Time Validation
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#171717] dark:text-zinc-50 sm:text-3xl">
            Predictive Workforce Attrition &amp; Financial Exposure
          </h1>
        </div>
        <p className="max-w-xl text-sm text-zinc-600 dark:text-zinc-400">
          Probabilistic departure forecasts summed across {dataset.current.length} active employees as of{' '}
          {dataset.referenceDate}.
        </p>
      </div>

      {/* Primary Forecast Horizon Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Expected Exits (30 Days)</span>
            <Activity className="h-4 w-4 text-amber-500" />
          </div>
          <div className="mt-2 font-mono text-3xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {baselineForecast.expected30 !== null ? baselineForecast.expected30.toFixed(1) : 'N/A'}
          </div>
          <p className="mt-1.5 text-xs text-zinc-500 dark:text-zinc-400">
            {ensemble.model30.supported
              ? `Trained on ${ensemble.model30.metrics.eligibleCount} historical records`
              : ensemble.model30.reasonIfUnsupported}
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Expected Exits (60 Days)</span>
            <Users className="h-4 w-4 text-[#FF8C42]" />
          </div>
          <div className="mt-2 font-mono text-3xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {baselineForecast.expected60 !== null ? baselineForecast.expected60.toFixed(1) : 'N/A'}
          </div>
          <p className="mt-1.5 text-xs text-zinc-500 dark:text-zinc-400">
            {ensemble.model60.supported
              ? `Trained on ${ensemble.model60.metrics.eligibleCount} historical records`
              : ensemble.model60.reasonIfUnsupported}
          </p>
        </div>

        <div className="rounded-xl border border-[#FF6B00]/40 bg-white p-5 dark:border-[#FF6B00]/40 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-[#FF6B00]">
            <span>Expected Exits (90 Days)</span>
            <TrendingDown className="h-4 w-4 text-[#FF6B00]" />
          </div>
          <div className="mt-2 font-mono text-3xl font-semibold tabular-nums text-[#FF6B00]">
            {baselineForecast.expected90.toFixed(1)}
          </div>
          <p className="mt-1.5 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
            95% uncertainty range: {baselineForecast.expected90CI[0].toFixed(1)} –{' '}
            {baselineForecast.expected90CI[1].toFixed(1)} employees
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>90-Day Replacement Exposure</span>
            <DollarSign className="h-4 w-4 text-purple-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {formatCAD(baselineForecast.totalReplacementExposure90CAD)}
          </div>
          <p className="mt-1.5 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
            95% range: {formatCAD(baselineForecast.exposure90CI[0])} – {formatCAD(baselineForecast.exposure90CI[1])}
          </p>
        </div>
      </section>

      {/* Collapsible Model Performance & Methodology */}
      <section className="rounded-xl border border-zinc-200 bg-white dark:border-zinc-800 dark:bg-[#171717]">
        <button
          type="button"
          onClick={() => setShowPerformance((prev) => !prev)}
          className="flex w-full items-center justify-between px-5 py-3.5 text-left transition-colors hover:bg-zinc-50 dark:hover:bg-zinc-900/60"
        >
          <div className="flex items-center gap-2.5">
            <Info className="h-4 w-4 text-[#FF6B00]" />
            <span className="text-sm font-semibold text-[#171717] dark:text-white">
              Model Validation &amp; Out-of-Time Performance Metrics
            </span>
            <span className="hidden text-xs text-zinc-500 dark:text-zinc-400 sm:inline">
              · 90d ROC-AUC {ensemble.model90.metrics.rocAuc.toFixed(3)} · F1{' '}
              {ensemble.model90.metrics.f1.toFixed(3)}
            </span>
          </div>
          {showPerformance ? (
            <ChevronUp className="h-4 w-4 text-zinc-500" />
          ) : (
            <ChevronDown className="h-4 w-4 text-zinc-500" />
          )}
        </button>

        {showPerformance && (
          <div className="border-t border-zinc-100 px-5 py-4 dark:border-zinc-800">
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-zinc-200 text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                    <th className="py-2 pr-3 font-medium">Horizon</th>
                    <th className="py-2 pr-3 font-medium">Train / Test Split (Chronological)</th>
                    <th className="py-2 pr-3 text-right font-medium">Accuracy</th>
                    <th className="py-2 pr-3 text-right font-medium">Precision</th>
                    <th className="py-2 pr-3 text-right font-medium">Recall</th>
                    <th className="py-2 pr-3 text-right font-medium">F1 Score</th>
                    <th className="py-2 pr-3 text-right font-medium">ROC-AUC</th>
                    <th className="py-2 text-right font-medium">Brier</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                  {horizonModels.map((m) => (
                    <tr key={m.horizonDays}>
                      <td className="py-2.5 pr-3 font-semibold text-[#171717] dark:text-zinc-100">
                        {m.horizonDays}-Day Model
                      </td>
                      <td className="py-2.5 pr-3 text-zinc-600 dark:text-zinc-300">
                        {m.supported ? (
                          <span>
                            Train: {m.metrics.trainCount} ({m.metrics.trainDateRange}) · Test: {m.metrics.testCount} (
                            {m.metrics.testDateRange})
                          </span>
                        ) : (
                          <span className="text-amber-600 dark:text-amber-400">{m.reasonIfUnsupported}</span>
                        )}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.metrics.accuracy * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.metrics.precision * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {m.supported ? `${(m.metrics.recall * 100).toFixed(1)}%` : '—'}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono tabular-nums">
                        {m.supported ? m.metrics.f1.toFixed(3) : '—'}
                      </td>
                      <td className="py-2.5 pr-3 text-right font-mono font-semibold text-[#FF6B00] tabular-nums">
                        {m.supported ? m.metrics.rocAuc.toFixed(3) : '—'}
                      </td>
                      <td className="py-2.5 text-right font-mono tabular-nums">
                        {m.supported ? m.metrics.brierScore.toFixed(3) : '—'}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
            <p className="mt-3 text-xs text-zinc-500 dark:text-zinc-400">
              Preprocessing pipeline (median imputation for missing numeric values, mode imputation + one-hot encoding
              for categorical fields, and z-score standardization) is fit exclusively on each chronological training
              window. Excluded fields: Employee_ID, Snapshot_Date, Hire_Date, Exit_Date, Employment_Status,
              Attrition_Within_90_Days, Estimated_Replacement_Cost_CAD, and all protected attributes.
            </p>
          </div>
        )}
      </section>

      {/* What-If Scenario Simulator */}
      <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
        <div className="flex flex-wrap items-start justify-between gap-3 border-b border-zinc-100 pb-4 dark:border-zinc-800">
          <div className="flex items-start gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FFF0E5] text-[#FF6B00] dark:bg-[#FF6B00]/15">
              <Sliders className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[#171717] dark:text-white">
                Workforce Retention What-If Scenario Modeling
              </h2>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Adjust workplace levers across all {dataset.current.length} active employees. Scenarios reflect
                model-based associations, not guaranteed causal effects.
              </p>
            </div>
          </div>

          {hasWhatIfChanges && (
            <button
              type="button"
              onClick={() => setWhatIf(DEFAULT_WHAT_IF)}
              className="inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium text-[#FF6B00] hover:bg-[#FFF0E5] dark:hover:bg-zinc-800 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Scenario
            </button>
          )}
        </div>

        <div className="mt-5 grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* 5 Scenario Sliders */}
          <div className="space-y-4 lg:col-span-7">
            <div>
              <div className="mb-1 flex justify-between text-xs font-medium">
                <span className="text-zinc-700 dark:text-zinc-300">Annual Salary Adjustment</span>
                <span className="font-mono text-[#FF6B00] tabular-nums">+{whatIf.salaryIncreasePct}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={25}
                step={1}
                value={whatIf.salaryIncreasePct}
                onChange={(e) => setWhatIf({ ...whatIf, salaryIncreasePct: Number(e.target.value) })}
                className="forge-slider w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-medium">
                <span className="text-zinc-700 dark:text-zinc-300">Monthly Overtime Reduction</span>
                <span className="font-mono text-[#FF6B00] tabular-nums">-{whatIf.overtimeReductionPct}%</span>
              </div>
              <input
                type="range"
                min={0}
                max={100}
                step={5}
                value={whatIf.overtimeReductionPct}
                onChange={(e) => setWhatIf({ ...whatIf, overtimeReductionPct: Number(e.target.value) })}
                className="forge-slider w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-medium">
                <span className="text-zinc-700 dark:text-zinc-300">Job Satisfaction Improvement (capped at 5.0)</span>
                <span className="font-mono text-[#FF6B00] tabular-nums">+{whatIf.satisfactionBoost.toFixed(1)} pts</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.satisfactionBoost}
                onChange={(e) => setWhatIf({ ...whatIf, satisfactionBoost: Number(e.target.value) })}
                className="forge-slider w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-medium">
                <span className="text-zinc-700 dark:text-zinc-300">Workload Pressure Reduction (floored at 1.0)</span>
                <span className="font-mono text-[#FF6B00] tabular-nums">-{whatIf.workloadReduction.toFixed(1)} pts</span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.workloadReduction}
                onChange={(e) => setWhatIf({ ...whatIf, workloadReduction: Number(e.target.value) })}
                className="forge-slider w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex justify-between text-xs font-medium">
                <span className="text-zinc-700 dark:text-zinc-300">Management Support Improvement (capped at 5.0)</span>
                <span className="font-mono text-[#FF6B00] tabular-nums">
                  +{whatIf.managerSupportBoost.toFixed(1)} pts
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={whatIf.managerSupportBoost}
                onChange={(e) => setWhatIf({ ...whatIf, managerSupportBoost: Number(e.target.value) })}
                className="forge-slider w-full"
              />
            </div>
          </div>

          {/* Baseline vs Simulated Summary */}
          <div className="flex flex-col justify-between rounded-xl bg-[#F8F9FC] p-4 dark:bg-zinc-900/80 lg:col-span-5">
            <div>
              <p className="text-xs font-semibold text-zinc-500 dark:text-zinc-400">
                Model-Based Scenario Comparison (90-Day Horizon)
              </p>

              <div className="mt-3 grid grid-cols-2 gap-3">
                <div className="rounded-lg border border-zinc-200 bg-white p-3 dark:border-zinc-800 dark:bg-[#171717]">
                  <span className="text-xs text-zinc-500 dark:text-zinc-400">Baseline Exits</span>
                  <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
                    {baselineForecast.expected90.toFixed(1)}
                  </div>
                  <div className="mt-0.5 font-mono text-xs tabular-nums text-zinc-500">
                    {formatCAD(baselineForecast.totalReplacementExposure90CAD)}
                  </div>
                </div>

                <div className="rounded-lg border border-emerald-500/40 bg-white p-3 dark:border-emerald-500/30 dark:bg-[#171717]">
                  <span className="text-xs text-emerald-600 dark:text-emerald-400">Simulated Exits</span>
                  <div className="mt-1 font-mono text-2xl font-semibold tabular-nums text-emerald-600 dark:text-emerald-400">
                    {simulatedForecast.expected90.toFixed(1)}
                  </div>
                  <div className="mt-0.5 font-mono text-xs tabular-nums text-zinc-500">
                    {formatCAD(simulatedForecast.totalReplacementExposure90CAD)}
                  </div>
                </div>
              </div>

              <div className="mt-4 space-y-2 border-t border-zinc-200 pt-3 text-sm dark:border-zinc-800">
                <div className="flex items-center justify-between">
                  <span className="text-zinc-600 dark:text-zinc-300">Departure Change</span>
                  <span
                    className={`font-mono font-semibold tabular-nums ${
                      deltaDepartures < -0.05
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : deltaDepartures > 0.05
                        ? 'text-[#FF6B00]'
                        : 'text-zinc-500'
                    }`}
                  >
                    {deltaDepartures >= 0 ? '+' : ''}
                    {deltaDepartures.toFixed(1)} employees
                  </span>
                </div>
                <div className="flex items-center justify-between">
                  <span className="text-zinc-600 dark:text-zinc-300">Financial Exposure Change</span>
                  <span
                    className={`font-mono font-semibold tabular-nums ${
                      deltaExposureCAD < -1000
                        ? 'text-emerald-600 dark:text-emerald-400'
                        : deltaExposureCAD > 1000
                        ? 'text-[#FF6B00]'
                        : 'text-zinc-500'
                    }`}
                  >
                    {deltaExposureCAD >= 0 ? '+' : ''}
                    {formatCAD(deltaExposureCAD)}
                  </span>
                </div>
              </div>
            </div>

            <p className="mt-4 text-xs text-zinc-500 dark:text-zinc-400">
              Note: Counterfactual projections show shifts in logistic regression output under altered inputs and do not
              guarantee causal outcomes.
            </p>
          </div>
        </div>
      </section>

      {/* 3D Probability Surface + Key Factors */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717] xl:col-span-7">
          <div className="mb-3 flex flex-wrap items-start justify-between gap-3">
            <div>
              <h3 className="text-base font-semibold text-[#171717] dark:text-white">
                Attrition Probability Surface: Overtime vs. Job Satisfaction
              </h3>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Model inference across representative profile ({representativeProfile.Job_Role},{' '}
                {representativeProfile.Department}, {formatCAD(representativeProfile.Annual_Salary_CAD)})
              </p>
            </div>

            <div className="inline-flex rounded-lg bg-[#F8F9FC] p-1 dark:bg-zinc-900">
              <button
                type="button"
                onClick={() => setSurfaceViewMode('3d')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  surfaceViewMode === '3d'
                    ? 'bg-white text-[#FF6B00] shadow-sm dark:bg-zinc-800'
                    : 'text-zinc-600 hover:text-[#171717] dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                <Cuboid className="h-3.5 w-3.5" />
                3D Surface
              </button>
              <button
                type="button"
                onClick={() => setSurfaceViewMode('2d')}
                className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap shrink-0 ${
                  surfaceViewMode === '2d'
                    ? 'bg-white text-[#FF6B00] shadow-sm dark:bg-zinc-800'
                    : 'text-zinc-600 hover:text-[#171717] dark:text-zinc-400 dark:hover:text-zinc-200'
                }`}
              >
                <Grid className="h-3.5 w-3.5" />
                2D Contour
              </button>
            </div>
          </div>

          <PlotlyChart data={surfaceData} layout={surfaceLayout} style={{ height: 420 }} />
        </section>

        <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717] xl:col-span-5">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Key Factors Associated with Attrition
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Top standardized coefficients from 90-day logistic classifier (orange increases risk, emerald reduces)
            </p>
          </div>
          <PlotlyChart data={factorsData} layout={factorsLayout} style={{ height: 420 }} />
        </section>
      </div>

      {/* Forecasted Departmental Attrition & Financial Exposure */}
      <section className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
        <div className="mb-4">
          <h3 className="text-base font-semibold text-[#171717] dark:text-white">
            Forecasted Departmental Attrition &amp; Replacement Cost Exposure (90 Days)
          </h3>
          <p className="text-xs text-zinc-500 dark:text-zinc-400">
            Summed predicted resignation probabilities and expected CAD replacement exposure across current workforce
          </p>
        </div>

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="xl:col-span-6">
            <PlotlyChart data={deptChartData} layout={deptChartLayout} style={{ height: 320 }} />
          </div>

          <div className="overflow-x-auto xl:col-span-6">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th className="py-2 pr-2 font-medium">Department</th>
                  <th className="py-2 pr-2 text-right font-medium">Active</th>
                  <th className="py-2 pr-2 text-right font-medium">Base Exits</th>
                  <th className="py-2 pr-2 text-right font-medium">Base Exposure</th>
                  {hasWhatIfChanges && (
                    <>
                      <th className="py-2 pr-2 text-right font-medium text-emerald-600 dark:text-emerald-400">
                        Sim. Exits
                      </th>
                      <th className="py-2 text-right font-medium text-emerald-600 dark:text-emerald-400">
                        Sim. Exposure
                      </th>
                    </>
                  )}
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/70">
                {deptForecast.map((row) => (
                  <tr key={row.department} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/40">
                    <td className="py-2.5 pr-2 font-medium text-[#171717] dark:text-zinc-100">
                      {row.department}
                    </td>
                    <td className="py-2.5 pr-2 text-right font-mono tabular-nums text-zinc-600 dark:text-zinc-300">
                      {row.headcount}
                    </td>
                    <td className="py-2.5 pr-2 text-right font-mono font-medium tabular-nums text-[#FF6B00]">
                      {row.baseExpected90.toFixed(1)}
                    </td>
                    <td className="py-2.5 pr-2 text-right font-mono tabular-nums text-[#171717] dark:text-zinc-100">
                      {formatCAD(row.baseExposureCAD)}
                    </td>
                    {hasWhatIfChanges && (
                      <>
                        <td className="py-2.5 pr-2 text-right font-mono font-medium tabular-nums text-emerald-600 dark:text-emerald-400">
                          {row.simExpected90.toFixed(1)}
                        </td>
                        <td className="py-2.5 text-right font-mono tabular-nums text-emerald-600 dark:text-emerald-400">
                          {formatCAD(row.simExposureCAD)}
                        </td>
                      </>
                    )}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </section>
    </div>
  );
};
