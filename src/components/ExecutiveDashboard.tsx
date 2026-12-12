import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  AlertCircle,
  Brain,
  Clock,
  DollarSign,
  Filter,
  RefreshCw,
  RotateCcw,
  Smile,
  TrendingDown,
  UserMinus,
  Users,
} from 'lucide-react';
import type { Data, Layout } from 'plotly.js';
import { DashboardFilters, ParsedDataset } from '../types/workforce';
import { TrainedEnsemble } from '../ml/logisticModel';
import { computeDashboardAnalytics } from '../data/analytics';
import { PlotlyChart } from './PlotlyChart';

interface ExecutiveDashboardProps {
  dataset: ParsedDataset;
  ensemble: TrainedEnsemble;
  filters: DashboardFilters;
  onFiltersChange: (next: DashboardFilters) => void;
  isDark: boolean;
}

interface ExecutiveAISummary {
  headline: string;
  keyFindings: string[];
  retentionRecommendations: string[];
  methodologyNote: string;
}

const CHART_COLORS = {
  orange: '#FF6B00',
  vibrantOrange: '#FF8C42',
  softOrange: '#FFF0E5',
  emerald: '#10B981',
  purple: '#8B5CF6',
  cyan: '#06B6D4',
  amber: '#F59E0B',
  charcoal: '#171717',
};

function formatCAD(val: number): string {
  return new Intl.NumberFormat('en-CA', {
    style: 'currency',
    currency: 'CAD',
    maximumFractionDigits: 0,
  }).format(val);
}

export const ExecutiveDashboard: React.FC<ExecutiveDashboardProps> = ({
  dataset,
  ensemble,
  filters,
  onFiltersChange,
  isDark,
}) => {
  const analytics = useMemo(
    () => computeDashboardAnalytics(dataset, filters, ensemble),
    [dataset, filters, ensemble]
  );

  const [aiSummary, setAiSummary] = useState<ExecutiveAISummary | null>(null);
  const [aiLoading, setAiLoading] = useState(false);
  const [aiError, setAiError] = useState<string | null>(null);

  const hasActiveFilters =
    filters.department !== 'All' ||
    filters.jobRole !== 'All' ||
    filters.workLocation !== 'All' ||
    filters.shiftPattern !== 'All';

  const fetchExecutiveSummary = useCallback(async () => {
    setAiLoading(true);
    setAiError(null);
    try {
      const payload = {
        referenceDate: dataset.referenceDate,
        filters,
        kpis: {
          activeEmployees: analytics.activeCount,
          recentResignationsLastMonth: analytics.recentResignationsCount,
          historicalEligibleRecords: analytics.historicalEligibleCount,
          historical90DayAttritionRatePct: analytics.historicalAttritionRate90d,
          avgCurrentSatisfactionOutOf5: analytics.avgSatisfactionCurrent,
          avgCurrentMonthlyOvertimeHrs: analytics.avgOvertimeCurrent,
          expectedDeparturesNext90Days: analytics.expectedDepartures90d,
          expectedDepartures90CI: analytics.expectedDepartures90CI,
          estimatedReplacementExposure90dCAD: analytics.estimatedReplacementCost90dCAD,
        },
        topRiskDepartments: analytics.attritionByDepartment.slice(0, 4),
        satisfactionBreakdown: analytics.satisfactionVsAttrition,
        overtimeBreakdown: analytics.overtimeWorkload,
        retentionFactorGaps: analytics.retentionFactors,
        attritionCorrelations: analytics.correlationMatrix.labels.map((lbl, idx) => ({
          variable: lbl,
          pearsonRWithAttrition: analytics.correlationMatrix.matrix[0]?.[idx] ?? 0,
        })),
      };

      const res = await fetch('/api/insights/executive', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const json = await res.json();
      if (!res.ok) {
        throw new Error(json?.error || `Request failed (${res.status})`);
      }
      setAiSummary(json as ExecutiveAISummary);
    } catch (err: unknown) {
      setAiError(err instanceof Error ? err.message : 'Unable to generate AI executive summary.');
    } finally {
      setAiLoading(false);
    }
  }, [analytics, dataset.referenceDate, filters]);

  useEffect(() => {
    fetchExecutiveSummary();
  }, [fetchExecutiveSummary]);

  const axisColor = isDark ? '#A1A1AA' : '#52525B';
  const gridColor = isDark ? 'rgba(255,255,255,0.08)' : 'rgba(23,23,23,0.07)';
  const fontColor = isDark ? '#E4E4E7' : '#171717';

  const baseLayout: Partial<Layout> = useMemo(
    () => ({
      font: { family: 'Plus Jakarta Sans, sans-serif', color: fontColor, size: 12 },
      margin: { t: 24, r: 20, b: 44, l: 52 },
      hoverlabel: {
        bgcolor: isDark ? '#1F1F23' : '#171717',
        bordercolor: CHART_COLORS.orange,
        font: { color: '#FFFFFF', size: 12 },
      },
      legend: {
        orientation: 'h',
        y: -0.22,
        x: 0,
        font: { size: 11, color: axisColor },
      },
    }),
    [axisColor, fontColor, isDark]
  );

  // 1. Historical Attrition Trends (Quarterly Cohorts)
  const trendsData: Data[] = useMemo(
    () => [
      {
        x: analytics.historicalTrends.map((d) => d.period),
        y: analytics.historicalTrends.map((d) => d.observations),
        type: 'bar',
        name: 'Snapshot Observations',
        marker: { color: isDark ? 'rgba(255, 140, 66, 0.32)' : 'rgba(23, 23, 23, 0.14)' },
        yaxis: 'y',
        hovertemplate: '%{x}<br>Cohort Observations: %{y}<extra></extra>',
      },
      {
        x: analytics.historicalTrends.map((d) => d.period),
        y: analytics.historicalTrends.map((d) => d.attritionRatePct),
        type: 'scatter',
        mode: 'lines+markers',
        name: '90-Day Attrition Rate (%)',
        line: { color: CHART_COLORS.orange, width: 3 },
        marker: { color: CHART_COLORS.orange, size: 7 },
        yaxis: 'y2',
        hovertemplate: '%{x}<br>90d Attrition Rate: %{y:.1f}%<extra></extra>',
      },
    ],
    [analytics.historicalTrends, isDark]
  );

  const trendsLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 20, r: 48, b: 56, l: 48 },
      xaxis: { tickfont: { color: axisColor, size: 11 }, gridcolor: 'transparent' },
      yaxis: {
        title: { text: 'Cohort Size', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
      },
      yaxis2: {
        title: { text: 'Attrition %', font: { size: 11, color: CHART_COLORS.orange } },
        tickfont: { color: CHART_COLORS.orange },
        overlaying: 'y',
        side: 'right',
        rangemode: 'tozero',
        gridcolor: 'transparent',
      },
    }),
    [axisColor, baseLayout, gridColor]
  );

  // 2. Attrition Rate by Department
  const deptAttritionSorted = useMemo(
    () => [...analytics.attritionByDepartment].reverse(),
    [analytics.attritionByDepartment]
  );
  const deptData: Data[] = useMemo(
    () => [
      {
        y: deptAttritionSorted.map((d) => d.department),
        x: deptAttritionSorted.map((d) => d.attritionRatePct),
        type: 'bar',
        orientation: 'h',
        marker: {
          color: deptAttritionSorted.map((d, idx) =>
            idx >= deptAttritionSorted.length - 2 ? CHART_COLORS.orange : CHART_COLORS.vibrantOrange
          ),
        },
        text: deptAttritionSorted.map((d) => `${d.attritionRatePct.toFixed(1)}%`),
        textposition: 'outside',
        textfont: { color: fontColor, size: 11 },
        customdata: deptAttritionSorted.map((d) => [d.resignations, d.observations]),
        hovertemplate:
          '<b>%{y}</b><br>90d Attrition Rate: %{x:.1f}%<br>Resignations: %{customdata[0]} / %{customdata[1]} records<extra></extra>',
      },
    ],
    [deptAttritionSorted, fontColor]
  );

  const deptLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 16, r: 44, b: 36, l: 120 },
      xaxis: {
        title: { text: '90-Day Attrition Rate (%)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
        range: [0, Math.max(35, ...deptAttritionSorted.map((d) => d.attritionRatePct + 6))],
      },
      yaxis: { tickfont: { color: fontColor, size: 11 }, gridcolor: 'transparent' },
      showlegend: false,
    }),
    [axisColor, baseLayout, deptAttritionSorted, fontColor, gridColor]
  );

  // 3. Job Satisfaction vs Historical Attrition
  const satData: Data[] = useMemo(
    () => [
      {
        x: analytics.satisfactionVsAttrition.map((d) => d.score),
        y: analytics.satisfactionVsAttrition.map((d) => d.attritionRatePct),
        type: 'bar',
        name: '90d Attrition Rate (%)',
        marker: {
          color: [
            CHART_COLORS.orange,
            CHART_COLORS.vibrantOrange,
            CHART_COLORS.amber,
            CHART_COLORS.cyan,
            CHART_COLORS.emerald,
          ],
        },
        text: analytics.satisfactionVsAttrition.map((d) => `${d.attritionRatePct.toFixed(1)}%`),
        textposition: 'outside',
        customdata: analytics.satisfactionVsAttrition.map((d) => [d.resignations, d.observations]),
        hovertemplate:
          '<b>%{x}</b><br>Attrition Rate: %{y:.1f}%<br>Exits: %{customdata[0]} of %{customdata[1]}<extra></extra>',
      },
    ],
    [analytics.satisfactionVsAttrition]
  );

  const satLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 22, r: 20, b: 38, l: 48 },
      xaxis: { tickfont: { color: axisColor }, gridcolor: 'transparent' },
      yaxis: {
        title: { text: '90d Attrition Rate (%)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
        range: [0, Math.max(40, ...analytics.satisfactionVsAttrition.map((d) => d.attritionRatePct + 8))],
      },
      showlegend: false,
    }),
    [analytics.satisfactionVsAttrition, axisColor, baseLayout, gridColor]
  );

  // 4. Overtime and Workload Analysis
  const otData: Data[] = useMemo(
    () => [
      {
        x: analytics.overtimeWorkload.map((d) => d.bucket),
        y: analytics.overtimeWorkload.map((d) => d.attritionRatePct),
        type: 'bar',
        name: '90d Attrition Rate (%)',
        marker: { color: CHART_COLORS.purple },
        yaxis: 'y',
        hovertemplate: '%{x}<br>Attrition Rate: %{y:.1f}%<extra></extra>',
      },
      {
        x: analytics.overtimeWorkload.map((d) => d.bucket),
        y: analytics.overtimeWorkload.map((d) => d.avgWorkload),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Avg Workload Score (1–5)',
        line: { color: CHART_COLORS.cyan, width: 3 },
        marker: { color: CHART_COLORS.cyan, size: 8 },
        yaxis: 'y2',
        hovertemplate: '%{x}<br>Avg Workload: %{y:.2f} / 5<extra></extra>',
      },
    ],
    [analytics.overtimeWorkload]
  );

  const otLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 20, r: 48, b: 56, l: 48 },
      xaxis: { tickfont: { color: axisColor }, gridcolor: 'transparent' },
      yaxis: {
        title: { text: 'Attrition Rate (%)', font: { size: 11, color: CHART_COLORS.purple } },
        tickfont: { color: CHART_COLORS.purple },
        gridcolor: gridColor,
        rangemode: 'tozero',
      },
      yaxis2: {
        title: { text: 'Workload (1–5)', font: { size: 11, color: CHART_COLORS.cyan } },
        tickfont: { color: CHART_COLORS.cyan },
        overlaying: 'y',
        side: 'right',
        range: [1, 5],
        gridcolor: 'transparent',
      },
    }),
    [axisColor, baseLayout, gridColor]
  );

  // 5. Employee Retention Factors (Retained vs Resigned)
  const retentionData: Data[] = useMemo(
    () => [
      {
        x: analytics.retentionFactors.map((d) => d.retainedAvg),
        y: analytics.retentionFactors.map((d) => d.metric),
        type: 'bar',
        orientation: 'h',
        name: 'Retained (Active at Follow-Up)',
        marker: { color: CHART_COLORS.emerald },
        hovertemplate: '%{y}<br>Retained Avg: %{x:.2f}<extra></extra>',
      },
      {
        x: analytics.retentionFactors.map((d) => d.resignedAvg),
        y: analytics.retentionFactors.map((d) => d.metric),
        type: 'bar',
        orientation: 'h',
        name: 'Resigned within 90d',
        marker: { color: CHART_COLORS.orange },
        hovertemplate: '%{y}<br>Resigned Avg: %{x:.2f}<extra></extra>',
      },
    ],
    [analytics.retentionFactors]
  );

  const retentionLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      barmode: 'group',
      margin: { t: 16, r: 20, b: 54, l: 155 },
      xaxis: {
        title: { text: 'Mean Score (1–5 Scale)', font: { size: 11, color: axisColor } },
        tickfont: { color: axisColor },
        gridcolor: gridColor,
        range: [0, 5.2],
      },
      yaxis: { tickfont: { color: fontColor, size: 11 }, gridcolor: 'transparent' },
    }),
    [axisColor, baseLayout, fontColor, gridColor]
  );

  // 6. Departmental Workforce Distribution (Current Active Headcount)
  const distColors = [
    CHART_COLORS.orange,
    CHART_COLORS.cyan,
    CHART_COLORS.emerald,
    CHART_COLORS.purple,
    CHART_COLORS.amber,
    CHART_COLORS.vibrantOrange,
    '#3B82F6',
    '#EC4899',
  ];
  const distData: Data[] = useMemo(
    () => [
      {
        labels: analytics.departmentalWorkforce.map((d) => d.department),
        values: analytics.departmentalWorkforce.map((d) => d.activeEmployees),
        type: 'pie',
        hole: 0.56,
        marker: {
          colors: analytics.departmentalWorkforce.map((_, idx) => distColors[idx % distColors.length]),
          line: { color: isDark ? '#171717' : '#FFFFFF', width: 2 },
        },
        textinfo: 'percent',
        textfont: { size: 11, color: '#FFFFFF' },
        customdata: analytics.departmentalWorkforce.map((d) => [formatCAD(d.avgSalaryCAD), d.avgOvertime]),
        hovertemplate:
          '<b>%{label}</b><br>Active Employees: %{value} (%{percent})<br>Avg Salary: %{customdata[0]}<br>Avg Overtime: %{customdata[1]} hrs<extra></extra>',
      },
    ],
    [analytics.departmentalWorkforce, isDark]
  );

  const distLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 12, r: 12, b: 12, l: 12 },
      legend: {
        orientation: 'v',
        x: 1.02,
        y: 0.5,
        font: { size: 11, color: axisColor },
      },
      annotations: [
        {
          text: `<b>${analytics.activeCount}</b><br>Active`,
          showarrow: false,
          font: { size: 14, color: fontColor, family: 'Outfit, sans-serif' },
        },
      ],
    }),
    [analytics.activeCount, axisColor, baseLayout, fontColor]
  );

  // 7. Correlation Heat Map
  const corrLabels = analytics.correlationMatrix.labels;
  const corrZ = analytics.correlationMatrix.matrix;
  const corrData: Data[] = useMemo(
    () => [
      {
        z: corrZ,
        x: corrLabels,
        y: corrLabels,
        type: 'heatmap',
        zmin: -1,
        zmax: 1,
        colorscale: [
          [0, '#06B6D4'],
          [0.5, isDark ? '#27272A' : '#F4F4F5'],
          [1, '#FF6B00'],
        ],
        text: corrZ.map((row) => row.map((v) => v.toFixed(2))) as unknown as string[],
        texttemplate: '%{text}',
        textfont: { size: 11, color: fontColor },
        hovertemplate: '%{y} × %{x}<br>Pearson r: %{z:.2f}<extra></extra>',
      },
    ],
    [corrLabels, corrZ, fontColor, isDark]
  );

  const corrLayout: Partial<Layout> = useMemo(
    () => ({
      ...baseLayout,
      margin: { t: 16, r: 24, b: 84, l: 110 },
      xaxis: { tickfont: { color: axisColor, size: 11 }, tickangle: -28 },
      yaxis: { tickfont: { color: axisColor, size: 11 }, autorange: 'reversed' },
    }),
    [axisColor, baseLayout]
  );

  return (
    <div className="space-y-6">
      {/* Page Title & Context Strip */}
      <div className="flex flex-col gap-3 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium tracking-wide text-[#FF6B00]">
            Forge Oil and Gas · Calgary, Alberta · Snapshot {dataset.referenceDate}
          </p>
          <h1 className="mt-1 text-2xl font-semibold tracking-tight text-[#171717] dark:text-zinc-50 sm:text-3xl">
            Executive Workforce Dashboard
          </h1>
        </div>
        <p className="max-w-xl text-sm text-zinc-600 dark:text-zinc-400">
          Descriptive and diagnostic intelligence separating {dataset.historical.length} historical cohorts,{' '}
          {dataset.current.length} active employees, and {dataset.recentExits.length} recent exits.
        </p>
      </div>

      {/* Filter Bar */}
      <section className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
        <div className="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-zinc-100 dark:border-zinc-800/80">
          <div className="flex items-center gap-2 text-sm font-medium text-[#171717] dark:text-zinc-200">
            <Filter className="h-4 w-4 text-[#FF6B00]" />
            <span>Workforce Segment Filters</span>
          </div>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={() =>
                onFiltersChange({
                  department: 'All',
                  jobRole: 'All',
                  workLocation: 'All',
                  shiftPattern: 'All',
                })
              }
              className="inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium text-[#FF6B00] hover:bg-[#FFF0E5] dark:hover:bg-zinc-800 transition-colors whitespace-nowrap shrink-0"
            >
              <RotateCcw className="h-3.5 w-3.5" />
              Reset Filters
            </button>
          )}
        </div>

        <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {[
            {
              label: 'Department',
              key: 'department' as const,
              options: dataset.departments,
            },
            {
              label: 'Job Role',
              key: 'jobRole' as const,
              options: dataset.jobRoles,
            },
            {
              label: 'Work Location',
              key: 'workLocation' as const,
              options: dataset.workLocations,
            },
            {
              label: 'Shift Pattern',
              key: 'shiftPattern' as const,
              options: dataset.shiftPatterns,
            },
          ].map((f) => (
            <label key={f.key} className="block">
              <span className="mb-1 block text-xs font-medium text-zinc-500 dark:text-zinc-400">
                {f.label}
              </span>
              <select
                value={filters[f.key]}
                onChange={(e) =>
                  onFiltersChange({
                    ...filters,
                    [f.key]: e.target.value,
                  })
                }
                className="w-full rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-2 text-sm text-[#171717] outline-none focus:border-[#FF6B00] focus:ring-2 focus:ring-[#FF6B00]/20 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-100"
              >
                <option value="All">All {f.label}s</option>
                {f.options.map((opt) => (
                  <option key={opt} value={opt}>
                    {opt}
                  </option>
                ))}
              </select>
            </label>
          ))}
        </div>
      </section>

      {/* 7 Executive KPI Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Active Employees</span>
            <Users className="h-4 w-4 text-[#FF6B00]" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {analytics.activeCount}
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">Current snapshot</p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Recent Exits</span>
            <UserMinus className="h-4 w-4 text-[#FF6B00]" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#FF6B00]">
            {analytics.recentResignationsCount}
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">Voluntary last month</p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Hist. 90d Attrition</span>
            <TrendingDown className="h-4 w-4 text-amber-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {analytics.historicalAttritionRate90d.toFixed(1)}%
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
            {analytics.historicalResignationsCount} of {analytics.historicalEligibleCount} eligible
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Avg Satisfaction</span>
            <Smile className="h-4 w-4 text-emerald-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {analytics.avgSatisfactionCurrent.toFixed(2)}
            <span className="text-sm font-normal text-zinc-400"> / 5</span>
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">Current workforce</p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Avg Monthly OT</span>
            <Clock className="h-4 w-4 text-cyan-500" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {analytics.avgOvertimeCurrent.toFixed(1)}
            <span className="text-sm font-normal text-zinc-400"> hrs</span>
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">Last 30 days</p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Expected 90d Exits</span>
            <TrendingDown className="h-4 w-4 text-[#FF6B00]" />
          </div>
          <div className="mt-2 font-mono text-2xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {analytics.expectedDepartures90d.toFixed(1)}
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400 tabular-nums">
            95% range: {analytics.expectedDepartures90CI[0].toFixed(1)}–{analytics.expectedDepartures90CI[1].toFixed(1)}
          </p>
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-4 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="flex items-center justify-between text-xs font-medium text-zinc-500 dark:text-zinc-400">
            <span>Est. Replacement Cost</span>
            <DollarSign className="h-4 w-4 text-purple-500" />
          </div>
          <div className="mt-2 font-mono text-xl font-semibold tabular-nums text-[#171717] dark:text-white">
            {formatCAD(analytics.estimatedReplacementCost90dCAD)}
          </div>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">90-day expected CAD</p>
        </div>
      </section>

      {/* AI Executive Summary */}
      <section className="rounded-xl border border-[#FF6B00]/25 bg-white p-5 dark:border-[#FF6B00]/30 dark:bg-[#171717]">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#FFF0E5] text-[#FF6B00] dark:bg-[#FF6B00]/15">
              <Brain className="h-4 w-4" />
            </div>
            <div>
              <h2 className="text-base font-semibold text-[#171717] dark:text-white">
                AI Executive Workforce Summary
              </h2>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Synthesizes current filtered metrics while distinguishing statistical association from causation
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={fetchExecutiveSummary}
            disabled={aiLoading}
            className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-1.5 text-xs font-medium text-[#171717] hover:border-[#FF6B00] hover:text-[#FF6B00] disabled:opacity-50 dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${aiLoading ? 'animate-spin' : ''}`} />
            {aiLoading ? 'Analyzing...' : 'Refresh Summary'}
          </button>
        </div>

        <div className="mt-4">
          {aiLoading && !aiSummary && (
            <div className="space-y-2.5 animate-pulse">
              <div className="h-4 w-3/4 rounded bg-zinc-200 dark:bg-zinc-800" />
              <div className="h-3.5 w-full rounded bg-zinc-100 dark:bg-zinc-800/70" />
              <div className="h-3.5 w-5/6 rounded bg-zinc-100 dark:bg-zinc-800/70" />
            </div>
          )}

          {aiError && (
            <div className="flex items-start gap-2.5 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/30 dark:text-amber-200">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400" />
              <div>
                <p className="font-medium">AI Summary Unavailable</p>
                <p className="mt-0.5 text-xs opacity-90">{aiError}</p>
              </div>
            </div>
          )}

          {aiSummary && !aiError && (
            <div className="space-y-4">
              <p className="text-sm font-medium text-[#171717] dark:text-zinc-100">{aiSummary.headline}</p>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                <div className="rounded-lg bg-[#F8F9FC] p-3.5 dark:bg-zinc-900/70">
                  <h3 className="text-xs font-semibold text-zinc-700 dark:text-zinc-300">
                    Key Analytical Findings
                  </h3>
                  <ul className="mt-2 space-y-1.5 text-sm text-zinc-600 dark:text-zinc-300">
                    {aiSummary.keyFindings.map((item, idx) => (
                      <li key={idx} className="flex gap-2">
                        <span className="font-mono text-xs text-[#FF6B00] mt-0.5">0{idx + 1}</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                <div className="rounded-lg bg-[#FFF0E5]/60 p-3.5 dark:bg-[#FF6B00]/10">
                  <h3 className="text-xs font-semibold text-[#171717] dark:text-orange-200">
                    Supportive Workforce Recommendations
                  </h3>
                  <ul className="mt-2 space-y-1.5 text-sm text-zinc-700 dark:text-zinc-200">
                    {aiSummary.retentionRecommendations.map((item, idx) => (
                      <li key={idx} className="flex gap-2">
                        <span className="font-mono text-xs text-[#FF6B00] mt-0.5">→</span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ul>
                </div>
              </div>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">{aiSummary.methodologyNote}</p>
            </div>
          )}
        </div>
      </section>

      {/* Primary Charts Grid */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2 flex items-start justify-between gap-2">
            <div>
              <h3 className="text-base font-semibold text-[#171717] dark:text-white">
                Historical Employee Attrition Trends
              </h3>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Quarterly historical snapshot cohorts and 90-day exit rates (cohort sizes, not monthly headcounts)
              </p>
            </div>
          </div>
          {analytics.historicalTrends.length > 0 ? (
            <PlotlyChart data={trendsData} layout={trendsLayout} style={{ height: 300 }} />
          ) : (
            <div className="flex h-[300px] items-center justify-center text-sm text-zinc-500">
              No historical records match the active filters.
            </div>
          )}
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Historical Attrition Rate by Department
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              90-day voluntary resignation share across eligible historical cohorts
            </p>
          </div>
          {analytics.attritionByDepartment.length > 0 ? (
            <PlotlyChart data={deptData} layout={deptLayout} style={{ height: 300 }} />
          ) : (
            <div className="flex h-[300px] items-center justify-center text-sm text-zinc-500">
              No departmental records match the active filters.
            </div>
          )}
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Job Satisfaction vs. Historical Attrition
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Observed 90-day resignation rate across job satisfaction levels (1 = Low, 5 = High)
            </p>
          </div>
          <PlotlyChart data={satData} layout={satLayout} style={{ height: 290 }} />
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Overtime &amp; Workload Analysis
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Monthly overtime brackets compared with mean workload pressure and 90-day attrition
            </p>
          </div>
          <PlotlyChart data={otData} layout={otLayout} style={{ height: 290 }} />
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Employee Retention Factors
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Mean workplace ratings comparing retained cohorts versus employees who resigned within 90 days
            </p>
          </div>
          <PlotlyChart data={retentionData} layout={retentionLayout} style={{ height: 300 }} />
        </div>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Departmental Workforce Distribution
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Active employee composition as of {dataset.referenceDate} ({analytics.activeCount} employees)
            </p>
          </div>
          {analytics.departmentalWorkforce.length > 0 ? (
            <PlotlyChart data={distData} layout={distLayout} style={{ height: 300 }} />
          ) : (
            <div className="flex h-[300px] items-center justify-center text-sm text-zinc-500">
              No active employees match the active filters.
            </div>
          )}
        </div>
      </div>

      {/* Correlation Heat Map + Recent Exits */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="xl:col-span-7 rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-2">
            <h3 className="text-base font-semibold text-[#171717] dark:text-white">
              Workforce Variable Correlation Heat Map
            </h3>
            <p className="text-xs text-zinc-500 dark:text-zinc-400">
              Pearson correlation (r) across eligible historical records — statistical association only, not causal proof
            </p>
          </div>
          <PlotlyChart data={corrData} layout={corrLayout} style={{ height: 360 }} />
        </div>

        <div className="xl:col-span-5 rounded-xl border border-zinc-200 bg-white p-5 dark:border-zinc-800 dark:bg-[#171717]">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h3 className="text-base font-semibold text-[#171717] dark:text-white">
                Recent Exits Cohort
              </h3>
              <p className="text-xs text-zinc-500 dark:text-zinc-400">
                Voluntary resignations in the final reporting month (kept separate from active headcount)
              </p>
            </div>
            <span className="font-mono text-xs font-semibold text-[#FF6B00] tabular-nums">
              {dataset.recentExits.length} records
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-zinc-200 text-zinc-500 dark:border-zinc-800 dark:text-zinc-400">
                  <th className="py-2 pr-2 font-medium">ID</th>
                  <th className="py-2 pr-2 font-medium">Role &amp; Dept</th>
                  <th className="py-2 pr-2 font-medium">Exit Date</th>
                  <th className="py-2 text-right font-medium">Repl. Cost</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-zinc-100 dark:divide-zinc-800/80">
                {dataset.recentExits.map((ex) => (
                  <tr key={ex.Employee_ID} className="hover:bg-zinc-50 dark:hover:bg-zinc-900/50">
                    <td className="py-2.5 pr-2 font-mono font-medium text-[#171717] dark:text-zinc-100">
                      {ex.Employee_ID}
                    </td>
                    <td className="py-2.5 pr-2">
                      <div className="font-medium text-[#171717] dark:text-zinc-100">{ex.Job_Role}</div>
                      <div className="text-zinc-500 dark:text-zinc-400">
                        {ex.Department} · {ex.Work_Location}
                      </div>
                    </td>
                    <td className="py-2.5 pr-2 font-mono tabular-nums text-zinc-600 dark:text-zinc-300">
                      {ex.Exit_Date}
                    </td>
                    <td className="py-2.5 text-right font-mono tabular-nums text-[#FF6B00]">
                      {formatCAD(ex.Estimated_Replacement_Cost_CAD ?? 0)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="mt-4 rounded-lg bg-[#F8F9FC] p-3 text-xs text-zinc-600 dark:bg-zinc-900/80 dark:text-zinc-400">
            Recent exit context: These {dataset.recentExits.length} departures occurred in November 2026 across{' '}
            {Array.from(new Set(dataset.recentExits.map((e) => e.Department))).join(' and ')}, representing{' '}
            <span className="font-mono font-medium text-[#171717] dark:text-zinc-200 tabular-nums">
              {formatCAD(
                dataset.recentExits.reduce((sum, e) => sum + (e.Estimated_Replacement_Cost_CAD ?? 0), 0)
              )}
            </span>{' '}
            in immediate replacement costs.
          </div>
        </div>
      </div>
    </div>
  );
};
