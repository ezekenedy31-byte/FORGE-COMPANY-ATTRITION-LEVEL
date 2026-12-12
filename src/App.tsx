import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  ChevronLeft,
  ChevronRight,
  Flame,
  LineChart,
  Menu,
  Moon,
  RefreshCw,
  SlidersHorizontal,
  Sun,
  Upload,
  X,
} from 'lucide-react';
import { DashboardFilters, ParsedDataset } from './types/workforce';
import { fetchDefaultDataset, parseWorkforceCSV } from './data/csvLoader';
import { TrainedEnsemble, trainAttritionEnsemble } from './ml/logisticModel';
import { ExecutiveDashboard } from './components/ExecutiveDashboard';
import { PredictiveAnalytics } from './components/PredictiveAnalytics';
import { AttritionSimulator } from './components/AttritionSimulator';

type NavTab = 'executive' | 'predictive' | 'simulator';

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'executive', label: 'Executive Dashboard', icon: BarChart3 },
  { id: 'predictive', label: 'Predictive Analytics', icon: LineChart },
  { id: 'simulator', label: 'Employee Attrition Simulator', icon: SlidersHorizontal },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('executive');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Light mode default, persisted in localStorage
  const [isDark, setIsDark] = useState<boolean>(() => {
    try {
      return localStorage.getItem('forge-theme') === 'dark';
    } catch {
      return false;
    }
  });

  useEffect(() => {
    const root = document.documentElement;
    if (isDark) {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
    try {
      localStorage.setItem('forge-theme', isDark ? 'dark' : 'light');
    } catch {
      // Ignore storage failures in restricted frames
    }
  }, [isDark]);

  const [dataset, setDataset] = useState<ParsedDataset | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [uploadNotice, setUploadNotice] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [filters, setFilters] = useState<DashboardFilters>({
    department: 'All',
    jobRole: 'All',
    workLocation: 'All',
    shiftPattern: 'All',
  });

  const loadDefaultData = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    setUploadNotice(null);
    try {
      const parsed = await fetchDefaultDataset();
      setDataset(parsed);
      setFilters({
        department: 'All',
        jobRole: 'All',
        workLocation: 'All',
        shiftPattern: 'All',
      });
    } catch (err: unknown) {
      setLoadError(err instanceof Error ? err.message : 'Unable to load workforce dataset.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadDefaultData();
  }, [loadDefaultData]);

  const ensemble: TrainedEnsemble | null = useMemo(() => {
    if (!dataset) return null;
    return trainAttritionEnsemble(dataset.historical, dataset.referenceDate);
  }, [dataset]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;

    try {
      const text = await file.text();
      const parsed = parseWorkforceCSV(text, file.name);
      setDataset(parsed);
      setLoadError(null);
      setUploadNotice(
        `Loaded ${file.name} (${parsed.historical.length} historical, ${parsed.current.length} current, ${parsed.recentExits.length} recent exits).`
      );
      setFilters({
        department: 'All',
        jobRole: 'All',
        workLocation: 'All',
        shiftPattern: 'All',
      });
    } catch (err: unknown) {
      setLoadError(err instanceof Error ? err.message : 'Uploaded CSV failed schema validation.');
    }
  };

  const activeNavTitle = NAV_ITEMS.find((n) => n.id === activeTab)?.label ?? 'Executive Dashboard';

  return (
    <div className="min-h-screen bg-[#F8F9FC] text-[#171717] transition-colors duration-200 dark:bg-[#101012] dark:text-zinc-100">
      {/* Mobile Sidebar Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/50 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Collapsible Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex flex-col border-r border-zinc-200 bg-white transition-all duration-200 dark:border-zinc-800 dark:bg-[#171717] ${
          sidebarCollapsed ? 'lg:w-[76px]' : 'lg:w-[264px]'
        } ${mobileMenuOpen ? 'w-[264px] translate-x-0' : '-translate-x-full lg:translate-x-0'}`}
      >
        {/* Brand Block */}
        <div className="flex h-16 items-center justify-between border-b border-zinc-200 px-4 dark:border-zinc-800">
          <div className="flex items-center gap-3 overflow-hidden">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-[#FF6B00] text-white">
              <Flame className="h-5 w-5" />
            </div>
            {!sidebarCollapsed && (
              <div className="min-w-0">
                <div className="truncate font-display text-sm font-bold tracking-tight text-[#171717] dark:text-white">
                  Forge Oil &amp; Gas
                </div>
                <div className="truncate text-[11px] text-zinc-500 dark:text-zinc-400">
                  Workforce Intelligence
                </div>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="rounded-lg p-1.5 text-zinc-500 hover:bg-zinc-100 dark:hover:bg-zinc-800 lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Navigation: Exactly 3 Items */}
        <nav className="flex-1 space-y-1.5 px-3 py-5" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setActiveTab(item.id);
                  setMobileMenuOpen(false);
                }}
                title={sidebarCollapsed ? item.label : undefined}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-left text-sm font-medium transition-colors cursor-pointer ${
                  active
                    ? 'bg-[#FFF0E5] text-[#FF6B00] dark:bg-[#FF6B00]/15 dark:text-[#FF8C42]'
                    : 'text-zinc-600 hover:bg-zinc-100 hover:text-[#171717] dark:text-zinc-400 dark:hover:bg-zinc-800/80 dark:hover:text-zinc-100'
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                {!sidebarCollapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>

        {/* Sidebar Footer & Collapse Control */}
        <div className="border-t border-zinc-200 p-3 dark:border-zinc-800">
          {!sidebarCollapsed && dataset && (
            <div className="mb-3 rounded-lg bg-[#F8F9FC] p-3 text-[11px] text-zinc-500 dark:bg-zinc-900 dark:text-zinc-400">
              <div className="font-medium text-[#171717] dark:text-zinc-200">Calgary HQ · Synthetic Demo</div>
              <div className="mt-1 truncate">{dataset.fileName}</div>
              <div className="mt-0.5 font-mono tabular-nums">
                {dataset.historical.length} hist · {dataset.current.length} active · {dataset.recentExits.length} exits
              </div>
            </div>
          )}

          <button
            type="button"
            onClick={() => setSidebarCollapsed((c) => !c)}
            className="hidden w-full items-center justify-center gap-2 rounded-lg border border-zinc-200 py-2 text-xs font-medium text-zinc-600 hover:border-[#FF6B00] hover:text-[#FF6B00] dark:border-zinc-700 dark:text-zinc-400 lg:flex transition-colors cursor-pointer"
            aria-label={sidebarCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
          >
            {sidebarCollapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
            {!sidebarCollapsed && <span>Collapse Sidebar</span>}
          </button>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div
        className={`flex min-h-screen flex-col transition-all duration-200 ${
          sidebarCollapsed ? 'lg:pl-[76px]' : 'lg:pl-[264px]'
        }`}
      >
        {/* Top Header */}
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-zinc-200 bg-white/95 px-4 backdrop-blur-sm dark:border-zinc-800 dark:bg-[#171717]/95 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-lg p-2 text-zinc-600 hover:bg-zinc-100 dark:text-zinc-300 dark:hover:bg-zinc-800 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-5 w-5" />
            </button>

            <div className="flex items-center gap-2 text-sm truncate">
              <span className="hidden text-zinc-400 sm:inline">Forge Intelligence</span>
              <span className="hidden text-zinc-300 dark:text-zinc-700 sm:inline">/</span>
              <span className="font-medium text-[#171717] dark:text-zinc-100 truncate">{activeNavTitle}</span>
            </div>
          </div>

          <div className="flex items-center gap-2.5 shrink-0">
            <input
              ref={fileInputRef}
              type="file"
              accept=".csv,text/csv"
              onChange={handleFileUpload}
              className="hidden"
            />

            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-1.5 text-xs font-medium text-[#171717] hover:border-[#FF6B00] hover:text-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Upload className="h-3.5 w-3.5" />
              <span>Upload CSV</span>
            </button>

            <button
              type="button"
              onClick={loadDefaultData}
              title="Reload default dataset and retrain models"
              className="inline-flex items-center gap-1.5 rounded-lg border border-zinc-200 bg-[#F8F9FC] px-3 py-1.5 text-xs font-medium text-[#171717] hover:border-[#FF6B00] hover:text-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh</span>
            </button>

            <button
              type="button"
              onClick={() => setIsDark((d) => !d)}
              aria-label={isDark ? 'Switch to light theme' : 'Switch to dark theme'}
              className="inline-flex h-8 w-8 items-center justify-center rounded-lg border border-zinc-200 bg-[#F8F9FC] text-[#171717] hover:border-[#FF6B00] hover:text-[#FF6B00] dark:border-zinc-700 dark:bg-zinc-900 dark:text-zinc-200 transition-colors cursor-pointer"
            >
              {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </header>

        {/* Main Viewport */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 p-4 sm:p-6 lg:p-8">
          {/* Validation / Upload Notices */}
          {loadError && (
            <div className="mb-6 flex items-start justify-between gap-3 rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-900 dark:border-red-900/60 dark:bg-red-950/30 dark:text-red-200">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-600 dark:text-red-400" />
                <div>
                  <p className="font-semibold">Dataset Validation Error</p>
                  <p className="mt-0.5 text-xs opacity-90">{loadError}</p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setLoadError(null)}
                className="text-xs font-medium underline hover:opacity-80"
              >
                Dismiss
              </button>
            </div>
          )}

          {uploadNotice && (
            <div className="mb-6 flex items-center justify-between gap-3 rounded-xl border border-emerald-200 bg-emerald-50 px-4 py-3 text-xs text-emerald-900 dark:border-emerald-900/50 dark:bg-emerald-950/30 dark:text-emerald-200">
              <span>{uploadNotice}</span>
              <button
                type="button"
                onClick={() => setUploadNotice(null)}
                className="font-medium underline hover:opacity-80"
              >
                Dismiss
              </button>
            </div>
          )}

          {dataset && dataset.validationWarnings.length > 0 && (
            <div className="mb-6 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-xs text-amber-900 dark:border-amber-900/50 dark:bg-amber-950/30 dark:text-amber-200">
              {dataset.validationWarnings.join(' ')}
            </div>
          )}

          {loading && !dataset && (
            <div className="space-y-4">
              <div className="h-10 w-72 animate-pulse rounded-lg bg-zinc-200 dark:bg-zinc-800" />
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="h-28 animate-pulse rounded-xl bg-zinc-200 dark:bg-zinc-800" />
                ))}
              </div>
            </div>
          )}

          {dataset && ensemble && (
            <>
              {activeTab === 'executive' && (
                <ExecutiveDashboard
                  dataset={dataset}
                  ensemble={ensemble}
                  filters={filters}
                  onFiltersChange={setFilters}
                  isDark={isDark}
                />
              )}
              {activeTab === 'predictive' && (
                <PredictiveAnalytics dataset={dataset} ensemble={ensemble} isDark={isDark} />
              )}
              {activeTab === 'simulator' && <AttritionSimulator dataset={dataset} ensemble={ensemble} />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
