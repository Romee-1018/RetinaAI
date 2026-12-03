import { useState } from "react";
import {
  FileText,
  FlaskConical,
  GitCompare,
  Menu,
  Moon,
  ScanEye,
  Sun,
  X,
} from "lucide-react";
import type { SystemStatus, ThemeMode, WorkspaceTab } from "../types/clinical";
import { ReticleMark } from "./ReticleMark";

interface HeaderBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  systemStatus: SystemStatus | null;
  lastLatencyMs?: number | null;
}

const TABS: { id: WorkspaceTab; label: string; icon: typeof ScanEye }[] = [
  { id: "workstation", label: "Workstation", icon: ScanEye },
  { id: "preprocessing", label: "Preprocessing Lab", icon: FlaskConical },
  { id: "benchmarks", label: "Benchmarks", icon: GitCompare },
  { id: "report", label: "Clinical Report", icon: FileText },
];

export function HeaderBar({
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  systemStatus,
  lastLatencyMs,
}: HeaderBarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const isReady =
    systemStatus?.warmup.state === "ready" ||
    (systemStatus?.loaded_models.length ?? 0) > 0;
  const isWarming = systemStatus?.warmup.state === "warming";
  const isCuda = systemStatus?.device === "cuda";

  const statusColor = isReady
    ? "var(--positive)"
    : isWarming
      ? "var(--warning)"
      : "var(--text-muted)";

  const statusText = isReady
    ? "Engine ready"
    : isWarming
      ? "Warming model"
      : "Standby";

  return (
    <header className="no-print sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]">
      <div className="max-w-[1520px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        {/* Flat Optical Reticle Brand */}
        <div className="flex items-center gap-3 shrink-0">
          <ReticleMark size={26} className="text-[var(--text-primary)] shrink-0" />
          <div className="flex items-baseline gap-2">
            <span className="text-base font-semibold text-[var(--text-primary)] leading-none">
              RetinaAI
            </span>
            <span className="hidden xl:inline text-xs text-[var(--text-muted)]">
              DR Clinical Workstation
            </span>
          </div>
        </div>

        {/* Desktop Navigation */}
        <nav
          aria-label="Primary workspace views"
          className="hidden lg:flex items-center gap-1"
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`h-9 px-3 rounded-lg inline-flex items-center gap-2 text-[13px] whitespace-nowrap border cursor-pointer transition-[background-color,color,border-color] duration-150 ${
                  active
                    ? "active-row-step text-[var(--text-primary)] font-medium"
                    : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]/60"
                }`}
              >
                <Icon
                  size={16}
                  strokeWidth={1.5}
                  className={active ? "text-[var(--accent-ink)]" : "text-[var(--text-muted)]"}
                />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* System Status & Theme Controls */}
        <div className="flex items-center gap-2 shrink-0">
          {lastLatencyMs != null && (
            <span
              className="hidden sm:inline-flex items-center h-8 px-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs font-mono-num text-[var(--text-secondary)]"
              title="Latest inference time"
            >
              {lastLatencyMs.toFixed(0)} ms
            </span>
          )}

          <div
            className="hidden sm:inline-flex items-center gap-2 h-8 px-3 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-xs"
            title={systemStatus?.device_label ?? "Detecting hardware"}
          >
            <span className="font-mono-num text-[var(--text-secondary)]">
              {isCuda ? "CUDA" : "CPU"}
            </span>
            <span className="h-3 w-px bg-[var(--border-strong)]" />
            <span className="inline-flex items-center gap-2">
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: statusColor }}
              />
              <span className="text-[var(--text-primary)] font-medium">
                {statusText}
              </span>
            </span>
          </div>

          <button
            type="button"
            onClick={onToggleTheme}
            className="w-8 h-8 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] inline-flex items-center justify-center transition-colors duration-150 cursor-pointer"
            title={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
          >
            {theme === "dark" ? (
              <Sun size={16} strokeWidth={1.5} />
            ) : (
              <Moon size={16} strokeWidth={1.5} />
            )}
          </button>

          <button
            type="button"
            onClick={() => setMobileMenuOpen((v) => !v)}
            className="lg:hidden w-8 h-8 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] inline-flex items-center justify-center transition-colors duration-150 cursor-pointer"
            aria-label="Toggle navigation menu"
          >
            {mobileMenuOpen ? (
              <X size={16} strokeWidth={1.5} />
            ) : (
              <Menu size={16} strokeWidth={1.5} />
            )}
          </button>
        </div>
      </div>

      {/* Mobile Collapsible Navigation */}
      {mobileMenuOpen && (
        <nav
          aria-label="Mobile workspace views"
          className="lg:hidden border-t border-[var(--border-subtle)] bg-[var(--bg-surface)] px-4 py-3 space-y-1"
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => {
                  onTabChange(tab.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full h-9 px-3 rounded-lg flex items-center gap-2 text-[13px] border cursor-pointer transition-colors duration-150 ${
                  active
                    ? "active-row-step text-[var(--text-primary)] font-medium"
                    : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                <Icon
                  size={16}
                  strokeWidth={1.5}
                  className={active ? "text-[var(--accent-ink)]" : "text-[var(--text-muted)]"}
                />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      )}
    </header>
  );
}
