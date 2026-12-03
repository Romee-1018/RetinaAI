import { useState } from "react";
import { FileText, FlaskConical, Info, Menu, Moon, ScanEye, Sun, X } from "lucide-react";
import type { SystemStatus, ThemeMode, WorkspaceTab } from "../types/clinical";
import { ReticleMark } from "./ReticleMark";

interface HeaderBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  theme: ThemeMode;
  onToggleTheme: () => void;
  systemStatus: SystemStatus | null;
  hasResult: boolean;
}

const TABS: { id: WorkspaceTab; label: string; icon: typeof ScanEye }[] = [
  { id: "screening", label: "Screening", icon: ScanEye },
  { id: "report", label: "Report", icon: FileText },
  { id: "research", label: "Research", icon: FlaskConical },
  { id: "about", label: "About", icon: Info },
];

export function HeaderBar({
  activeTab,
  onTabChange,
  theme,
  onToggleTheme,
  systemStatus,
  hasResult,
}: HeaderBarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const state = systemStatus?.warmup.state;
  const isReady = state === "ready" || (systemStatus?.loaded_models.length ?? 0) > 0;
  const isError = state === "error";
  const statusColor = isReady ? "var(--positive)" : isError ? "var(--negative)" : "var(--warning)";
  const statusText = isReady ? "Model ready" : isError ? "Model unavailable" : "Loading model";

  const navButton = (tab: (typeof TABS)[number], mobile = false) => {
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
        aria-current={active ? "page" : undefined}
        className={`relative h-9 px-3 rounded-lg inline-flex items-center gap-2 text-[13px] font-medium cursor-pointer transition-colors duration-150 ${
          mobile ? "w-full justify-start" : ""
        } ${
          active
            ? "bg-[var(--accent-soft)] text-[var(--accent-ink)]"
            : "text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)]"
        }`}
      >
        <Icon size={16} strokeWidth={1.75} />
        <span>{tab.label}</span>
        {tab.id === "report" && hasResult && (
          <span className="w-1.5 h-1.5 rounded-full bg-[var(--accent)]" aria-label="Report ready" />
        )}
      </button>
    );
  };

  return (
    <header className="no-print sticky top-0 z-30 border-b border-[var(--border-subtle)] bg-[var(--bg-surface)]/95 backdrop-blur">
      <div className="max-w-[1440px] mx-auto px-4 sm:px-6 h-16 flex items-center justify-between gap-4">
        <button
          type="button"
          onClick={() => onTabChange("screening")}
          className="flex items-center gap-3 shrink-0 cursor-pointer"
        >
          <span className="w-9 h-9 rounded-lg bg-[var(--accent)] text-white flex items-center justify-center">
            <ReticleMark size={22} />
          </span>
          <span className="text-left leading-tight">
            <span className="block text-[15px] font-semibold text-[var(--text-primary)]">RetinaAI</span>
            <span className="block text-[11px] text-[var(--text-muted)]">
              Diabetic retinopathy screening
            </span>
          </span>
        </button>

        <nav aria-label="Main" className="hidden md:flex items-center gap-1">
          {TABS.map((t) => navButton(t))}
        </nav>

        <div className="flex items-center gap-2 shrink-0">
          <span
            className="hidden sm:inline-flex items-center gap-2 h-8 px-3 rounded-full border border-[var(--border-subtle)] text-xs text-[var(--text-secondary)]"
            title={systemStatus ? `${systemStatus.device_label} · PyTorch ${systemStatus.pytorch_version}` : undefined}
          >
            <span className="w-2 h-2 rounded-full" style={{ backgroundColor: statusColor }} />
            {statusText}
          </span>
          <button
            type="button"
            onClick={onToggleTheme}
            aria-label={theme === "dark" ? "Switch to light mode" : "Switch to dark mode"}
            className="w-9 h-9 rounded-lg inline-flex items-center justify-center text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)] cursor-pointer"
          >
            {theme === "dark" ? <Sun size={16} strokeWidth={1.75} /> : <Moon size={16} strokeWidth={1.75} />}
          </button>
          <button
            type="button"
            onClick={() => setMobileMenuOpen((o) => !o)}
            aria-label="Toggle menu"
            className="md:hidden w-9 h-9 rounded-lg inline-flex items-center justify-center text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] cursor-pointer"
          >
            {mobileMenuOpen ? <X size={16} /> : <Menu size={16} />}
          </button>
        </div>
      </div>
      {mobileMenuOpen && (
        <nav aria-label="Main mobile" className="md:hidden border-t border-[var(--border-subtle)] px-4 py-2 space-y-1">
          {TABS.map((t) => navButton(t, true))}
        </nav>
      )}
    </header>
  );
}
