import type { ReactNode } from "react";
import { FlaskConical, GitCompare } from "lucide-react";
import type { ResearchTab } from "../types/clinical";

interface ResearchViewProps {
  tab: ResearchTab;
  onTabChange: (tab: ResearchTab) => void;
  preprocessing: ReactNode;
  comparison: ReactNode;
}

const TABS: { id: ResearchTab; label: string; hint: string; icon: typeof GitCompare }[] = [
  { id: "comparison", label: "Model comparison", hint: "Baseline vs. proposed model", icon: GitCompare },
  { id: "preprocessing", label: "Preprocessing lab", hint: "Effect of image enhancement", icon: FlaskConical },
];

export function ResearchView({ tab, onTabChange, preprocessing, comparison }: ResearchViewProps) {
  return (
    <div className="space-y-5">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Research</h1>
          <p className="text-[13px] text-[var(--text-secondary)] max-w-2xl">
            Tools for examiners and developers: compare the single-head baseline with the proposed multi-task model,
            and inspect how each preprocessing option changes the input image.
          </p>
        </div>
        <div className="inline-flex gap-1 p-1 rounded-xl bg-[var(--bg-rail)] border border-[var(--border-subtle)] self-start">
          {TABS.map((t) => {
            const Icon = t.icon;
            const active = tab === t.id;
            return (
              <button
                key={t.id}
                type="button"
                onClick={() => onTabChange(t.id)}
                aria-pressed={active}
                className={`h-9 px-3 rounded-lg inline-flex items-center gap-2 text-[13px] font-medium cursor-pointer transition-colors ${
                  active
                    ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-sm"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
                title={t.hint}
              >
                <Icon size={15} /> {t.label}
              </button>
            );
          })}
        </div>
      </div>
      {tab === "comparison" ? comparison : preprocessing}
    </div>
  );
}
