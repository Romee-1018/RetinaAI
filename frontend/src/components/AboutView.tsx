import { useEffect, useState } from "react";
import { AlertTriangle, Cpu, Database, GraduationCap, Layers, Users } from "lucide-react";
import { fetchBenchmarks } from "../api/client";
import type { BenchmarksPayload, SystemStatus } from "../types/clinical";

interface AboutViewProps {
  systemStatus: SystemStatus | null;
}

function pct(v: unknown): string {
  return typeof v === "number" ? `${(v * 100).toFixed(1)}%` : "n/a";
}

function Card({ icon: Icon, title, children }: { icon: typeof Cpu; title: string; children: React.ReactNode }) {
  return (
    <section className="clinical-panel rounded-2xl p-5 space-y-3">
      <h2 className="flex items-center gap-2 text-sm font-semibold">
        <span className="w-7 h-7 rounded-lg bg-[var(--accent-soft)] text-[var(--accent-ink)] inline-flex items-center justify-center">
          <Icon size={15} />
        </span>
        {title}
      </h2>
      <div className="text-[13px] text-[var(--text-secondary)] leading-relaxed space-y-2">{children}</div>
    </section>
  );
}

export function AboutView({ systemStatus }: AboutViewProps) {
  const [bench, setBench] = useState<BenchmarksPayload | null>(null);
  useEffect(() => {
    fetchBenchmarks().then(setBench).catch(() => {});
  }, []);

  const info = systemStatus?.project_info;
  const team = info ? Object.values(info.team) : [];
  const students = team.filter((m) => m.registration_no);
  const supervisor = team.find((m) => !m.registration_no);
  const p = bench?.proposed_metrics ?? {};
  const b = bench?.baseline_metrics ?? {};

  return (
    <div className="space-y-5">
      <div className="clinical-panel rounded-2xl p-6 sm:p-8">
        <div className="text-xs font-semibold uppercase tracking-wide text-[var(--accent-ink)]">
          Final Year Project · BS Computer Science
        </div>
        <h1 className="mt-2 text-2xl font-semibold tracking-tight max-w-3xl">
          Diabetic Retinopathy Severity Grading and Clinical Triage Using a Multi-Task Swin Transformer V2 with
          Feature Pyramid Network
        </h1>
        <p className="mt-2 text-[13px] text-[var(--text-secondary)]">
          {info?.department ?? "Department of Computing"} · {info?.institution ?? "Abasyn University Islamabad Campus"}
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <Card icon={Users} title="Project team">
          {students.map((s) => (
            <div key={s.name} className="flex justify-between gap-3">
              <span className="font-medium text-[var(--text-primary)]">{s.name}</span>
              <span className="font-mono-num text-xs">{s.registration_no}</span>
            </div>
          ))}
          {supervisor && (
            <div className="pt-2 border-t border-[var(--border-subtle)]">
              <div className="text-xs text-[var(--text-muted)]">Supervisor</div>
              <div className="font-medium text-[var(--text-primary)]">{supervisor.name}</div>
            </div>
          )}
        </Card>

        <Card icon={Layers} title="Model">
          <p>
            A Swin Transformer V2 backbone extracts features at four scales. A Feature Pyramid Network fuses them, and
            two heads share the fused features: one decides referral (referable vs. non-referable), the other grades
            severity on the ICDR scale (0–4).
          </p>
          <p>Each prediction is explained with Grad-CAM heat-maps from both heads.</p>
        </Card>

        <Card icon={Database} title="Data">
          <p>
            APTOS 2019 Blindness Detection: 3,662 labeled color fundus photographs from Aravind Eye Hospital, India,
            split by grade into 2,562 training, 550 validation (to choose the best epoch) and 550 test images (used only for the final results).
          </p>
        </Card>
      </div>

      <section className="clinical-panel rounded-2xl p-5 space-y-3">
        <h2 className="flex items-center gap-2 text-sm font-semibold">
          <span className="w-7 h-7 rounded-lg bg-[var(--accent-soft)] text-[var(--accent-ink)] inline-flex items-center justify-center">
            <GraduationCap size={15} />
          </span>
          Test results (550 images never used in training)
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full text-[13px]">
            <thead>
              <tr className="text-left text-xs text-[var(--text-muted)] border-b border-[var(--border-subtle)]">
                <th className="py-2 pr-4 font-medium">Model</th>
                <th className="py-2 pr-4 font-medium">Grade accuracy</th>
                <th className="py-2 pr-4 font-medium">Quadratic kappa</th>
                <th className="py-2 pr-4 font-medium">Severe-grade recall</th>
                <th className="py-2 pr-4 font-medium">Referral sensitivity</th>
                <th className="py-2 font-medium">Referral specificity</th>
              </tr>
            </thead>
            <tbody className="font-mono-num">
              <tr className="border-b border-[var(--border-subtle)]">
                <td className="py-2 pr-4 font-sans">Swin V2 single-head (baseline)</td>
                <td className="py-2 pr-4">{pct(b.severity_accuracy)}</td>
                <td className="py-2 pr-4">{typeof b.quadratic_weighted_kappa === "number" ? b.quadratic_weighted_kappa.toFixed(4) : "n/a"}</td>
                <td className="py-2 pr-4">{pct(b.severe_recall)}</td>
                <td className="py-2 pr-4">{pct(b.triage_sensitivity)}</td>
                <td className="py-2">{pct(b.triage_specificity)}</td>
              </tr>
              <tr>
                <td className="py-2 pr-4 font-sans font-semibold text-[var(--text-primary)]">Swin V2 + FPN multi-task (proposed)</td>
                <td className="py-2 pr-4">{pct(p.severity_accuracy)}</td>
                <td className="py-2 pr-4">{typeof p.quadratic_weighted_kappa === "number" ? p.quadratic_weighted_kappa.toFixed(4) : "n/a"}</td>
                <td className="py-2 pr-4">{pct(p.severe_recall)}</td>
                <td className="py-2 pr-4">{pct(p.triage_sensitivity)}</td>
                <td className="py-2">{pct(p.triage_specificity)}</td>
              </tr>
            </tbody>
          </table>
        </div>
        {typeof p.validation_status === "string" && (
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{p.validation_status}</p>
        )}
        <p className="text-xs text-[var(--text-muted)]">
          Baseline referral figures are derived from its five-stage predictions (grade 2 or higher = referable); the multi-task model has its own referral head.
        </p>
      </section>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <Card icon={AlertTriangle} title="Intended use and limitations">
          <ul className="list-disc pl-5 space-y-1">
            <li>Decision support for screening programs, not a diagnostic device. A specialist confirms every result.</li>
            <li>Validated on one public dataset from one hospital network; performance on other cameras and populations is unknown.</li>
            <li>The severe (Stage 3) class is rare in the data, so recall for that grade is the weakest.</li>
            <li>Ungradable or non-retinal images are rejected by a quality check, but the check is heuristic.</li>
          </ul>
        </Card>
        <Card icon={Cpu} title="Runtime">
          <p>
            Running on <strong className="text-[var(--text-primary)]">{systemStatus?.device_label ?? "…"}</strong> with
            PyTorch {systemStatus?.pytorch_version ?? "…"}. Loaded models:{" "}
            {systemStatus?.loaded_models.length ? systemStatus.loaded_models.join(", ") : "none yet"}.
          </p>
          <p>Back end: FastAPI (Python). Front end: React + TypeScript. Images are processed in memory and not stored.</p>
        </Card>
      </div>
    </div>
  );
}
