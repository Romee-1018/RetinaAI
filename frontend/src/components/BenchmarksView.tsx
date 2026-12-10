import { useEffect, useState } from "react";
import { Check, GitCompare, Loader2, Minus } from "lucide-react";
import { fetchBenchmarks, runAblationComparison } from "../api/client";
import type {
  AblationComparisonResponse,
  ActiveScanSource,
  BenchmarksPayload,
  EyeLaterality,
  PreprocessMode,
} from "../types/clinical";

interface BenchmarksViewProps {
  activeSource: ActiveScanSource | null;
  preprocessMode: PreprocessMode;
  eyeLaterality: EyeLaterality;
  lesionThreshold: number;
}

function formatHighlightTitle(key: string): string {
  const words = key.replace(/_/g, " ").replace(/\bf1\b/gi, "F1");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function BenchmarksView({
  activeSource,
  preprocessMode,
  eyeLaterality,
  lesionThreshold,
}: BenchmarksViewProps) {
  const [benchmarks, setBenchmarks] = useState<BenchmarksPayload | null>(null);
  const [ablation, setAblation] = useState<AblationComparisonResponse | null>(null);
  const [runningAblation, setRunningAblation] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchBenchmarks()
      .then(setBenchmarks)
      .catch(() => {
        // handled cleanly in UI
      });
  }, []);

  const handleRunAblation = async () => {
    if (!activeSource) return;
    setRunningAblation(true);
    setError(null);
    try {
      const res = await runAblationComparison({
        source: activeSource,
        preprocessMode,
        eyeLaterality,
        lesionThreshold,
      });
      setAblation(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ablation execution failed");
    } finally {
      setRunningAblation(false);
    }
  };

  const valSamples =
    typeof benchmarks?.training_execution?.test_samples === "number"
      ? benchmarks.training_execution.test_samples
      : 550;

  return (
    <div className="space-y-4">
      {/* Live Head-to-Head Ablation Section */}
      <section className="clinical-panel rounded-2xl p-5 space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-lg font-medium text-[var(--text-primary)]">
              Compare both models on the current image
            </h1>
            <p className="text-[13px] text-[var(--text-secondary)]">
              Runs the single-head baseline and the proposed multi-task FPN model on the same image and shows where they differ
            </p>
          </div>

          <button
            type="button"
            disabled={!activeSource || runningAblation}
            onClick={handleRunAblation}
            className="shrink-0 h-10 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed transition-[background-color,transform,opacity] duration-150 cursor-pointer"
          >
            {runningAblation ? (
              <>
                <Loader2 size={16} strokeWidth={1.5} className="animate-spin" />
                <span>Running both models</span>
              </>
            ) : (
              <>
                <GitCompare size={16} strokeWidth={1.5} />
                <span>Run comparison</span>
              </>
            )}
          </button>
        </div>

        {!activeSource && (
          <p className="text-xs text-[var(--text-muted)]">
            Load a fundus image on the Screening page first to compare both models on it
          </p>
        )}

        {error && (
          <div
            className="clinical-card rounded-lg p-3 text-xs"
            style={{ color: "var(--negative)" }}
          >
            {error}
          </div>
        )}

        {ablation && (
          <div className="space-y-4 pt-2 animate-clinical-enter">
            {/* Delta Summary Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
              <div className="clinical-card rounded-xl p-4 space-y-1">
                <div className="text-xs text-[var(--text-secondary)]">Severity agreement</div>
                <div className="text-sm font-medium text-[var(--text-primary)]">
                  {ablation.comparison.severity_agreed
                    ? "Agreed"
                    : `Shifted (${Number(ablation.comparison.severity_stage_delta) > 0 ? "+" : ""}${ablation.comparison.severity_stage_delta} stage)`}
                </div>
              </div>
              <div className="clinical-card rounded-xl p-4 space-y-1">
                <div className="text-xs text-[var(--text-secondary)]">Triage agreement</div>
                <div className="text-sm font-medium text-[var(--text-primary)]">
                  {ablation.comparison.triage_agreed ? "Agreed" : "Diverged"}
                </div>
              </div>
              <div className="clinical-card rounded-xl p-4 space-y-1">
                <div className="text-xs text-[var(--text-secondary)]">Confidence delta</div>
                <div className="text-sm font-medium font-mono-num text-[var(--text-primary)]">
                  {Number(ablation.comparison.confidence_delta_pct) >= 0 ? "+" : ""}
                  {Number(ablation.comparison.confidence_delta_pct).toFixed(1)}%
                </div>
              </div>
              <div className="clinical-card rounded-xl p-4 space-y-1">
                <div className="text-xs text-[var(--text-secondary)]">Lesion focus delta</div>
                <div className="text-sm font-medium font-mono-num text-[var(--text-primary)]">
                  {Number(ablation.comparison.lesion_area_delta_pct) >= 0 ? "+" : ""}
                  {Number(ablation.comparison.lesion_area_delta_pct).toFixed(1)}%
                </div>
              </div>
            </div>

            {/* Side-by-Side Model Cards */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {[
                { key: "baseline", data: ablation.baseline, isProposed: false },
                { key: "proposed", data: ablation.proposed, isProposed: true },
              ].map(({ key, data, isProposed }) => (
                <div
                  key={key}
                  className={`clinical-card rounded-xl p-4 border space-y-3 ${
                    isProposed ? "border-[var(--accent-border)]" : "border-[var(--border-subtle)]"
                  }`}
                >
                  <div className="flex items-baseline justify-between gap-2">
                    <div>
                      <div className="text-sm font-medium text-[var(--text-primary)]">
                        {data.model_label}
                      </div>
                      <div className="text-xs text-[var(--text-muted)]">
                        {data.is_native_triage_head
                          ? "Native dual-head triage + FPN P2/P4"
                          : "Single-head 5-class + Stage 4 norm"}
                      </div>
                    </div>
                    <span className="font-mono-num text-xs text-[var(--text-secondary)] shrink-0">
                      {data.inference_ms.toFixed(0)} ms
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="rounded-lg bg-[var(--bg-surface)] p-3 border border-[var(--border-subtle)] space-y-1">
                      <div className="text-[var(--text-muted)]">Predicted grade</div>
                      <div className="font-medium text-[var(--text-primary)]">
                        Stage {data.predicted_severity} · {data.severity_name} ({(data.severity_confidence * 100).toFixed(1)}%)
                      </div>
                    </div>
                    <div className="rounded-lg bg-[var(--bg-surface)] p-3 border border-[var(--border-subtle)] space-y-1">
                      <div className="text-[var(--text-muted)]">Clinical triage</div>
                      <div className="font-medium text-[var(--text-primary)]">
                        {data.effective_referable ? "Referable" : "Non-referable"} ({(data.triage_confidence * 100).toFixed(1)}%)
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-2 gap-3">
                    <div className="space-y-1">
                      <div className="text-xs text-[var(--text-muted)]">Severity Grad-CAM</div>
                      <img
                        src={data.images.severity_overlay}
                        alt={`${data.model_label} severity Grad-CAM`}
                        className="w-full rounded-lg aspect-square object-cover border border-[var(--border-subtle)] bg-black"
                      />
                    </div>
                    <div className="space-y-1">
                      <div className="text-xs text-[var(--text-muted)]">Triage Grad-CAM</div>
                      <img
                        src={data.images.triage_overlay}
                        alt={`${data.model_label} triage Grad-CAM`}
                        className="w-full rounded-lg aspect-square object-cover border border-[var(--border-subtle)] bg-black"
                      />
                    </div>
                  </div>

                  <div className="text-xs text-[var(--text-secondary)] flex items-center justify-between pt-1">
                    <span>
                      Lesion area{" "}
                      <strong className="font-mono-num font-medium text-[var(--text-primary)]">
                        {data.quantification.involvement_percentage.toFixed(1)}%
                      </strong>
                    </span>
                    <span>
                      Peak{" "}
                      <strong className="font-medium text-[var(--text-primary)]">
                        {data.quantification.peak_quadrant}
                      </strong>
                    </span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* Test-split benchmarks */}
      {benchmarks && (
        <div className="space-y-4">
          {Object.keys(benchmarks.ablation_highlights).length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {Object.entries(benchmarks.ablation_highlights).map(([k, v]) => (
                <div key={k} className="clinical-panel rounded-2xl p-5 space-y-2">
                  <div className="text-xs font-medium text-[var(--text-secondary)]">
                    {formatHighlightTitle(k)}
                  </div>
                  <p className="text-[13px] text-[var(--text-primary)] leading-relaxed">{v}</p>
                </div>
              ))}
            </div>
          )}

          <div className="clinical-panel rounded-2xl p-5 space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h2 className="text-sm font-medium text-[var(--text-primary)]">
                Comparison on the independent test split
              </h2>
              <span className="text-xs font-mono-num text-[var(--text-muted)]">
                APTOS 2019 test split (never used in training) · n = {valSamples}
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse text-[13px]">
                <thead>
                  <tr className="border-b border-[var(--border-strong)] text-xs text-[var(--text-secondary)]">
                    <th className="py-3 px-3 font-medium">Architecture</th>
                    <th className="py-3 px-3 font-medium text-center">FPN</th>
                    <th className="py-3 px-3 font-medium text-center">Multi-task</th>
                    <th className="py-3 px-3 font-medium text-right">Accuracy</th>
                    <th className="py-3 px-3 font-medium text-right">QWK</th>
                    <th className="py-3 px-3 font-medium text-right">Severe recall</th>
                  </tr>
                </thead>
                <tbody>
                  {benchmarks.comparison_table.map((row) => {
                    const highlight = row.fpn && row.multitask;
                    return (
                      <tr
                        key={row.model}
                        className={`border-b border-[var(--border-subtle)] last:border-b-0 ${
                          highlight ? "bg-[var(--accent-soft)]" : ""
                        }`}
                      >
                        <td className="py-3 px-3">
                          <div className="font-medium text-[var(--text-primary)]">{row.model}</div>
                          <div className="text-xs text-[var(--text-muted)]">{row.paradigm}</div>
                          {row.status && (
                            <div className="mt-1 text-xs text-[var(--text-secondary)] max-w-xl">{row.status}</div>
                          )}
                        </td>
                        <td className="py-3 px-3 text-center">
                          {row.fpn ? (
                            <Check
                              size={16}
                              strokeWidth={1.5}
                              className="inline"
                              style={{ color: "var(--positive)" }}
                            />
                          ) : (
                            <Minus
                              size={16}
                              strokeWidth={1.5}
                              className="inline text-[var(--text-muted)]"
                            />
                          )}
                        </td>
                        <td className="py-3 px-3 text-center">
                          {row.multitask ? (
                            <Check
                              size={16}
                              strokeWidth={1.5}
                              className="inline"
                              style={{ color: "var(--positive)" }}
                            />
                          ) : (
                            <Minus
                              size={16}
                              strokeWidth={1.5}
                              className="inline text-[var(--text-muted)]"
                            />
                          )}
                        </td>
                        <td className="py-3 px-3 text-right font-mono-num font-medium text-[var(--text-primary)]">
                          {row.accuracy != null ? `${row.accuracy.toFixed(2)}%` : "not validated"}
                        </td>
                        <td
                          className="py-3 px-3 text-right font-mono-num font-medium"
                          style={{ color: highlight ? "var(--accent-ink)" : "var(--text-primary)" }}
                        >
                          {row.qwk != null ? row.qwk.toFixed(4) : "—"}
                        </td>
                        <td className="py-3 px-3 text-right font-mono-num font-medium text-[var(--text-primary)]">
                          {row.severe_recall != null ? `${row.severe_recall.toFixed(2)}%` : "—"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {benchmarks.figures.length > 0 && (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {benchmarks.figures.map((fig) => (
                <div key={fig.id} className="clinical-panel rounded-2xl p-4 space-y-3">
                  <h3 className="text-[13px] font-medium text-[var(--text-primary)]">
                    {fig.title}
                  </h3>
                  <div className="rounded-lg overflow-hidden bg-white border border-[var(--border-subtle)] p-3 h-[340px] flex items-center justify-center">
                    <img
                      src={fig.url}
                      alt={fig.title}
                      className="max-h-full max-w-full w-auto h-auto object-contain"
                    />
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
