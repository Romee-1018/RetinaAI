import { useCallback, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  FileText,
  Info,
  Loader2,
  ShieldAlert,
} from "lucide-react";
import type {
  ActiveScanSource,
  AnalysisResult,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  SampleCaseInfo,
} from "../types/clinical";
import { STAGE_STYLES, computeLiveQuantification } from "../utils/saliency";
import { ControlSidebar } from "./ControlSidebar";
import { QuadrantRadarSvg } from "./QuadrantRadarSvg";
import { RetinalCanvasViewer } from "./RetinalCanvasViewer";
import { ReticleMark } from "./ReticleMark";

interface WorkstationViewProps {
  activeSource: ActiveScanSource | null;
  onSelectSource: (source: ActiveScanSource, autoAnalyze?: boolean) => void;
  samples: SampleCaseInfo[];
  modelType: ModelType;
  onModelTypeChange: (val: ModelType) => void;
  preprocessMode: PreprocessMode;
  onPreprocessModeChange: (val: PreprocessMode) => void;
  eyeLaterality: EyeLaterality;
  onEyeLateralityChange: (val: EyeLaterality) => void;
  lesionThreshold: number;
  onLesionThresholdChange: (val: number) => void;
  analysis: AnalysisResult | null;
  isAnalyzing: boolean;
  error: string | null;
  onAnalyze: () => void;
  onReset: () => void;
  onOpenReport: () => void;
}

export function WorkstationView({
  activeSource,
  onSelectSource,
  samples,
  modelType,
  onModelTypeChange,
  preprocessMode,
  onPreprocessModeChange,
  eyeLaterality,
  onEyeLateralityChange,
  lesionThreshold,
  onLesionThresholdChange,
  analysis,
  isAnalyzing,
  error,
  onAnalyze,
  onReset,
  onOpenReport,
}: WorkstationViewProps) {
  const [grayCamData, setGrayCamData] = useState<{
    bytes: Uint8ClampedArray;
    size: number;
  } | null>(null);

  const handleGrayCamReady = useCallback((bytes: Uint8ClampedArray, size: number) => {
    setGrayCamData({ bytes, size });
  }, []);

  const liveQuant = useMemo(() => {
    if (!analysis) return null;
    if (!grayCamData) {
      return {
        involvementPercentage: analysis.quantification.involvement_percentage,
        peakQuadrant: analysis.quantification.peak_quadrant,
        quadrantScores: analysis.quantification.quadrant_scores,
      };
    }
    return computeLiveQuantification(
      grayCamData.bytes,
      grayCamData.size,
      lesionThreshold,
      eyeLaterality,
    );
  }, [analysis, grayCamData, lesionThreshold, eyeLaterality]);

  const stageStyle = analysis
    ? STAGE_STYLES[analysis.predicted_severity] ?? STAGE_STYLES[0]
    : null;

  return (
    <div className="grid grid-cols-1 lg:grid-cols-[280px_minmax(0,1fr)] gap-6 items-start">
      {/* Left Control Rail */}
      <ControlSidebar
        activeSource={activeSource}
        onSelectSource={onSelectSource}
        samples={samples}
        modelType={modelType}
        onModelTypeChange={onModelTypeChange}
        preprocessMode={preprocessMode}
        onPreprocessModeChange={onPreprocessModeChange}
        eyeLaterality={eyeLaterality}
        onEyeLateralityChange={onEyeLateralityChange}
        lesionThreshold={lesionThreshold}
        onLesionThresholdChange={onLesionThresholdChange}
        isAnalyzing={isAnalyzing}
        onAnalyze={onAnalyze}
        onReset={() => {
          setGrayCamData(null);
          onReset();
        }}
      />

      {/* Fluid Diagnostic Workspace */}
      <div className="min-w-0 space-y-4">
        {error && (
          <div className="clinical-panel rounded-2xl p-4 flex items-start gap-3 border-[var(--negative)]/40">
            <ShieldAlert
              size={16}
              strokeWidth={1.5}
              className="shrink-0 mt-0.5"
              style={{ color: "var(--negative)" }}
            />
            <div className="space-y-1">
              <h3 className="text-[13px] font-medium text-[var(--text-primary)]">
                Screening error
              </h3>
              <p className="text-xs text-[var(--text-secondary)]">{error}</p>
            </div>
          </div>
        )}

        {isAnalyzing && (
          <div className="clinical-panel rounded-2xl p-12 flex flex-col items-center justify-center text-center space-y-3">
            <Loader2
              size={20}
              strokeWidth={1.5}
              className="animate-spin text-[var(--accent-ink)]"
            />
            <div className="space-y-1">
              <h3 className="text-base font-medium text-[var(--text-primary)]">
                Running dual-head screening
              </h3>
              <p className="text-xs text-[var(--text-secondary)]">
                Standardizing fundus disc, grading ICDR severity, and computing P2/P4 Grad-CAM maps
              </p>
            </div>
          </div>
        )}

        {!analysis && !isAnalyzing && !error && (
          <div className="clinical-panel rounded-2xl p-8 sm:p-10">
            <div className="max-w-xl space-y-6">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] flex items-center justify-center shrink-0">
                  <ReticleMark size={22} className="text-[var(--text-primary)]" />
                </div>
                <div>
                  <h1 className="text-xl font-medium text-[var(--text-primary)]">
                    Retinal screening bay
                  </h1>
                  <p className="text-xs text-[var(--text-muted)]">
                    Swin V2 + Feature Pyramid Network · ICDR 5-stage grading
                  </p>
                </div>
              </div>

              <p className="text-sm text-[var(--text-secondary)] leading-relaxed">
                Upload a digital fundus photograph or select a sample case on the left to evaluate referable diabetic retinopathy, inspect multi-scale Grad-CAM saliency, and export a clinical report.
              </p>

              <dl className="divide-y divide-[var(--border-subtle)] border-y border-[var(--border-subtle)] text-[13px]">
                <div className="py-3 flex items-baseline justify-between gap-4">
                  <dt className="text-[var(--text-secondary)]">Triage head</dt>
                  <dd className="font-mono-num text-xs text-[var(--text-primary)]">
                    Referable vs. routine follow-up
                  </dd>
                </div>
                <div className="py-3 flex items-baseline justify-between gap-4">
                  <dt className="text-[var(--text-secondary)]">Severity grading</dt>
                  <dd className="font-mono-num text-xs text-[var(--text-primary)]">
                    ICDR Stages 0–4 ordinal probability
                  </dd>
                </div>
                <div className="py-3 flex items-baseline justify-between gap-4">
                  <dt className="text-[var(--text-secondary)]">Explainability</dt>
                  <dd className="font-mono-num text-xs text-[var(--text-primary)]">
                    FPN P2 focal &amp; P4 global Grad-CAM
                  </dd>
                </div>
              </dl>

              {samples.length > 0 && (
                <div>
                  <button
                    type="button"
                    onClick={() =>
                      onSelectSource(
                        {
                          kind: "sample",
                          sampleId: samples[0].id,
                          previewUrl: samples[0].image_url,
                          name: samples[0].filename,
                        },
                        true,
                      )
                    }
                    className="h-10 px-4 rounded-lg inline-flex items-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.98] transition-[background-color,transform] duration-150 cursor-pointer"
                  >
                    <span>Screen Case 1</span>
                    <ArrowRight size={16} strokeWidth={1.5} />
                  </button>
                </div>
              )}
            </div>
          </div>
        )}

        {analysis && !isAnalyzing && stageStyle && liveQuant && (
          <div className="space-y-4 animate-clinical-enter">
            {/* Quality & Baseline Disclosure Notices */}
            {analysis.quality.status === "warning" && (
              <div className="clinical-panel rounded-xl px-4 py-3 flex items-start gap-3 text-xs text-[var(--text-primary)] border-[var(--warning)]/40">
                <AlertTriangle
                  size={16}
                  strokeWidth={1.5}
                  className="shrink-0 mt-0.5"
                  style={{ color: "var(--warning)" }}
                />
                <span>{analysis.quality.message}</span>
              </div>
            )}

            {analysis.triage_disclosure && (
              <div className="clinical-panel rounded-xl px-4 py-3 flex items-start gap-3 text-xs text-[var(--text-secondary)]">
                <Info
                  size={16}
                  strokeWidth={1.5}
                  className="shrink-0 mt-0.5 text-[var(--accent-ink)]"
                />
                <span>{analysis.triage_disclosure}</span>
              </div>
            )}

            {/* Top Diagnostic Summary Strip */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 items-stretch">
              {/* Clinical Triage Card */}
              <div className="clinical-panel rounded-2xl p-5 flex flex-col justify-between gap-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs text-[var(--text-secondary)]">
                    Clinical triage
                  </span>
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{
                      backgroundColor: analysis.effective_referable
                        ? "var(--negative)"
                        : "var(--positive)",
                    }}
                  />
                </div>

                <div
                  className="text-xl font-medium leading-snug"
                  style={{
                    color: analysis.effective_referable
                      ? "var(--negative)"
                      : "var(--positive)",
                  }}
                >
                  {analysis.effective_referable ? "Referable DR" : "Non-referable"}
                </div>

                <div className="flex items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
                  <span className="font-mono-num">
                    {(analysis.triage_confidence * 100).toFixed(1)}% confidence
                  </span>
                  <span className="text-[var(--text-muted)]">
                    {analysis.head_agreement === "aligned"
                      ? "Heads aligned"
                      : analysis.head_agreement === "safety_escalated_by_severity"
                        ? "Escalated (Stage ≥ 2)"
                        : "Triage flagged"}
                  </span>
                </div>
              </div>

              {/* ICDR Severity Card */}
              <div className="clinical-panel rounded-2xl p-5 flex flex-col justify-between gap-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs text-[var(--text-secondary)]">
                    ICDR severity
                  </span>
                  <span className="font-mono-num text-xs text-[var(--text-muted)]">
                    {(analysis.severity_confidence * 100).toFixed(1)}% confidence
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <span
                    className="w-2 h-2 rounded-full shrink-0"
                    style={{ backgroundColor: stageStyle.color }}
                  />
                  <span className="text-xl font-medium text-[var(--text-primary)] leading-snug">
                    Stage {analysis.predicted_severity} · {analysis.severity_name}
                  </span>
                </div>

                <div className="flex items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
                  <span>
                    Follow-up <strong className="font-medium text-[var(--text-primary)]">{analysis.clinical_directive.follow_up_window}</strong>
                  </span>
                  <span className="text-[var(--text-muted)]">
                    {analysis.clinical_directive.risk_level}
                  </span>
                </div>
              </div>

              {/* Lesion Burden Card */}
              <div className="clinical-panel rounded-2xl p-5 flex flex-col justify-between gap-3">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs text-[var(--text-secondary)]">
                    Lesion burden
                  </span>
                  <span className="font-mono-num text-xs text-[var(--text-muted)]">
                    τ ≥ {lesionThreshold.toFixed(2)}
                  </span>
                </div>

                <div className="flex items-baseline gap-2">
                  <span className="text-[28px] leading-none font-medium font-mono-num text-[var(--text-primary)]">
                    {liveQuant.involvementPercentage.toFixed(1)}%
                  </span>
                  <span className="text-xs text-[var(--text-muted)]">of retinal disc</span>
                </div>

                <div className="flex items-center justify-between gap-2 text-xs text-[var(--text-secondary)]">
                  <span className="truncate">
                    Peak <strong className="font-medium text-[var(--text-primary)]">{liveQuant.peakQuadrant}</strong>
                  </span>
                  <span className="font-mono-num text-[var(--text-muted)] shrink-0">
                    {analysis.inference_ms.toFixed(0)} ms
                  </span>
                </div>
              </div>
            </div>

            {/* Interactive PACS Dual-Head Grad-CAM Viewport */}
            <RetinalCanvasViewer
              images={analysis.images}
              eyeLaterality={eyeLaterality}
              lesionThreshold={lesionThreshold}
              isNativeTriageHead={analysis.is_native_triage_head}
              onGrayCamReady={handleGrayCamReady}
            />

            {/* Asymmetric Data Breakdown: Primary Probability Distribution + Compact Quadrant Reticle */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
              <div className="xl:col-span-7 clinical-panel rounded-2xl p-5 space-y-4">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-medium text-[var(--text-primary)]">
                    5-stage ICDR probability distribution
                  </h3>
                  <span className="text-xs font-mono-num text-[var(--text-muted)] truncate">
                    {analysis.model_label}
                  </span>
                </div>

                <div className="space-y-3">
                  {STAGE_STYLES.map((st) => {
                    const prob = analysis.severity_probabilities[st.label] ?? 0;
                    const pct = prob * 100;
                    const isTop = st.idx === analysis.predicted_severity;
                    return (
                      <div key={st.label} className="space-y-1">
                        <div className="flex items-center justify-between text-xs">
                          <span
                            className={
                              isTop
                                ? "font-medium text-[var(--text-primary)]"
                                : "text-[var(--text-secondary)]"
                            }
                          >
                            {st.shortLabel} · {st.label}
                          </span>
                          <span
                            className="font-mono-num font-medium"
                            style={{ color: isTop ? st.color : "var(--text-secondary)" }}
                          >
                            {pct.toFixed(1)}%
                          </span>
                        </div>
                        <div className="h-2 w-full rounded bg-[var(--bg-rail)] overflow-hidden">
                          <div
                            className="h-full rounded transition-[width] duration-300"
                            style={{
                              width: `${Math.max(pct, 1)}%`,
                              backgroundColor: isTop ? st.color : "var(--text-muted)",
                              opacity: isTop ? 1 : 0.32,
                            }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>

              <div className="xl:col-span-5 clinical-panel rounded-2xl p-5 space-y-4">
                <div className="flex items-baseline justify-between gap-2">
                  <h3 className="text-sm font-medium text-[var(--text-primary)]">
                    Anatomical quadrants
                  </h3>
                  <span className="text-xs font-mono-num text-[var(--text-muted)]">
                    {eyeLaterality === "OD" ? "OD · Right eye" : "OS · Left eye"}
                  </span>
                </div>

                <QuadrantRadarSvg
                  quadrantScores={liveQuant.quadrantScores}
                  peakQuadrant={liveQuant.peakQuadrant}
                  eyeLaterality={eyeLaterality}
                />
              </div>
            </div>

            {/* Clinical Findings & Report Handoff */}
            <div className="clinical-panel rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div className="space-y-2 flex-1">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <span className="text-sm font-medium text-[var(--text-primary)]">
                    Clinical findings &amp; directive
                  </span>
                  <span className="text-xs font-mono-num text-[var(--text-muted)]">
                    Quality: {analysis.quality.status} · {analysis.quality.width}×{analysis.quality.height}
                  </span>
                </div>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  <strong className="font-medium text-[var(--text-primary)]">Findings:</strong>{" "}
                  {analysis.clinical_directive.clinical_findings}
                </p>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  <strong className="font-medium text-[var(--text-primary)]">Recommendation:</strong>{" "}
                  {analysis.clinical_directive.action_recommendation}
                </p>
              </div>

              <button
                type="button"
                onClick={onOpenReport}
                className="shrink-0 h-9 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[13px] font-medium bg-[var(--bg-elevated)] border border-[var(--border-strong)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] active:scale-[0.98] transition-[background-color,transform] duration-150 cursor-pointer"
              >
                <FileText size={16} strokeWidth={1.5} />
                <span>Open clinical report</span>
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
