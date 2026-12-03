import { useCallback, useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Info,
  Loader2,
  ShieldAlert,
  Stethoscope,
} from "lucide-react";
import type {
  ActiveScanSource,
  AnalysisResult,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  ReportMetadata,
  SampleCaseInfo,
} from "../types/clinical";
import { STAGE_STYLES, computeLiveQuantification } from "../utils/saliency";
import { IntakePanel } from "./IntakePanel";
import { QuadrantRadarSvg } from "./QuadrantRadarSvg";
import { RetinalCanvasViewer } from "./RetinalCanvasViewer";

interface ScreeningViewProps {
  activeSource: ActiveScanSource | null;
  onSelectSource: (source: ActiveScanSource, autoAnalyze?: boolean) => void;
  samples: SampleCaseInfo[];
  metadata: ReportMetadata;
  onMetadataChange: (next: ReportMetadata) => void;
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

const STEPS = ["Patient & image", "AI analysis", "Report"];

function Stepper({ current }: { current: number }) {
  return (
    <ol className="flex items-center gap-2 text-xs" aria-label="Screening progress">
      {STEPS.map((label, i) => {
        const done = i < current;
        const active = i === current;
        return (
          <li key={label} className="flex items-center gap-2">
            <span
              className={`w-6 h-6 rounded-full inline-flex items-center justify-center font-semibold ${
                done
                  ? "bg-[var(--accent)] text-white"
                  : active
                    ? "bg-[var(--accent-soft)] text-[var(--accent-ink)] ring-1 ring-[var(--accent-border)]"
                    : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
              }`}
            >
              {done ? <CheckCircle2 size={14} /> : i + 1}
            </span>
            <span className={active || done ? "text-[var(--text-primary)] font-medium" : "text-[var(--text-muted)]"}>
              {label}
            </span>
            {i < STEPS.length - 1 && <span className="w-8 h-px bg-[var(--border-strong)] mx-1" />}
          </li>
        );
      })}
    </ol>
  );
}

export function ScreeningView(props: ScreeningViewProps) {
  const { analysis, isAnalyzing, error, eyeLaterality, lesionThreshold, activeSource } = props;
  const [grayCamData, setGrayCamData] = useState<{ bytes: Uint8ClampedArray; size: number } | null>(null);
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
    return computeLiveQuantification(grayCamData.bytes, grayCamData.size, lesionThreshold, eyeLaterality);
  }, [analysis, grayCamData, lesionThreshold, eyeLaterality]);

  const stageStyle = analysis ? STAGE_STYLES[analysis.predicted_severity] ?? STAGE_STYLES[0] : null;
  const step = analysis ? 2 : activeSource ? 1 : 0;
  const refer = analysis?.effective_referable ?? false;

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[var(--text-primary)]">
            Diabetic retinopathy screening
          </h1>
          <p className="text-[13px] text-[var(--text-secondary)]">
            Grade a colour fundus photograph on the 5-stage ICDR scale and decide whether the patient needs referral.
          </p>
        </div>
        <Stepper current={step} />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-[320px_minmax(0,1fr)] gap-5 items-start">
        <IntakePanel
          {...props}
          onReset={() => {
            setGrayCamData(null);
            props.onReset();
          }}
        />

        <div className="min-w-0 space-y-4">
          {error && (
            <div className="clinical-panel rounded-2xl p-4 flex items-start gap-3" style={{ borderColor: "var(--negative)" }}>
              <ShieldAlert size={18} className="shrink-0 mt-0.5" style={{ color: "var(--negative)" }} />
              <div>
                <h3 className="text-[13px] font-semibold">The image could not be analysed</h3>
                <p className="text-xs text-[var(--text-secondary)]">{error}</p>
              </div>
            </div>
          )}

          {isAnalyzing && (
            <div className="clinical-panel rounded-2xl p-14 flex flex-col items-center text-center gap-3">
              <Loader2 size={24} className="animate-spin text-[var(--accent)]" />
              <h3 className="text-base font-semibold">Analysing fundus image</h3>
              <p className="text-xs text-[var(--text-secondary)] max-w-sm">
                Checking image quality, cropping the retina, grading severity and building the heat-maps. This
                usually takes under two seconds.
              </p>
            </div>
          )}

          {!analysis && !isAnalyzing && !error && (
            <div className="clinical-panel rounded-2xl p-8 sm:p-10">
              <div className="grid md:grid-cols-[minmax(0,1fr)_220px] gap-8 items-center">
                <div className="space-y-5">
                  <div className="w-11 h-11 rounded-xl bg-[var(--accent-soft)] text-[var(--accent-ink)] flex items-center justify-center">
                    <Stethoscope size={22} />
                  </div>
                  <div className="space-y-2">
                    <h2 className="text-lg font-semibold">
                      {activeSource ? "Image loaded. Ready to analyse." : "Start a new screening"}
                    </h2>
                    <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed max-w-lg">
                      {activeSource
                        ? "Check the eye selection on the left, then press Analyse image. The result will show the referral decision, the ICDR grade and a heat-map of the regions the model relied on."
                        : "Enter a patient ID, choose which eye was photographed and upload a fundus photograph, or pick one of the demo cases."}
                    </p>
                  </div>
                  <ul className="grid sm:grid-cols-3 gap-3 text-xs">
                    {[
                      ["Referral decision", "Refer or routine rescreen"],
                      ["ICDR grade", "Stage 0 (none) to 4 (proliferative)"],
                      ["Explanation", "Grad-CAM heat-map per head"],
                    ].map(([t, d]) => (
                      <li key={t} className="clinical-card rounded-xl p-3">
                        <div className="font-semibold text-[var(--text-primary)]">{t}</div>
                        <div className="text-[var(--text-muted)]">{d}</div>
                      </li>
                    ))}
                  </ul>
                  {activeSource && (
                    <button
                      type="button"
                      onClick={props.onAnalyze}
                      className="h-10 px-5 rounded-lg inline-flex items-center gap-2 text-[13px] font-semibold bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] cursor-pointer"
                    >
                      Analyse image <ArrowRight size={16} />
                    </button>
                  )}
                </div>
                <div className="hidden md:block">
                  {activeSource ? (
                    <img
                      src={activeSource.previewUrl}
                      alt="Loaded fundus"
                      className="w-full aspect-square object-cover rounded-full bg-black ring-4 ring-[var(--accent-soft)]"
                    />
                  ) : (
                    <div className="w-full aspect-square rounded-full border-2 border-dashed border-[var(--border-strong)] flex items-center justify-center text-xs text-[var(--text-muted)]">
                      No image yet
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}

          {analysis && !isAnalyzing && stageStyle && liveQuant && (
            <div className="space-y-4 animate-clinical-enter">
              {/* Decision banner */}
              <section
                className="rounded-2xl p-5 sm:p-6 border"
                style={{
                  backgroundColor: refer ? "var(--negative-soft)" : "var(--positive-soft)",
                  borderColor: refer ? "var(--negative)" : "var(--positive)",
                }}
              >
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div className="flex items-start gap-3">
                    {refer ? (
                      <AlertTriangle size={26} className="shrink-0" style={{ color: "var(--negative)" }} />
                    ) : (
                      <CheckCircle2 size={26} className="shrink-0" style={{ color: "var(--positive)" }} />
                    )}
                    <div className="space-y-1">
                      <div className="text-xs font-semibold uppercase tracking-wide" style={{ color: refer ? "var(--negative)" : "var(--positive)" }}>
                        {refer ? "Referable diabetic retinopathy" : "No referable diabetic retinopathy"}
                      </div>
                      <h2 className="text-xl font-semibold text-[var(--text-primary)]">
                        {refer
                          ? `Refer to an ophthalmologist: ${analysis.clinical_directive.follow_up_window}`
                          : `Routine rescreening: ${analysis.clinical_directive.follow_up_window}`}
                      </h2>
                      <p className="text-[13px] text-[var(--text-secondary)] max-w-2xl">
                        {analysis.clinical_directive.action_recommendation}
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={props.onOpenReport}
                    className="shrink-0 h-10 px-4 rounded-lg inline-flex items-center gap-2 text-[13px] font-semibold bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] cursor-pointer"
                  >
                    Continue to report <ArrowRight size={16} />
                  </button>
                </div>
              </section>

              {analysis.quality.status === "warning" && (
                <div className="clinical-panel rounded-xl px-4 py-3 flex items-start gap-3 text-xs" style={{ borderColor: "var(--warning)" }}>
                  <AlertTriangle size={16} className="shrink-0 mt-0.5" style={{ color: "var(--warning)" }} />
                  <span>
                    <strong>Image quality:</strong> {analysis.quality.message}
                  </span>
                </div>
              )}
              {analysis.triage_disclosure && (
                <div className="clinical-panel rounded-xl px-4 py-3 flex items-start gap-3 text-xs text-[var(--text-secondary)]">
                  <Info size={16} className="shrink-0 mt-0.5 text-[var(--accent-ink)]" />
                  <span>{analysis.triage_disclosure}</span>
                </div>
              )}

              {/* Key figures */}
              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="clinical-panel rounded-2xl p-5 space-y-2">
                  <div className="text-xs text-[var(--text-secondary)]">ICDR severity grade</div>
                  <div className="flex items-center gap-2">
                    <span className="w-2.5 h-2.5 rounded-full" style={{ backgroundColor: stageStyle.color }} />
                    <span className="text-lg font-semibold">
                      Stage {analysis.predicted_severity} · {analysis.severity_name}
                    </span>
                  </div>
                  <div className="text-xs text-[var(--text-muted)] font-mono-num">
                    {(analysis.severity_confidence * 100).toFixed(1)}% model confidence
                  </div>
                </div>
                <div className="clinical-panel rounded-2xl p-5 space-y-2">
                  <div className="text-xs text-[var(--text-secondary)]">Referral (triage) head</div>
                  <div className="text-lg font-semibold" style={{ color: refer ? "var(--negative)" : "var(--positive)" }}>
                    {refer ? "Refer" : "Do not refer"}
                  </div>
                  <div className="text-xs text-[var(--text-muted)] font-mono-num">
                    {(analysis.triage_confidence * 100).toFixed(1)}% confidence ·{" "}
                    {analysis.head_agreement === "aligned"
                      ? "both heads agree"
                      : analysis.head_agreement === "safety_escalated_by_severity"
                        ? "escalated because grade ≥ 2"
                        : "flagged by triage head"}
                  </div>
                </div>
                <div className="clinical-panel rounded-2xl p-5 space-y-2">
                  <div className="text-xs text-[var(--text-secondary)]">Highlighted retinal area</div>
                  <div className="text-lg font-semibold font-mono-num">
                    {liveQuant.involvementPercentage.toFixed(1)}%
                  </div>
                  <div className="text-xs text-[var(--text-muted)]">
                    Most activity in the <strong className="text-[var(--text-secondary)]">{liveQuant.peakQuadrant}</strong>{" "}
                    quadrant · {analysis.inference_ms.toFixed(0)} ms
                  </div>
                </div>
              </div>

              <RetinalCanvasViewer
                images={analysis.images}
                eyeLaterality={eyeLaterality}
                lesionThreshold={lesionThreshold}
                isNativeTriageHead={analysis.is_native_triage_head}
                onGrayCamReady={handleGrayCamReady}
              />

              <div className="grid grid-cols-1 xl:grid-cols-12 gap-4 items-stretch">
                <div className="xl:col-span-7 clinical-panel rounded-2xl p-5 space-y-4">
                  <div className="flex items-baseline justify-between gap-2">
                    <h3 className="text-sm font-semibold">Probability of each ICDR grade</h3>
                    <span className="text-xs text-[var(--text-muted)] truncate">{analysis.model_label}</span>
                  </div>
                  <div className="space-y-3">
                    {STAGE_STYLES.map((st) => {
                      const pct = (analysis.severity_probabilities[st.label] ?? 0) * 100;
                      const isTop = st.idx === analysis.predicted_severity;
                      return (
                        <div key={st.label} className="space-y-1">
                          <div className="flex justify-between text-xs">
                            <span className={isTop ? "font-semibold" : "text-[var(--text-secondary)]"}>
                              {st.shortLabel} · {st.label}
                            </span>
                            <span className="font-mono-num" style={{ color: isTop ? st.color : "var(--text-secondary)" }}>
                              {pct.toFixed(1)}%
                            </span>
                          </div>
                          <div className="h-2 rounded bg-[var(--bg-rail)] overflow-hidden">
                            <div
                              className="h-full rounded transition-[width] duration-300"
                              style={{
                                width: `${Math.max(pct, 1)}%`,
                                backgroundColor: isTop ? st.color : "var(--text-muted)",
                                opacity: isTop ? 1 : 0.3,
                              }}
                            />
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
                <div className="xl:col-span-5 clinical-panel rounded-2xl p-5 space-y-4">
                  <div className="flex items-baseline justify-between">
                    <h3 className="text-sm font-semibold">Heat-map by retinal quadrant</h3>
                    <span className="text-xs text-[var(--text-muted)]">
                      {eyeLaterality === "OD" ? "Right eye" : "Left eye"}
                    </span>
                  </div>
                  <QuadrantRadarSvg
                    quadrantScores={liveQuant.quadrantScores}
                    peakQuadrant={liveQuant.peakQuadrant}
                    eyeLaterality={eyeLaterality}
                  />
                </div>
              </div>

              <div className="clinical-panel rounded-2xl p-5 space-y-2">
                <h3 className="text-sm font-semibold">What the model found</h3>
                <p className="text-[13px] text-[var(--text-secondary)] leading-relaxed">
                  {analysis.clinical_directive.clinical_findings}
                </p>
                <p className="text-xs text-[var(--text-muted)] pt-2 border-t border-[var(--border-subtle)]">
                  Decision support only. RetinaAI was trained and validated on the public APTOS 2019 dataset and has
                  not been clinically approved. A qualified ophthalmologist must confirm every result. Image quality:{" "}
                  {analysis.quality.status} ({analysis.quality.width}×{analysis.quality.height} px).
                </p>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
