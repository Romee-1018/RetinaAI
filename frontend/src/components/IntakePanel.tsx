import { useRef, useState } from "react";
import { ChevronDown, Loader2, Play, RotateCcw, SlidersHorizontal, Upload } from "lucide-react";
import type {
  ActiveScanSource,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  ReportMetadata,
  SampleCaseInfo,
} from "../types/clinical";

interface IntakePanelProps {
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
  isAnalyzing: boolean;
  onAnalyze: () => void;
  onReset: () => void;
}

function SectionTitle({ step, title }: { step: number; title: string }) {
  return (
    <div className="flex items-center gap-2">
      <span className="w-5 h-5 rounded-full bg-[var(--accent-soft)] text-[var(--accent-ink)] text-[11px] font-semibold inline-flex items-center justify-center">
        {step}
      </span>
      <h2 className="text-[13px] font-semibold text-[var(--text-primary)]">{title}</h2>
    </div>
  );
}

export function IntakePanel(props: IntakePanelProps) {
  const {
    activeSource,
    onSelectSource,
    samples,
    metadata,
    onMetadataChange,
    eyeLaterality,
    onEyeLateralityChange,
    isAnalyzing,
    onAnalyze,
    onReset,
  } = props;
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const handleFile = (file: File | undefined | null) => {
    if (!file) return;
    onSelectSource({ kind: "file", file, previewUrl: URL.createObjectURL(file), name: file.name }, false);
  };

  return (
    <aside className="space-y-4" aria-label="Case intake">
      {/* Step 1: patient */}
      <section className="clinical-panel rounded-2xl p-4 space-y-3">
        <SectionTitle step={1} title="Patient" />
        <div className="grid grid-cols-2 gap-2">
          <label className="col-span-2 space-y-1">
            <span className="block text-xs text-[var(--text-secondary)]">Patient / study ID</span>
            <input
              value={metadata.patientId}
              onChange={(e) => onMetadataChange({ ...metadata, patientId: e.target.value })}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] font-mono-num"
            />
          </label>
          <label className="col-span-2 space-y-1">
            <span className="block text-xs text-[var(--text-secondary)]">Name (optional)</span>
            <input
              value={metadata.patientName}
              placeholder="Leave blank to keep the case anonymous"
              onChange={(e) => onMetadataChange({ ...metadata, patientName: e.target.value })}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px]"
            />
          </label>
        </div>
        <div className="space-y-1">
          <span className="block text-xs text-[var(--text-secondary)]">Eye examined</span>
          <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-[var(--bg-rail)] border border-[var(--border-subtle)]">
            {(
              [
                { id: "OD", label: "Right eye (OD)" },
                { id: "OS", label: "Left eye (OS)" },
              ] as const
            ).map((opt) => (
              <button
                key={opt.id}
                type="button"
                onClick={() => onEyeLateralityChange(opt.id)}
                aria-pressed={eyeLaterality === opt.id}
                className={`h-8 rounded-md text-xs font-medium cursor-pointer transition-colors duration-150 ${
                  eyeLaterality === opt.id
                    ? "bg-[var(--bg-surface)] text-[var(--text-primary)] shadow-sm border border-[var(--border-strong)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Step 2: image */}
      <section className="clinical-panel rounded-2xl p-4 space-y-3">
        <SectionTitle step={2} title="Fundus photograph" />
        <div
          role="button"
          tabIndex={0}
          aria-label="Upload fundus photograph"
          onKeyDown={(e) => (e.key === "Enter" || e.key === " ") && fileInputRef.current?.click()}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
            handleFile(e.dataTransfer.files?.[0]);
          }}
          onClick={() => fileInputRef.current?.click()}
          className={`relative rounded-xl overflow-hidden cursor-pointer transition-colors duration-150 ${
            activeSource
              ? "border border-[var(--border-subtle)] bg-black"
              : isDragging
                ? "border-2 border-dashed border-[var(--accent)] bg-[var(--accent-soft)]"
                : "border-2 border-dashed border-[var(--border-strong)] hover:border-[var(--accent-border)] bg-[var(--bg-elevated)]"
          }`}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp,image/bmp,image/tiff"
            className="hidden"
            onChange={(e) => handleFile(e.target.files?.[0])}
          />
          {activeSource ? (
            <div className="relative group aspect-[4/3] w-full flex items-center justify-center bg-black">
              <img src={activeSource.previewUrl} alt="Selected fundus" className="w-full h-full object-contain" />
              <div className="absolute inset-x-0 bottom-0 px-3 py-2 bg-gradient-to-t from-black/80 to-transparent text-[11px] text-white/90 truncate font-mono-num">
                {activeSource.name}
              </div>
              <div className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity flex items-center justify-center gap-2 text-white text-xs font-medium">
                <Upload size={16} /> Replace image
              </div>
            </div>
          ) : (
            <div className="py-9 px-4 text-center space-y-2">
              <div className="w-10 h-10 rounded-full bg-[var(--accent-soft)] text-[var(--accent-ink)] mx-auto flex items-center justify-center">
                <Upload size={18} strokeWidth={1.75} />
              </div>
              <div className="text-[13px] font-medium text-[var(--text-primary)]">
                Drop a fundus photo or click to browse
              </div>
              <p className="text-xs text-[var(--text-muted)]">PNG, JPG, TIFF · colour retinal image</p>
            </div>
          )}
        </div>

        {samples.length > 0 && (
          <div className="space-y-2">
            <div className="text-xs text-[var(--text-secondary)]">Or use a demo case</div>
            <div className="grid grid-cols-5 gap-2">
              {samples.map((s, i) => {
                const selected = activeSource?.kind === "sample" && activeSource.sampleId === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    disabled={isAnalyzing}
                    title={`${s.title} — ${s.subtitle}`}
                    onClick={() =>
                      onSelectSource({ kind: "sample", sampleId: s.id, previewUrl: s.image_url, name: s.filename }, false)
                    }
                    className={`relative aspect-square rounded-lg overflow-hidden bg-black cursor-pointer border-2 transition-colors ${
                      selected ? "border-[var(--accent)]" : "border-transparent hover:border-[var(--accent-border)]"
                    }`}
                  >
                    <img src={s.image_url} alt={s.title} className="w-full h-full object-cover" />
                    <span className="absolute bottom-0.5 right-1 text-[10px] font-semibold text-white drop-shadow">
                      {i + 1}
                    </span>
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </section>

      {/* Step 3: analyse */}
      <section className="clinical-panel rounded-2xl p-4 space-y-3">
        <SectionTitle step={3} title="Analyse" />
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={!activeSource || isAnalyzing}
            onClick={onAnalyze}
            className="flex-1 h-11 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[14px] font-semibold bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed transition-[background-color,transform,opacity] duration-150 cursor-pointer"
          >
            {isAnalyzing ? <Loader2 size={16} className="animate-spin" /> : <Play size={16} />}
            {isAnalyzing ? "Analysing…" : "Analyse image"}
          </button>
          <button
            type="button"
            disabled={isAnalyzing}
            onClick={onReset}
            title="Start a new case"
            aria-label="Start a new case"
            className="w-11 h-11 rounded-lg border border-[var(--border-strong)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:bg-[var(--bg-elevated)] disabled:opacity-40 inline-flex items-center justify-center cursor-pointer"
          >
            <RotateCcw size={16} />
          </button>
        </div>

        <div className="border-t border-[var(--border-subtle)] pt-3">
          <button
            type="button"
            onClick={() => setAdvancedOpen((o) => !o)}
            aria-expanded={advancedOpen}
            className="w-full flex items-center justify-between text-xs font-medium text-[var(--text-secondary)] hover:text-[var(--text-primary)] cursor-pointer"
          >
            <span className="inline-flex items-center gap-2">
              <SlidersHorizontal size={14} /> Advanced settings
            </span>
            <ChevronDown size={14} className={`transition-transform ${advancedOpen ? "rotate-180" : ""}`} />
          </button>
          {advancedOpen && (
            <div className="mt-3 space-y-3">
              <label className="block space-y-1">
                <span className="block text-xs text-[var(--text-secondary)]">Model</span>
                <select
                  value={props.modelType}
                  onChange={(e) => props.onModelTypeChange(e.target.value as ModelType)}
                  className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] cursor-pointer"
                >
                  <option value="baseline">Swin V2, single-head (baseline)</option>
                  <option value="multitask_fpn">Swin V2 + FPN, multi-task (proposed)</option>
                </select>
              </label>
              <label className="block space-y-1">
                <span className="block text-xs text-[var(--text-secondary)]">Image enhancement</span>
                <select
                  value={props.preprocessMode}
                  onChange={(e) => props.onPreprocessModeChange(e.target.value as PreprocessMode)}
                  className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] cursor-pointer"
                >
                  <option value="raw">None (cropped retina only)</option>
                  <option value="ben_graham">Ben Graham illumination correction</option>
                  <option value="clahe">CLAHE contrast enhancement</option>
                </select>
              </label>
              <label className="block space-y-1">
                <span className="flex justify-between text-xs text-[var(--text-secondary)]">
                  <span>Heat-map highlight threshold</span>
                  <span className="font-mono-num text-[var(--text-primary)]">{props.lesionThreshold.toFixed(2)}</span>
                </span>
                <input
                  type="range"
                  min={0.2}
                  max={0.75}
                  step={0.05}
                  value={props.lesionThreshold}
                  onChange={(e) => props.onLesionThresholdChange(parseFloat(e.target.value))}
                  className="w-full accent-[var(--accent)] cursor-pointer"
                />
              </label>
            </div>
          )}
        </div>
      </section>
    </aside>
  );
}
