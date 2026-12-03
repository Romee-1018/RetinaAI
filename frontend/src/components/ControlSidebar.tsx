import { useRef, useState } from "react";
import { Loader2, Play, RotateCcw, Upload } from "lucide-react";
import type {
  ActiveScanSource,
  EyeLaterality,
  ModelType,
  PreprocessMode,
  SampleCaseInfo,
} from "../types/clinical";

interface ControlSidebarProps {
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
  isAnalyzing: boolean;
  onAnalyze: () => void;
  onReset: () => void;
}

export function ControlSidebar({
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
  isAnalyzing,
  onAnalyze,
  onReset,
}: ControlSidebarProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);

  const handleFile = (file: File | undefined | null) => {
    if (!file) return;
    const previewUrl = URL.createObjectURL(file);
    onSelectSource(
      {
        kind: "file",
        file,
        previewUrl,
        name: file.name,
      },
      false,
    );
  };

  return (
    <aside className="space-y-4">
      {/* Acquisition & Inference Controls */}
      <div className="clinical-panel rounded-2xl p-4 space-y-4">
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-[13px] font-medium text-[var(--text-primary)]">
            Retinal fundus
          </h2>
          {activeSource && (
            <span
              className="text-xs font-mono-num text-[var(--text-muted)] truncate max-w-[140px]"
              title={activeSource.name}
            >
              {activeSource.name}
            </span>
          )}
        </div>

        <div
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
          className={`relative rounded-lg overflow-hidden cursor-pointer transition-colors duration-150 ${
            activeSource
              ? "border border-[var(--border-subtle)] bg-black"
              : isDragging
                ? "border border-dashed border-[var(--accent)] bg-[var(--accent-soft)]"
                : "border border-dashed border-[var(--border-strong)] hover:border-[var(--text-muted)] bg-[var(--bg-rail)]"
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
            <div className="relative group aspect-square max-h-52 w-full mx-auto flex items-center justify-center bg-black">
              <img
                src={activeSource.previewUrl}
                alt="Selected retinal fundus"
                className="w-full h-full object-contain"
              />
              <div className="absolute inset-0 bg-black/65 opacity-0 group-hover:opacity-100 transition-opacity duration-150 flex flex-col items-center justify-center gap-2 text-white text-xs font-medium">
                <Upload size={16} strokeWidth={1.5} />
                <span>Replace fundus scan</span>
              </div>
            </div>
          ) : (
            <div className="py-8 px-4 text-center space-y-2">
              <div className="w-9 h-9 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] mx-auto flex items-center justify-center text-[var(--text-secondary)]">
                <Upload size={16} strokeWidth={1.5} />
              </div>
              <div className="text-[13px] font-medium text-[var(--text-primary)]">
                Drop fundus scan
              </div>
              <p className="text-xs text-[var(--text-muted)]">
                PNG, JPG or TIFF
              </p>
            </div>
          )}
        </div>

        {/* Ocular Laterality Segmented Control */}
        <div className="space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-medium text-[var(--text-secondary)]">
              Ocular laterality
            </span>
            <span className="font-mono-num text-[var(--text-muted)]">
              {eyeLaterality === "OD" ? "Nasal ← Temporal" : "Temporal → Nasal"}
            </span>
          </div>
          <div className="grid grid-cols-2 gap-1 p-1 rounded-lg bg-[var(--bg-rail)] border border-[var(--border-subtle)]">
            {(
              [
                { id: "OD", label: "OD · Right" },
                { id: "OS", label: "OS · Left" },
              ] as const
            ).map((opt) => {
              const active = eyeLaterality === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onEyeLateralityChange(opt.id)}
                  className={`h-8 px-2 rounded-md text-xs font-medium border cursor-pointer transition-[background-color,color,border-color] duration-150 ${
                    active
                      ? "active-row-step text-[var(--text-primary)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </div>

        {/* Model & Pipeline Selectors */}
        <div className="space-y-3">
          <div className="space-y-1">
            <label
              htmlFor="model-select"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Model architecture
            </label>
            <select
              id="model-select"
              value={modelType}
              onChange={(e) => onModelTypeChange(e.target.value as ModelType)}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] cursor-pointer"
            >
              <option value="multitask_fpn">Swin V2 + FPN (Multi-task)</option>
              <option value="baseline">Swin V2 (Single-head)</option>
            </select>
          </div>

          <div className="space-y-1">
            <label
              htmlFor="preprocess-select"
              className="block text-xs font-medium text-[var(--text-secondary)]"
            >
              Illumination pipeline
            </label>
            <select
              id="preprocess-select"
              value={preprocessMode}
              onChange={(e) => onPreprocessModeChange(e.target.value as PreprocessMode)}
              className="clinical-input w-full h-9 rounded-lg px-3 text-[13px] cursor-pointer"
            >
              <option value="raw">Raw standardized disc</option>
              <option value="ben_graham">Ben Graham normalization</option>
              <option value="clahe">CLAHE enhancement</option>
            </select>
          </div>

          <div className="space-y-2 pt-1">
            <div className="flex items-center justify-between text-xs">
              <label
                htmlFor="threshold-range"
                className="font-medium text-[var(--text-secondary)]"
              >
                Lesion threshold (τ)
              </label>
              <span className="font-mono-num font-medium text-[var(--text-primary)]">
                {lesionThreshold.toFixed(2)}
              </span>
            </div>
            <input
              id="threshold-range"
              type="range"
              min={0.2}
              max={0.75}
              step={0.05}
              value={lesionThreshold}
              onChange={(e) => onLesionThresholdChange(parseFloat(e.target.value))}
              className="w-full accent-[var(--accent)] cursor-pointer"
            />
          </div>
        </div>

        {/* Primary Action Row */}
        <div className="flex items-center gap-2 pt-1">
          <button
            type="button"
            disabled={!activeSource || isAnalyzing}
            onClick={onAnalyze}
            className="flex-1 h-10 px-4 rounded-lg inline-flex items-center justify-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] active:scale-[0.98] disabled:opacity-40 disabled:cursor-not-allowed transition-[background-color,transform,opacity] duration-150 cursor-pointer"
          >
            {isAnalyzing ? (
              <>
                <Loader2 size={16} strokeWidth={1.5} className="animate-spin" />
                <span>Analyzing</span>
              </>
            ) : (
              <>
                <Play size={16} strokeWidth={1.5} />
                <span>Run screening</span>
              </>
            )}
          </button>

          <button
            type="button"
            disabled={isAnalyzing}
            onClick={onReset}
            title="Reset workstation"
            aria-label="Reset workstation"
            className="w-10 h-10 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] active:scale-[0.98] disabled:opacity-40 inline-flex items-center justify-center transition-[background-color,color,border-color,transform] duration-150 cursor-pointer"
          >
            <RotateCcw size={16} strokeWidth={1.5} />
          </button>
        </div>
      </div>

      {/* Curated Sample Cases */}
      {samples.length > 0 && (
        <div className="clinical-panel rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between">
            <h3 className="text-[13px] font-medium text-[var(--text-primary)]">
              Sample cases
            </h3>
            <span className="text-xs font-mono-num text-[var(--text-muted)]">
              {samples.length}
            </span>
          </div>

          <div className="space-y-1">
            {samples.map((sample, idx) => {
              const selected =
                activeSource?.kind === "sample" && activeSource.sampleId === sample.id;
              return (
                <button
                  key={sample.id}
                  type="button"
                  disabled={isAnalyzing}
                  onClick={() =>
                    onSelectSource(
                      {
                        kind: "sample",
                        sampleId: sample.id,
                        previewUrl: sample.image_url,
                        name: sample.filename,
                      },
                      true,
                    )
                  }
                  className={`w-full p-2 rounded-lg border text-left flex items-center gap-3 cursor-pointer transition-[background-color,border-color] duration-150 ${
                    selected
                      ? "active-row-step border-[var(--accent-border)]"
                      : "bg-transparent border-transparent hover:bg-[var(--bg-elevated)]/60"
                  }`}
                >
                  <img
                    src={sample.image_url}
                    alt={sample.title}
                    className="w-10 h-10 rounded-md object-cover bg-black shrink-0 border border-[var(--border-subtle)]"
                  />
                  <div className="min-w-0 flex-1">
                    <div className="text-[13px] font-medium text-[var(--text-primary)] truncate">
                      Case {idx + 1} · {sample.title.replace(/^Case \d+\s*·\s*/, "")}
                    </div>
                    <div className="text-xs text-[var(--text-muted)] truncate">
                      {sample.subtitle}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </aside>
  );
}
