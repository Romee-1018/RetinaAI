import { useEffect, useState } from "react";
import { ArrowRight, Loader2 } from "lucide-react";
import { fetchPreprocessingPreviews } from "../api/client";
import type {
  ActiveScanSource,
  PreprocessMode,
  PreprocessingPreviewResponse,
  SampleCaseInfo,
} from "../types/clinical";

interface PreprocessingLabViewProps {
  activeSource: ActiveScanSource | null;
  samples: SampleCaseInfo[];
  onSelectSource: (source: ActiveScanSource) => void;
  onRunWithMode: (mode: PreprocessMode) => void;
}

const MODE_CARDS: {
  key: PreprocessMode;
  title: string;
  meta: string;
  buttonLabel: string;
  formula: string;
  desc: string;
}[] = [
  {
    key: "raw",
    title: "Raw standardized disc",
    meta: "Model native",
    buttonLabel: "Screen with Raw",
    formula: "Auto-Crop(gray > 10) → 224×224",
    desc: "Strips uninformative peripheral black camera margins while preserving natural fundus color balance and optic disc luminance.",
  },
  {
    key: "ben_graham",
    title: "Ben Graham normalization",
    meta: "Gaussian subtraction",
    buttonLabel: "Screen with Ben Graham",
    formula: "I_norm = 4·I − 4·G_σ(I) + 128",
    desc: "Neutralizes uneven camera flash glare, vignette falloff, and inter-clinic color cast to normalize retinal background gradients.",
  },
  {
    key: "clahe",
    title: "CLAHE enhancement",
    meta: "LAB L-channel",
    buttonLabel: "Screen with CLAHE",
    formula: "CLAHE(L_LAB, clip=2.5, grid=8×8)",
    desc: "Enhances local vessel and capillary contrast in perceptual LAB lightness space without distorting crimson hemorrhage hue.",
  },
];

export function PreprocessingLabView({
  activeSource,
  samples,
  onSelectSource,
  onRunWithMode,
}: PreprocessingLabViewProps) {
  const [data, setData] = useState<PreprocessingPreviewResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (!activeSource) {
      setData(null);
      return;
    }
    let cancelled = false;
    setLoading(true);
    setError(null);
    fetchPreprocessingPreviews(activeSource)
      .then((res) => {
        if (!cancelled) setData(res);
      })
      .catch((err) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to preprocess scan");
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [activeSource]);

  return (
    <div className="space-y-4">
      <div className="clinical-panel rounded-2xl p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <h1 className="text-lg font-medium text-[var(--text-primary)]">
            Ophthalmic preprocessing lab
          </h1>
          <p className="text-[13px] text-[var(--text-secondary)]">
            Compare all three disc standardization pipelines side by side before running neural inference
          </p>
        </div>

        {samples.length > 0 && (
          <div className="inline-flex flex-wrap items-center gap-1 p-1 rounded-lg bg-[var(--bg-rail)] border border-[var(--border-subtle)] self-start md:self-auto">
            {samples.map((s, idx) => {
              const active = activeSource?.sampleId === s.id;
              return (
                <button
                  key={s.id}
                  type="button"
                  onClick={() =>
                    onSelectSource({
                      kind: "sample",
                      sampleId: s.id,
                      previewUrl: s.image_url,
                      name: s.filename,
                    })
                  }
                  className={`h-8 px-3 rounded-md text-xs font-medium border cursor-pointer transition-[background-color,color,border-color] duration-150 ${
                    active
                      ? "active-row-step text-[var(--text-primary)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  Case {idx + 1}
                </button>
              );
            })}
          </div>
        )}
      </div>

      {!activeSource && (
        <div className="clinical-panel rounded-2xl p-10 text-center space-y-4">
          <p className="text-[13px] text-[var(--text-secondary)]">
            No retinal scan selected yet. Pick a sample case above or upload an image on the Screening page
          </p>
          {samples.length > 0 && (
            <button
              type="button"
              onClick={() =>
                onSelectSource({
                  kind: "sample",
                  sampleId: samples[0].id,
                  previewUrl: samples[0].image_url,
                  name: samples[0].filename,
                })
              }
              className="h-9 px-4 rounded-lg inline-flex items-center gap-2 text-[13px] font-medium bg-[var(--cta-bg)] text-[var(--cta-text)] hover:bg-[var(--cta-hover)] transition-colors duration-150 cursor-pointer"
            >
              <span>Load Case 1</span>
              <ArrowRight size={16} strokeWidth={1.5} />
            </button>
          )}
        </div>
      )}

      {loading && (
        <div className="clinical-panel rounded-2xl p-10 flex items-center justify-center gap-3 text-[13px] text-[var(--text-secondary)]">
          <Loader2 size={16} strokeWidth={1.5} className="animate-spin text-[var(--accent-ink)]" />
          <span>Generating tri-mode ophthalmic previews</span>
        </div>
      )}

      {error && (
        <div
          className="clinical-panel rounded-2xl p-4 text-xs"
          style={{ color: "var(--negative)" }}
        >
          {error}
        </div>
      )}

      {data && !loading && (
        <div className="space-y-4 animate-clinical-enter">
          {/* Quality Telemetry Bar */}
          <div className="grid grid-cols-2 sm:grid-cols-5 gap-4">
            {[
              { label: "Source resolution", value: `${data.quality.width} × ${data.quality.height}` },
              { label: "Cropped disc", value: `${data.cropped_width} × ${data.cropped_height}` },
              { label: "Mean luminance", value: `${data.quality.brightness_mean}` },
              { label: "Contrast std (σ)", value: `${data.quality.contrast_std}` },
              { label: "Red/green ratio", value: `${data.quality.red_green_ratio}` },
            ].map((m) => (
              <div key={m.label} className="clinical-panel rounded-xl p-4 space-y-1">
                <div className="text-xs text-[var(--text-secondary)]">{m.label}</div>
                <div className="text-base font-medium font-mono-num text-[var(--text-primary)]">
                  {m.value}
                </div>
              </div>
            ))}
          </div>

          {/* 3-Up Comparison Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
            {MODE_CARDS.map((card) => (
              <div key={card.key} className="clinical-panel rounded-2xl p-4 flex flex-col gap-3">
                <div className="space-y-1">
                  <div className="flex items-baseline justify-between gap-2">
                    <h2 className="text-sm font-medium text-[var(--text-primary)]">
                      {card.title}
                    </h2>
                    <span className="text-xs font-mono-num text-[var(--text-muted)] shrink-0">
                      {card.meta}
                    </span>
                  </div>
                  <div className="text-xs font-mono-num text-[var(--accent-ink)]">
                    {card.formula}
                  </div>
                </div>

                <div className="rounded-lg overflow-hidden bg-black aspect-square border border-[var(--border-subtle)]">
                  <img
                    src={data.previews[card.key]}
                    alt={card.title}
                    className="w-full h-full object-contain"
                  />
                </div>

                <p className="text-xs text-[var(--text-secondary)] leading-relaxed flex-1">
                  {card.desc}
                </p>

                <button
                  type="button"
                  onClick={() => onRunWithMode(card.key)}
                  className="w-full h-9 px-3 rounded-lg inline-flex items-center justify-center gap-2 text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-strong)] text-[var(--text-primary)] hover:bg-[var(--bg-hover)] active:scale-[0.98] transition-[background-color,transform] duration-150 cursor-pointer"
                >
                  <span>{card.buttonLabel}</span>
                  <ArrowRight size={16} strokeWidth={1.5} />
                </button>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
