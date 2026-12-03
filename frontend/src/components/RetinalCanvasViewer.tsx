import { useEffect, useRef, useState } from "react";
import {
  Crosshair,
  Download,
  Grid,
  Maximize2,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import type {
  AnalysisImages,
  EyeLaterality,
  HeatmapPalette,
} from "../types/clinical";
import { samplePaletteRgb } from "../utils/saliency";

interface RetinalCanvasViewerProps {
  images: AnalysisImages;
  eyeLaterality: EyeLaterality;
  lesionThreshold: number;
  isNativeTriageHead: boolean;
  onGrayCamReady?: (grayPixels: Uint8ClampedArray, size: number) => void;
}

type PanelKey = "disc" | "severity" | "triage";

function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(e);
    img.src = src;
  });
}

function extractGrayBytes(img: HTMLImageElement, targetSize = 224): Uint8ClampedArray {
  const off = document.createElement("canvas");
  off.width = targetSize;
  off.height = targetSize;
  const ctx = off.getContext("2d");
  if (!ctx) return new Uint8ClampedArray(targetSize * targetSize);
  ctx.drawImage(img, 0, 0, targetSize, targetSize);
  const data = ctx.getImageData(0, 0, targetSize, targetSize).data;
  const bytes = new Uint8ClampedArray(targetSize * targetSize);
  for (let i = 0; i < bytes.length; i++) {
    bytes[i] = data[i * 4];
  }
  return bytes;
}

function drawRetinalPanel(
  canvas: HTMLCanvasElement,
  baseImg: HTMLImageElement,
  camBytes: Uint8ClampedArray | null,
  options: {
    opacity: number;
    palette: HeatmapPalette;
    threshold: number;
    showCrosshair: boolean;
    eyeLaterality: EyeLaterality;
    zoom: number;
    pan: { x: number; y: number };
  },
) {
  const size = canvas.width;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  ctx.clearRect(0, 0, size, size);
  ctx.fillStyle = "#0a0a0b";
  ctx.fillRect(0, 0, size, size);

  ctx.save();
  ctx.translate(size / 2 + options.pan.x, size / 2 + options.pan.y);
  ctx.scale(options.zoom, options.zoom);
  ctx.translate(-size / 2, -size / 2);

  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(baseImg, 0, 0, size, size);

  if (camBytes && options.opacity > 0.01) {
    const camSize = 224;
    const heatCanvas = document.createElement("canvas");
    heatCanvas.width = camSize;
    heatCanvas.height = camSize;
    const hCtx = heatCanvas.getContext("2d");
    if (hCtx) {
      const imgData = hCtx.createImageData(camSize, camSize);
      const px = imgData.data;
      for (let i = 0; i < camBytes.length; i++) {
        const val = camBytes[i] / 255;
        const [r, g, b, alphaScale] = samplePaletteRgb(
          val,
          options.palette,
          options.threshold,
        );
        px[i * 4] = r;
        px[i * 4 + 1] = g;
        px[i * 4 + 2] = b;
        px[i * 4 + 3] = Math.round(255 * alphaScale);
      }
      hCtx.putImageData(imgData, 0, 0);

      ctx.save();
      ctx.globalAlpha = options.opacity;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(heatCanvas, 0, 0, size, size);
      ctx.restore();
    }
  }

  // Optical reticle overlay calibrated to OD / OS anatomy
  if (options.showCrosshair) {
    ctx.save();
    ctx.strokeStyle = "rgba(237, 237, 237, 0.42)";
    ctx.lineWidth = 1 / options.zoom;
    ctx.setLineDash([4 / options.zoom, 4 / options.zoom]);

    ctx.beginPath();
    ctx.moveTo(size / 2, 16);
    ctx.lineTo(size / 2, size - 16);
    ctx.moveTo(16, size / 2);
    ctx.lineTo(size - 16, size / 2);
    ctx.stroke();

    ctx.setLineDash([]);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.5)";
    ctx.beginPath();
    ctx.arc(size / 2, size / 2, size * 0.44, 0, Math.PI * 2);
    ctx.stroke();

    const labels =
      options.eyeLaterality === "OS"
        ? { tl: "ST", tr: "SN", bl: "IT", br: "IN" }
        : { tl: "SN", tr: "ST", bl: "IN", br: "IT" };

    ctx.font = `500 ${Math.round(12 / options.zoom)}px "IBM Plex Mono", monospace`;
    ctx.fillStyle = "rgba(237, 237, 237, 0.88)";
    ctx.fillText(labels.tl, 16, 26);
    ctx.fillText(labels.tr, size - 32, 26);
    ctx.fillText(labels.bl, 16, size - 16);
    ctx.fillText(labels.br, size - 32, size - 16);
    ctx.restore();
  }

  ctx.restore();
}

export function RetinalCanvasViewer({
  images,
  eyeLaterality,
  lesionThreshold,
  isNativeTriageHead,
  onGrayCamReady,
}: RetinalCanvasViewerProps) {
  const [viewMode, setViewMode] = useState<"grid" | "focus">("grid");
  const [focusedPanel, setFocusedPanel] = useState<PanelKey>("severity");
  const [opacity, setOpacity] = useState<number>(0.48);
  const [palette, setPalette] = useState<HeatmapPalette>("jet");
  const [showCrosshair, setShowCrosshair] = useState<boolean>(true);
  const [zoom, setZoom] = useState<number>(1);
  const [pan, setPan] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null);

  const loadedAssetsRef = useRef<{
    baseImg: HTMLImageElement;
    sevCam: Uint8ClampedArray;
    triCam: Uint8ClampedArray;
  } | null>(null);
  const [assetsVersion, setAssetsVersion] = useState(0);

  const canvasDiscRef = useRef<HTMLCanvasElement | null>(null);
  const canvasSevRef = useRef<HTMLCanvasElement | null>(null);
  const canvasTriRef = useRef<HTMLCanvasElement | null>(null);
  const canvasFocusRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    let cancelled = false;
    Promise.all([
      loadImage(images.highres_cropped),
      loadImage(images.severity_cam_gray),
      loadImage(images.triage_cam_gray),
    ])
      .then(([baseImg, sevImg, triImg]) => {
        if (cancelled) return;
        const sevCam = extractGrayBytes(sevImg, 224);
        const triCam = extractGrayBytes(triImg, 224);
        loadedAssetsRef.current = { baseImg, sevCam, triCam };
        onGrayCamReady?.(sevCam, 224);
        setAssetsVersion((v) => v + 1);
      })
      .catch(() => {
        // ignore aborted image decode
      });

    return () => {
      cancelled = true;
    };
  }, [images, onGrayCamReady]);

  useEffect(() => {
    const assets = loadedAssetsRef.current;
    if (!assets) return;

    const sharedOpts = {
      opacity,
      palette,
      threshold: lesionThreshold,
      showCrosshair,
      eyeLaterality,
      zoom: viewMode === "focus" ? zoom : 1,
      pan: viewMode === "focus" ? pan : { x: 0, y: 0 },
    };

    if (viewMode === "grid") {
      if (canvasDiscRef.current) {
        drawRetinalPanel(canvasDiscRef.current, assets.baseImg, null, {
          ...sharedOpts,
          opacity: 0,
        });
      }
      if (canvasSevRef.current) {
        drawRetinalPanel(canvasSevRef.current, assets.baseImg, assets.sevCam, sharedOpts);
      }
      if (canvasTriRef.current) {
        drawRetinalPanel(canvasTriRef.current, assets.baseImg, assets.triCam, sharedOpts);
      }
    } else if (canvasFocusRef.current) {
      const cam =
        focusedPanel === "disc"
          ? null
          : focusedPanel === "severity"
            ? assets.sevCam
            : assets.triCam;
      drawRetinalPanel(canvasFocusRef.current, assets.baseImg, cam, sharedOpts);
    }
  }, [
    assetsVersion,
    viewMode,
    focusedPanel,
    opacity,
    palette,
    lesionThreshold,
    showCrosshair,
    eyeLaterality,
    zoom,
    pan,
  ]);

  const handleDownloadFocused = () => {
    const targetCanvas =
      viewMode === "focus"
        ? canvasFocusRef.current
        : canvasSevRef.current;
    if (!targetCanvas) return;
    const link = document.createElement("a");
    link.download = `retina_ai_${focusedPanel}_view.png`;
    link.href = targetCanvas.toDataURL("image/png");
    link.click();
  };

  const colorbarGradient =
    palette === "inferno"
      ? "linear-gradient(90deg, #000004 0%, #57106e 35%, #bc3754 65%, #fcffa4 100%)"
      : palette === "lesion_mask"
        ? "linear-gradient(90deg, rgba(255,215,40,0.2) 0%, #f59e0b 55%, #ef4444 100%)"
        : "linear-gradient(90deg, #00008f 0%, #0060ff 24%, #00ff9f 50%, #ffdf00 75%, #8f0000 100%)";

  return (
    <section className="clinical-panel rounded-2xl p-5 space-y-4">
      {/* Viewer Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-[var(--border-subtle)]">
        <div className="inline-flex items-center gap-1 p-1 rounded-lg bg-[var(--bg-rail)] border border-[var(--border-subtle)]">
          <button
            type="button"
            onClick={() => {
              setViewMode("grid");
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className={`h-8 px-3 rounded-md inline-flex items-center gap-2 text-xs font-medium border cursor-pointer transition-[background-color,color,border-color] duration-150 ${
              viewMode === "grid"
                ? "active-row-step text-[var(--text-primary)]"
                : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Grid size={16} strokeWidth={1.5} />
            <span>3-up view</span>
          </button>

          <button
            type="button"
            onClick={() => setViewMode("focus")}
            className={`h-8 px-3 rounded-md inline-flex items-center gap-2 text-xs font-medium border cursor-pointer transition-[background-color,color,border-color] duration-150 ${
              viewMode === "focus"
                ? "active-row-step text-[var(--text-primary)]"
                : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Maximize2 size={16} strokeWidth={1.5} />
            <span>Inspect &amp; zoom</span>
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-xs">
            <label htmlFor="cam-opacity" className="text-[var(--text-secondary)]">
              CAM opacity
            </label>
            <input
              id="cam-opacity"
              type="range"
              min={0}
              max={1}
              step={0.02}
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
              className="w-24 accent-[var(--accent)] cursor-pointer"
            />
            <span className="font-mono-num w-9 text-right text-[var(--text-primary)]">
              {Math.round(opacity * 100)}%
            </span>
          </div>

          <select
            aria-label="Saliency colormap"
            value={palette}
            onChange={(e) => setPalette(e.target.value as HeatmapPalette)}
            className="clinical-input h-8 rounded-lg px-3 text-xs font-medium cursor-pointer"
          >
            <option value="jet">Clinical JET</option>
            <option value="inferno">Thermal Inferno</option>
            <option value="lesion_mask">Lesion Mask (≥ τ)</option>
          </select>

          <button
            type="button"
            onClick={() => setShowCrosshair((v) => !v)}
            className={`h-8 px-3 rounded-lg inline-flex items-center gap-2 text-xs font-medium border cursor-pointer transition-colors duration-150 ${
              showCrosshair
                ? "bg-[var(--accent-soft)] border-[var(--accent-border)] text-[var(--text-primary)]"
                : "bg-[var(--bg-elevated)] border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
            }`}
          >
            <Crosshair
              size={16}
              strokeWidth={1.5}
              className={showCrosshair ? "text-[var(--accent-ink)]" : "text-[var(--text-muted)]"}
            />
            <span>Reticle</span>
          </button>

          <button
            type="button"
            onClick={handleDownloadFocused}
            title="Export canvas PNG"
            className="h-8 px-3 rounded-lg inline-flex items-center gap-2 text-xs font-medium bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] hover:border-[var(--border-strong)] transition-colors duration-150 cursor-pointer"
          >
            <Download size={16} strokeWidth={1.5} />
            <span className="hidden sm:inline">PNG</span>
          </button>
        </div>
      </div>

      {/* Canvas Stage */}
      {viewMode === "grid" ? (
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          {(
            [
              {
                key: "disc" as const,
                ref: canvasDiscRef,
                title: "Standardized fundus disc",
                meta: "Input",
                sub: "Cropped & illumination-normalized disc",
              },
              {
                key: "severity" as const,
                ref: canvasSevRef,
                title: "Severity Grad-CAM",
                meta: "FPN P2 · 28×28",
                sub: "Focal microaneurysms & blot hemorrhages",
              },
              {
                key: "triage" as const,
                ref: canvasTriRef,
                title: "Triage Grad-CAM",
                meta: isNativeTriageHead ? "FPN P4 · 7×7" : "5-class proxy",
                sub: isNativeTriageHead
                  ? "Global sight-threatening referral context"
                  : "Stage 0/1 gradient proxy (baseline)",
              },
            ]
          ).map((panel) => (
            <div
              key={panel.key}
              className="clinical-card rounded-xl p-3 flex flex-col gap-2"
            >
              <div className="flex items-baseline justify-between gap-2">
                <span className="text-[13px] font-medium text-[var(--text-primary)]">
                  {panel.title}
                </span>
                <span className="text-xs font-mono-num text-[var(--text-muted)] shrink-0">
                  {panel.meta}
                </span>
              </div>
              <button
                type="button"
                onClick={() => {
                  setFocusedPanel(panel.key);
                  setViewMode("focus");
                }}
                title="Inspect and zoom"
                className="relative rounded-md overflow-hidden bg-black aspect-square cursor-zoom-in border border-[var(--border-subtle)] p-0 block w-full"
              >
                <canvas ref={panel.ref} width={448} height={448} className="w-full h-full block" />
              </button>
              <p className="text-xs text-[var(--text-muted)]">{panel.sub}</p>
            </div>
          ))}
        </div>
      ) : (
        <div className="space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="inline-flex items-center gap-1 p-1 rounded-lg bg-[var(--bg-rail)] border border-[var(--border-subtle)]">
              {(
                [
                  { id: "disc", label: "Standardized disc" },
                  { id: "severity", label: "Severity (P2)" },
                  { id: "triage", label: "Triage (P4)" },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFocusedPanel(tab.id)}
                  className={`h-8 px-3 rounded-md text-xs font-medium border cursor-pointer transition-colors duration-150 ${
                    focusedPanel === tab.id
                      ? "active-row-step text-[var(--text-primary)]"
                      : "border-transparent text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(1, Number((z - 0.5).toFixed(1))))}
                className="w-8 h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] inline-flex items-center justify-center cursor-pointer transition-colors duration-150"
                title="Zoom out"
                aria-label="Zoom out"
              >
                <ZoomOut size={16} strokeWidth={1.5} />
              </button>
              <span className="font-mono-num text-xs px-2 text-[var(--text-primary)] min-w-[48px] text-center">
                {zoom.toFixed(1)}×
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(4, Number((z + 0.5).toFixed(1))))}
                className="w-8 h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] inline-flex items-center justify-center cursor-pointer transition-colors duration-150"
                title="Zoom in"
                aria-label="Zoom in"
              >
                <ZoomIn size={16} strokeWidth={1.5} />
              </button>
              <button
                type="button"
                onClick={() => {
                  setZoom(1);
                  setPan({ x: 0, y: 0 });
                }}
                className="w-8 h-8 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)] text-[var(--text-secondary)] hover:text-[var(--text-primary)] inline-flex items-center justify-center cursor-pointer transition-colors duration-150"
                title="Reset pan and zoom"
                aria-label="Reset pan and zoom"
              >
                <RotateCcw size={16} strokeWidth={1.5} />
              </button>
            </div>
          </div>

          <div
            onWheel={(e) => {
              e.preventDefault();
              const delta = e.deltaY < 0 ? 0.25 : -0.25;
              setZoom((z) => Math.min(4, Math.max(1, Number((z + delta).toFixed(2)))));
            }}
            onMouseDown={(e) => setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y })}
            onMouseMove={(e) => {
              if (!dragStart) return;
              setPan({ x: e.clientX - dragStart.x, y: e.clientY - dragStart.y });
            }}
            onMouseUp={() => setDragStart(null)}
            onMouseLeave={() => setDragStart(null)}
            className="rounded-xl overflow-hidden bg-black max-w-[520px] aspect-square mx-auto border border-[var(--border-strong)] cursor-grab active:cursor-grabbing"
          >
            <canvas ref={canvasFocusRef} width={520} height={520} className="w-full h-full block" />
          </div>
          <p className="text-xs text-center text-[var(--text-muted)]">
            Scroll to zoom (1.0× – 4.0×) · Drag to pan macular and optic disc vasculature
          </p>
        </div>
      )}

      {/* Calibrated Saliency Scale */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 pt-1 text-xs text-[var(--text-secondary)]">
        <div className="flex items-center gap-3 flex-1">
          <span className="whitespace-nowrap">Grad-CAM saliency</span>
          <div className="relative flex-1 max-w-xs h-2 rounded bg-[var(--bg-rail)] overflow-hidden border border-[var(--border-subtle)]">
            <div className="w-full h-full" style={{ background: colorbarGradient }} />
            <div
              className="absolute top-0 bottom-0 w-0.5 bg-white"
              style={{ left: `${lesionThreshold * 100}%` }}
              title={`Lesion threshold τ = ${lesionThreshold.toFixed(2)}`}
            />
          </div>
          <span className="font-mono-num text-xs text-[var(--text-muted)]">
            0.00 · τ {lesionThreshold.toFixed(2)} · 1.00
          </span>
        </div>
        <span className="text-xs text-[var(--text-muted)]">
          Pixels ≥ τ contribute to active lesion burden
        </span>
      </div>
    </section>
  );
}
