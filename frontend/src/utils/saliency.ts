import type { EyeLaterality, HeatmapPalette } from "../types/clinical";

export interface StageStyle {
  idx: number;
  label: string;
  shortLabel: string;
  color: string;
}

export const STAGE_STYLES: StageStyle[] = [
  {
    idx: 0,
    label: "No DR",
    shortLabel: "Stage 0",
    color: "var(--positive)",
  },
  {
    idx: 1,
    label: "Mild",
    shortLabel: "Stage 1",
    color: "var(--accent-ink)",
  },
  {
    idx: 2,
    label: "Moderate",
    shortLabel: "Stage 2",
    color: "var(--warning)",
  },
  {
    idx: 3,
    label: "Severe",
    shortLabel: "Stage 3",
    color: "var(--urgent)",
  },
  {
    idx: 4,
    label: "Proliferative DR",
    shortLabel: "Stage 4",
    color: "var(--negative)",
  },
];

// Precomputed 256-entry RGB lookup tables matching OpenCV JET & Inferno-like thermal palettes
const JET_LUT = new Uint8ClampedArray(256 * 3);
const INFERNO_LUT = new Uint8ClampedArray(256 * 3);

function initLuts(): void {
  for (let i = 0; i < 256; i++) {
    const v = i / 255;

    // OpenCV-style JET colormap
    const rJ = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 3)));
    const gJ = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 2)));
    const bJ = Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - 1)));
    JET_LUT[i * 3] = Math.round(rJ * 255);
    JET_LUT[i * 3 + 1] = Math.round(gJ * 255);
    JET_LUT[i * 3 + 2] = Math.round(bJ * 255);

    // High-contrast medical thermal (dark purple -> magenta -> orange -> bright gold)
    const rI = Math.min(1, Math.max(0, v < 0.35 ? (v / 0.35) * 0.58 : 0.58 + ((v - 0.35) / 0.65) * 0.42));
    const gI = Math.min(1, Math.max(0, v < 0.4 ? 0.04 : ((v - 0.4) / 0.6) * 0.96));
    const bI = Math.min(
      1,
      Math.max(
        0,
        v < 0.25 ? (v / 0.25) * 0.55 : v < 0.65 ? 0.55 - ((v - 0.25) / 0.4) * 0.45 : ((v - 0.65) / 0.35) * 0.72,
      ),
    );
    INFERNO_LUT[i * 3] = Math.round(rI * 255);
    INFERNO_LUT[i * 3 + 1] = Math.round(gI * 255);
    INFERNO_LUT[i * 3 + 2] = Math.round(bI * 255);
  }
}

initLuts();

export function samplePaletteRgb(
  value01: number,
  palette: HeatmapPalette,
  threshold: number,
): [number, number, number, number] {
  const clamped = Math.min(1, Math.max(0, value01));
  const idx = Math.round(clamped * 255);

  if (palette === "lesion_mask") {
    if (clamped < threshold) {
      return [0, 0, 0, 0];
    }
    const normAbove = (clamped - threshold) / Math.max(1 - threshold, 0.01);
    const r = 255;
    const g = Math.round(215 - normAbove * 165);
    const b = Math.round(40 - normAbove * 40);
    return [r, g, b, 0.35 + normAbove * 0.65];
  }

  const lut = palette === "inferno" ? INFERNO_LUT : JET_LUT;
  return [lut[idx * 3], lut[idx * 3 + 1], lut[idx * 3 + 2], 1];
}

export function computeLiveQuantification(
  grayCamBytes: Uint8ClampedArray,
  size: number,
  threshold: number,
  eyeLaterality: EyeLaterality,
): {
  involvementPercentage: number;
  peakQuadrant: string;
  quadrantScores: Record<string, number>;
} {
  const cy = Math.floor(size / 2);
  const cx = Math.floor(size / 2);
  const r = Math.min(cx, cy, size - cy, size - cx);
  const rSq = r * r;

  let discArea = 0;
  let activeArea = 0;

  let tlSum = 0;
  let tlCnt = 0;
  let trSum = 0;
  let trCnt = 0;
  let blSum = 0;
  let blCnt = 0;
  let brSum = 0;
  let brCnt = 0;

  for (let y = 0; y < size; y++) {
    const dy = y - cy;
    for (let x = 0; x < size; x++) {
      const dx = x - cx;
      if (dx * dx + dy * dy <= rSq) {
        const val = grayCamBytes[y * size + x] / 255;
        discArea += 1;
        if (val >= threshold) {
          activeArea += 1;
        }
        if (y < cy && x < cx) {
          tlSum += val;
          tlCnt += 1;
        } else if (y < cy && x >= cx) {
          trSum += val;
          trCnt += 1;
        } else if (y >= cy && x < cx) {
          blSum += val;
          blCnt += 1;
        } else {
          brSum += val;
          brCnt += 1;
        }
      }
    }
  }

  const tl = tlCnt > 0 ? tlSum / tlCnt : 0;
  const tr = trCnt > 0 ? trSum / trCnt : 0;
  const bl = blCnt > 0 ? blSum / blCnt : 0;
  const br = brCnt > 0 ? brSum / brCnt : 0;

  const quadrantScores: Record<string, number> =
    eyeLaterality === "OS"
      ? {
          "Superior-Temporal (ST)": tl,
          "Superior-Nasal (SN)": tr,
          "Inferior-Temporal (IT)": bl,
          "Inferior-Nasal (IN)": br,
        }
      : {
          "Superior-Nasal (SN)": tl,
          "Superior-Temporal (ST)": tr,
          "Inferior-Nasal (IN)": bl,
          "Inferior-Temporal (IT)": br,
        };

  let peakQuadrant = Object.keys(quadrantScores)[0];
  let bestScore = -1;
  for (const [name, score] of Object.entries(quadrantScores)) {
    if (score > bestScore) {
      bestScore = score;
      peakQuadrant = name;
    }
  }

  return {
    involvementPercentage: (activeArea / Math.max(discArea, 1)) * 100,
    peakQuadrant,
    quadrantScores,
  };
}
