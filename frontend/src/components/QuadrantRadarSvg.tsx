import type { EyeLaterality } from "../types/clinical";

interface QuadrantRadarSvgProps {
  quadrantScores: Record<string, number>;
  peakQuadrant: string;
  eyeLaterality: EyeLaterality;
}

export function QuadrantRadarSvg({
  quadrantScores,
  peakQuadrant,
  eyeLaterality,
}: QuadrantRadarSvgProps) {
  const sn = quadrantScores["Superior-Nasal (SN)"] ?? 0;
  const st = quadrantScores["Superior-Temporal (ST)"] ?? 0;
  const inVal = quadrantScores["Inferior-Nasal (IN)"] ?? 0;
  const it = quadrantScores["Inferior-Temporal (IT)"] ?? 0;

  const cells =
    eyeLaterality === "OS"
      ? [
          { key: "Superior-Temporal (ST)", short: "ST", score: st, path: "M 100 100 L 100 16 A 84 84 0 0 0 16 100 Z", lx: 56, ly: 60 },
          { key: "Superior-Nasal (SN)", short: "SN", score: sn, path: "M 100 100 L 184 100 A 84 84 0 0 0 100 16 Z", lx: 144, ly: 60 },
          { key: "Inferior-Temporal (IT)", short: "IT", score: it, path: "M 100 100 L 16 100 A 84 84 0 0 0 100 184 Z", lx: 56, ly: 142 },
          { key: "Inferior-Nasal (IN)", short: "IN", score: inVal, path: "M 100 100 L 100 184 A 84 84 0 0 0 184 100 Z", lx: 144, ly: 142 },
        ]
      : [
          { key: "Superior-Nasal (SN)", short: "SN", score: sn, path: "M 100 100 L 100 16 A 84 84 0 0 0 16 100 Z", lx: 56, ly: 60 },
          { key: "Superior-Temporal (ST)", short: "ST", score: st, path: "M 100 100 L 184 100 A 84 84 0 0 0 100 16 Z", lx: 144, ly: 60 },
          { key: "Inferior-Nasal (IN)", short: "IN", score: inVal, path: "M 100 100 L 16 100 A 84 84 0 0 0 100 184 Z", lx: 56, ly: 142 },
          { key: "Inferior-Temporal (IT)", short: "IT", score: it, path: "M 100 100 L 100 184 A 84 84 0 0 0 184 100 Z", lx: 144, ly: 142 },
        ];

  const maxScore = Math.max(...cells.map((c) => c.score), 0.01);

  return (
    <div className="flex flex-col sm:flex-row items-center gap-5">
      <div className="shrink-0">
        <svg viewBox="0 0 200 200" className="w-36 h-36">
          <circle
            cx="100"
            cy="100"
            r="88"
            fill="none"
            stroke="var(--border-strong)"
            strokeWidth="1"
          />
          {cells.map((c) => {
            const isPeak = c.key === peakQuadrant;
            const norm = c.score / maxScore;
            const fill = isPeak
              ? `rgba(229, 169, 60, ${0.14 + norm * 0.22})`
              : `rgba(161, 161, 166, ${0.05 + norm * 0.12})`;
            const stroke = isPeak ? "var(--warning)" : "var(--border-strong)";

            return (
              <g key={c.key}>
                <path d={c.path} fill={fill} stroke={stroke} strokeWidth={isPeak ? 1.5 : 1} />
                <text
                  x={c.lx}
                  y={c.ly - 4}
                  textAnchor="middle"
                  className="text-[11px] font-medium"
                  fill={isPeak ? "var(--warning)" : "var(--text-primary)"}
                >
                  {c.short}
                </text>
                <text
                  x={c.lx}
                  y={c.ly + 11}
                  textAnchor="middle"
                  className="text-[11px] font-mono-num"
                  fill="var(--text-secondary)"
                >
                  {(c.score * 100).toFixed(1)}%
                </text>
              </g>
            );
          })}
          {/* Optic disc reference marker */}
          <circle
            cx={eyeLaterality === "OS" ? 132 : 68}
            cy="100"
            r="8"
            fill="none"
            stroke="var(--text-muted)"
            strokeWidth="1"
            strokeDasharray="2 2"
          />
          <circle cx="100" cy="100" r="2.5" fill="var(--accent)" />
        </svg>
        <div className="text-xs text-center font-mono-num text-[var(--text-muted)] mt-1">
          {eyeLaterality === "OD" ? "Nasal ← | → Temporal" : "Temporal ← | → Nasal"}
        </div>
      </div>

      <div className="flex-1 w-full space-y-3">
        {Object.entries(quadrantScores).map(([name, val]) => {
          const isPeak = name === peakQuadrant;
          const pct = Math.min(100, Math.max(0, val * 100));
          return (
            <div key={name} className="space-y-1">
              <div className="flex items-center justify-between gap-2 text-xs">
                <span className={isPeak ? "font-medium text-[var(--text-primary)]" : "text-[var(--text-secondary)]"}>
                  {name}
                  {isPeak ? " · Peak" : ""}
                </span>
                <span className="font-mono-num font-medium text-[var(--text-primary)]">
                  {pct.toFixed(1)}%
                </span>
              </div>
              <div className="h-1 w-full rounded bg-[var(--bg-rail)] overflow-hidden">
                <div
                  className="h-full rounded transition-[width] duration-300"
                  style={{
                    width: `${Math.max(pct, 2)}%`,
                    backgroundColor: isPeak ? "var(--warning)" : "var(--text-muted)",
                    opacity: isPeak ? 1 : 0.45,
                  }}
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
