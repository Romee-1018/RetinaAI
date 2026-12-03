interface ReticleMarkProps {
  size?: number;
  className?: string;
}

/** Flat monochrome optical fundus reticle — the workstation's signature mark. */
export function ReticleMark({ size = 24, className = "" }: ReticleMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      fill="none"
      aria-hidden="true"
      className={className}
    >
      <circle
        cx="14"
        cy="14"
        r="11.5"
        stroke="currentColor"
        strokeOpacity="0.28"
        strokeWidth="1.25"
      />
      <circle
        cx="14"
        cy="14"
        r="6.5"
        stroke="var(--accent)"
        strokeWidth="1.4"
      />
      <circle cx="14" cy="14" r="1.75" fill="var(--accent)" />
      <path
        d="M14 1.5V5M14 23V26.5M1.5 14H5M23 14H26.5"
        stroke="currentColor"
        strokeOpacity="0.65"
        strokeWidth="1.25"
        strokeLinecap="round"
      />
    </svg>
  );
}
