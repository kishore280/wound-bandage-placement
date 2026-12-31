import { useId, useState } from "react";

interface CompareSliderProps {
  beforeSrc: string;
  afterSrc: string;
  beforeLabel?: string;
  afterLabel?: string;
  onSeedClick?: (xNorm: number, yNorm: number) => void;
  seedActive?: boolean;
  seedPoint?: { xNorm: number; yNorm: number } | null;
  overlaySrc?: string | null;
  overlayOpacity?: number;
}

export function CompareSlider({
  beforeSrc,
  afterSrc,
  beforeLabel = "Original",
  afterLabel = "Placed",
  onSeedClick,
  seedActive = false,
  seedPoint = null,
  overlaySrc = null,
  overlayOpacity = 0.45,
}: CompareSliderProps) {
  const [split, setSplit] = useState(50);
  const sliderId = useId();

  function handleImageClick(event: React.MouseEvent<HTMLDivElement>) {
    if (!seedActive || !onSeedClick) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const xNorm = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    const yNorm = Math.max(0, Math.min(1, (event.clientY - rect.top) / rect.height));
    onSeedClick(xNorm, yNorm);
  }

  return (
    <div className="compare-wrap">
      <div
        className={`compare-stage ${seedActive ? "seed-cursor" : ""}`}
        onClick={handleImageClick}
      >
        <img
          src={afterSrc}
          alt={afterLabel}
          className="compare-img"
          draggable={false}
        />
        <div
          className="compare-before-clip"
          style={{ clipPath: `inset(0 ${100 - split}% 0 0)` }}
        >
          <img
            src={beforeSrc}
            alt={beforeLabel}
            className="compare-img"
            draggable={false}
          />
        </div>

        {overlaySrc && overlayOpacity > 0 && (
          <img
            src={overlaySrc}
            alt=""
            aria-hidden="true"
            className="compare-overlay-layer"
            style={{ opacity: overlayOpacity }}
            draggable={false}
          />
        )}

        <span className="stage-tag tag-left">{beforeLabel}</span>
        <span className="stage-tag tag-right">{afterLabel}</span>

        <div className="compare-divider" style={{ left: `${split}%` }} aria-hidden="true">
          <div className="compare-handle">
            <svg width="16" height="16" viewBox="0 0 16 16" fill="none">
              <path
                d="M6 4L2.5 8L6 12M10 4L13.5 8L10 12"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        {seedPoint && (
          <div
            className="seed-pin"
            style={{
              left: `${seedPoint.xNorm * 100}%`,
              top: `${seedPoint.yNorm * 100}%`,
            }}
            aria-hidden="true"
          />
        )}

        {!seedActive && (
          <input
            id={sliderId}
            type="range"
            min={0}
            max={100}
            step={0.5}
            value={split}
            aria-label="Before and after comparison position"
            aria-valuetext={`${Math.round(split)}% original, ${Math.round(100 - split)}% placed`}
            onChange={(e) => setSplit(Number(e.target.value))}
            className="compare-range-overlay"
          />
        )}
      </div>

      <div className="compare-bar">
        <label htmlFor={`${sliderId}-bar`} className="compare-bar-label">
          Split
        </label>
        <input
          id={`${sliderId}-bar`}
          type="range"
          min={0}
          max={100}
          step={1}
          value={split}
          aria-valuetext={`${Math.round(split)}% original`}
          onChange={(e) => setSplit(Number(e.target.value))}
          className="range-input"
        />
        <span className="mono compare-pct">{Math.round(split)}%</span>
      </div>
    </div>
  );
}
