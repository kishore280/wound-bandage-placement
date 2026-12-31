import { useEffect, useMemo, useRef, useState } from "react";
import { CompareSlider } from "./components/CompareSlider";
import type {
  ApproachPayload,
  PlacementResponse,
  ReportPayload,
  SampleItem,
} from "./types";

type NavTab = "studio" | "approach" | "report";
type ViewTab = "compare" | "quad" | "result" | "crop" | "variants";
type OverlayLayer = "none" | "mask" | "depth";
type GroupFilter = "all" | SampleItem["group"];

const GROUP_LABELS: Record<GroupFilter, string> = {
  all: "All",
  arms: "Arms",
  real_world: "Real-World",
  controls: "No-Wound",
};

export default function App() {
  const [nav, setNav] = useState<NavTab>("studio");
  const [view, setView] = useState<ViewTab>("compare");
  const [inspectorOpen, setInspectorOpen] = useState(true);

  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [groupFilter, setGroupFilter] = useState<GroupFilter>("all");
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);

  const [style, setStyle] = useState<"photo" | "procedural">("photo");
  const [rotationOffset, setRotationOffset] = useState(0);
  const [seedActive, setSeedActive] = useState(false);
  const [seedNorm, setSeedNorm] = useState<{ xNorm: number; yNorm: number } | null>(null);

  const [overlayLayer, setOverlayLayer] = useState<OverlayLayer>("none");
  const [overlayOpacity, setOverlayOpacity] = useState(0.5);

  const [loading, setLoading] = useState(false);
  const [loadingVariants, setLoadingVariants] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PlacementResponse | null>(null);

  const [approach, setApproach] = useState<ApproachPayload | null>(null);
  const [report, setReport] = useState<ReportPayload | null>(null);

  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useEffect(() => {
    fetch("/api/samples")
      .then((r) => r.json())
      .then((data) => {
        const list: SampleItem[] = data.samples ?? [];
        setSamples(list);
        if (list.length > 0) {
          setSelectedSampleId(list[0].id);
          void runPlacement({
            sampleId: list[0].id,
            file: null,
            style: "photo",
            rotation: 0,
            includeVariants: false,
          });
        }
      })
      .catch(() => setErrorMsg("Could not reach backend API on /api/samples."));
  }, []);

  useEffect(() => {
    if (nav === "approach" && !approach) {
      fetch("/api/approach")
        .then((r) => r.json())
        .then(setApproach)
        .catch(() => {});
    }
    if (nav === "report" && !report) {
      fetch("/api/report")
        .then((r) => r.json())
        .then(setReport)
        .catch(() => {});
    }
  }, [nav, approach, report]);

  async function runPlacement(opts: {
    sampleId: string | null;
    file: File | null;
    style: "photo" | "procedural";
    rotation: number;
    includeVariants: boolean;
    seed?: { xNorm: number; yNorm: number } | null;
  }) {
    if (!opts.sampleId && !opts.file) return;
    if (opts.includeVariants) setLoadingVariants(true);
    else setLoading(true);
    setErrorMsg(null);

    try {
      const fd = new FormData();
      if (opts.file) fd.append("file", opts.file);
      else if (opts.sampleId) fd.append("sample_id", opts.sampleId);
      fd.append("style", opts.style);
      fd.append("rotation_offset", String(opts.rotation));
      fd.append("include_variants", opts.includeVariants ? "true" : "false");
      if (opts.seed && result?.width && result?.height) {
        fd.append("point_x", String(Math.round(opts.seed.xNorm * result.width)));
        fd.append("point_y", String(Math.round(opts.seed.yNorm * result.height)));
      }

      const res = await fetch("/api/place", { method: "POST", body: fd });
      const data: PlacementResponse = await res.json();
      setResult(data);
      if (data.refused) {
        setView("compare");
        setOverlayLayer("none");
      } else if (opts.includeVariants && data.variants && data.variants.length > 0) {
        setView("variants");
      } else if (view === "variants") {
        setView("compare");
      }
    } catch {
      setErrorMsg("Pipeline request failed. Check that the backend server is running.");
    } finally {
      setLoading(false);
      setLoadingVariants(false);
    }
  }

  function handleSelectSample(item: SampleItem) {
    setUploadedFile(null);
    setSelectedSampleId(item.id);
    setSeedNorm(null);
    setSeedActive(false);
    void runPlacement({
      sampleId: item.id,
      file: null,
      style,
      rotation: rotationOffset,
      includeVariants: false,
    });
  }

  function handleFile(file: File | null) {
    if (!file) return;
    setUploadedFile(file);
    setSelectedSampleId(null);
    setSeedNorm(null);
    setSeedActive(false);
    void runPlacement({
      sampleId: null,
      file,
      style,
      rotation: rotationOffset,
      includeVariants: false,
    });
  }

  function handleSeedClick(xNorm: number, yNorm: number) {
    setSeedNorm({ xNorm, yNorm });
    setSeedActive(false);
    void runPlacement({
      sampleId: selectedSampleId,
      file: uploadedFile,
      style,
      rotation: rotationOffset,
      includeVariants: false,
      seed: { xNorm, yNorm },
    });
  }

  const filteredSamples = useMemo(
    () => (groupFilter === "all" ? samples : samples.filter((s) => s.group === groupFilter)),
    [samples, groupFilter]
  );

  const cliSnippet = useMemo(() => {
    const imgArg = uploadedFile
      ? `path/to/${uploadedFile.name}`
      : selectedSampleId
        ? `samples/${selectedSampleId}`
        : "samples/forearm_abrasion.jpg";
    const parts = [`bandage place --image ${imgArg} --out outputs`];
    if (rotationOffset !== 0) parts.push(`--rotation-offset ${rotationOffset}`);
    if (seedNorm && result?.width && result?.height) {
      parts.push(
        `--point ${Math.round(seedNorm.xNorm * result.width)},${Math.round(seedNorm.yNorm * result.height)}`
      );
    }
    return parts.join(" ");
  }, [uploadedFile, selectedSampleId, rotationOffset, seedNorm, result]);

  const jsonSnippet = useMemo(() => {
    if (!result) return "{}";
    if (result.refused) {
      return JSON.stringify(
        { refused: true, error_type: result.error_type, reason: result.reason },
        null,
        2
      );
    }
    return JSON.stringify(
      {
        mode: result.mode,
        detector: result.detector,
        placement: result.placement,
        metrics: result.metrics,
        total_ms: result.total_ms,
        warnings: result.warnings,
      },
      null,
      2
    );
  }, [result]);

  function copyText(text: string, key: string) {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1500);
  }

  const activeOverlaySrc =
    !result || result.refused || !result.images
      ? null
      : overlayLayer === "mask"
        ? result.images.mask
        : overlayLayer === "depth"
          ? result.images.depth
          : null;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" aria-hidden="true">
            <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
              <rect
                x="3"
                y="8"
                width="18"
                height="8"
                rx="4"
                transform="rotate(-35 12 12)"
                stroke="currentColor"
                strokeWidth="2"
              />
              <rect
                x="9.5"
                y="9.5"
                width="5"
                height="5"
                rx="1"
                transform="rotate(-35 12 12)"
                fill="currentColor"
              />
            </svg>
          </div>
          <div>
            <h1 className="brand-title">Wound Band-Aid Placement</h1>
            <div className="brand-sub">WoundTrace ONNX · Depth Anything V2 · CPU VFX</div>
          </div>
        </div>

        <nav className="nav-tabs" role="tablist" aria-label="Workspace sections">
          {(
            [
              ["studio", "Studio"],
              ["approach", "Approach Note"],
              ["report", "Test Report"],
            ] as Array<[NavTab, string]>
          ).map(([id, label]) => (
            <button
              key={id}
              type="button"
              role="tab"
              aria-selected={nav === id}
              className="nav-tab"
              onClick={() => setNav(id)}
            >
              {label}
            </button>
          ))}
        </nav>

        <div className="topbar-actions">
          {nav === "studio" && (
            <>
              <button
                type="button"
                className="ghost-btn"
                onClick={() => dialogRef.current?.showModal()}
                disabled={!result}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <path
                    d="M8 9l-3 3 3 3m8-6l3 3-3 3M14 5l-4 14"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
                CLI / JSON
              </button>
              <button
                type="button"
                className="ghost-btn"
                aria-expanded={inspectorOpen}
                onClick={() => setInspectorOpen((prev) => !prev)}
              >
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                  <rect x="3" y="4" width="18" height="16" rx="2" stroke="currentColor" strokeWidth="1.8" />
                  <path d="M15 4v16" stroke="currentColor" strokeWidth="1.8" />
                </svg>
                {inspectorOpen ? "Hide Inspector" : "Inspector"}
              </button>
            </>
          )}
        </div>
      </header>

      {nav === "studio" && (
        <main className={`canvas-workspace ${inspectorOpen ? "with-inspector" : "full-canvas"}`}>
          <section className="stage-col">
            <div className="stage-toolbar">
              <div className="view-tabs" role="tablist" aria-label="Output view">
                {(
                  [
                    ["compare", "Compare"],
                    ["quad", "2×2 Quad"],
                    ["result", "Result"],
                    ["crop", "1:1 Crop"],
                    ["variants", "Variants"],
                  ] as Array<[ViewTab, string]>
                ).map(([id, label]) => (
                  <button
                    key={id}
                    type="button"
                    role="tab"
                    aria-selected={view === id}
                    disabled={
                      (result?.refused && id !== "compare") ||
                      (id === "variants" && (!result?.variants || result.variants.length === 0))
                    }
                    className="view-tab"
                    onClick={() => setView(id)}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {!result?.refused && (view === "compare" || view === "result") && (
                <div className="overlay-bar" aria-label="Overlay layers">
                  <span className="overlay-label">Overlay</span>
                  {(["none", "mask", "depth"] as OverlayLayer[]).map((layer) => (
                    <button
                      key={layer}
                      type="button"
                      disabled={layer === "depth" && !result?.images?.depth}
                      className={`chip-btn ${overlayLayer === layer ? "active" : ""}`}
                      onClick={() => setOverlayLayer(layer)}
                    >
                      {layer === "none" ? "Off" : layer === "mask" ? "Mask" : "Depth"}
                    </button>
                  ))}
                  {overlayLayer !== "none" && (
                    <input
                      type="range"
                      min={0.1}
                      max={1}
                      step={0.05}
                      value={overlayOpacity}
                      aria-label="Overlay opacity"
                      onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                      className="range-input overlay-range"
                    />
                  )}
                </div>
              )}

              <div className="stage-actions">
                {result && (
                  <span
                    className={`badge ${
                      result.refused ? "refused" : result.mode === "WRAP" ? "wrap" : ""
                    }`}
                  >
                    {result.refused ? "REFUSED" : result.mode ?? "FLAT"}
                  </span>
                )}
                {result && !result.refused && result.images?.result && (
                  <a
                    href={result.images.result}
                    download="bandage_result.png"
                    className="icon-link"
                  >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <path
                        d="M12 4v12m0 0l-4-4m4 4l4-4M4 18v2a1 1 0 001 1h14a1 1 0 001-1v-2"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                    PNG
                  </a>
                )}
              </div>
            </div>

            {errorMsg && (
              <div className="refusal-box" style={{ borderRadius: 10, border: "1px solid #fca5a5" }}>
                <p className="refusal-title">Error</p>
                <p className="refusal-reason">{errorMsg}</p>
              </div>
            )}

            {(loading || loadingVariants) && (
              <div className="loading-banner" role="status">
                <div className="spinner" aria-hidden="true" />
                <span>
                  {loadingVariants
                    ? "Running all 9 variance settings on CPU…"
                    : "Running WoundTrace ONNX → Depth Anything V2 → VFX composite…"}
                </span>
              </div>
            )}

            <div className="viewer-card">
              {!result && !loading && (
                <div className="viewer-empty">
                  <h2>Pick a sample or upload a photo</h2>
                  <p>The pipeline runs locally on CPU and renders step-by-step diagnostics.</p>
                </div>
              )}

              {result?.refused && (
                <>
                  {result.original && (
                    <img src={result.original} alt="Input photo" className="single-img" />
                  )}
                  <div className="refusal-box">
                    <p className="refusal-title">Refused ({result.error_type})</p>
                    <p className="refusal-reason">{result.reason}</p>
                  </div>
                </>
              )}

              {result && !result.refused && result.images && (
                <>
                  {view === "compare" && (
                    <CompareSlider
                      beforeSrc={result.images.original}
                      afterSrc={result.images.result}
                      onSeedClick={handleSeedClick}
                      seedActive={seedActive}
                      seedPoint={seedNorm}
                      overlaySrc={activeOverlaySrc}
                      overlayOpacity={overlayOpacity}
                    />
                  )}
                  {view === "quad" && (
                    <div className="quad-grid">
                      <figure className="quad-cell">
                        <img src={result.images.original} alt="Original photo" />
                        <figcaption>Original</figcaption>
                      </figure>
                      <figure className="quad-cell">
                        <img src={result.images.mask} alt="Wound mask and footprint" />
                        <figcaption>Wound Mask</figcaption>
                      </figure>
                      <figure className="quad-cell">
                        {result.images.depth ? (
                          <img src={result.images.depth} alt="Depth Anything V2 depth map" />
                        ) : (
                          <div className="quad-placeholder">Depth unavailable</div>
                        )}
                        <figcaption>Depth Map</figcaption>
                      </figure>
                      <figure className="quad-cell">
                        <img src={result.images.result} alt="Placed band-aid result" />
                        <figcaption>Result ({result.mode})</figcaption>
                      </figure>
                    </div>
                  )}
                  {view === "result" && (
                    <div className="overlay-single-wrap">
                      <img src={result.images.result} alt="Band-aid placed result" className="single-img" />
                      {activeOverlaySrc && (
                        <img
                          src={activeOverlaySrc}
                          alt=""
                          aria-hidden="true"
                          className="compare-overlay-layer"
                          style={{ opacity: overlayOpacity }}
                        />
                      )}
                    </div>
                  )}
                  {view === "crop" && (
                    <img src={result.images.crop} alt="1:1 native detail crop" className="single-img" />
                  )}
                  {view === "variants" && result.variants && (
                    <div className="variants-grid">
                      {result.variants.map((v) => (
                        <div className="variant-card" key={v.name}>
                          {v.image && <img src={v.image} alt={`Variant ${v.name}`} />}
                          <div className="variant-meta">
                            <span className="variant-name">{v.name}</span>
                            {v.error ? (
                              <span style={{ color: "var(--danger)", fontSize: 11 }}>refused</span>
                            ) : (
                              <span className="mono" style={{ fontSize: 11, color: "var(--ink-muted)" }}>
                                exp {v.exposed_pct}% · ΔE {v.seam_delta_e00}
                              </span>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}
                </>
              )}
            </div>

            {/* Bottom Sample Filmstrip (Roboflow Playground pattern) */}
            <section className="panel filmstrip-panel" aria-label="Sample gallery">
              <div className="filmstrip-header">
                <h2 className="panel-heading" style={{ margin: 0 }}>
                  Samples
                </h2>
                <div className="filter-chips" role="group" aria-label="Filter samples">
                  {(["all", "arms", "real_world", "controls"] as GroupFilter[]).map((g) => (
                    <button
                      key={g}
                      type="button"
                      className={`chip-btn ${groupFilter === g ? "active" : ""}`}
                      onClick={() => setGroupFilter(g)}
                    >
                      {GROUP_LABELS[g]}
                    </button>
                  ))}
                </div>
              </div>
              <div className="filmstrip">
                {filteredSamples.map((s) => (
                  <button
                    key={s.id}
                    type="button"
                    className={`film-card ${selectedSampleId === s.id && !uploadedFile ? "active" : ""}`}
                    onClick={() => handleSelectSample(s)}
                  >
                    <img src={s.url} alt="" loading="lazy" />
                    <span className="film-label">{s.label}</span>
                  </button>
                ))}
              </div>
            </section>

            {result?.steps && result.steps.length > 0 && (
              <section className="panel">
                <h2 className="panel-heading">
                  Pipeline Trace {result.total_ms ? `· ${result.total_ms} ms total` : ""}
                </h2>
                <div className="steps-grid">
                  {result.steps.map((step) => (
                    <div key={step.id} className={`step-item ${step.status}`}>
                      <div className="step-top">
                        <span>{step.label}</span>
                        <span className="step-ms">{step.ms} ms</span>
                      </div>
                      <div className="step-detail" title={step.detail}>
                        {step.detail}
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}
          </section>

          {inspectorOpen && (
            <aside className="inspector">
              <section className="panel">
                <h2 className="panel-heading">Input Photo</h2>
                <div
                  className={`dropzone ${dragging ? "dragging" : ""}`}
                  onDragOver={(e) => {
                    e.preventDefault();
                    setDragging(true);
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(e) => {
                    e.preventDefault();
                    setDragging(false);
                    handleFile(e.dataTransfer.files?.[0] ?? null);
                  }}
                >
                  <input
                    type="file"
                    accept="image/*"
                    aria-label="Upload wound photo"
                    onChange={(e) => handleFile(e.target.files?.[0] ?? null)}
                  />
                  <div className="dropzone-icon" aria-hidden="true">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none">
                      <path
                        d="M12 16V4m0 0l-4 4m4-4l4 4M4 17v2a2 2 0 002 2h12a2 2 0 002-2v-2"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                      />
                    </svg>
                  </div>
                  <div className="dropzone-title">
                    {uploadedFile ? uploadedFile.name : "Upload or drop photo"}
                  </div>
                  <div className="dropzone-hint">JPG, PNG, WEBP · CPU only</div>
                </div>
              </section>

              <section className="panel">
                <h2 className="panel-heading">Controls</h2>
                <div className="control-row">
                  <div className="control-label">Dressing Style</div>
                  <div className="segmented" role="group" aria-label="Dressing style">
                    <button
                      type="button"
                      className={`seg-btn ${style === "photo" ? "active" : ""}`}
                      onClick={() => setStyle("photo")}
                    >
                      Fabric Photo
                    </button>
                    <button
                      type="button"
                      className={`seg-btn ${style === "procedural" ? "active" : ""}`}
                      onClick={() => setStyle("procedural")}
                    >
                      Procedural
                    </button>
                  </div>
                </div>

                <div className="control-row">
                  <label htmlFor="rot-slider" className="control-label">
                    <span>Rotation Offset</span>
                    <span className="mono">
                      {rotationOffset > 0 ? `+${rotationOffset}°` : `${rotationOffset}°`}
                    </span>
                  </label>
                  <input
                    id="rot-slider"
                    type="range"
                    min={-45}
                    max={45}
                    step={1}
                    value={rotationOffset}
                    onChange={(e) => setRotationOffset(Number(e.target.value))}
                    className="range-input"
                  />
                </div>

                <div className="control-row">
                  <button
                    type="button"
                    className={`toggle-btn ${seedActive ? "active" : ""}`}
                    onClick={() => {
                      setSeedActive((prev) => !prev);
                      setView("compare");
                    }}
                  >
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" aria-hidden="true">
                      <circle cx="12" cy="12" r="7" stroke="currentColor" strokeWidth="1.8" />
                      <path
                        d="M12 2v4m0 12v4M2 12h4m12 0h4"
                        stroke="currentColor"
                        strokeWidth="1.8"
                        strokeLinecap="round"
                      />
                    </svg>
                    {seedActive ? "Tap wound on image…" : "Seed Tap Fallback"}
                  </button>
                </div>

                <div className="btn-row">
                  <button
                    type="button"
                    className="btn-primary"
                    disabled={loading || loadingVariants || (!selectedSampleId && !uploadedFile)}
                    onClick={() =>
                      void runPlacement({
                        sampleId: selectedSampleId,
                        file: uploadedFile,
                        style,
                        rotation: rotationOffset,
                        includeVariants: false,
                        seed: seedNorm,
                      })
                    }
                  >
                    {loading ? "Processing…" : "Run Placement"}
                  </button>
                  <button
                    type="button"
                    className="btn-secondary"
                    disabled={loading || loadingVariants || (!selectedSampleId && !uploadedFile)}
                    onClick={() =>
                      void runPlacement({
                        sampleId: selectedSampleId,
                        file: uploadedFile,
                        style,
                        rotation: rotationOffset,
                        includeVariants: true,
                        seed: seedNorm,
                      })
                    }
                  >
                    {loadingVariants ? "Generating…" : "Generate 9 Variants"}
                  </button>
                </div>
              </section>

              {result && !result.refused && result.metrics && result.placement && (
                <section className="panel">
                  <h2 className="panel-heading">Metrics</h2>
                  <div className="metrics-grid compact">
                    <div className="metric-card">
                      <div className="metric-label">Angle</div>
                      <div className="metric-val">{result.placement.angle_deg}°</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Exposed</div>
                      <div className="metric-val">{result.metrics.exposed_pct}%</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Seam ΔE00</div>
                      <div className="metric-val">{result.metrics.seam_delta_e00}</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Grad Ratio</div>
                      <div className="metric-val">{result.metrics.boundary_gradient_ratio}</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Noise Ratio</div>
                      <div className="metric-val">{result.metrics.noise_sigma_ratio}</div>
                    </div>
                    <div className="metric-card">
                      <div className="metric-label">Coverage</div>
                      <div className="metric-val">{result.metrics.coverage_index}</div>
                    </div>
                  </div>
                  {result.warnings && result.warnings.length > 0 && (
                    <ul className="warnings-list">
                      {result.warnings.map((w, i) => (
                        <li key={i}>{w}</li>
                      ))}
                    </ul>
                  )}
                </section>
              )}
            </aside>
          )}
        </main>
      )}

      {nav === "approach" && (
        <main className="doc-container">
          <article className="doc-card">
            <div className="doc-header">
              <h2>Approach Note</h2>
              {approach && <span className="badge">{approach.word_count} / 300 words</span>}
            </div>
            <div className="doc-prose">
              {approach
                ? approach.markdown
                    .replace(/^#\s*Approach\s*/i, "")
                    .trim()
                    .split(/\n\s*\n/)
                    .map((para, idx) => (
                      <p key={idx}>
                        {para
                          .replace(/\s+/g, " ")
                          .split(/(\*\*[^*]+\*\*|`[^`]+`)/g)
                          .map((part, j) => {
                            if (part.startsWith("**") && part.endsWith("**")) {
                              return <strong key={j}>{part.slice(2, -2)}</strong>;
                            }
                            if (part.startsWith("`") && part.endsWith("`")) {
                              return <code key={j}>{part.slice(1, -1)}</code>;
                            }
                            return part;
                          })}
                      </p>
                    ))
                : "Loading…"}
            </div>
          </article>
        </main>
      )}

      {nav === "report" && (
        <main className="doc-container">
          <article className="doc-card">
            <div className="doc-header">
              <h2>Variance Test Report</h2>
              <span className="badge">outputs/report.md</span>
            </div>
            <pre className="doc-pre">{report ? report.markdown : "Loading…"}</pre>
          </article>

          {report && report.grids.length > 0 && (
            <div className="report-grid-list">
              {report.grids.map((g) => (
                <section className="report-grid-card" key={g.name}>
                  <h3>{g.label} — Variance Grid</h3>
                  <img src={g.url} alt={`${g.label} variance grid`} loading="lazy" />
                </section>
              ))}
            </div>
          )}
        </main>
      )}

      {/* Roboflow-style CLI / JSON inspection dialog */}
      <dialog ref={dialogRef} className="snippet-dialog">
        <div className="dialog-head">
          <h3>CLI Command & Metrics JSON</h3>
          <button type="button" className="ghost-btn" onClick={() => dialogRef.current?.close()}>
            Close
          </button>
        </div>
        <div className="dialog-section">
          <div className="dialog-subhead">
            <span>CLI</span>
            <button type="button" className="chip-btn" onClick={() => copyText(cliSnippet, "cli")}>
              {copiedKey === "cli" ? "Copied" : "Copy"}
            </button>
          </div>
          <pre className="doc-pre">{cliSnippet}</pre>
        </div>
        <div className="dialog-section">
          <div className="dialog-subhead">
            <span>Metrics JSON</span>
            <button type="button" className="chip-btn" onClick={() => copyText(jsonSnippet, "json")}>
              {copiedKey === "json" ? "Copied" : "Copy"}
            </button>
          </div>
          <pre className="doc-pre">{jsonSnippet}</pre>
        </div>
      </dialog>
    </div>
  );
}
