import { useEffect, useState } from "react";
import { CompareSlider } from "./components/CompareSlider";
import type {
  ApproachPayload,
  PlacementResponse,
  ReportPayload,
  SampleItem,
} from "./types";

type NavTab = "studio" | "approach" | "report";
type ViewTab = "compare" | "result" | "mask" | "depth" | "crop" | "variants";

const GROUP_LABELS: Record<SampleItem["group"], string> = {
  arms: "Arms (Demo)",
  real_world: "Real-World Photos",
  controls: "No-Wound Controls",
};

export default function App() {
  const [nav, setNav] = useState<NavTab>("studio");
  const [view, setView] = useState<ViewTab>("compare");

  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);
  const [dragging, setDragging] = useState(false);

  const [style, setStyle] = useState<"photo" | "procedural">("photo");
  const [rotationOffset, setRotationOffset] = useState(0);
  const [seedActive, setSeedActive] = useState(false);
  const [seedNorm, setSeedNorm] = useState<{ xNorm: number; yNorm: number } | null>(null);

  const [loading, setLoading] = useState(false);
  const [loadingVariants, setLoadingVariants] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<PlacementResponse | null>(null);

  const [approach, setApproach] = useState<ApproachPayload | null>(null);
  const [report, setReport] = useState<ReportPayload | null>(null);

  useEffect(() => {
    fetch("/api/samples")
      .then((r) => r.json())
      .then((data) => {
        const list: SampleItem[] = data.samples ?? [];
        setSamples(list);
        if (list.length > 0) {
          setSelectedSampleId(list[0].id);
          void runPlacement({ sampleId: list[0].id, file: null, style: "photo", rotation: 0, includeVariants: false });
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

  const groupedSamples: Record<SampleItem["group"], SampleItem[]> = {
    arms: [],
    real_world: [],
    controls: [],
  };
  for (const s of samples) groupedSamples[s.group].push(s);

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
      </header>

      {nav === "studio" && (
        <main className="workspace">
          <aside className="sidebar">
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
                  const f = e.dataTransfer.files?.[0] ?? null;
                  handleFile(f);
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
                  {uploadedFile ? uploadedFile.name : "Upload or drop a photo"}
                </div>
                <div className="dropzone-hint">JPG, PNG, or WEBP · Runs locally on CPU</div>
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
                  <span className="mono">{rotationOffset > 0 ? `+${rotationOffset}°` : `${rotationOffset}°`}</span>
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
                    <path d="M12 2v4m0 12v4M2 12h4m12 0h4" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" />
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
                  {loadingVariants ? "Generating 9 Variants…" : "Generate Variance Grid"}
                </button>
              </div>
            </section>

            <section className="panel">
              <h2 className="panel-heading">Sample Photos</h2>
              {(["arms", "real_world", "controls"] as Array<SampleItem["group"]>).map((grp) =>
                groupedSamples[grp].length ? (
                  <div className="sample-group" key={grp}>
                    <div className="sample-group-label">{GROUP_LABELS[grp]}</div>
                    <div className="sample-list">
                      {groupedSamples[grp].map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          className={`sample-btn ${selectedSampleId === s.id && !uploadedFile ? "active" : ""}`}
                          onClick={() => handleSelectSample(s)}
                        >
                          <img src={s.url} alt="" className="sample-thumb" loading="lazy" />
                          <span>{s.label}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null
              )}
            </section>
          </aside>

          <section className="stage-col">
            <div className="stage-toolbar">
              <div className="view-tabs" role="tablist" aria-label="Output view">
                {(
                  [
                    ["compare", "Compare"],
                    ["result", "Result"],
                    ["mask", "Wound Mask"],
                    ["depth", "Depth Map"],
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
                      (id === "depth" && !result?.images?.depth) ||
                      (id === "variants" && (!result?.variants || result.variants.length === 0))
                    }
                    className="view-tab"
                    onClick={() => setView(id)}
                  >
                    {label}
                  </button>
                ))}
              </div>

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
                    Download PNG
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
                    />
                  )}
                  {view === "result" && (
                    <img src={result.images.result} alt="Band-aid placed result" className="single-img" />
                  )}
                  {view === "mask" && (
                    <img src={result.images.mask} alt="Detected wound mask and placement outline" className="single-img" />
                  )}
                  {view === "depth" && result.images.depth && (
                    <img src={result.images.depth} alt="Depth Anything V2 relative depth map" className="single-img" />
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

            {result && !result.refused && result.metrics && result.placement && (
              <section className="panel">
                <h2 className="panel-heading">Placement & Realism Metrics</h2>
                <div className="metrics-grid">
                  <div className="metric-card">
                    <div className="metric-label">Angle</div>
                    <div className="metric-val">{result.placement.angle_deg}°</div>
                  </div>
                  <div className="metric-card">
                    <div className="metric-label">Wound Exposed</div>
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
                    <div className="metric-label">Coverage Idx</div>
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
          </section>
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
    </div>
  );
}
