export interface SampleItem {
  id: string;
  group: "arms" | "real_world" | "controls";
  label: string;
  filename: string;
  url: string;
}

export interface PipelineStep {
  id: string;
  label: string;
  status: "ok" | "refused" | "skipped";
  ms: number;
  detail: string;
}

export interface VariantResult {
  name: string;
  image?: string;
  exposed_pct?: number;
  coverage_index?: number;
  seam_delta_e00?: number;
  grad_ratio?: number;
  error?: string;
}

export interface PlacementResponse {
  refused: boolean;
  error_type?: string;
  reason?: string;
  original?: string;
  mode?: "FLAT" | "WRAP";
  detector?: string;
  width: number;
  height: number;
  placement?: {
    center_x: number;
    center_y: number;
    length_px: number;
    width_px: number;
    angle_deg: number;
  };
  metrics?: {
    exposed_pct: number;
    over_pct: number;
    coverage_index: number;
    wound_px: number;
    seam_delta_e00: number;
    boundary_gradient_ratio: number;
    noise_sigma_ratio: number;
  };
  warnings?: string[];
  steps: PipelineStep[];
  total_ms?: number;
  images?: {
    original: string;
    result: string;
    mask: string;
    depth: string | null;
    crop: string;
  };
  variants?: VariantResult[];
}

export interface ApproachPayload {
  markdown: string;
  word_count: number;
}

export interface ReportPayload {
  markdown: string;
  grids: Array<{ name: string; label: string; url: string }>;
}
