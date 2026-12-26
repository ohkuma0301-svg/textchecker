export interface SimParams {
  min_line_v_mm: number;
  min_line_h_mm: number;
  min_knockout_v_mm: number;
  min_knockout_h_mm: number;
  gain_v_mm: number;
  gain_h_mm: number;
  bleed_strength: number;
}

export interface PrintPreset {
  id: string;
  name: string;
  description: string;
  builtin: boolean;
  params: SimParams;
}

export interface NegativeRegion {
  id: string;
  page: number;
  bbox: [number, number, number, number];
}

export type AppMode = "print_sim" | "registration";

export type PreviewMode = "before" | "after" | "diff" | "split";

export type RegViewMode = "shifted" | "highlight" | "split";

export type PlateShifts = Record<string, [number, number]>;

export interface RegistrationAnalyzeResponse {
  page: number;
  dpi: number;
  findings: Finding[];
  overlay_key: string;
  gap_tiles: string[];
  gap_pixel_count: number;
  checked_tiles: number;
}

export interface PageInfo {
  index: number;
  width_mm: number;
  height_mm: number;
  trim_box: [number, number, number, number] | null;
  bleed_box: [number, number, number, number] | null;
  object_count: number;
  live_text_count: number;
}

export interface InkInfo {
  name: string;
  kind: "process" | "spot";
  display_rgb: [number, number, number];
}

export interface LayerInfo {
  name: string;
  visible: boolean;
}

export interface AlertInfo {
  level: "error" | "warning" | "info";
  code: string;
  message: string;
}

export interface Finding {
  id: string;
  check_id: string;
  category: string;
  severity: "NG" | "WARN" | "REVIEW" | "INFO";
  page: number;
  bbox: [number, number, number, number];
  title: string;
  reason: string;
  measured: number | null;
  threshold: number | null;
  unit: string | null;
  focus_point: [number, number] | null;
  related_object_ids: number[];
  extra: Record<string, unknown>;
}

export interface JobSummary {
  job_id: string;
  source_name: string;
  source_format: "pdf" | "ai" | "esko_pdf";
  producer: string | null;
  pages: PageInfo[];
  inks: InkInfo[];
  layers: LayerInfo[];
  alerts: AlertInfo[];
  base_plate_sizes?: Record<string, [number, number]>;
  findings?: Finding[];
}
