export interface ParamSpec {
  key: string;
  label: string;
  unit: string;
  default: number;
  min: number;
  max: number;
  step: number;
}

export interface CheckMeta {
  id: string;
  name: string;
  category: string;
  color: string;
  description: string;
  implemented: boolean;
  phase: number;
  params: ParamSpec[];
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
  findings?: Finding[];
}

export interface InkSample {
  x_mm: number;
  y_mm: number;
  overprint: boolean;
  inks: Record<string, number>;
}
