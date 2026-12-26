import type {
  Finding,
  JobSummary,
  NegativeRegion,
  PlateShifts,
  PrintPreset,
  RegistrationAnalyzeResponse,
  SimParams,
} from "./types";

export class ApiError extends Error {
  code?: string;
  constructor(message: string, code?: string) {
    super(message);
    this.code = code;
  }
}

async function handleJson<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    let code: string | undefined;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") {
        msg = body.detail;
      } else if (body.detail && typeof body.detail === "object") {
        msg = body.detail.message || msg;
        code = body.detail.code;
      }
    } catch {
      // ignore
    }
    throw new ApiError(msg, code);
  }
  return res.json() as Promise<T>;
}

export async function fetchPresets(): Promise<PrintPreset[]> {
  return handleJson<PrintPreset[]>(await fetch("/api/presets"));
}

export async function savePreset(payload: {
  id?: string;
  name: string;
  description?: string;
  params: SimParams;
}): Promise<PrintPreset> {
  return handleJson<PrintPreset>(
    await fetch("/api/presets", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  );
}

export async function deletePreset(
  presetId: string
): Promise<{ id: string; deleted: boolean; presets: PrintPreset[] }> {
  return handleJson(await fetch(`/api/presets/${encodeURIComponent(presetId)}`, { method: "DELETE" }));
}

export async function uploadFile(file: File): Promise<JobSummary> {
  const form = new FormData();
  form.append("file", file);
  return handleJson<JobSummary>(await fetch("/api/jobs", { method: "POST", body: form }));
}

export async function loadSampleJob(): Promise<JobSummary> {
  return handleJson<JobSummary>(await fetch("/api/jobs/sample", { method: "POST" }));
}

export async function runPrintSim(
  jobId: string,
  simParams: SimParams,
  negativeRegions: NegativeRegion[],
  targetPlates?: string[] | null,
  signal?: AbortSignal
): Promise<{ job_id: string; cancelled?: boolean; findings: Finding[] }> {
  const printSimPayload: Record<string, unknown> = {
    ...simParams,
    negative_regions: negativeRegions.map((r) => ({ page: r.page, bbox: r.bbox })),
  };
  if (targetPlates !== undefined && targetPlates !== null) {
    printSimPayload.target_plates = targetPlates;
  }
  return handleJson(
    await fetch(`/api/jobs/${jobId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        enabled_checks: ["print_sim"],
        params: {
          print_sim: printSimPayload,
        },
      }),
    })
  );
}

export async function cancelChecks(jobId: string): Promise<void> {
  await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => {});
}

export interface JobProgressResponse {
  job_id: string;
  check: {
    running: boolean;
    percent: number;
    done: number;
    total: number;
    stage: string;
  };
  tile: {
    running: boolean;
    percent: number;
    stage: string;
  };
}

export async function fetchJobProgress(
  jobId: string,
  signal?: AbortSignal
): Promise<JobProgressResponse> {
  return handleJson<JobProgressResponse>(await fetch(`/api/jobs/${jobId}/progress`, { signal }));
}

export function buildRenderUrl(
  jobId: string,
  pageIdx: number,
  opts: { plates?: string[] | null; grayscale?: boolean; dpi?: number } = {}
): string {
  const q = new URLSearchParams({
    overprint: "true",
    grayscale: String(Boolean(opts.grayscale)),
    dpi: String(opts.dpi ?? 150),
  });
  if (opts.plates !== undefined && opts.plates !== null) {
    q.set("plates", opts.plates.join(","));
  }
  return `/api/jobs/${jobId}/pages/${pageIdx}/render?${q.toString()}`;
}

export function buildPlateLayerUrl(
  jobId: string,
  pageIdx: number,
  plate: string,
  mono: boolean
): string {
  const q = new URLSearchParams({
    plate,
    mono: String(mono),
  });
  return `/api/jobs/${jobId}/pages/${pageIdx}/plate-layer?${q.toString()}`;
}

export async function detectNegativeRegions(
  jobId: string,
  pageIdx: number,
  plates?: string[] | null
): Promise<{
  page: number;
  regions: { bbox: [number, number, number, number]; plates: string[]; glyph_count: number }[];
}> {
  const q = new URLSearchParams();
  if (plates && plates.length > 0) {
    q.set("plates", plates.join(","));
  }
  const qs = q.toString();
  return handleJson(
    await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/detect-negative-regions${qs ? `?${qs}` : ""}`, {
      method: "POST",
    })
  );
}

export async function analyzeRegistration(
  jobId: string,
  pageIdx: number,
  shifts: PlateShifts,
  opts: {
    enabledPlates?: string[] | null;
    minGapMm?: number;
    signal?: AbortSignal;
  } = {}
): Promise<RegistrationAnalyzeResponse> {
  return handleJson<RegistrationAnalyzeResponse>(
    await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/registration/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: opts.signal,
      body: JSON.stringify({
        shifts,
        enabled_plates: opts.enabledPlates ?? null,
        min_gap_mm: opts.minGapMm ?? 0.03,
      }),
    })
  );
}

export function buildRegOverlayUrl(jobId: string, pageIdx: number, key: string): string {
  const q = new URLSearchParams({ key });
  return `/api/jobs/${jobId}/pages/${pageIdx}/registration/overlay?${q.toString()}`;
}

export function buildRegTileOverlayUrl(
  jobId: string,
  pageIdx: number,
  tx: number,
  ty: number,
  key: string
): string {
  const q = new URLSearchParams({ key });
  return `/api/jobs/${jobId}/pages/${pageIdx}/registration/tile-overlay/${tx}/${ty}?${q.toString()}`;
}

export function buildBaseSimLayerUrl(
  jobId: string,
  pageIdx: number,
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: {
    mode: "after" | "diff" | "diff_marks";
    plate?: string;
    plates?: string[] | null;
    simPlates?: string[] | null;
    mono?: boolean;
  }
): string {
  const q = new URLSearchParams({
    mode: opts.mode,
    mono: String(Boolean(opts.mono)),
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
  });
  if (opts.plate) {
    q.set("plate", opts.plate);
  }
  if (opts.plates !== undefined && opts.plates !== null) {
    q.set("plates", opts.plates.join(","));
  }
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  return `/api/jobs/${jobId}/pages/${pageIdx}/base-sim-layer?${q.toString()}`;
}

export interface WorldTileMeta {
  tx: number;
  ty: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  dpi?: number;
  active_plates: string[];
}

export interface WorldTileBundleEntry {
  tx: number;
  ty: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  dpi: number;
  active_plates: string[];
  before: Record<string, ArrayBuffer>;
  after: Record<string, ArrayBuffer>;
  diff_marks: Record<string, ArrayBuffer>;
}

export interface WorldTilesBundleResult {
  dpi: number;
  tiles: Record<string, WorldTileBundleEntry>;
}

export async function fetchWorldTilesBundle(
  jobId: string,
  pageIdx: number,
  tileKeys: string[],
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: {
    layers: ("before" | "after" | "diff_marks")[];
    simPlates?: string[] | null;
    beforeDpi?: 600 | 1200;
    maxPx?: number;
    force?: boolean;
  },
  signal?: AbortSignal
): Promise<WorldTilesBundleResult> {
  const q = new URLSearchParams({
    tiles: tileKeys.join(","),
    layers: opts.layers.join(","),
    before_dpi: String(opts.beforeDpi ?? 1200),
    max_px: String(opts.maxPx ?? 1536),
    force: String(Boolean(opts.force)),
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
  });
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  const resp = await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/world-tiles/bundle?${q.toString()}`, {
    signal,
  });
  if (!resp.ok) {
    let msg = `HTTP ${resp.status}`;
    try {
      const data = await resp.json();
      if (data?.detail) msg = String(data.detail);
    } catch {
      // ignore
    }
    throw new ApiError(msg, String(resp.status));
  }
  const buf = await resp.arrayBuffer();
  if (buf.byteLength < 4) {
    throw new Error("Invalid world-tiles bundle response");
  }
  const dv = new DataView(buf);
  const headerLen = dv.getUint32(0, false);
  if (4 + headerLen > buf.byteLength) {
    throw new Error("Truncated world-tiles bundle header");
  }
  const headerJson = new TextDecoder().decode(new Uint8Array(buf, 4, headerLen));
  const parsed = JSON.parse(headerJson) as {
    dpi: number;
    tiles: Record<
      string,
      {
        tx: number;
        ty: number;
        x0: number;
        y0: number;
        x1: number;
        y1: number;
        dpi: number;
        active_plates: string[];
        before?: Record<string, [number, number]>;
        after?: Record<string, [number, number]>;
        diff_marks?: Record<string, [number, number]>;
      }
    >;
  };

  const bodyBase = 4 + headerLen;
  const sliceMap = (m?: Record<string, [number, number]>): Record<string, ArrayBuffer> => {
    const out: Record<string, ArrayBuffer> = {};
    if (!m) return out;
    for (const [pname, range] of Object.entries(m)) {
      const [off, len] = range;
      const start = bodyBase + off;
      const end = start + len;
      if (len > 0 && end <= buf.byteLength) {
        out[pname] = buf.slice(start, end);
      }
    }
    return out;
  };

  const tiles: Record<string, WorldTileBundleEntry> = {};
  for (const [key, t] of Object.entries(parsed.tiles ?? {})) {
    tiles[key] = {
      tx: t.tx,
      ty: t.ty,
      x0: t.x0,
      y0: t.y0,
      x1: t.x1,
      y1: t.y1,
      dpi: t.dpi || parsed.dpi || 1200,
      active_plates: t.active_plates ?? [],
      before: sliceMap(t.before),
      after: sliceMap(t.after),
      diff_marks: sliceMap(t.diff_marks),
    };
  }
  return { dpi: parsed.dpi || 1200, tiles };
}

export async function prepareWorldTiles(
  jobId: string,
  pageIdx: number,
  tileKeys: string[],
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: {
    mode?: "before" | "after" | "diff" | "diff_marks";
    simPlates?: string[] | null;
  } = {},
  signal?: AbortSignal
): Promise<{ tiles: Record<string, WorldTileMeta>; dpi: number }> {
  const q = new URLSearchParams({
    tiles: tileKeys.join(","),
    mode: opts.mode ?? "after",
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
  });
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  return handleJson(
    await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/world-tiles/prepare?${q.toString()}`, { signal })
  );
}

export function buildWorldTileLayerUrl(
  jobId: string,
  pageIdx: number,
  tx: number,
  ty: number,
  mode: "before" | "after" | "diff" | "diff_marks",
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: { plates?: string[] | null; simPlates?: string[] | null; mono?: boolean; maxPx?: number } = {}
): string {
  const q = new URLSearchParams({
    mode,
    mono: String(Boolean(opts.mono)),
    max_px: String(opts.maxPx ?? 1536),
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
  });
  if (opts.plates !== undefined && opts.plates !== null) {
    q.set("plates", opts.plates.join(","));
  }
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  return `/api/jobs/${jobId}/pages/${pageIdx}/world-tiles/${tx}/${ty}/layer?${q.toString()}`;
}

export async function prepareSimViewport(
  jobId: string,
  pageIdx: number,
  box: { x0: number; y0: number; x1: number; y1: number },
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: {
    mode?: "before" | "after" | "diff";
    simPlates?: string[] | null;
    maxPx?: number;
  } = {},
  signal?: AbortSignal
): Promise<{ active_plates: string[]; simulated_plates: string[]; dpi: number; overview: boolean }> {
  const q = new URLSearchParams({
    x0: box.x0.toFixed(3),
    y0: box.y0.toFixed(3),
    x1: box.x1.toFixed(3),
    y1: box.y1.toFixed(3),
    mode: opts.mode ?? "after",
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
    max_px: String(opts.maxPx ?? 1600),
  });
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  return handleJson(await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/sim-prepare?${q.toString()}`, { signal }));
}

export function buildSimCropUrl(
  jobId: string,
  pageIdx: number,
  box: { x0: number; y0: number; x1: number; y1: number },
  mode: "before" | "after" | "diff",
  simParams: SimParams,
  negBoxes: [number, number, number, number][],
  opts: { plates?: string[] | null; simPlates?: string[] | null; mono?: boolean; maxPx?: number } = {}
): string {
  const q = new URLSearchParams({
    x0: box.x0.toFixed(3),
    y0: box.y0.toFixed(3),
    x1: box.x1.toFixed(3),
    y1: box.y1.toFixed(3),
    mode,
    min_line_v_mm: String(simParams.min_line_v_mm),
    min_line_h_mm: String(simParams.min_line_h_mm),
    min_knockout_v_mm: String(simParams.min_knockout_v_mm),
    min_knockout_h_mm: String(simParams.min_knockout_h_mm),
    gain_v_mm: String(simParams.gain_v_mm),
    gain_h_mm: String(simParams.gain_h_mm),
    bleed_strength: String(simParams.bleed_strength),
    mono: String(Boolean(opts.mono)),
    max_px: String(opts.maxPx ?? 1600),
  });
  if (opts.plates !== undefined && opts.plates !== null) {
    q.set("plates", opts.plates.join(","));
  }
  if (opts.simPlates !== undefined && opts.simPlates !== null) {
    q.set("sim_plates", opts.simPlates.join(","));
  }
  if (negBoxes.length > 0) {
    q.set("neg_boxes", JSON.stringify(negBoxes));
  }
  return `/api/jobs/${jobId}/pages/${pageIdx}/sim-crop?${q.toString()}`;
}
