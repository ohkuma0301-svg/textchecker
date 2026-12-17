import type { CheckMeta, Finding, InkSample, JobSummary } from "./types";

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

export async function fetchChecks(): Promise<CheckMeta[]> {
  return handleJson<CheckMeta[]>(await fetch("/api/checks"));
}

export async function uploadFile(file: File): Promise<JobSummary> {
  const form = new FormData();
  form.append("file", file);
  return handleJson<JobSummary>(await fetch("/api/jobs", { method: "POST", body: form }));
}

export async function parseManuscriptFile(file: File): Promise<{ filename: string; text: string }> {
  const form = new FormData();
  form.append("file", file);
  return handleJson<{ filename: string; text: string }>(
    await fetch("/api/manuscript/parse", { method: "POST", body: form })
  );
}

export async function loadSampleJob(): Promise<JobSummary> {
  return handleJson<JobSummary>(await fetch("/api/jobs/sample", { method: "POST" }));
}

export async function runChecks(
  jobId: string,
  enabledChecks: string[],
  params: Record<string, Record<string, number>>,
  manuscriptText = "",
  signal?: AbortSignal
): Promise<{ job_id: string; cancelled?: boolean; findings: Finding[] }> {
  return handleJson(
    await fetch(`/api/jobs/${jobId}/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal,
      body: JSON.stringify({
        enabled_checks: enabledChecks,
        params,
        manuscript_text: manuscriptText,
      }),
    })
  );
}

export async function cancelChecks(jobId: string): Promise<void> {
  await fetch(`/api/jobs/${jobId}/cancel`, { method: "POST" }).catch(() => {});
}

export function buildRenderUrl(
  jobId: string,
  pageIdx: number,
  opts: { overprint: boolean; plates: string[] | null; grayscale: boolean; dpi?: number }
): string {
  const q = new URLSearchParams();
  q.set("overprint", String(opts.overprint));
  q.set("grayscale", String(opts.grayscale));
  q.set("dpi", String(opts.dpi ?? 150));
  if (opts.plates !== null) {
    q.set("plates", opts.plates.join(","));
  }
  return `/api/jobs/${jobId}/pages/${pageIdx}/render?${q.toString()}`;
}

export function buildCropUrl(
  jobId: string,
  pageIdx: number,
  box: { x0: number; y0: number; x1: number; y1: number },
  maxPx = 1400
): string {
  const q = new URLSearchParams({
    x0: box.x0.toFixed(3),
    y0: box.y0.toFixed(3),
    x1: box.x1.toFixed(3),
    y1: box.y1.toFixed(3),
    max_px: String(maxPx),
  });
  return `/api/jobs/${jobId}/pages/${pageIdx}/crop?${q.toString()}`;
}

export async function fetchInkAt(
  jobId: string,
  pageIdx: number,
  xMm: number,
  yMm: number,
  overprint: boolean,
  dpi = 150
): Promise<InkSample> {
  const q = new URLSearchParams({
    x_mm: xMm.toFixed(2),
    y_mm: yMm.toFixed(2),
    overprint: String(overprint),
    dpi: String(dpi),
  });
  return handleJson<InkSample>(await fetch(`/api/jobs/${jobId}/pages/${pageIdx}/ink?${q.toString()}`));
}
