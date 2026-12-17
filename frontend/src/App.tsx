import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildCropUrl,
  buildRenderUrl,
  cancelChecks,
  fetchChecks,
  fetchInkAt,
  loadSampleJob,
  parseManuscriptFile,
  runChecks,
  uploadFile,
} from "./api";
import type { CheckMeta, Finding, InkSample, JobSummary } from "./types";

const SEVERITY_LABEL: Record<Finding["severity"], string> = {
  NG: "NG",
  WARN: "要注意",
  REVIEW: "要目視",
  INFO: "情報",
};

// 論理座標: 1mm = 4px（scale = 15.0 で 1500%、最大 4000% まで無段階拡大）
const BASE_PX_PER_MM = 4;
const MIN_SCALE = 0.05;
const MAX_SCALE = 40.0;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export function App() {
  const [checks, setChecks] = useState<CheckMeta[]>([]);
  const [enabledChecks, setEnabledChecks] = useState<Record<string, boolean>>({});
  const [visibleOverlays, setVisibleOverlays] = useState<Record<string, boolean>>({});
  const [params, setParams] = useState<Record<string, Record<string, number>>>({});

  const [job, setJob] = useState<JobSummary | null>(null);
  const [pageIdx, setPageIdx] = useState(0);
  const [findings, setFindings] = useState<Finding[]>([]);
  const [selectedFindingId, setSelectedFindingId] = useState<string | null>(null);

  const [enabledPlates, setEnabledPlates] = useState<Record<string, boolean>>({});
  const [singleGrayscale, setSingleGrayscale] = useState(false);

  // ビューポート変換状態（panX, panY は stage 左上基準 px）
  const [view, setView] = useState({ scale: 1.0, panX: 24, panY: 24 });
  const [animateView, setAnimateView] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
    moved: boolean;
  }>({ active: false, startX: 0, startY: 0, origPanX: 0, origPanY: 0, moved: false });

  // 1500%+ 高精細ベクタークロップタイル（プリロード後に差し替えてチラつきゼロ）
  const [hiResTile, setHiResTile] = useState<{
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    url: string;
  } | null>(null);

  const [inkSample, setInkSample] = useState<InkSample | null>(null);
  const [manuscriptText, setManuscriptText] = useState("");
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const inkTimerRef = useRef<number | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetchChecks()
      .then((list) => {
        setChecks(list);
        const en: Record<string, boolean> = {};
        const vis: Record<string, boolean> = {};
        const prm: Record<string, Record<string, number>> = {};
        for (const c of list) {
          en[c.id] = c.id !== "manuscript_diff"; // 原稿照合は原稿入力時に ON、線幅・濁点は初期 ON
          vis[c.category] = true;
          prm[c.id] = {};
          for (const p of c.params) {
            prm[c.id][p.key] = p.default;
          }
        }
        setEnabledChecks(en);
        setVisibleOverlays(vis);
        setParams(prm);
      })
      .catch((e) => setUploadError(String(e)));
  }, []);

  const currentPage = job?.pages[pageIdx] ?? null;

  const fitToStage = useCallback(
    (pageOverride?: { width_mm: number; height_mm: number } | null, smooth = true) => {
      const pg = pageOverride ?? currentPage;
      const stage = stageRef.current;
      if (!pg || !stage) return;
      const sw = stage.clientWidth;
      const sh = stage.clientHeight;
      if (sw <= 0 || sh <= 0) return;
      const docW = pg.width_mm * BASE_PX_PER_MM;
      const docH = pg.height_mm * BASE_PX_PER_MM;
      const pad = 32;
      const s = clamp(Math.min((sw - pad * 2) / docW, (sh - pad * 2) / docH), MIN_SCALE, MAX_SCALE);
      const px = (sw - docW * s) / 2;
      const py = (sh - docH * s) / 2;
      setAnimateView(smooth);
      setView({ scale: s, panX: px, panY: py });
    },
    [currentPage]
  );

  const initJob = useCallback(
    (summary: JobSummary) => {
      setJob(summary);
      setPageIdx(0);
      setFindings(summary.findings ?? []);
      setSelectedFindingId(null);
      setUploadError(null);
      setStatusNote(null);
      setInkSample(null);
      setHiResTile(null);
      const plates: Record<string, boolean> = {};
      for (const ink of summary.inks) {
        plates[ink.name] = true;
      }
      setEnabledPlates(plates);
      if (summary.pages[0]) {
        window.requestAnimationFrame(() => fitToStage(summary.pages[0], false));
      }
    },
    [fitToStage]
  );

  const handleFile = useCallback(
    async (file: File) => {
      setBusy(true);
      setUploadError(null);
      setStatusNote(null);
      try {
        const res = await uploadFile(file);
        initJob(res);
      } catch (e) {
        if (e instanceof ApiError) {
          setUploadError(e.message);
        } else if (e instanceof Error) {
          setUploadError(`ファイルの読み込みに失敗しました（${e.message}）`);
        } else {
          setUploadError("ファイルの読み込みに失敗しました。");
        }
      } finally {
        setBusy(false);
      }
    },
    [initJob]
  );

  const handleSample = useCallback(async () => {
    setBusy(true);
    setUploadError(null);
    setStatusNote(null);
    try {
      const res = await loadSampleJob();
      initJob(res);
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [initJob]);

  const handleRunChecks = useCallback(async () => {
    if (!job) return;
    setChecking(true);
    setUploadError(null);
    setStatusNote(null);
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      const ids = Object.entries(enabledChecks)
        .filter(([, v]) => v)
        .map(([k]) => k);
      const res = await runChecks(job.job_id, ids, params, manuscriptText, ac.signal);
      if (res.cancelled) {
        setStatusNote("検査をキャンセルしました。");
      } else {
        setFindings(res.findings);
        setSelectedFindingId(null);
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") {
        setStatusNote("検査をキャンセルしました。");
      } else {
        setUploadError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      abortRef.current = null;
      setChecking(false);
    }
  }, [job, enabledChecks, params, manuscriptText]);

  const handleCancelChecks = useCallback(async () => {
    if (!job) return;
    setStatusNote("キャンセルしています...");
    abortRef.current?.abort();
    await cancelChecks(job.job_id);
  }, [job]);

  const activePlateList = useMemo(() => {
    if (!job) return null;
    const allNames = job.inks.map((i) => i.name);
    const selected = allNames.filter((n) => enabledPlates[n] !== false);
    if (selected.length === allNames.length) return null;
    return selected;
  }, [job, enabledPlates]);

  const renderUrl = useMemo(() => {
    if (!job) return null;
    return buildRenderUrl(job.job_id, pageIdx, {
      overprint: true,
      plates: activePlateList,
      grayscale: singleGrayscale,
      dpi: 150,
    });
  }, [job, pageIdx, activePlateList, singleGrayscale]);

  const colorByCategory = useMemo(() => {
    const map: Record<string, string> = {};
    for (const c of checks) map[c.category] = c.color;
    return map;
  }, [checks]);

  const visibleFindings = useMemo(
    () => findings.filter((f) => f.page === pageIdx && visibleOverlays[f.category] !== false),
    [findings, pageIdx, visibleOverlays]
  );

  // 指定の指摘箇所へ最適倍率で自動ズーム＆画面中央へ移動
  const focusFinding = useCallback(
    (f: Finding) => {
      setSelectedFindingId(f.id);
      if (f.page !== pageIdx) setPageIdx(f.page);
      const stage = stageRef.current;
      const pg = job?.pages[f.page];
      if (!stage || !pg) return;

      const sw = stage.clientWidth;
      const sh = stage.clientHeight;
      if (sw <= 0 || sh <= 0) return;

      const [x0, y0, x1, y1] = f.bbox;
      const cx = (x0 + x1) * 0.5;
      const cy = (y0 + y1) * 0.5;
      const boxW = Math.max(x1 - x0, 5.0) * 3.0;
      const boxH = Math.max(y1 - y0, 5.0) * 3.0;

      const targetScale = clamp(
        Math.min(sw / (boxW * BASE_PX_PER_MM), sh / (boxH * BASE_PX_PER_MM)),
        MIN_SCALE,
        MAX_SCALE
      );
      const targetPanX = sw * 0.5 - cx * BASE_PX_PER_MM * targetScale;
      const targetPanY = sh * 0.5 - cy * BASE_PX_PER_MM * targetScale;

      setAnimateView(true);
      setView({ scale: targetScale, panX: targetPanX, panY: targetPanY });
    },
    [job, pageIdx]
  );

  const stepFinding = useCallback(
    (delta: number) => {
      if (findings.length === 0) return;
      const curIdx = findings.findIndex((f) => f.id === selectedFindingId);
      const nextIdx =
        curIdx === -1 ? (delta > 0 ? 0 : findings.length - 1) : (curIdx + delta + findings.length) % findings.length;
      focusFinding(findings[nextIdx]);
    },
    [findings, selectedFindingId, focusFinding]
  );

  const zoomToScale = useCallback((targetScale: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const cx = stage.clientWidth / 2;
    const cy = stage.clientHeight / 2;
    setAnimateView(true);
    setView((prev) => {
      const nextScale = clamp(targetScale, MIN_SCALE, MAX_SCALE);
      const docX = (cx - prev.panX) / prev.scale;
      const docY = (cy - prev.panY) / prev.scale;
      return {
        scale: nextScale,
        panX: cx - docX * nextScale,
        panY: cy - docY * nextScale,
      };
    });
  }, []);

  const zoomByFactor = useCallback((factor: number) => {
    const stage = stageRef.current;
    if (!stage) return;
    const cx = stage.clientWidth / 2;
    const cy = stage.clientHeight / 2;
    setAnimateView(true);
    setView((prev) => {
      const nextScale = clamp(prev.scale * factor, MIN_SCALE, MAX_SCALE);
      const docX = (cx - prev.panX) / prev.scale;
      const docY = (cy - prev.panY) / prev.scale;
      return {
        scale: nextScale,
        panX: cx - docX * nextScale,
        panY: cy - docY * nextScale,
      };
    });
  }, []);

  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!job) return;
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
      setAnimateView(false);
      setView((prev) => {
        const nextScale = clamp(prev.scale * factor, MIN_SCALE, MAX_SCALE);
        const docX = (mx - prev.panX) / prev.scale;
        const docY = (my - prev.panY) / prev.scale;
        return {
          scale: nextScale,
          panX: mx - docX * nextScale,
          panY: my - docY * nextScale,
        };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [job]);

  const handleStageMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!job) return;
    if (e.button !== 0 && e.button !== 1) return;
    e.preventDefault();
    setAnimateView(false);
    setIsPanning(true);
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      origPanX: view.panX,
      origPanY: view.panY,
      moved: false,
    };
  };

  const handleStageMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        dragRef.current.moved = true;
      }
      setView((prev) => ({
        ...prev,
        panX: dragRef.current.origPanX + dx,
        panY: dragRef.current.origPanY + dy,
      }));
      return;
    }

    if (!job || !currentPage || !stageRef.current) return;
    const rect = stageRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const xMm = (mx - view.panX) / (BASE_PX_PER_MM * view.scale);
    const yMm = (my - view.panY) / (BASE_PX_PER_MM * view.scale);
    if (xMm < 0 || xMm > currentPage.width_mm || yMm < 0 || yMm > currentPage.height_mm) {
      return;
    }
    if (inkTimerRef.current) window.clearTimeout(inkTimerRef.current);
    inkTimerRef.current = window.setTimeout(() => {
      fetchInkAt(job.job_id, pageIdx, xMm, yMm, true)
        .then(setInkSample)
        .catch(() => {});
    }, 60);
  };

  const endPan = () => {
    if (dragRef.current.active) {
      dragRef.current.active = false;
      setIsPanning(false);
    }
  };

  const selectedPlateCount = job
    ? job.inks.filter((i) => enabledPlates[i.name] !== false).length
    : 0;

  // 1500%+ ぼやけゼロの高解像度ベクタークロップ（最大 6000dpi・HiDPI対応・プリロード差し替え）
  useEffect(() => {
    if (!job || !currentPage || !stageRef.current) {
      setHiResTile(null);
      return;
    }
    // 版別絞り込み中や単版グレースケール時は Ghostscript 版別画像を表示
    if (activePlateList !== null || singleGrayscale) {
      setHiResTile(null);
      return;
    }
    const sw = stageRef.current.clientWidth;
    const sh = stageRef.current.clientHeight;
    if (sw <= 0 || sh <= 0) return;

    const visX0 = Math.max(0, -view.panX / (BASE_PX_PER_MM * view.scale));
    const visY0 = Math.max(0, -view.panY / (BASE_PX_PER_MM * view.scale));
    const visX1 = Math.min(currentPage.width_mm, (sw - view.panX) / (BASE_PX_PER_MM * view.scale));
    const visY1 = Math.min(currentPage.height_mm, (sh - view.panY) / (BASE_PX_PER_MM * view.scale));

    const visW = visX1 - visX0;
    const visH = visY1 - visY0;
    if (visW <= 0.2 || visH <= 0.2 || (visW > currentPage.width_mm * 0.9 && visH > currentPage.height_mm * 0.9)) {
      setHiResTile(null);
      return;
    }

    let cancelled = false;
    const timer = window.setTimeout(() => {
      const padX = visW * 0.06;
      const padY = visH * 0.06;
      const x0 = Math.max(0, visX0 - padX);
      const y0 = Math.max(0, visY0 - padY);
      const x1 = Math.min(currentPage.width_mm, visX1 + padX);
      const y1 = Math.min(currentPage.height_mm, visY1 + padY);
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const reqMaxPx = clamp(Math.round(Math.max(sw, sh) * dpr * 1.15), 1200, 3200);
      const url = buildCropUrl(job.job_id, pageIdx, { x0, y0, x1, y1 }, reqMaxPx);

      // 新しい高精細画像を裏で読み込んでから差し替える（移動中のチラつき・ぼやけ戻りを防止）
      const pre = new Image();
      pre.onload = () => {
        if (!cancelled) {
          setHiResTile({ x0, y0, x1, y1, url });
        }
      };
      pre.src = url;
    }, 80);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [job, currentPage, pageIdx, view, activePlateList, singleGrayscale]);

  const pxToMm = 1 / Math.max(0.01, BASE_PX_PER_MM * view.scale);

  return (
    <div className="app-shell">
      {/* 左パネル: アップロード & チェック設定 */}
      <aside className="panel panel-left">
        <header className="brand">
          <h1>製版 線幅・白抜きチェッカー</h1>
          <span className="badge-phase">シンプル版</span>
        </header>

        <div
          className={`dropzone ${isDraggingFile ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDraggingFile(true);
          }}
          onDragLeave={() => setIsDraggingFile(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDraggingFile(false);
            const f = e.dataTransfer.files[0];
            if (f) handleFile(f);
          }}
        >
          <p className="drop-title">PDF / .ai をドラッグ＆ドロップ</p>
          <p className="drop-sub">正規化PDF（PackEdge）・PDF互換あり.ai対応</p>
          <div className="drop-actions">
            <label className="btn btn-secondary">
              ファイルを選択
              <input
                type="file"
                accept=".pdf,.ai"
                hidden
                onChange={(e) => {
                  const f = e.target.files?.[0];
                  if (f) handleFile(f);
                  e.target.value = "";
                }}
              />
            </label>
            <button className="btn btn-primary" onClick={handleSample} disabled={busy || checking}>
              サンプル読込
            </button>
          </div>
        </div>

        {uploadError && (
          <div className="alert alert-error" role="alert">
            <strong>エラー:</strong> {uploadError}
          </div>
        )}

        {statusNote && (
          <div className="alert alert-info" role="status">
            {statusNote}
          </div>
        )}

        {job && job.alerts.length > 0 && (
          <div className="alert-stack">
            {job.alerts.map((a, i) => (
              <div key={i} className={`alert alert-${a.level}`}>
                {a.message}
              </div>
            ))}
          </div>
        )}

        <section className="section">
          <div className="section-head">
            <h2>チェック項目</h2>
            {checking ? (
              <button className="btn btn-danger btn-sm" onClick={handleCancelChecks}>
                キャンセル
              </button>
            ) : (
              <button className="btn btn-primary btn-sm" onClick={handleRunChecks} disabled={!job || busy}>
                検査実行
              </button>
            )}
          </div>
          {checking && <p className="checking-banner">検査中... 時間のかかるデータは「キャンセル」で中断できます。</p>}
          <div className="check-list">
            {checks.map((c) => (
              <div key={c.id} className="check-card">
                <label className="check-header">
                  <input
                    type="checkbox"
                    checked={Boolean(enabledChecks[c.id])}
                    onChange={(e) => setEnabledChecks((prev) => ({ ...prev, [c.id]: e.target.checked }))}
                  />
                  <span className="swatch" style={{ background: c.color }} />
                  <span className="check-name">{c.name}</span>
                </label>
                {c.params.length > 0 && (
                  <div className="param-grid">
                    {c.params.map((p) => (
                      <label key={p.key} className="param-row">
                        <span>{p.label}</span>
                        <div className="param-input-wrap">
                          <input
                            type="number"
                            value={params[c.id]?.[p.key] ?? p.default}
                            min={p.min}
                            max={p.max}
                            step={p.step}
                            onChange={(e) => {
                              const val = parseFloat(e.target.value);
                              setParams((prev) => ({
                                ...prev,
                                [c.id]: { ...(prev[c.id] ?? {}), [p.key]: Number.isNaN(val) ? p.default : val },
                              }));
                            }}
                          />
                          <span className="unit">{p.unit}</span>
                        </div>
                      </label>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
        </section>

        <section className="section">
          <div className="section-head">
            <h2>元原稿（照合用）</h2>
            <label className="btn btn-sm">
              ファイル読込
              <input
                type="file"
                accept=".txt,.docx,.pdf"
                hidden
                onChange={async (e) => {
                  const f = e.target.files?.[0];
                  if (!f) return;
                  try {
                    const res = await parseManuscriptFile(f);
                    setManuscriptText(res.text);
                    setEnabledChecks((prev) => ({ ...prev, manuscript_diff: true }));
                  } catch (err) {
                    setUploadError(err instanceof Error ? err.message : String(err));
                  }
                  e.target.value = "";
                }}
              />
            </label>
          </div>
          <textarea
            className="manuscript-box"
            rows={5}
            placeholder="元原稿を貼り付けるか、txt / docx / pdf を読み込んでください（改行・空白は無視して照合します）"
            value={manuscriptText}
            onChange={(e) => {
              setManuscriptText(e.target.value);
              if (e.target.value.trim()) {
                setEnabledChecks((prev) => ({ ...prev, manuscript_diff: true }));
              }
            }}
          />
        </section>
      </aside>

      {/* 中央: プレビュー + ツールバー + ステータスバー */}
      <main className="preview-area">
        <div className="toolbar">
          <div className="tool-group">
            <button className="btn btn-sm" onClick={() => zoomByFactor(1 / 1.35)} title="縮小">
              −
            </button>
            <span className="zoom-val">{Math.round(view.scale * 100)}%</span>
            <button className="btn btn-sm" onClick={() => zoomByFactor(1.35)} title="拡大">
              ＋
            </button>
            <button className="btn btn-sm" onClick={() => fitToStage()} disabled={!job} title="全体表示">
              全体表示
            </button>
            <button className="btn btn-sm" onClick={() => zoomToScale(15.0)} disabled={!job} title="1500%拡大">
              1500%
            </button>
          </div>

          {job && (
            <div className="tool-group plates-group">
              <span className="tool-label">版表示:</span>
              {job.inks.map((ink) => {
                const on = enabledPlates[ink.name] !== false;
                const [r, g, b] = ink.display_rgb;
                return (
                  <button
                    key={ink.name}
                    className={`plate-chip ${on ? "active" : ""}`}
                    onClick={() => setEnabledPlates((prev) => ({ ...prev, [ink.name]: !on }))}
                    title={ink.kind === "spot" ? `特色: ${ink.name}` : ink.name}
                  >
                    <span className="dot" style={{ background: `rgb(${r},${g},${b})` }} />
                    {ink.name}
                  </button>
                );
              })}
              <button
                className="btn btn-sm"
                onClick={() => {
                  const all: Record<string, boolean> = {};
                  for (const i of job.inks) all[i.name] = true;
                  setEnabledPlates(all);
                }}
              >
                全版
              </button>
              <label className="toggle-pill" title="1版だけ選択しているときにグレースケールで表示">
                <input
                  type="checkbox"
                  checked={singleGrayscale}
                  disabled={selectedPlateCount !== 1}
                  onChange={(e) => setSingleGrayscale(e.target.checked)}
                />
                <span>単版グレースケール</span>
              </label>
            </div>
          )}
        </div>

        <div
          className={`stage ${isPanning ? "panning" : job ? "pannable" : ""}`}
          ref={stageRef}
          onMouseDown={handleStageMouseDown}
          onMouseMove={handleStageMouseMove}
          onMouseUp={endPan}
          onMouseLeave={endPan}
        >
          {!job || !renderUrl || !currentPage ? (
            <div className="empty-stage">
              <p>左パネルから製版データ（PDF / .ai）をドロップするか、「サンプル読込」を押してください。</p>
            </div>
          ) : (
            <>
              <div
                className={`canvas-wrap ${animateView ? "smooth-transform" : ""}`}
                style={{
                  width: `${currentPage.width_mm * BASE_PX_PER_MM}px`,
                  height: `${currentPage.height_mm * BASE_PX_PER_MM}px`,
                  transform: `translate3d(${view.panX}px, ${view.panY}px, 0) scale(${view.scale})`,
                }}
              >
                <img src={renderUrl} alt={job.source_name} className="page-img" draggable={false} />
              </div>

              {/* 高精細クロップ画像は scale() の外側（等倍の画面ピクセル座標）に配置して GPU 縮小ボケを完全に防止 */}
              {hiResTile && (
                <img
                  src={hiResTile.url}
                  alt=""
                  className={`hires-tile-screen ${animateView ? "smooth-pos" : ""}`}
                  draggable={false}
                  style={{
                    left: `${view.panX + hiResTile.x0 * BASE_PX_PER_MM * view.scale}px`,
                    top: `${view.panY + hiResTile.y0 * BASE_PX_PER_MM * view.scale}px`,
                    width: `${(hiResTile.x1 - hiResTile.x0) * BASE_PX_PER_MM * view.scale}px`,
                    height: `${(hiResTile.y1 - hiResTile.y0) * BASE_PX_PER_MM * view.scale}px`,
                  }}
                />
              )}

              {/* SVG オーバーレイを高精細画像の上に重ねる */}
              <div
                className={`overlay-wrap ${animateView ? "smooth-transform" : ""}`}
                style={{
                  width: `${currentPage.width_mm * BASE_PX_PER_MM}px`,
                  height: `${currentPage.height_mm * BASE_PX_PER_MM}px`,
                  transform: `translate3d(${view.panX}px, ${view.panY}px, 0) scale(${view.scale})`,
                }}
              >
                <svg
                  className="overlay-svg"
                  viewBox={`0 0 ${currentPage.width_mm} ${currentPage.height_mm}`}
                  preserveAspectRatio="none"
                >
                {visibleFindings.map((f, idx) => {
                  const [x0, y0, x1, y1] = f.bbox;
                  const color = colorByCategory[f.category] ?? "#fb8c00";
                  const selected = f.id === selectedFindingId;
                  const sw = (selected ? 3.5 : 2.0) * pxToMm;
                  const badgeR = (selected ? 11 : 8.5) * pxToMm;
                  const fontSz = (selected ? 10 : 8) * pxToMm;
                  const pad = 2 * pxToMm;
                  return (
                    <g
                      key={f.id}
                      onClick={(e) => {
                        e.stopPropagation();
                        if (!dragRef.current.moved) focusFinding(f);
                      }}
                      style={{ cursor: "pointer" }}
                    >
                      {selected && (
                        <rect
                          x={x0 - pad * 2}
                          y={y0 - pad * 2}
                          width={Math.max(0.3, x1 - x0) + pad * 4}
                          height={Math.max(0.3, y1 - y0) + pad * 4}
                          fill="none"
                          stroke="#ffffff"
                          strokeWidth={sw * 1.4}
                        />
                      )}
                      <rect
                        x={x0 - pad}
                        y={y0 - pad}
                        width={Math.max(0.3, x1 - x0) + pad * 2}
                        height={Math.max(0.3, y1 - y0) + pad * 2}
                        fill={color}
                        fillOpacity={selected ? 0.22 : 0.08}
                        stroke={color}
                        strokeWidth={sw}
                      />
                      <circle cx={x0 - pad} cy={y0 - pad} r={badgeR} fill={color} stroke="#fff" strokeWidth={1.2 * pxToMm} />
                      <text
                        x={x0 - pad}
                        y={y0 - pad + fontSz * 0.36}
                        textAnchor="middle"
                        fontSize={fontSz}
                        fill="#fff"
                        fontWeight="bold"
                      >
                        {idx + 1}
                      </text>
                      {f.focus_point && (
                        <g>
                          <circle
                            cx={f.focus_point[0]}
                            cy={f.focus_point[1]}
                            r={(selected ? 10 : 6) * pxToMm}
                            fill="none"
                            stroke="#ff1744"
                            strokeWidth={2 * pxToMm}
                          />
                          <circle cx={f.focus_point[0]} cy={f.focus_point[1]} r={2.5 * pxToMm} fill="#ff1744" />
                        </g>
                      )}
                    </g>
                  );
                })}
                </svg>
              </div>
            </>
          )}
        </div>

        {/* 下部ステータスバー（操作ヒント・座標・各版インキ値表示） */}
        <footer className="statusbar">
          {inkSample ? (
            <>
              <span className="coord">
                X: {inkSample.x_mm.toFixed(1)} mm / Y: {inkSample.y_mm.toFixed(1)} mm
              </span>
              <div className="ink-readout">
                {Object.entries(inkSample.inks).map(([name, pct]) => (
                  <span key={name} className={`ink-val ${pct > 0 ? "ink-nonzero" : ""}`}>
                    {name}: <strong>{pct.toFixed(0)}%</strong>
                  </span>
                ))}
              </div>
            </>
          ) : (
            <span className="muted">
              ホイール: カーソル中心ズーム（1500%+ 高精細描画） ／ ドラッグ: 画面移動 ／ 右一覧クリック: 該当箇所へ自動ズーム
            </span>
          )}
        </footer>
      </main>

      {/* 右パネル: ドキュメント情報 & 指摘一覧 */}
      <aside className="panel panel-right">
        {job && (
          <section className="section">
            <h2>データ情報</h2>
            <dl className="meta-dl">
              <dt>ファイル</dt>
              <dd title={job.source_name}>{job.source_name}</dd>
              <dt>形式</dt>
              <dd>{job.source_format.toUpperCase()}</dd>
              {currentPage && (
                <>
                  <dt>サイズ</dt>
                  <dd>
                    {currentPage.width_mm.toFixed(1)} × {currentPage.height_mm.toFixed(1)} mm
                  </dd>
                  <dt>パス数</dt>
                  <dd>{currentPage.object_count.toLocaleString()}</dd>
                </>
              )}
              <dt>レイヤー</dt>
              <dd>{job.layers.length > 0 ? job.layers.map((l) => l.name).join(" / ") : "なし"}</dd>
            </dl>
          </section>
        )}

        <section className="section">
          <h2>枠の表示切替</h2>
          <div className="overlay-toggles">
            {checks.map((c) => (
              <label key={c.category} className="overlay-chip">
                <input
                  type="checkbox"
                  checked={visibleOverlays[c.category] !== false}
                  onChange={(e) => setVisibleOverlays((p) => ({ ...p, [c.category]: e.target.checked }))}
                />
                <span className="swatch" style={{ background: c.color }} />
                <span>{c.name}</span>
              </label>
            ))}
          </div>
        </section>

        <section className="section findings-section">
          <div className="section-head">
            <h2>検出一覧 ({findings.length})</h2>
            {job && (
              <a
                className="btn btn-sm btn-primary"
                href={`/api/jobs/${job.job_id}/report.pdf`}
                download
                style={{ textDecoration: "none" }}
              >
                PDFレポート
              </a>
            )}
          </div>
          {findings.length > 0 && (
            <div className="nav-row">
              <button className="btn btn-sm" onClick={() => stepFinding(-1)}>
                ◀ 前の指摘
              </button>
              <button className="btn btn-sm" onClick={() => stepFinding(1)}>
                次の指摘 ▶
              </button>
            </div>
          )}
          {findings.length === 0 ? (
            <p className="muted small">
              現在指摘はありません。左パネルでチェック項目を選んで「検査実行」を押してください。
            </p>
          ) : (
            <ul className="finding-list">
              {findings.map((f, idx) => (
                <li
                  key={f.id}
                  className={`finding-item ${f.id === selectedFindingId ? "selected" : ""}`}
                  onClick={() => focusFinding(f)}
                >
                  <div className="finding-top">
                    <span className="num-badge" style={{ background: colorByCategory[f.category] ?? "#fb8c00" }}>
                      {idx + 1}
                    </span>
                    <span className={`sev sev-${f.severity}`}>{SEVERITY_LABEL[f.severity]}</span>
                    <span className="finding-title">{f.title}</span>
                  </div>
                  <p className="finding-reason">{f.reason}</p>
                  {f.measured !== null && f.threshold !== null && (
                    <div className="finding-metrics">
                      実測: <strong>{f.measured.toFixed(2)}{f.unit}</strong> / 基準: {f.threshold.toFixed(2)}{f.unit}
                      （差 {(f.measured - f.threshold).toFixed(2)}{f.unit}）
                    </div>
                  )}
                  {f.check_id === "manuscript_diff" && (
                    <div className="diff-compare">
                      <div>
                        <span className="diff-label">原稿:</span>{" "}
                        <code>{String(f.extra?.expected_text ?? "（なし）") || "（なし）"}</code>
                      </div>
                      <div>
                        <span className="diff-label">製版:</span>{" "}
                        <code>{String(f.extra?.actual_text ?? "（なし）") || "（なし）"}</code>
                      </div>
                    </div>
                  )}
                </li>
              ))}
            </ul>
          )}
        </section>
      </aside>
    </div>
  );
}
