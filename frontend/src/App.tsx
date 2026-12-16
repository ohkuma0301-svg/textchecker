import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildRenderUrl,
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

export function App() {
  const [checks, setChecks] = useState<CheckMeta[]>([]);
  const [enabledChecks, setEnabledChecks] = useState<Record<string, boolean>>({});
  const [visibleOverlays, setVisibleOverlays] = useState<Record<string, boolean>>({});
  const [params, setParams] = useState<Record<string, Record<string, number>>>({});

  const [job, setJob] = useState<JobSummary | null>(null);
  const [pageIdx, setPageIdx] = useState(0);
  const [findings, setFindings] = useState<Finding[]>([]);
  const [selectedFindingId, setSelectedFindingId] = useState<string | null>(null);

  const [overprint, setOverprint] = useState(true);
  const [enabledPlates, setEnabledPlates] = useState<Record<string, boolean>>({});
  const [singleGrayscale, setSingleGrayscale] = useState(false);
  const [zoom, setZoom] = useState(1.0);
  const [loupeOn, setLoupeOn] = useState(false);
  const [loupePos, setLoupePos] = useState<{ xPct: number; yPct: number; clientX: number; clientY: number } | null>(null);

  const [inkSample, setInkSample] = useState<InkSample | null>(null);
  const [manuscriptText, setManuscriptText] = useState("");
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const imgRef = useRef<HTMLImageElement | null>(null);
  const inkTimerRef = useRef<number | null>(null);

  useEffect(() => {
    fetchChecks()
      .then((list) => {
        setChecks(list);
        const en: Record<string, boolean> = {};
        const vis: Record<string, boolean> = {};
        const prm: Record<string, Record<string, number>> = {};
        for (const c of list) {
          en[c.id] = c.implemented;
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

  const initJob = useCallback((summary: JobSummary) => {
    setJob(summary);
    setPageIdx(0);
    setFindings(summary.findings ?? []);
    setSelectedFindingId(null);
    setUploadError(null);
    setInkSample(null);
    setZoom(1.0);
    const plates: Record<string, boolean> = {};
    for (const ink of summary.inks) {
      plates[ink.name] = true;
    }
    setEnabledPlates(plates);
  }, []);

  const handleFile = useCallback(
    async (file: File) => {
      setBusy(true);
      setUploadError(null);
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
    setBusy(true);
    try {
      const ids = Object.entries(enabledChecks)
        .filter(([, v]) => v)
        .map(([k]) => k);
      const res = await runChecks(job.job_id, ids, params, manuscriptText);
      setFindings(res.findings);
      setSelectedFindingId(null);
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [job, enabledChecks, params, manuscriptText]);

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
      overprint,
      plates: activePlateList,
      grayscale: singleGrayscale,
      dpi: 150,
    });
  }, [job, pageIdx, overprint, activePlateList, singleGrayscale]);

  const currentPage = job?.pages[pageIdx] ?? null;

  const colorByCategory = useMemo(() => {
    const map: Record<string, string> = {};
    for (const c of checks) map[c.category] = c.color;
    return map;
  }, [checks]);

  const visibleFindings = useMemo(
    () => findings.filter((f) => f.page === pageIdx && visibleOverlays[f.category] !== false),
    [findings, pageIdx, visibleOverlays]
  );

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!job || !currentPage || !imgRef.current) return;
    const rect = imgRef.current.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = (e.clientY - rect.top) / rect.height;
    if (rx < 0 || rx > 1 || ry < 0 || ry > 1) {
      setLoupePos(null);
      return;
    }
    if (loupeOn) {
      setLoupePos({ xPct: rx * 100, yPct: ry * 100, clientX: e.clientX, clientY: e.clientY });
    }
    const xMm = rx * currentPage.width_mm;
    const yMm = ry * currentPage.height_mm;
    if (inkTimerRef.current) window.clearTimeout(inkTimerRef.current);
    inkTimerRef.current = window.setTimeout(() => {
      fetchInkAt(job.job_id, pageIdx, xMm, yMm, overprint)
        .then(setInkSample)
        .catch(() => {});
    }, 60);
  };

  const focusFinding = (f: Finding) => {
    setSelectedFindingId(f.id);
    if (f.page !== pageIdx) setPageIdx(f.page);
    setZoom((z) => Math.max(z, 2.0));
    window.setTimeout(() => {
      const stage = stageRef.current;
      const img = imgRef.current;
      if (!stage || !img || !currentPage) return;
      const cx = ((f.bbox[0] + f.bbox[2]) / 2 / currentPage.width_mm) * img.clientWidth;
      const cy = ((f.bbox[1] + f.bbox[3]) / 2 / currentPage.height_mm) * img.clientHeight;
      stage.scrollTo({
        left: Math.max(0, cx - stage.clientWidth / 2),
        top: Math.max(0, cy - stage.clientHeight / 2),
        behavior: "smooth",
      });
    }, 50);
  };

  const selectedPlateCount = job
    ? job.inks.filter((i) => enabledPlates[i.name] !== false).length
    : 0;

  return (
    <div className="app-shell">
      {/* 左パネル: アップロード & チェック設定 */}
      <aside className="panel panel-left">
        <header className="brand">
          <h1>製版文字チェッカー</h1>
          <span className="badge-phase">Phase 8 完了</span>
        </header>

        <div
          className={`dropzone ${isDragging ? "dragging" : ""}`}
          onDragOver={(e) => {
            e.preventDefault();
            setIsDragging(true);
          }}
          onDragLeave={() => setIsDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setIsDragging(false);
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
            <button className="btn btn-primary" onClick={handleSample} disabled={busy}>
              テストサンプル読込
            </button>
          </div>
        </div>

        {uploadError && (
          <div className="alert alert-error" role="alert">
            <strong>読み込みエラー:</strong> {uploadError}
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
            <button className="btn btn-primary btn-sm" onClick={handleRunChecks} disabled={!job || busy}>
              検査実行
            </button>
          </div>
          <div className="check-list">
            {checks.map((c) => (
              <div key={c.id} className={`check-card ${c.implemented ? "" : "check-pending"}`}>
                <label className="check-header">
                  <input
                    type="checkbox"
                    checked={Boolean(enabledChecks[c.id])}
                    disabled={!c.implemented}
                    onChange={(e) => setEnabledChecks((prev) => ({ ...prev, [c.id]: e.target.checked }))}
                  />
                  <span className="swatch" style={{ background: c.color }} />
                  <span className="check-name">{c.name}</span>
                  {!c.implemented && <span className="tag-phase">Phase {c.phase}</span>}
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
            <h2>元原稿（⑥照合用）</h2>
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
            placeholder="ここに元原稿を貼り付けるか、txt / docx / pdf を読み込んでください（改行・空白は無視して照合します）"
            value={manuscriptText}
            onChange={(e) => setManuscriptText(e.target.value)}
          />
        </section>
      </aside>

      {/* 中央: プレビュー + ツールバー + ステータスバー */}
      <main className="preview-area">
        <div className="toolbar">
          <div className="tool-group">
            <button className="btn btn-sm" onClick={() => setZoom((z) => Math.max(0.25, +(z - 0.25).toFixed(2)))}>
              −
            </button>
            <span className="zoom-val">{Math.round(zoom * 100)}%</span>
            <button className="btn btn-sm" onClick={() => setZoom((z) => Math.min(8, +(z + 0.25).toFixed(2)))}>
              ＋
            </button>
            <button className="btn btn-sm" onClick={() => setZoom(1.0)}>
              100%
            </button>
          </div>

          <div className="tool-group">
            <label className="toggle-pill">
              <input type="checkbox" checked={overprint} onChange={(e) => setOverprint(e.target.checked)} />
              <span>ノセ反映（オーバープリント）</span>
            </label>
            <label className="toggle-pill">
              <input type="checkbox" checked={loupeOn} onChange={(e) => setLoupeOn(e.target.checked)} />
              <span>ルーペ (4x)</span>
            </label>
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
          className="stage"
          ref={stageRef}
          onMouseMove={handleMouseMove}
          onMouseLeave={() => setLoupePos(null)}
        >
          {!job || !renderUrl || !currentPage ? (
            <div className="empty-stage">
              <p>左パネルから製版データ（PDF / .ai）をドロップするか、「テストサンプル読込」を押してください。</p>
            </div>
          ) : (
            <div
              className="canvas-wrap"
              style={{
                width: `${currentPage.width_mm * 3.5 * zoom}px`,
              }}
            >
              <img ref={imgRef} src={renderUrl} alt={job.source_name} className="page-img" draggable={false} />
              <svg
                className="overlay-svg"
                viewBox={`0 0 ${currentPage.width_mm} ${currentPage.height_mm}`}
                preserveAspectRatio="none"
              >
                {visibleFindings.map((f, idx) => {
                  const [x0, y0, x1, y1] = f.bbox;
                  const isKnockout = f.check_id === "overprint_map" && f.extra?.state === "knockout";
                  const color = isKnockout ? "#00acc1" : (colorByCategory[f.category] ?? "#e53935");
                  const selected = f.id === selectedFindingId;
                  return (
                    <g key={f.id} onClick={() => focusFinding(f)} style={{ cursor: "pointer" }}>
                      <rect
                        x={x0}
                        y={y0}
                        width={Math.max(0.5, x1 - x0)}
                        height={Math.max(0.5, y1 - y0)}
                        fill={color}
                        fillOpacity={selected ? 0.25 : 0.1}
                        stroke={color}
                        strokeWidth={selected ? 0.7 : 0.35}
                        strokeDasharray={isKnockout ? "1.2 0.8" : undefined}
                      />
                      <circle cx={x0} cy={y0} r={1.8} fill={color} />
                      <text x={x0} y={y0 + 0.7} textAnchor="middle" fontSize="1.8" fill="#fff" fontWeight="bold">
                        {idx + 1}
                      </text>
                      {f.focus_point && (
                        <g>
                          <circle
                            cx={f.focus_point[0]}
                            cy={f.focus_point[1]}
                            r={selected ? 1.2 : 0.7}
                            fill="none"
                            stroke="#ff1744"
                            strokeWidth={0.25}
                          />
                          <circle cx={f.focus_point[0]} cy={f.focus_point[1]} r={0.25} fill="#ff1744" />
                        </g>
                      )}
                    </g>
                  );
                })}
              </svg>
            </div>
          )}

          {loupeOn && loupePos && renderUrl && (
            <div
              className="loupe"
              style={{
                left: `${loupePos.clientX + 20}px`,
                top: `${loupePos.clientY + 20}px`,
                backgroundImage: `url("${renderUrl}")`,
                backgroundPosition: `${loupePos.xPct}% ${loupePos.yPct}%`,
              }}
            >
              <div className="loupe-cross-h" />
              <div className="loupe-cross-v" />
            </div>
          )}
        </div>

        {/* 下部ステータスバー（座標・各版インキ値表示） */}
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
            <span className="muted">プレビュー上にカーソルを乗せると、座標と各版の網%を表示します</span>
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
          <h2>オーバーレイ表示</h2>
          <div className="overlay-toggles">
            {checks.map((c) => (
              <label key={c.category} className="overlay-chip">
                <input
                  type="checkbox"
                  checked={visibleOverlays[c.category] !== false}
                  onChange={(e) => setVisibleOverlays((p) => ({ ...p, [c.category]: e.target.checked }))}
                />
                <span className="swatch" style={{ background: c.color }} />
                <span>{c.name.replace(/^.\s/, "")}</span>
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
                PDFレポート出力
              </a>
            )}
          </div>
          {findings.length === 0 ? (
            <p className="muted small">
              現在指摘はありません（Phase 1 以降で各チェックを実装するとここに一覧表示され、クリックで該当箇所へズームします）。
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
                    <span className="num-badge" style={{ background: colorByCategory[f.category] ?? "#e53935" }}>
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
