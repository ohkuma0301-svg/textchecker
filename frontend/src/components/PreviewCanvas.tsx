import React from "react";
import type { Messages } from "../i18n";
import type { Finding, JobSummary, NegativeRegion, PreviewMode } from "../types";
import type { RulerLineState } from "../hooks/useViewport";
import { BASE_PX_PER_MM, type CachedWorldTile } from "../hooks/useWorldTileCache";

export interface PlateLayerPair {
  name: string;
  colorUrl: string;
  monoUrl: string;
}

export interface DiffMarkLayer {
  name: string;
  url: string;
}

interface PreviewCanvasProps {
  t: Messages;
  stageRef: React.RefObject<HTMLDivElement | null>;
  job: JobSummary | null;
  pageIdx: number;
  view: { scale: number; panX: number; panY: number };
  animateView: boolean;
  isPanning: boolean;
  drawNegMode: boolean;
  rulerMode: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  splitPct: number;
  plateMono: boolean;
  enabledPlates: Record<string, boolean>;
  simPlateSet: Set<string>;
  simConfigKey: string;
  isOverviewSim: boolean;
  tileLoading: boolean;
  showTileToast: boolean;
  tileProgress: { percent: number; stage: string };
  basePlateLayers: PlateLayerPair[];
  baseSimPlateLayers: PlateLayerPair[];
  baseDiffMarkLayers: DiffMarkLayer[];
  renderedWorldTiles: CachedWorldTile[];
  pageNegRegions: NegativeRegion[];
  draftNegBox: [number, number, number, number] | null;
  rulerLine: RulerLineState | null;
  rulerStats: { dist: number; dx: number; dy: number } | null;
  visibleFindings: Finding[];
  selectedFindingId: string | null;
  onMouseDown: (e: React.MouseEvent<HTMLDivElement>) => void;
  onMouseMove: (e: React.MouseEvent<HTMLDivElement>) => void;
  onEndInteraction: () => void;
  onStartSplitDrag: (e: React.MouseEvent) => void;
  wasDragged: () => boolean;
  onFocusFinding: (f: Finding) => void;
}

function formatMm(v: number): string {
  return v < 1.0 ? v.toFixed(3) : v.toFixed(2);
}

export const PreviewCanvas = React.memo(function PreviewCanvas({
  t,
  stageRef,
  job,
  pageIdx,
  view,
  animateView,
  isPanning,
  drawNegMode,
  rulerMode,
  previewMode,
  splitRightMode,
  splitPct,
  plateMono,
  enabledPlates,
  simPlateSet,
  simConfigKey,
  isOverviewSim,
  tileLoading,
  showTileToast,
  tileProgress,
  basePlateLayers,
  baseSimPlateLayers,
  baseDiffMarkLayers,
  renderedWorldTiles,
  pageNegRegions,
  draftNegBox,
  rulerLine,
  rulerStats,
  visibleFindings,
  selectedFindingId,
  onMouseDown,
  onMouseMove,
  onEndInteraction,
  onStartSplitDrag,
  wasDragged,
  onFocusFinding,
}: PreviewCanvasProps) {
  const currentPage = job?.pages[pageIdx] ?? null;
  const docW = currentPage ? currentPage.width_mm * BASE_PX_PER_MM : 0;
  const docH = currentPage ? currentPage.height_mm * BASE_PX_PER_MM : 0;
  const canvasTransform = `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`;

  return (
    <div
      ref={stageRef}
      className={`stage ${job && !drawNegMode && !rulerMode ? "pannable" : ""} ${isPanning ? "panning" : ""} ${drawNegMode || rulerMode ? "drawing-neg" : ""}`}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onEndInteraction}
      onMouseLeave={onEndInteraction}
    >
      {job && tileLoading && showTileToast && (
        <div className="stage-progress-toast">
          <div className="stage-progress-head">
            <span>
              {tileProgress.stage === "separate"
                ? t.tileStageSeparate
                : tileProgress.stage === "simulate"
                  ? t.tileStageSimulate
                  : tileProgress.stage === "render"
                    ? t.tileStageRender
                    : t.tileStagePrepare}
            </span>
            <span>{tileProgress.percent}%</span>
          </div>
          <div className="progress-bar-track">
            <div
              className="progress-bar-fill amber"
              style={{ width: `${Math.max(4, tileProgress.percent)}%` }}
            />
          </div>
        </div>
      )}

      {!job && (
        <div className="empty-stage">
          <p>{t.emptyStage}</p>
        </div>
      )}

      {job && currentPage && basePlateLayers.length > 0 && (
        <>
          {/* 1) 元データ（Before）レイヤー */}
          {(previewMode === "before" || previewMode === "split") && (
            <div
              className={`canvas-wrap ${animateView ? "smooth-transform" : ""}`}
              style={{ width: docW, height: docH, transform: canvasTransform }}
            >
              <div className="plate-stack-layer">
                {basePlateLayers.map((layer) => {
                  const isOn = enabledPlates[layer.name] !== false;
                  return (
                    <React.Fragment key={layer.name}>
                      <img
                        src={layer.colorUrl}
                        alt=""
                        className="plate-layer-img"
                        draggable={false}
                        style={{ visibility: isOn && !plateMono ? "visible" : "hidden" }}
                      />
                      <img
                        src={layer.monoUrl}
                        alt=""
                        className="plate-layer-img"
                        draggable={false}
                        style={{ visibility: isOn && plateMono ? "visible" : "hidden" }}
                      />
                    </React.Fragment>
                  );
                })}
              </div>

              {!isOverviewSim &&
                renderedWorldTiles.map((tile) => {
                  const hasAll = tile.activePlates.every((p) =>
                    Boolean(tile.beforeMono[p] || tile.beforeColor[p])
                  );
                  if (!hasAll) return null;
                  return (
                    <div
                      key={tile.key}
                      className="world-tile-stack"
                      style={{
                        left: tile.x0 * BASE_PX_PER_MM,
                        top: tile.y0 * BASE_PX_PER_MM,
                        width: (tile.x1 - tile.x0) * BASE_PX_PER_MM,
                        height: (tile.y1 - tile.y0) * BASE_PX_PER_MM,
                      }}
                    >
                      {tile.activePlates.map((pname) => {
                        const isOn = enabledPlates[pname] !== false;
                        const url = plateMono ? tile.beforeMono[pname] : tile.beforeColor[pname];
                        if (!url) return null;
                        return (
                          <img
                            key={pname}
                            src={url}
                            alt=""
                            className="plate-layer-img"
                            draggable={false}
                            style={{ visibility: isOn ? "visible" : "hidden" }}
                          />
                        );
                      })}
                    </div>
                  );
                })}
            </div>
          )}

          {/* 2) 印刷シミュレーション（After）レイヤー */}
          {(previewMode === "after" || (previewMode === "split" && splitRightMode === "after")) && (
            <div
              className={previewMode === "split" ? "split-clip-pane" : undefined}
              style={
                previewMode === "split"
                  ? { clipPath: `inset(0 0 0 ${splitPct}%)` }
                  : { position: "absolute", inset: 0, pointerEvents: "none" }
              }
            >
              <div
                className={`canvas-wrap ${previewMode === "split" ? "canvas-wrap-overlay" : ""} ${animateView ? "smooth-transform" : ""}`}
                style={{ width: docW, height: docH, transform: canvasTransform }}
              >
                <div className="plate-stack-layer">
                  {baseSimPlateLayers.map((layer) => {
                    const isOn = enabledPlates[layer.name] !== false;
                    return (
                      <React.Fragment key={layer.name}>
                        <img
                          src={layer.colorUrl}
                          alt=""
                          className="plate-layer-img"
                          draggable={false}
                          style={{ visibility: isOn && !plateMono ? "visible" : "hidden" }}
                        />
                        <img
                          src={layer.monoUrl}
                          alt=""
                          className="plate-layer-img"
                          draggable={false}
                          style={{ visibility: isOn && plateMono ? "visible" : "hidden" }}
                        />
                      </React.Fragment>
                    );
                  })}
                </div>

                {!isOverviewSim &&
                  renderedWorldTiles.map((tile) => {
                    if (tile.afterKey !== simConfigKey) return null;
                    const hasAll = tile.activePlates.every((p) => {
                      const isSim = simPlateSet.has(p);
                      if (isSim) return Boolean(tile.afterMono[p] || tile.afterColor[p]);
                      return Boolean(tile.beforeMono[p] || tile.beforeColor[p]);
                    });
                    if (!hasAll) return null;
                    return (
                      <div
                        key={tile.key}
                        className="world-tile-stack"
                        style={{
                          left: tile.x0 * BASE_PX_PER_MM,
                          top: tile.y0 * BASE_PX_PER_MM,
                          width: (tile.x1 - tile.x0) * BASE_PX_PER_MM,
                          height: (tile.y1 - tile.y0) * BASE_PX_PER_MM,
                        }}
                      >
                        {tile.activePlates.map((pname) => {
                          const isOn = enabledPlates[pname] !== false;
                          const isSim = simPlateSet.has(pname);
                          const url = isSim
                            ? plateMono
                              ? tile.afterMono[pname]
                              : tile.afterColor[pname]
                            : plateMono
                              ? tile.beforeMono[pname]
                              : tile.beforeColor[pname];
                          if (!url) return null;
                          return (
                            <img
                              key={pname}
                              src={url}
                              alt=""
                              className="plate-layer-img"
                              draggable={false}
                              style={{ visibility: isOn ? "visible" : "hidden" }}
                            />
                          );
                        })}
                      </div>
                    );
                  })}
              </div>
            </div>
          )}

          {/* 3) 差分（青=欠落/赤=潰れ）レイヤー: 既存 Before 淡色背景 + 版別透過 diff_marks で版切替・モノクロ切替 0ms */}
          {(previewMode === "diff" || (previewMode === "split" && splitRightMode === "diff")) && (
            <div
              className={previewMode === "split" ? "split-clip-pane" : undefined}
              style={
                previewMode === "split"
                  ? { clipPath: `inset(0 0 0 ${splitPct}%)` }
                  : { position: "absolute", inset: 0, pointerEvents: "none" }
              }
            >
              <div
                className={`canvas-wrap ${previewMode === "split" ? "canvas-wrap-overlay" : ""} ${animateView ? "smooth-transform" : ""}`}
                style={{ width: docW, height: docH, transform: canvasTransform }}
              >
                {/* 広域淡色背景（既存 basePlateLayers を再利用 = 0ms） */}
                <div className="plate-stack-layer diff-bg-stack">
                  {basePlateLayers.map((layer) => {
                    const isOn = enabledPlates[layer.name] !== false;
                    return (
                      <React.Fragment key={layer.name}>
                        <img
                          src={layer.colorUrl}
                          alt=""
                          className="plate-layer-img"
                          draggable={false}
                          style={{ visibility: isOn && !plateMono ? "visible" : "hidden" }}
                        />
                        <img
                          src={layer.monoUrl}
                          alt=""
                          className="plate-layer-img"
                          draggable={false}
                          style={{ visibility: isOn && plateMono ? "visible" : "hidden" }}
                        />
                      </React.Fragment>
                    );
                  })}
                </div>
                {/* 広域版別透過差分マーク */}
                {baseDiffMarkLayers.map((layer) => {
                  const isOn = enabledPlates[layer.name] !== false;
                  return (
                    <img
                      key={`base-dm-${layer.name}`}
                      src={layer.url}
                      alt=""
                      className="diff-marks-img"
                      draggable={false}
                      style={{ visibility: isOn ? "visible" : "hidden" }}
                    />
                  );
                })}

                {/* 24mm 高精細差分タイル（キャッシュ済み Before 淡色背景 + 透過 diff_marks = 版切替/M切替 0ms） */}
                {!isOverviewSim &&
                  renderedWorldTiles.map((tile) => {
                    if (tile.diffKey !== simConfigKey) return null;
                    const hasAllBefore = tile.activePlates.every((p) =>
                      Boolean(tile.beforeMono[p] || tile.beforeColor[p])
                    );
                    if (!hasAllBefore) return null;
                    return (
                      <div
                        key={tile.key}
                        className="world-tile-stack"
                        style={{
                          left: tile.x0 * BASE_PX_PER_MM,
                          top: tile.y0 * BASE_PX_PER_MM,
                          width: (tile.x1 - tile.x0) * BASE_PX_PER_MM,
                          height: (tile.y1 - tile.y0) * BASE_PX_PER_MM,
                        }}
                      >
                        <div className="diff-bg-stack">
                          {tile.activePlates.map((pname) => {
                            const isOn = enabledPlates[pname] !== false;
                            const url = plateMono ? tile.beforeMono[pname] : tile.beforeColor[pname];
                            if (!url) return null;
                            return (
                              <img
                                key={`db-${pname}`}
                                src={url}
                                alt=""
                                className="plate-layer-img"
                                draggable={false}
                                style={{ visibility: isOn ? "visible" : "hidden" }}
                              />
                            );
                          })}
                        </div>
                        {tile.activePlates.map((pname) => {
                          if (!simPlateSet.has(pname)) return null;
                          const dmUrl = tile.diffMarks[pname];
                          if (!dmUrl) return null;
                          const isOn = enabledPlates[pname] !== false;
                          return (
                            <img
                              key={`dm-${pname}`}
                              src={dmUrl}
                              alt=""
                              className="diff-marks-img"
                              draggable={false}
                              style={{ visibility: isOn ? "visible" : "hidden" }}
                            />
                          );
                        })}
                      </div>
                    );
                  })}
              </div>
            </div>
          )}

          {/* 指摘枠・白抜き領域・定規オーバーレイ */}
          <div
            className={`overlay-wrap ${animateView ? "smooth-transform" : ""}`}
            style={{ width: docW, height: docH, transform: canvasTransform }}
          >
            <svg
              className="overlay-svg"
              viewBox={`0 0 ${currentPage.width_mm} ${currentPage.height_mm}`}
              preserveAspectRatio="none"
            >
              {pageNegRegions.map((r, i) => {
                const [x0, y0, x1, y1] = r.bbox;
                const sw = Math.max(0.12, 0.5 / Math.sqrt(view.scale));
                return (
                  <g key={r.id}>
                    <rect
                      x={x0}
                      y={y0}
                      width={x1 - x0}
                      height={y1 - y0}
                      fill="rgba(6, 182, 212, 0.12)"
                      stroke="#06b6d4"
                      strokeDasharray={`${sw * 3} ${sw * 2}`}
                      strokeWidth={sw}
                    />
                    <text
                      x={x0 + sw * 2}
                      y={y0 + Math.max(1.2, 3.2 / Math.sqrt(view.scale))}
                      fill="#06b6d4"
                      fontSize={Math.max(1.0, 2.8 / Math.sqrt(view.scale))}
                      fontWeight="bold"
                    >
                      {t.negLabel(i + 1)}
                    </text>
                  </g>
                );
              })}

              {draftNegBox && (
                <rect
                  x={draftNegBox[0]}
                  y={draftNegBox[1]}
                  width={Math.max(0.1, draftNegBox[2] - draftNegBox[0])}
                  height={Math.max(0.1, draftNegBox[3] - draftNegBox[1])}
                  fill="rgba(6, 182, 212, 0.2)"
                  stroke="#22d3ee"
                  strokeWidth={Math.max(0.15, 0.6 / Math.sqrt(view.scale))}
                />
              )}

              {rulerLine && rulerLine.page === pageIdx && rulerStats && (() => {
                const { x1, y1, x2, y2 } = rulerLine;
                const inv = 1 / (BASE_PX_PER_MM * view.scale);
                const sw = inv * 1.8;
                const outlineSw = inv * 3.6;
                const tickLen = inv * 7;
                const mx = (x1 + x2) * 0.5;
                const my = (y1 + y2) * 0.5;
                const len = Math.hypot(x2 - x1, y2 - y1);
                const nx = len > 1e-6 ? -(y2 - y1) / len : 0;
                const ny = len > 1e-6 ? (x2 - x1) / len : 1;
                const fontSize = inv * 12;
                const padX = inv * 6;
                const padY = inv * 3.5;
                const labelText = `${formatMm(rulerStats.dist)} mm`;
                const boxW = labelText.length * fontSize * 0.62 + padX * 2;
                const boxH = fontSize + padY * 2;
                const labelY = my - inv * 12;
                return (
                  <g className="ruler-overlay">
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#0f172a" strokeWidth={outlineSw} />
                    <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#facc15" strokeWidth={sw} />
                    <line x1={x1 - nx * tickLen} y1={y1 - ny * tickLen} x2={x1 + nx * tickLen} y2={y1 + ny * tickLen} stroke="#0f172a" strokeWidth={outlineSw} />
                    <line x1={x1 - nx * tickLen} y1={y1 - ny * tickLen} x2={x1 + nx * tickLen} y2={y1 + ny * tickLen} stroke="#facc15" strokeWidth={sw} />
                    <line x1={x2 - nx * tickLen} y1={y2 - ny * tickLen} x2={x2 + nx * tickLen} y2={y2 + ny * tickLen} stroke="#0f172a" strokeWidth={outlineSw} />
                    <line x1={x2 - nx * tickLen} y1={y2 - ny * tickLen} x2={x2 + nx * tickLen} y2={y2 + ny * tickLen} stroke="#facc15" strokeWidth={sw} />
                    <rect
                      x={mx - boxW * 0.5}
                      y={labelY - boxH * 0.5}
                      width={boxW}
                      height={boxH}
                      rx={inv * 3}
                      fill="rgba(15, 23, 42, 0.9)"
                      stroke="#facc15"
                      strokeWidth={inv * 1.2}
                    />
                    <text x={mx} y={labelY + fontSize * 0.35} textAnchor="middle" fontSize={fontSize} fill="#fef08a" fontWeight="bold">
                      {labelText}
                    </text>
                  </g>
                );
              })()}

              {visibleFindings.map((f, idx) => {
                const [x0, y0, x1, y1] = f.bbox;
                const color = f.severity === "NG" ? "#ef4444" : "#f59e0b";
                const selected = f.id === selectedFindingId;
                const sw = Math.max(0.12, (selected ? 0.9 : 0.45) / Math.sqrt(view.scale));
                const badgeR = Math.max(0.9, 2.4 / Math.sqrt(view.scale));
                return (
                  <g
                    key={f.id}
                    className="finding-box"
                    onClick={(ev) => {
                      ev.stopPropagation();
                      if (wasDragged()) return;
                      onFocusFinding(f);
                    }}
                  >
                    <rect
                      x={x0}
                      y={y0}
                      width={Math.max(x1 - x0, 0.4)}
                      height={Math.max(y1 - y0, 0.4)}
                      fill={color}
                      fillOpacity={selected ? 0.2 : 0.08}
                      stroke={color}
                      strokeWidth={sw}
                    />
                    <circle cx={x0} cy={y0} r={badgeR} fill={color} />
                    <text x={x0} y={y0 + badgeR * 0.36} textAnchor="middle" fontSize={badgeR * 1.1} fill="#fff" fontWeight="bold">
                      {idx + 1}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>

          {previewMode === "split" && (
            <>
              <div className="split-badge split-badge-left">{t.splitBadgeLeft}</div>
              <div className="split-badge split-badge-right">
                {splitRightMode === "after" ? t.splitBadgeRightAfter : t.splitBadgeRightDiff}
              </div>
              <div
                className="split-divider"
                style={{ left: `${splitPct}%` }}
                onMouseDown={(e) => {
                  e.preventDefault();
                  onStartSplitDrag(e);
                }}
              >
                <div className="split-handle">◀ ▶</div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
});
