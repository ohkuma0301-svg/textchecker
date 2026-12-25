import React from "react";
import type { Messages } from "../i18n";
import type { JobSummary, PreviewMode } from "../types";

interface PreviewToolbarProps {
  t: Messages;
  job: JobSummary | null;
  pageIdx: number;
  zoomPct: number;
  rulerMode: boolean;
  hasRulerStats: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  isOverviewSim: boolean;
  tileLoading: boolean;
  tileProgress: { percent: number; stage: string };
  onZoomOut: () => void;
  onZoomIn: () => void;
  onFitView: () => void;
  onToggleRuler: () => void;
  onClearRuler: () => void;
  onChangeMode: (mode: PreviewMode) => void;
  onChangeSplitRight: (mode: "after" | "diff") => void;
  onChangePage: (idx: number) => void;
}

export const PreviewToolbar = React.memo(function PreviewToolbar({
  t,
  job,
  pageIdx,
  zoomPct,
  rulerMode,
  hasRulerStats,
  previewMode,
  splitRightMode,
  isOverviewSim,
  tileLoading,
  tileProgress,
  onZoomOut,
  onZoomIn,
  onFitView,
  onToggleRuler,
  onClearRuler,
  onChangeMode,
  onChangeSplitRight,
  onChangePage,
}: PreviewToolbarProps) {
  return (
    <header className="toolbar">
      <div className="tool-group">
        <button className="btn btn-sm" onClick={onZoomOut} disabled={!job}>
          −
        </button>
        <span className="zoom-val">{zoomPct}%</span>
        <button className="btn btn-sm" onClick={onZoomIn} disabled={!job}>
          ＋
        </button>
        <button className="btn btn-sm" onClick={onFitView} disabled={!job}>
          {t.fitView}
        </button>
        <button
          className={`btn btn-sm ${rulerMode ? "btn-ruler-active" : ""}`}
          disabled={!job}
          title={t.rulerHint}
          onClick={onToggleRuler}
        >
          📏 {t.rulerBtn}
        </button>
        {hasRulerStats && (
          <button className="btn btn-sm" onClick={onClearRuler}>
            {t.rulerClear}
          </button>
        )}
      </div>

      <div className="mode-tabs">
        {(
          [
            ["before", t.modeBefore],
            ["after", t.modeAfter],
            ["diff", t.modeDiff],
            ["split", t.modeSplit],
          ] as [PreviewMode, string][]
        ).map(([m, label]) => (
          <button
            key={m}
            className={`mode-tab ${previewMode === m ? "active" : ""}`}
            disabled={!job}
            onClick={() => onChangeMode(m)}
          >
            {label}
          </button>
        ))}
      </div>

      {previewMode === "split" && (
        <div className="tool-group">
          <span className="muted-sm">{t.rightSide}</span>
          <button
            className={`btn btn-sm ${splitRightMode === "after" ? "btn-primary" : ""}`}
            onClick={() => onChangeSplitRight("after")}
          >
            {t.splitAfterShort}
          </button>
          <button
            className={`btn btn-sm ${splitRightMode === "diff" ? "btn-primary" : ""}`}
            onClick={() => onChangeSplitRight("diff")}
          >
            {t.splitDiffShort}
          </button>
        </div>
      )}

      {previewMode !== "before" && job && (
        <span
          className="badge-phase"
          style={
            isOverviewSim
              ? { background: "#3b2810", color: "#fbbf24" }
              : { background: "#12312a", color: "#34d399" }
          }
        >
          {isOverviewSim ? t.badgeOverview : t.badgeExact}
        </span>
      )}

      {job &&
        (tileLoading ? (
          <span className="progress-pill busy">
            <span>
              {t.tileBusyBadge(
                tileProgress.percent,
                tileProgress.stage === "separate"
                  ? t.tileStageSeparate
                  : tileProgress.stage === "simulate"
                    ? t.tileStageSimulate
                    : tileProgress.stage === "render"
                      ? t.tileStageRender
                      : t.tileStagePrepare
              )}
            </span>
            <span className="progress-mini-track">
              <span
                className="progress-mini-fill"
                style={{ width: `${Math.max(4, tileProgress.percent)}%` }}
              />
            </span>
          </span>
        ) : (
          <span className="progress-pill done">{t.tileDoneBadge}</span>
        ))}

      {job && job.pages.length > 1 && (
        <div className="tool-group">
          <span>{t.pageLabel}</span>
          {job.pages.map((p) => (
            <button
              key={p.index}
              className={`btn btn-sm ${p.index === pageIdx ? "btn-primary" : ""}`}
              onClick={() => onChangePage(p.index)}
            >
              {p.index + 1}
            </button>
          ))}
        </div>
      )}
    </header>
  );
});
