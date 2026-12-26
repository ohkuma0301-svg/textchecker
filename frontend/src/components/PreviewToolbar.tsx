import React from "react";
import type { TileStatus } from "../hooks/useWorldTileCache";
import type { Messages } from "../i18n";
import type { AppMode, JobSummary, PreviewMode, RegViewMode } from "../types";

interface PreviewToolbarProps {
  appMode: AppMode;
  t: Messages;
  job: JobSummary | null;
  pageIdx: number;
  zoomPct: number;
  rulerMode: boolean;
  hasRulerStats: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  regViewMode: RegViewMode;
  regAnalyzing: boolean;
  isOverviewSim: boolean;
  tileLoading: boolean;
  tileStatus: TileStatus;
  activeTileDpi: number;
  tileProgress: { percent: number; stage: string };
  onZoomOut: () => void;
  onZoomIn: () => void;
  onFitView: () => void;
  onForceRefreshTiles: () => void;
  onToggleRuler: () => void;
  onClearRuler: () => void;
  onChangeMode: (mode: PreviewMode) => void;
  onChangeSplitRight: (mode: "after" | "diff") => void;
  onChangeRegViewMode: (mode: RegViewMode) => void;
  onChangePage: (idx: number) => void;
}

export const PreviewToolbar = React.memo(function PreviewToolbar({
  appMode,
  t,
  job,
  pageIdx,
  zoomPct,
  rulerMode,
  hasRulerStats,
  previewMode,
  splitRightMode,
  regViewMode,
  regAnalyzing,
  isOverviewSim,
  tileLoading,
  tileStatus,
  activeTileDpi,
  tileProgress,
  onZoomOut,
  onZoomIn,
  onFitView,
  onForceRefreshTiles,
  onToggleRuler,
  onClearRuler,
  onChangeMode,
  onChangeSplitRight,
  onChangeRegViewMode,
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

      {appMode === "print_sim" ? (
        <>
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
        </>
      ) : (
        <>
          <div className="mode-tabs">
            {(
              [
                ["shifted", t.regModeShifted],
                ["highlight", t.regModeHighlight],
                ["split", t.regModeSplit],
              ] as [RegViewMode, string][]
            ).map(([m, label]) => (
              <button
                key={m}
                className={`mode-tab reg-mode-tab ${regViewMode === m ? "active" : ""}`}
                disabled={!job}
                onClick={() => onChangeRegViewMode(m)}
              >
                {label}
              </button>
            ))}
          </div>
          {job && regAnalyzing && (
            <span className="progress-pill busy">
              <span>{t.computing}</span>
            </span>
          )}
        </>
      )}

      {job && (
        <div className="tool-group">
          {tileLoading || tileStatus === "loading" ? (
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
          ) : tileStatus === "error" ? (
            <span className="progress-pill error">{t.tileErrorBadge}</span>
          ) : tileStatus === "overview" ? (
            <span className="progress-pill overview">{t.tileOverviewBadge}</span>
          ) : (
            <span className="progress-pill done">{t.tileHdDoneBadge(activeTileDpi)}</span>
          )}
          <button
            className="btn btn-sm btn-recalc"
            disabled={!job}
            title={t.tileRecalcTip}
            onClick={onForceRefreshTiles}
          >
            {t.tileRecalcBtn}
          </button>
        </div>
      )}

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
