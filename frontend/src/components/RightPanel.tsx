import React from "react";
import { localizeFinding, type Lang, type Messages } from "../i18n";
import type { AppMode, Finding, JobSummary, PageInfo, PlateShifts } from "../types";

interface RightPanelProps {
  appMode: AppMode;
  lang: Lang;
  t: Messages;
  job: JobSummary | null;
  currentPage: PageInfo | null;
  plateMono: boolean;
  onSetPlateMono: (mono: boolean) => void;
  enabledPlates: Record<string, boolean>;
  simPlates: Record<string, boolean>;
  regShifts: PlateShifts;
  regLockedPlates: Record<string, boolean>;
  activePlateList: string[] | null;
  simPlateListLength: number;
  onEnableAllPlates: () => void;
  onToggleAllSimPlates: () => void;
  onTogglePlate: (name: string) => void;
  onSoloPlate: (name: string) => void;
  onToggleSimPlate: (name: string) => void;
  visibleSeverities: { NG: boolean; WARN: boolean };
  onToggleSeverity: (sev: "NG" | "WARN", checked: boolean) => void;
  findings: Finding[];
  selectedFindingId: string | null;
  ngCount: number;
  warnCount: number;
  severityLabel: (sev: Finding["severity"]) => string;
  onStepFinding: (delta: number) => void;
  onFocusFinding: (f: Finding) => void;
}

export const RightPanel = React.memo(function RightPanel({
  appMode,
  lang,
  t,
  job,
  currentPage,
  plateMono,
  onSetPlateMono,
  enabledPlates,
  simPlates,
  regShifts,
  regLockedPlates,
  activePlateList,
  simPlateListLength,
  onEnableAllPlates,
  onToggleAllSimPlates,
  onTogglePlate,
  onSoloPlate,
  onToggleSimPlate,
  visibleSeverities,
  onToggleSeverity,
  findings,
  selectedFindingId,
  ngCount,
  warnCount,
  severityLabel,
  onStepFinding,
  onFocusFinding,
}: RightPanelProps) {
  const isReg = appMode === "registration";
  return (
    <aside className="panel panel-right">
      {job && job.inks.length > 0 && (
        <section className="section ps-channels-section">
          <div className="section-header">
            <h2>{t.channelsTitle}</h2>
            <div className="mode-tabs color-mono-switch">
              <button
                className={`mode-tab ${!plateMono ? "active" : ""}`}
                onClick={() => onSetPlateMono(false)}
              >
                {t.plateColorMode}
              </button>
              <button
                className={`mode-tab ${plateMono ? "active" : ""}`}
                onClick={() => onSetPlateMono(true)}
              >
                {t.plateMonoMode}
              </button>
            </div>
          </div>

          <div className="ps-channel-list">
            <div className="ps-channel-head">
              <span className="ps-head-eye">{t.channelsColView}</span>
              <span className="ps-head-name">{t.channelsColName}</span>
              <span className="ps-head-sim">{isReg ? t.regColShift : t.channelsColSim}</span>
            </div>

            {/* 合成（全版）行 */}
            <div
              className={`ps-channel-row ps-composite-row ${activePlateList === null ? "selected" : ""}`}
            >
              <button
                className={`ps-eye-btn ${activePlateList === null ? "on" : ""}`}
                onClick={onEnableAllPlates}
                title={t.channelsComposite}
              >
                {activePlateList === null ? "👁" : ""}
              </button>
              <button className="ps-row-main" onClick={onEnableAllPlates}>
                <span className="ps-swatch ps-swatch-composite" />
                <span className="ps-ch-name">{t.channelsComposite}</span>
                <span className="ps-key-hint">2</span>
              </button>
              {isReg ? (
                <span className="ps-sim-cell ps-reg-val">—</span>
              ) : (
                <label className="ps-sim-cell" title={t.channelsSimAllTip}>
                  <input
                    type="checkbox"
                    checked={job.inks.length > 0 && simPlateListLength === job.inks.length}
                    onChange={onToggleAllSimPlates}
                    aria-label={t.channelsSimAllTip}
                  />
                </label>
              )}
            </div>

            {/* 各版チャンネル行（CMYK + 特色） */}
            {job.inks.map((ink, idx) => {
              const isOn = enabledPlates[ink.name] !== false;
              const isSim = simPlates[ink.name] === true;
              const [dx, dy] = regShifts[ink.name] ?? [0, 0];
              const shiftMag = Math.hypot(dx, dy);
              const isLocked = Boolean(regLockedPlates[ink.name]);
              const isSolo =
                activePlateList !== null &&
                activePlateList.length === 1 &&
                activePlateList[0] === ink.name;
              const [r, g, b] = ink.display_rgb;
              const keyNum = idx < 7 ? String(idx + 3) : null;
              return (
                <div
                  key={ink.name}
                  className={`ps-channel-row ${isSolo ? "selected" : ""} ${isOn ? "visible" : "hidden"} ${!isReg && isSim ? "sim-target" : ""}`}
                >
                  <button
                    className={`ps-eye-btn ${isOn ? "on" : ""}`}
                    onClick={() => onTogglePlate(ink.name)}
                    aria-label={`Toggle ${ink.name}`}
                  >
                    {isOn ? "👁" : ""}
                  </button>
                  <button
                    className="ps-row-main"
                    title={t.plateSoloTip}
                    onClick={() => onSoloPlate(ink.name)}
                  >
                    <span
                      className="ps-swatch"
                      style={{
                        background: plateMono
                          ? "linear-gradient(135deg, #18181b 50%, #f4f4f5 50%)"
                          : `rgb(${r}, ${g}, ${b})`,
                      }}
                    />
                    <span className="ps-ch-name">{ink.name}</span>
                    {ink.kind === "spot" && <span className="spot-tag">{t.spotBadge}</span>}
                    {keyNum && <span className="ps-key-hint">{keyNum}</span>}
                  </button>
                  {isReg ? (
                    <span
                      className={`ps-sim-cell ps-reg-val ${shiftMag > 0.004 ? "shifted" : ""}`}
                      title={`X ${dx >= 0 ? "+" : ""}${dx.toFixed(2)} / Y ${dy >= 0 ? "+" : ""}${dy.toFixed(2)} mm`}
                    >
                      {isLocked ? "📌" : ""}
                      {shiftMag > 0.004 ? `${shiftMag.toFixed(2)}` : "0"}
                    </span>
                  ) : (
                    <label className="ps-sim-cell" title={t.channelsSimTip}>
                      <input
                        type="checkbox"
                        checked={isSim}
                        onChange={() => onToggleSimPlate(ink.name)}
                        aria-label={`Simulate ${ink.name}`}
                      />
                    </label>
                  )}
                </div>
              );
            })}
          </div>
          <div className="ps-channels-hint">{isReg ? t.regChannelsHint : t.channelsHint}</div>
        </section>
      )}

      {job && currentPage && (
        <section className="section">
          <h2>{t.dataInfoSection}</h2>
          <dl className="meta-list">
            <dt>{t.fileLabel}</dt>
            <dd>{job.source_name}</dd>
            <dt>{t.formatLabel}</dt>
            <dd>{job.source_format.toUpperCase()}</dd>
            <dt>{t.sizeLabel}</dt>
            <dd>
              {currentPage.width_mm.toFixed(1)} × {currentPage.height_mm.toFixed(1)} mm
            </dd>
            <dt>{t.pathCountLabel}</dt>
            <dd>{currentPage.object_count}</dd>
          </dl>
        </section>
      )}

      <section className="section">
        <h2>{t.filterSection}</h2>
        <label className="overlay-toggle">
          <input
            type="checkbox"
            checked={visibleSeverities.NG}
            onChange={(e) => onToggleSeverity("NG", e.target.checked)}
          />
          <span className="dot" style={{ background: isReg ? "#ec4899" : "#ef4444" }} />
          <span>{isReg ? t.regFilterNg(ngCount) : t.filterNg(ngCount)}</span>
        </label>
        <label className="overlay-toggle">
          <input
            type="checkbox"
            checked={visibleSeverities.WARN}
            onChange={(e) => onToggleSeverity("WARN", e.target.checked)}
          />
          <span className="dot" style={{ background: isReg ? "#f97316" : "#f59e0b" }} />
          <span>{isReg ? t.regFilterWarn(warnCount) : t.filterWarn(warnCount)}</span>
        </label>
      </section>

      <section className="section findings-section">
        <div className="section-header">
          <h2>{t.findingsSection(findings.length)}</h2>
          {job && !isReg && (
            <a
              className="btn btn-primary btn-sm"
              href={`/api/jobs/${job.job_id}/report.pdf`}
              target="_blank"
              rel="noreferrer"
            >
              {t.pdfReport}
            </a>
          )}
        </div>
        {findings.length > 0 && (
          <div className="nav-row">
            <button className="btn btn-sm" onClick={() => onStepFinding(-1)}>
              {t.prevFinding}
            </button>
            <button className="btn btn-sm" onClick={() => onStepFinding(1)}>
              {t.nextFinding}
            </button>
          </div>
        )}
        {findings.length === 0 ? (
          <div className="empty-findings">
            {job ? (isReg ? t.regEmptyFindingsLoaded : t.emptyFindingsLoaded) : t.emptyFindingsIdle}
          </div>
        ) : (
          <ul className="findings-list">
            {findings.map((f, idx) => {
              const color = isReg
                ? f.severity === "NG"
                  ? "#ec4899"
                  : "#f97316"
                : f.severity === "NG"
                  ? "#ef4444"
                  : "#f59e0b";
              const active = f.id === selectedFindingId;
              const loc = localizeFinding(f, lang);
              return (
                <li
                  key={f.id}
                  className={`finding-card ${active ? "active" : ""}`}
                  style={{ borderLeftColor: color }}
                  onClick={() => onFocusFinding(f)}
                >
                  <div className="finding-head">
                    <span className="finding-num" style={{ background: color }}>
                      {idx + 1}
                    </span>
                    <span className={`sev sev-${f.severity}`}>{severityLabel(f.severity)}</span>
                    <span className="finding-title">{loc.title}</span>
                  </div>
                  <p className="finding-reason">{loc.reason}</p>
                </li>
              );
            })}
          </ul>
        )}
      </section>
    </aside>
  );
});
