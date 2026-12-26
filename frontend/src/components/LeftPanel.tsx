import React, { useState } from "react";
import { localizePreset, type Lang, type Messages } from "../i18n";
import type { JobSummary, NegativeRegion, PrintPreset, SimParams } from "../types";

interface CheckProgressState {
  percent: number;
  done: number;
  total: number;
  stage: string;
  completed: boolean;
}

interface LeftPanelProps {
  lang: Lang;
  t: Messages;
  onChangeLang: (lang: Lang) => void;
  job: JobSummary | null;
  busy: boolean;
  uploadError: string | null;
  statusNote: string | null;
  onFile: (file: File) => void;
  onSample: () => void;
  presets: PrintPreset[];
  selectedPresetId: string;
  currentPreset: PrintPreset | null;
  onPresetChange: (presetId: string) => void;
  onSaveExistingPreset: () => void;
  onCreatePreset: (name: string) => Promise<boolean>;
  onDeletePreset: () => void;
  simParams: SimParams;
  onUpdateParam: (key: keyof SimParams, value: number) => void;
  pageNegRegions: NegativeRegion[];
  drawNegMode: boolean;
  detectingNeg: boolean;
  onToggleDrawNegMode: () => void;
  onAutoDetectNeg: () => void;
  onFocusBox: (bbox: [number, number, number, number]) => void;
  onRemoveNegRegion: (id: string) => void;
  simTargetCount: number;
  checking: boolean;
  checkProgress: CheckProgressState;
  ngCount: number;
  warnCount: number;
  onRunSimulation: () => void;
  onCancelChecks: () => void;
}

export const LeftPanel = React.memo(function LeftPanel({
  lang,
  t,
  onChangeLang,
  job,
  busy,
  uploadError,
  statusNote,
  onFile,
  onSample,
  presets,
  selectedPresetId,
  currentPreset,
  onPresetChange,
  onSaveExistingPreset,
  onCreatePreset,
  onDeletePreset,
  simParams,
  onUpdateParam,
  pageNegRegions,
  drawNegMode,
  detectingNeg,
  onToggleDrawNegMode,
  onAutoDetectNeg,
  onFocusBox,
  onRemoveNegRegion,
  simTargetCount,
  checking,
  checkProgress,
  ngCount,
  warnCount,
  onRunSimulation,
  onCancelChecks,
}: LeftPanelProps) {
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [newPresetName, setNewPresetName] = useState("");
  const [showNewPresetInput, setShowNewPresetInput] = useState(false);

  const handleAddPresetClick = async () => {
    const trimmed = newPresetName.trim();
    if (!trimmed) return;
    const ok = await onCreatePreset(trimmed);
    if (ok) {
      setNewPresetName("");
      setShowNewPresetInput(false);
    }
  };

  return (
    <aside className="panel panel-left">
      <div className="brand">
        <h1>{t.appTitle}</h1>
        <div className="lang-switcher" role="group" aria-label="Language">
          {(
            [
              ["ja", "日本語"],
              ["en", "EN"],
              ["vi", "VI"],
            ] as [Lang, string][]
          ).map(([code, label]) => (
            <button
              key={code}
              className={`lang-btn ${lang === code ? "active" : ""}`}
              onClick={() => onChangeLang(code)}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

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
          const f = e.dataTransfer.files?.[0];
          if (f) onFile(f);
        }}
      >
        <p className="drop-title">{t.dropTitle}</p>
        <p className="drop-sub">{t.dropSub}</p>
        <div className="drop-actions">
          <label className="btn btn-primary">
            {t.selectFile}
            <input
              type="file"
              accept=".pdf,.ai"
              hidden
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) onFile(f);
                e.target.value = "";
              }}
            />
          </label>
          <button className="btn btn-secondary" onClick={onSample} disabled={busy}>
            {t.loadSample}
          </button>
        </div>
      </div>

      {busy && <div className="checking-banner">{t.separatingBanner}</div>}
      {uploadError && <div className="alert alert-error">{uploadError}</div>}
      {statusNote && <div className="alert alert-info">{statusNote}</div>}

      {job?.alerts.map((a, idx) => (
        <div key={idx} className={`alert alert-${a.level}`}>
          {a.message}
        </div>
      ))}

      {/* 印刷条件プリセット */}
      <section className="section">
        <div className="section-header">
          <h2>{t.presetSection}</h2>
        </div>
        <select
          className="preset-select"
          value={selectedPresetId}
          onChange={(e) => onPresetChange(e.target.value)}
        >
          {presets.map((p) => {
            const loc = localizePreset(p, lang);
            return (
              <option key={p.id} value={p.id}>
                {loc.name} {p.builtin ? "" : t.customTag}
              </option>
            );
          })}
        </select>
        {currentPreset && localizePreset(currentPreset, lang).description && (
          <div className="preset-desc">{localizePreset(currentPreset, lang).description}</div>
        )}
        <div className="preset-actions">
          <button className="btn btn-sm" onClick={onSaveExistingPreset} disabled={!currentPreset}>
            {t.overwriteSave}
          </button>
          <button className="btn btn-sm" onClick={() => setShowNewPresetInput((v) => !v)}>
            {t.addNew}
          </button>
          <button className="btn btn-sm" onClick={onDeletePreset} disabled={!currentPreset}>
            {currentPreset?.builtin ? t.resetDefault : t.deleteBtn}
          </button>
        </div>
        {showNewPresetInput && (
          <div className="preset-new-row">
            <input
              type="text"
              className="preset-name-input"
              placeholder={t.presetPlaceholder}
              value={newPresetName}
              onChange={(e) => setNewPresetName(e.target.value)}
            />
            <button className="btn btn-primary btn-sm" onClick={handleAddPresetClick}>
              {t.addBtn}
            </button>
          </div>
        )}
      </section>

      {/* 物理条件パラメータ入力 (mm) */}
      <section className="section">
        <div className="section-header">
          <h2>{t.paramsSection}</h2>
        </div>
        <div className="sim-param-grid">
          <div className="sim-param-group">
            <div className="sim-param-title">{t.minLineTitle}</div>
            <div className="sim-param-pair">
              <label>
                <span>{t.vertical}</span>
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  max={5}
                  value={simParams.min_line_v_mm}
                  onChange={(e) => onUpdateParam("min_line_v_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
              <label>
                <span>{t.horizontal}</span>
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  max={5}
                  value={simParams.min_line_h_mm}
                  onChange={(e) => onUpdateParam("min_line_h_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
            </div>
          </div>

          <div className="sim-param-group">
            <div className="sim-param-title">{t.minKnockoutTitle}</div>
            <div className="sim-param-pair">
              <label>
                <span>{t.vertical}</span>
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  max={5}
                  value={simParams.min_knockout_v_mm}
                  onChange={(e) => onUpdateParam("min_knockout_v_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
              <label>
                <span>{t.horizontal}</span>
                <input
                  type="number"
                  step={0.01}
                  min={0}
                  max={5}
                  value={simParams.min_knockout_h_mm}
                  onChange={(e) => onUpdateParam("min_knockout_h_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
            </div>
          </div>

          <div className="sim-param-group">
            <div className="sim-param-title">{t.gainTitle}</div>
            <div className="sim-param-pair">
              <label>
                <span>{t.vertical}</span>
                <input
                  type="number"
                  step={0.005}
                  min={0}
                  max={2}
                  value={simParams.gain_v_mm}
                  onChange={(e) => onUpdateParam("gain_v_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
              <label>
                <span>{t.horizontal}</span>
                <input
                  type="number"
                  step={0.005}
                  min={0}
                  max={2}
                  value={simParams.gain_h_mm}
                  onChange={(e) => onUpdateParam("gain_h_mm", parseFloat(e.target.value))}
                />
                <em>mm</em>
              </label>
            </div>
          </div>

          <div className="sim-param-group">
            <div className="sim-param-title">
              {t.bleedTitle}: <strong>{simParams.bleed_strength.toFixed(2)}</strong>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={simParams.bleed_strength}
              onChange={(e) => onUpdateParam("bleed_strength", parseFloat(e.target.value))}
              className="bleed-slider"
            />
          </div>
        </div>
      </section>

      {/* 白抜き（ネガ）領域指定 */}
      <section className="section">
        <div className="section-header">
          <h2>{t.negSection(pageNegRegions.length)}</h2>
          <div className="neg-btn-group">
            <button
              className="btn btn-sm"
              disabled={!job || detectingNeg || busy}
              onClick={onAutoDetectNeg}
            >
              {detectingNeg ? "..." : t.negAutoDetect}
            </button>
            <button
              className={`btn btn-sm ${drawNegMode ? "btn-primary" : ""}`}
              disabled={!job}
              onClick={onToggleDrawNegMode}
            >
              {drawNegMode ? t.negEndMode : t.negAddBox}
            </button>
          </div>
        </div>
        {drawNegMode && <div className="neg-hint">{t.negHint}</div>}
        {pageNegRegions.length === 0 ? (
          <div className="muted-sm">{t.negNone}</div>
        ) : (
          <ul className="neg-list">
            {pageNegRegions.map((r, idx) => (
              <li key={r.id} className="neg-item">
                <button className="neg-focus-btn" onClick={() => onFocusBox(r.bbox)}>
                  {t.negLabel(idx + 1)} ({(r.bbox[2] - r.bbox[0]).toFixed(1)}×
                  {(r.bbox[3] - r.bbox[1]).toFixed(1)}mm)
                </button>
                <button className="btn btn-sm" onClick={() => onRemoveNegRegion(r.id)}>
                  ×
                </button>
              </li>
            ))}
          </ul>
        )}
      </section>

      {/* 実行 / キャンセル */}
      <div className="run-footer">
        {job && job.inks.length > 0 && (
          <div className="sim-target-pill">
            {t.simTargetCount(simTargetCount, job.inks.length)}
          </div>
        )}
        {checking ? (
          <>
            <div className="check-progress-box">
              <div className="check-progress-text">
                <span>
                  {t.checkProgressLabel(
                    checkProgress.percent,
                    checkProgress.done,
                    checkProgress.total,
                    checkProgress.stage === "extract"
                      ? t.checkStageExtract
                      : checkProgress.stage === "ocr"
                        ? t.checkStageOcr
                        : t.checkStageSimulate
                  )}
                </span>
              </div>
              <div className="progress-bar-track">
                <div
                  className="progress-bar-fill"
                  style={{ width: `${Math.max(2, checkProgress.percent)}%` }}
                />
              </div>
            </div>
            <button className="btn btn-danger btn-block" onClick={onCancelChecks}>
              {t.cancelBtn}
            </button>
          </>
        ) : (
          <>
            {checkProgress.completed && (
              <div className="check-progress-box done">
                <div className="check-progress-text">
                  <span>{t.checkDoneBadge(ngCount, warnCount)}</span>
                </div>
                <div className="progress-bar-track">
                  <div className="progress-bar-fill green" style={{ width: "100%" }} />
                </div>
              </div>
            )}
            <button
              className="btn btn-primary btn-block"
              disabled={!job || busy}
              onClick={onRunSimulation}
            >
              {t.runBtn}
            </button>
          </>
        )}
      </div>
    </aside>
  );
});
