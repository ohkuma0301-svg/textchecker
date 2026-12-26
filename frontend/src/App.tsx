import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildBaseSimLayerUrl,
  buildPlateLayerUrl,
  cancelChecks,
  deletePreset,
  detectNegativeRegions,
  fetchJobProgress,
  fetchPresets,
  loadSampleJob,
  runPrintSim,
  savePreset,
  uploadFile,
} from "./api";
import { LeftPanel } from "./components/LeftPanel";
import { PreviewCanvas } from "./components/PreviewCanvas";
import { PreviewToolbar } from "./components/PreviewToolbar";
import { RightPanel } from "./components/RightPanel";
import { useBasePlateLayers } from "./hooks/useBasePlateLayers";
import { useRegistration } from "./hooks/useRegistration";
import { useViewport } from "./hooks/useViewport";
import { useWorldTileCache } from "./hooks/useWorldTileCache";
import {
  getMessages,
  loadInitialLang,
  localizePreset,
  saveLang,
  type Lang,
} from "./i18n";
import type {
  AppMode,
  Finding,
  JobSummary,
  NegativeRegion,
  PreviewMode,
  PrintPreset,
  SimParams,
} from "./types";
import { isWhiteLikeInk } from "./utils/platePng";

const DEFAULT_PARAMS: SimParams = {
  min_line_v_mm: 0.05,
  min_line_h_mm: 0.05,
  min_knockout_v_mm: 0.08,
  min_knockout_h_mm: 0.08,
  gain_v_mm: 0.015,
  gain_h_mm: 0.015,
  bleed_strength: 0.35,
};

function formatMm(v: number): string {
  return v < 1.0 ? v.toFixed(3) : v.toFixed(2);
}

export function App() {
  const [lang, setLang] = useState<Lang>(loadInitialLang);
  const t = useMemo(() => getMessages(lang), [lang]);

  const handleChangeLang = useCallback((next: Lang) => {
    setLang(next);
    saveLang(next);
  }, []);

  const severityLabel = useCallback(
    (sev: Finding["severity"]) => {
      if (sev === "NG") return t.sevNg;
      if (sev === "WARN") return t.sevWarn;
      if (sev === "REVIEW") return t.sevReview;
      return t.sevInfo;
    },
    [t]
  );

  const [appMode, setAppMode] = useState<AppMode>("print_sim");

  const [presets, setPresets] = useState<PrintPreset[]>([]);
  const [selectedPresetId, setSelectedPresetId] = useState<string>("offset");
  const [simParams, setSimParams] = useState<SimParams>(DEFAULT_PARAMS);

  const [job, setJob] = useState<JobSummary | null>(null);
  const [pageIdx, setPageIdx] = useState(0);
  const [findings, setFindings] = useState<Finding[]>([]);
  const [selectedFindingId, setSelectedFindingId] = useState<string | null>(null);
  const [visibleSeverities, setVisibleSeverities] = useState<{ NG: boolean; WARN: boolean }>({
    NG: true,
    WARN: true,
  });

  const [previewMode, setPreviewMode] = useState<PreviewMode>("before");
  const [splitRightMode, setSplitRightMode] = useState<"after" | "diff">("after");

  const [enabledPlates, setEnabledPlates] = useState<Record<string, boolean>>({});
  const [simPlates, setSimPlates] = useState<Record<string, boolean>>({});
  const [plateMono, setPlateMono] = useState(false);

  const [negativeRegions, setNegativeRegions] = useState<NegativeRegion[]>([]);
  const [drawNegMode, setDrawNegMode] = useState(false);
  const [detectingNeg, setDetectingNeg] = useState(false);
  const [rulerMode, setRulerMode] = useState(false);

  const [uploadError, setUploadError] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [checkProgress, setCheckProgress] = useState<{
    percent: number;
    done: number;
    total: number;
    stage: string;
    completed: boolean;
  }>({ percent: 0, done: 0, total: 0, stage: "idle", completed: false });

  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    fetchPresets()
      .then((list) => {
        setPresets(list);
        if (list.length > 0) {
          setSelectedPresetId(list[0].id);
          setSimParams(list[0].params);
        }
      })
      .catch((e) => setUploadError(String(e)));
  }, []);

  const currentPage = job?.pages[pageIdx] ?? null;
  const currentPreset = useMemo(
    () => presets.find((p) => p.id === selectedPresetId) ?? null,
    [presets, selectedPresetId]
  );

  const pageNegRegions = useMemo(
    () => negativeRegions.filter((r) => r.page === pageIdx),
    [negativeRegions, pageIdx]
  );
  const pageNegBoxes = useMemo(() => pageNegRegions.map((r) => r.bbox), [pageNegRegions]);

  const simPlateList = useMemo(() => {
    if (!job || job.inks.length === 0) return [];
    return job.inks.map((i) => i.name).filter((n) => simPlates[n] === true);
  }, [job, simPlates]);

  const simPlateKey = useMemo(() => simPlateList.join("\u0001"), [simPlateList]);
  const simPlateSet = useMemo(() => new Set(simPlateList), [simPlateList]);

  const activePlateList = useMemo(() => {
    if (!job || job.inks.length === 0) return null;
    const allNames = job.inks.map((i) => i.name);
    const selected = allNames.filter((n) => enabledPlates[n] !== false);
    if (selected.length === allNames.length) return null;
    return selected;
  }, [job, enabledPlates]);

  const {
    regViewMode,
    regMaxShiftMm,
    setRegMaxShiftMm,
    regShifts,
    regLockedPlates,
    regHighlightGaps,
    regMinGapMm,
    regAnalyzing,
    regStale,
    regHasAnalyzed,
    regOverlayKey,
    regGapTiles,
    regFindings,
    regStats,
    regNgCount,
    regWarnCount,
    resetForJob: resetRegForJob,
    handleRandomizeReg,
    handleResetReg,
    handleUpdatePlateShift,
    handleToggleLockPlate,
    handleToggleRegHighlightGaps,
    handleChangeRegViewMode,
    handleChangeRegMinGapMm,
    handleRunRegAnalyze,
  } = useRegistration({
    job,
    pageIdx,
    activePlateList,
    t,
    setStatusNote,
    setUploadError,
    setSelectedFindingId,
  });

  const handleChangeAppMode = useCallback((next: AppMode) => {
    setAppMode(next);
    setSelectedFindingId(null);
    if (next === "registration") {
      setDrawNegMode(false);
    }
  }, []);

  const {
    stageRef,
    view,
    animateView,
    isPanning,
    splitPct,
    draftNegBox,
    setDraftNegBox,
    rulerLine,
    setRulerLine,
    rulerStats,
    clearRuler,
    fitToStage,
    handleFitView,
    handleZoomIn,
    handleZoomOut,
    focusFinding,
    focusBox,
    handleStageMouseDown,
    handleStageMouseMove,
    endInteraction,
    startSplitDrag,
    wasDragged,
  } = useViewport({
    job,
    pageIdx,
    setPageIdx,
    drawNegMode,
    setDrawNegMode,
    rulerMode,
    setNegativeRegions,
    setSelectedFindingId,
  });

  const {
    tileGridView,
    renderedWorldTiles,
    simConfigKey,
    isOverviewSim,
    tileLoading,
    tileStatus,
    activeTileDpi,
    showTileToast,
    tileProgress,
    clearWorldTiles,
    clearForceHighRes,
    resetTileStatus,
    forceReloadTiles,
  } = useWorldTileCache({
    appMode,
    regPadMm: regStats.padMm,
    job,
    pageIdx,
    stageRef,
    view,
    isPanning,
    previewMode,
    splitRightMode,
    simParams,
    simPlateList,
    simPlateKey,
    pageNegBoxes,
  });

  const handleFitViewReset = useCallback(() => {
    clearForceHighRes();
    handleFitView();
  }, [clearForceHighRes, handleFitView]);

  const initJob = useCallback(
    (summary: JobSummary) => {
      setJob(summary);
      setPageIdx(0);
      setFindings(summary.findings ?? []);
      setSelectedFindingId(null);
      setNegativeRegions([]);
      setDrawNegMode(false);
      setDraftNegBox(null);
      setRulerMode(false);
      setRulerLine(null);
      setUploadError(null);
      setStatusNote(null);
      clearWorldTiles();
      resetTileStatus();
      setCheckProgress({ percent: 0, done: 0, total: 0, stage: "idle", completed: false });
      const nextPlates: Record<string, boolean> = {};
      const nextSimPlates: Record<string, boolean> = {};
      let hasDefaultSim = false;
      for (const ink of summary.inks) {
        nextPlates[ink.name] = true;
        const isDefaultSim =
          ink.name === "Black" || (ink.kind === "spot" && !isWhiteLikeInk(ink));
        nextSimPlates[ink.name] = isDefaultSim;
        if (isDefaultSim) hasDefaultSim = true;
      }
      if (!hasDefaultSim) {
        for (const ink of summary.inks) {
          nextSimPlates[ink.name] = !isWhiteLikeInk(ink);
        }
      }
      setEnabledPlates(nextPlates);
      setSimPlates(nextSimPlates);
      setPlateMono(false);
      resetRegForJob(summary.inks);
      if (summary.pages[0]) {
        window.requestAnimationFrame(() => fitToStage(summary.pages[0], false));
      }
    },
    [fitToStage, clearWorldTiles, resetTileStatus, setDraftNegBox, setRulerLine, resetRegForJob]
  );

  const handleFile = useCallback(
    async (file: File) => {
      setBusy(true);
      setUploadError(null);
      setStatusNote(null);
      try {
        initJob(await uploadFile(file));
      } catch (e) {
        if (e instanceof ApiError) setUploadError(e.message);
        else if (e instanceof Error) setUploadError(`${t.uploadFailed} (${e.message})`);
        else setUploadError(t.uploadFailed);
      } finally {
        setBusy(false);
      }
    },
    [initJob, t]
  );

  const handleSample = useCallback(async () => {
    setBusy(true);
    setUploadError(null);
    setStatusNote(null);
    try {
      initJob(await loadSampleJob());
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [initJob]);

  const handlePresetChange = useCallback(
    (presetId: string) => {
      setSelectedPresetId(presetId);
      const found = presets.find((p) => p.id === presetId);
      if (found) {
        setSimParams({ ...found.params });
        setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
      }
    },
    [presets]
  );

  const handleSaveExistingPreset = useCallback(async () => {
    if (!currentPreset) return;
    try {
      const saved = await savePreset({
        id: currentPreset.id,
        name: currentPreset.name,
        description: currentPreset.description,
        params: simParams,
      });
      setPresets((prev) => prev.map((p) => (p.id === saved.id ? saved : p)));
      setStatusNote(t.presetUpdated(localizePreset(saved, lang).name));
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    }
  }, [currentPreset, simParams, t, lang]);

  const handleCreatePreset = useCallback(
    async (name: string): Promise<boolean> => {
      try {
        const saved = await savePreset({ name, description: "", params: simParams });
        setPresets((prev) => [...prev, saved]);
        setSelectedPresetId(saved.id);
        setStatusNote(t.presetAdded(saved.name));
        return true;
      } catch (e) {
        setUploadError(e instanceof Error ? e.message : String(e));
        return false;
      }
    },
    [simParams, t]
  );

  const handleDeletePreset = useCallback(async () => {
    if (!currentPreset) return;
    try {
      const res = await deletePreset(currentPreset.id);
      setPresets(res.presets);
      const next = res.presets.find((p) => p.id === currentPreset.id) ?? res.presets[0];
      if (next) {
        setSelectedPresetId(next.id);
        setSimParams({ ...next.params });
      }
      const dispName = localizePreset(currentPreset, lang).name;
      setStatusNote(currentPreset.builtin ? t.presetReset(dispName) : t.presetDeleted(dispName));
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    }
  }, [currentPreset, lang, t]);

  const updateParam = useCallback((key: keyof SimParams, value: number) => {
    setSimParams((prev) => ({ ...prev, [key]: Number.isFinite(value) ? value : 0 }));
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
  }, []);

  const toggleDrawNegMode = useCallback(() => {
    setDrawNegMode((v) => {
      const next = !v;
      if (next) setRulerMode(false);
      return next;
    });
  }, []);

  const handleAutoDetectNeg = useCallback(async () => {
    if (!job) return;
    setDetectingNeg(true);
    setUploadError(null);
    try {
      const res = await detectNegativeRegions(
        job.job_id,
        pageIdx,
        simPlateList.length > 0 ? simPlateList : null
      );
      if (res.regions.length === 0) {
        setStatusNote(t.negAutoDetectNone);
        return;
      }
      setNegativeRegions((prev) => {
        const existingHere = prev.filter((r) => r.page === pageIdx);
        const added: NegativeRegion[] = [];
        for (const cand of res.regions) {
          const [cx0, cy0, cx1, cy1] = cand.bbox;
          const dup = existingHere.some((e) => {
            const [ex0, ey0, ex1, ey1] = e.bbox;
            const ix0 = Math.max(cx0, ex0);
            const iy0 = Math.max(cy0, ey0);
            const ix1 = Math.min(cx1, ex1);
            const iy1 = Math.min(cy1, ey1);
            if (ix1 <= ix0 || iy1 <= iy0) return false;
            const ov = (ix1 - ix0) * (iy1 - iy0);
            const area = Math.min((cx1 - cx0) * (cy1 - cy0), (ex1 - ex0) * (ey1 - ey0));
            return ov / Math.max(area, 1e-6) >= 0.5;
          });
          if (!dup) {
            added.push({
              id: `neg-auto-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
              page: pageIdx,
              bbox: cand.bbox,
            });
          }
        }
        return added.length > 0 ? [...prev, ...added] : prev;
      });
      setStatusNote(t.negAutoDetectFound(res.regions.length));
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    } finally {
      setDetectingNeg(false);
    }
  }, [job, pageIdx, simPlateList, t]);

  const toggleRulerMode = useCallback(() => {
    setRulerMode((v) => {
      const next = !v;
      if (next) setDrawNegMode(false);
      return next;
    });
  }, []);

  const removeNegRegion = useCallback((id: string) => {
    setNegativeRegions((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const toggleSimPlate = useCallback((name: string) => {
    setSimPlates((prev) => ({ ...prev, [name]: !prev[name] }));
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
  }, []);

  const toggleAllSimPlates = useCallback(() => {
    if (!job) return;
    const allNames = job.inks.map((i) => i.name);
    const allSelected = allNames.every((n) => simPlates[n] === true);
    const next: Record<string, boolean> = {};
    for (const n of allNames) next[n] = !allSelected;
    setSimPlates(next);
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
  }, [job, simPlates]);

  const toggleSeverity = useCallback((sev: "NG" | "WARN", checked: boolean) => {
    setVisibleSeverities((s) => ({ ...s, [sev]: checked }));
  }, []);

  const handleRunSimulation = useCallback(async () => {
    if (!job) return;
    if (job.inks.length > 0 && simPlateList.length === 0) {
      setStatusNote(t.simTargetNoneAlert);
      return;
    }
    setChecking(true);
    setUploadError(null);
    setStatusNote(null);
    setCheckProgress({ percent: 1, done: 0, total: 0, stage: "extract", completed: false });
    const ac = new AbortController();
    abortRef.current = ac;

    let polling = true;
    const pollTimer = window.setInterval(async () => {
      if (!polling) return;
      try {
        const prog = await fetchJobProgress(job.job_id);
        if (!polling) return;
        if (prog.check.running) {
          setCheckProgress({
            percent: Math.max(1, prog.check.percent),
            done: prog.check.done,
            total: prog.check.total,
            stage: prog.check.stage,
            completed: false,
          });
        }
      } catch {
        // ignore transient poll errors
      }
    }, 200);

    try {
      const res = await runPrintSim(
        job.job_id,
        simParams,
        negativeRegions,
        job.inks.length > 0 ? simPlateList : null,
        ac.signal
      );
      polling = false;
      window.clearInterval(pollTimer);
      if (res.cancelled) {
        setStatusNote(t.cancelledNote);
        setCheckProgress({ percent: 0, done: 0, total: 0, stage: "cancelled", completed: false });
      } else {
        setFindings(res.findings);
        setSelectedFindingId(null);
        const nNg = res.findings.filter((f) => f.severity === "NG").length;
        const nWarn = res.findings.filter((f) => f.severity !== "NG").length;
        setStatusNote(res.findings.length === 0 ? t.resultNone : t.resultSummary(nNg, nWarn));
        setCheckProgress((prev) => ({
          percent: 100,
          done: prev.total,
          total: prev.total,
          stage: "done",
          completed: true,
        }));
        setPreviewMode((m) => (m === "before" ? "split" : m));
      }
    } catch (e) {
      polling = false;
      window.clearInterval(pollTimer);
      if (e instanceof DOMException && e.name === "AbortError") {
        setStatusNote(t.cancelledNote);
        setCheckProgress({ percent: 0, done: 0, total: 0, stage: "cancelled", completed: false });
      } else {
        setUploadError(e instanceof Error ? e.message : String(e));
        setCheckProgress({ percent: 0, done: 0, total: 0, stage: "error", completed: false });
      }
    } finally {
      polling = false;
      window.clearInterval(pollTimer);
      abortRef.current = null;
      setChecking(false);
    }
  }, [job, simParams, negativeRegions, simPlateList, t]);

  const handleCancelChecks = useCallback(async () => {
    if (!job) return;
    setStatusNote(t.cancellingNote);
    abortRef.current?.abort();
    await cancelChecks(job.job_id);
  }, [job, t]);

  const togglePlate = useCallback((name: string) => {
    setEnabledPlates((prev) => ({ ...prev, [name]: prev[name] === false }));
  }, []);

  const soloPlate = useCallback(
    (name: string) => {
      if (!job) return;
      const allNames = job.inks.map((i) => i.name);
      const selected = allNames.filter((n) => enabledPlates[n] !== false);
      const alreadySolo = selected.length === 1 && selected[0] === name;
      const next: Record<string, boolean> = {};
      for (const n of allNames) next[n] = alreadySolo ? true : n === name;
      setEnabledPlates(next);
    },
    [job, enabledPlates]
  );

  const enableAllPlates = useCallback(() => {
    if (!job) return;
    const next: Record<string, boolean> = {};
    for (const ink of job.inks) next[ink.name] = true;
    setEnabledPlates(next);
  }, [job]);

  const basePlateLayers = useBasePlateLayers(job, pageIdx);

  const baseSimPlateLayers = useMemo(() => {
    if (!job || appMode !== "print_sim" || previewMode === "before") return [];
    const simSet = new Set(simPlateList);
    const baseByName = new Map(basePlateLayers.map((l) => [l.name, l]));
    return job.inks.map((ink) => {
      if (!simSet.has(ink.name)) {
        const existing = baseByName.get(ink.name);
        if (existing) return existing;
        return {
          name: ink.name,
          colorUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, false),
          monoUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, true),
        };
      }
      return {
        name: ink.name,
        colorUrl: buildBaseSimLayerUrl(job.job_id, pageIdx, simParams, pageNegBoxes, {
          mode: "after",
          plate: ink.name,
          mono: false,
        }),
        monoUrl: buildBaseSimLayerUrl(job.job_id, pageIdx, simParams, pageNegBoxes, {
          mode: "after",
          plate: ink.name,
          mono: true,
        }),
      };
    });
  }, [job, appMode, pageIdx, previewMode, simParams, pageNegBoxes, simPlateList, basePlateLayers]);

  // 広域差分マーク（版別の透過 PNG。版 ON/OFF やカラー/モノクロ切替で再取得ゼロ）
  const baseDiffMarkLayers = useMemo(() => {
    const needDiff =
      appMode === "print_sim" &&
      (previewMode === "diff" || (previewMode === "split" && splitRightMode === "diff"));
    if (!job || !needDiff) return [];
    return simPlateList.map((pname) => ({
      name: pname,
      url: buildBaseSimLayerUrl(job.job_id, pageIdx, simParams, pageNegBoxes, {
        mode: "diff_marks",
        plate: pname,
      }),
    }));
  }, [job, appMode, pageIdx, previewMode, splitRightMode, simParams, pageNegBoxes, simPlateList]);

  const activeFindings = appMode === "registration" ? regFindings : findings;

  const visibleFindings = useMemo(
    () =>
      activeFindings.filter((f) => {
        if (f.page !== pageIdx) return false;
        return f.severity === "NG" ? visibleSeverities.NG : visibleSeverities.WARN;
      }),
    [activeFindings, pageIdx, visibleSeverities]
  );

  const ngCount = useMemo(() => findings.filter((f) => f.severity === "NG").length, [findings]);
  const warnCount = useMemo(() => findings.filter((f) => f.severity !== "NG").length, [findings]);
  const activeNgCount = appMode === "registration" ? regNgCount : ngCount;
  const activeWarnCount = appMode === "registration" ? regWarnCount : warnCount;

  const stepFinding = useCallback(
    (delta: number) => {
      if (activeFindings.length === 0) return;
      const curIdx = activeFindings.findIndex((f) => f.id === selectedFindingId);
      const nextIdx =
        curIdx === -1
          ? delta > 0
            ? 0
            : activeFindings.length - 1
          : (curIdx + delta + activeFindings.length) % activeFindings.length;
      focusFinding(activeFindings[nextIdx]);
    },
    [activeFindings, selectedFindingId, focusFinding]
  );

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (e.key === "Escape") {
        if (rulerMode) setRulerMode(false);
        if (drawNegMode) setDrawNegMode(false);
        return;
      }
      if (!job || job.inks.length === 0) return;
      if (e.key === "m" || e.key === "M") {
        setPlateMono((v) => !v);
      } else if (e.key === "2") {
        enableAllPlates();
      } else if (e.key >= "3" && e.key <= "9") {
        const idx = parseInt(e.key, 10) - 3;
        if (idx >= 0 && idx < job.inks.length) soloPlate(job.inks[idx].name);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [rulerMode, drawNegMode, job, enableAllPlates, soloPlate]);

  return (
    <div className="app-shell">
      <LeftPanel
        appMode={appMode}
        onChangeAppMode={handleChangeAppMode}
        lang={lang}
        t={t}
        onChangeLang={handleChangeLang}
        job={job}
        busy={busy}
        uploadError={uploadError}
        statusNote={statusNote}
        onFile={handleFile}
        onSample={handleSample}
        presets={presets}
        selectedPresetId={selectedPresetId}
        currentPreset={currentPreset}
        onPresetChange={handlePresetChange}
        onSaveExistingPreset={handleSaveExistingPreset}
        onCreatePreset={handleCreatePreset}
        onDeletePreset={handleDeletePreset}
        simParams={simParams}
        onUpdateParam={updateParam}
        pageNegRegions={pageNegRegions}
        drawNegMode={drawNegMode}
        detectingNeg={detectingNeg}
        onToggleDrawNegMode={toggleDrawNegMode}
        onAutoDetectNeg={handleAutoDetectNeg}
        onFocusBox={focusBox}
        onRemoveNegRegion={removeNegRegion}
        simTargetCount={simPlateList.length}
        checking={checking}
        checkProgress={checkProgress}
        ngCount={ngCount}
        warnCount={warnCount}
        onRunSimulation={handleRunSimulation}
        onCancelChecks={handleCancelChecks}
        regMaxShiftMm={regMaxShiftMm}
        onChangeRegMaxShiftMm={setRegMaxShiftMm}
        regShifts={regShifts}
        regLockedPlates={regLockedPlates}
        regHighlightGaps={regHighlightGaps}
        regMinGapMm={regMinGapMm}
        regAnalyzing={regAnalyzing}
        regStale={regStale}
        regNgCount={regNgCount}
        regWarnCount={regWarnCount}
        regHasAnalyzed={regHasAnalyzed}
        onRandomizeReg={handleRandomizeReg}
        onResetReg={handleResetReg}
        onUpdatePlateShift={handleUpdatePlateShift}
        onToggleLockPlate={handleToggleLockPlate}
        onToggleRegHighlightGaps={handleToggleRegHighlightGaps}
        onChangeRegMinGapMm={handleChangeRegMinGapMm}
        onRunRegAnalyze={handleRunRegAnalyze}
      />

      <main className="preview-area">
        <PreviewToolbar
          appMode={appMode}
          t={t}
          job={job}
          pageIdx={pageIdx}
          zoomPct={Math.round(view.scale * 100)}
          rulerMode={rulerMode}
          hasRulerStats={Boolean(rulerStats)}
          previewMode={previewMode}
          splitRightMode={splitRightMode}
          regViewMode={regViewMode}
          regAnalyzing={regAnalyzing}
          isOverviewSim={isOverviewSim}
          tileLoading={tileLoading}
          tileStatus={tileStatus}
          activeTileDpi={activeTileDpi}
          tileProgress={tileProgress}
          onZoomOut={handleZoomOut}
          onZoomIn={handleZoomIn}
          onFitView={handleFitViewReset}
          onForceRefreshTiles={forceReloadTiles}
          onToggleRuler={toggleRulerMode}
          onClearRuler={clearRuler}
          onChangeMode={setPreviewMode}
          onChangeSplitRight={setSplitRightMode}
          onChangeRegViewMode={handleChangeRegViewMode}
          onChangePage={setPageIdx}
        />

        <PreviewCanvas
          appMode={appMode}
          t={t}
          stageRef={stageRef}
          job={job}
          pageIdx={pageIdx}
          view={view}
          animateView={animateView}
          isPanning={isPanning}
          drawNegMode={drawNegMode}
          rulerMode={rulerMode}
          previewMode={previewMode}
          splitRightMode={splitRightMode}
          splitPct={splitPct}
          regViewMode={regViewMode}
          regShifts={regShifts}
          regHighlightGaps={regHighlightGaps}
          regOverlayKey={regOverlayKey}
          regGapTiles={regGapTiles}
          plateMono={plateMono}
          enabledPlates={enabledPlates}
          simPlateSet={simPlateSet}
          simConfigKey={simConfigKey}
          isOverviewSim={isOverviewSim}
          tileGridView={tileGridView}
          tileLoading={tileLoading}
          showTileToast={showTileToast}
          tileProgress={tileProgress}
          basePlateLayers={basePlateLayers}
          baseSimPlateLayers={baseSimPlateLayers}
          baseDiffMarkLayers={baseDiffMarkLayers}
          renderedWorldTiles={renderedWorldTiles}
          pageNegRegions={pageNegRegions}
          draftNegBox={draftNegBox}
          rulerLine={rulerLine}
          rulerStats={rulerStats}
          visibleFindings={visibleFindings}
          selectedFindingId={selectedFindingId}
          onMouseDown={handleStageMouseDown}
          onMouseMove={handleStageMouseMove}
          onEndInteraction={endInteraction}
          onStartSplitDrag={startSplitDrag}
          wasDragged={wasDragged}
          onFocusFinding={focusFinding}
        />

        <footer className="statusbar">
          <div className="status-left">
            {rulerStats ? (
              <strong className="ruler-status-val">
                📏 {t.rulerReadout(formatMm(rulerStats.dist), formatMm(rulerStats.dx), formatMm(rulerStats.dy))}
              </strong>
            ) : rulerMode ? (
              <span className="ruler-status-val">📏 {t.rulerHint}</span>
            ) : (
              t.statusHelp
            )}
          </div>
          <div className="status-right">
            <span>
              {appMode === "registration"
                ? t.regStatusSummary(regStats.maxMag.toFixed(2), regStats.shiftedCount)
                : t.statusParams(
                    simParams.gain_v_mm,
                    simParams.gain_h_mm,
                    simParams.min_line_v_mm,
                    simParams.min_line_h_mm
                  )}
            </span>
          </div>
        </footer>
      </main>

      <RightPanel
        appMode={appMode}
        lang={lang}
        t={t}
        job={job}
        currentPage={currentPage}
        plateMono={plateMono}
        onSetPlateMono={setPlateMono}
        enabledPlates={enabledPlates}
        simPlates={simPlates}
        regShifts={regShifts}
        regLockedPlates={regLockedPlates}
        activePlateList={activePlateList}
        simPlateListLength={simPlateList.length}
        onEnableAllPlates={enableAllPlates}
        onToggleAllSimPlates={toggleAllSimPlates}
        onTogglePlate={togglePlate}
        onSoloPlate={soloPlate}
        onToggleSimPlate={toggleSimPlate}
        visibleSeverities={visibleSeverities}
        onToggleSeverity={toggleSeverity}
        findings={activeFindings}
        selectedFindingId={selectedFindingId}
        ngCount={activeNgCount}
        warnCount={activeWarnCount}
        severityLabel={severityLabel}
        onStepFinding={stepFinding}
        onFocusFinding={focusFinding}
      />
    </div>
  );
}
