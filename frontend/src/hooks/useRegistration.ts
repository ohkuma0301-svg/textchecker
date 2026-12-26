import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { analyzeRegistration } from "../api";
import type { Messages } from "../i18n";
import type { Finding, InkInfo, JobSummary, PlateShifts, RegViewMode } from "../types";

interface UseRegistrationArgs {
  job: JobSummary | null;
  pageIdx: number;
  activePlateList: string[] | null;
  t: Messages;
  setStatusNote: (note: string | null) => void;
  setUploadError: (err: string | null) => void;
  setSelectedFindingId: (id: string | null) => void;
}

export function useRegistration({
  job,
  pageIdx,
  activePlateList,
  t,
  setStatusNote,
  setUploadError,
  setSelectedFindingId,
}: UseRegistrationArgs) {
  const [regViewMode, setRegViewMode] = useState<RegViewMode>("highlight");
  const [regMaxShiftMm, setRegMaxShiftMm] = useState<number>(0.2);
  const [regShifts, setRegShifts] = useState<PlateShifts>({});
  const [regLockedPlates, setRegLockedPlates] = useState<Record<string, boolean>>({});
  const [regHighlightGaps, setRegHighlightGaps] = useState<boolean>(true);
  const [regMinGapMm, setRegMinGapMm] = useState<number>(0.03);
  const [regAnalyzing, setRegAnalyzing] = useState<boolean>(false);
  const [regStale, setRegStale] = useState<boolean>(false);
  const [regHasAnalyzed, setRegHasAnalyzed] = useState<boolean>(false);
  const [regOverlayKey, setRegOverlayKey] = useState<string | null>(null);
  const [regGapTiles, setRegGapTiles] = useState<string[]>([]);
  const [regFindings, setRegFindings] = useState<Finding[]>([]);
  const regAbortRef = useRef<AbortController | null>(null);

  const regStats = useMemo(() => {
    let maxAxis = 0;
    let maxMag = 0;
    let shiftedCount = 0;
    for (const [dx, dy] of Object.values(regShifts)) {
      const ax = Math.max(Math.abs(dx), Math.abs(dy));
      const mag = Math.hypot(dx, dy);
      if (ax > maxAxis) maxAxis = ax;
      if (mag > maxMag) maxMag = mag;
      if (mag > 0.004) shiftedCount += 1;
    }
    return {
      // 量子化パディング: ランダム生成ごとに 2400dpi ワールドタイルが再取得されるのを防止
      padMm: maxAxis > 0 ? Math.ceil(Math.max(regMaxShiftMm, maxAxis)) : 0,
      maxMag,
      shiftedCount,
    };
  }, [regShifts, regMaxShiftMm]);

  const regNgCount = useMemo(
    () => regFindings.filter((f) => f.severity === "NG").length,
    [regFindings]
  );
  const regWarnCount = useMemo(
    () => regFindings.filter((f) => f.severity !== "NG").length,
    [regFindings]
  );

  const resetForJob = useCallback((inks: InkInfo[]) => {
    regAbortRef.current?.abort();
    regAbortRef.current = null;
    const zeroShifts: PlateShifts = {};
    for (const ink of inks) zeroShifts[ink.name] = [0, 0];
    setRegShifts(zeroShifts);
    setRegLockedPlates({});
    setRegFindings([]);
    setRegOverlayKey(null);
    setRegGapTiles([]);
    setRegHasAnalyzed(false);
    setRegStale(false);
    setRegAnalyzing(false);
  }, []);

  const executeRegAnalyze = useCallback(
    async (
      shiftsOverride?: PlateShifts,
      minGapOverride?: number,
      showZeroAlert = false
    ) => {
      if (!job) return;
      const targetShifts = shiftsOverride ?? regShifts;
      const targetMinGap = minGapOverride ?? regMinGapMm;
      const hasAnyShift = Object.values(targetShifts).some(
        ([dx, dy]) => Math.hypot(dx, dy) > 0.004
      );
      if (!hasAnyShift) {
        regAbortRef.current?.abort();
        regAbortRef.current = null;
        setRegFindings([]);
        setRegOverlayKey(null);
        setRegGapTiles([]);
        setRegHasAnalyzed(false);
        setRegStale(false);
        setRegAnalyzing(false);
        if (showZeroAlert) setStatusNote(t.regZeroShiftNote);
        return;
      }

      regAbortRef.current?.abort();
      const ac = new AbortController();
      regAbortRef.current = ac;
      setRegAnalyzing(true);
      setUploadError(null);
      try {
        const res = await analyzeRegistration(job.job_id, pageIdx, targetShifts, {
          enabledPlates: activePlateList,
          minGapMm: targetMinGap,
          signal: ac.signal,
        });
        if (ac.signal.aborted) return;
        setRegFindings(res.findings);
        setRegOverlayKey(res.overlay_key);
        setRegGapTiles(res.gap_tiles);
        setRegHasAnalyzed(true);
        setRegStale(false);
        setSelectedFindingId(null);
        const nNg = res.findings.filter((f) => f.severity === "NG").length;
        const nWarn = res.findings.filter((f) => f.severity !== "NG").length;
        setStatusNote(res.findings.length === 0 ? t.regNoGapsNote : t.regSummaryNote(nNg, nWarn));
      } catch (e) {
        if (e instanceof DOMException && e.name === "AbortError") return;
        setUploadError(e instanceof Error ? e.message : String(e));
      } finally {
        if (regAbortRef.current === ac) {
          regAbortRef.current = null;
          setRegAnalyzing(false);
        }
      }
    },
    [job, pageIdx, regShifts, regMinGapMm, activePlateList, t, setStatusNote, setUploadError, setSelectedFindingId]
  );

  const handleRandomizeReg = useCallback(() => {
    if (!job || job.inks.length === 0) return;
    const maxMm = Math.max(0, Math.min(5, regMaxShiftMm));
    const next: PlateShifts = {};
    for (const ink of job.inks) {
      if (regLockedPlates[ink.name]) {
        next[ink.name] = regShifts[ink.name] ?? [0, 0];
      } else if (maxMm <= 0) {
        next[ink.name] = [0, 0];
      } else {
        const theta = Math.random() * Math.PI * 2;
        const r = maxMm * (0.35 + 0.65 * Math.random());
        const dx = Math.round(Math.cos(theta) * r * 100) / 100;
        const dy = Math.round(Math.sin(theta) * r * 100) / 100;
        next[ink.name] = [dx, dy];
      }
    }
    setRegShifts(next);
    setRegOverlayKey(null);
    setRegGapTiles([]);
    setRegStale(true);
    setStatusNote(null);
    if (regHighlightGaps || regViewMode === "highlight") {
      void executeRegAnalyze(next, regMinGapMm, false);
    }
  }, [
    job,
    regMaxShiftMm,
    regLockedPlates,
    regShifts,
    regHighlightGaps,
    regViewMode,
    regMinGapMm,
    executeRegAnalyze,
    setStatusNote,
  ]);

  const handleResetReg = useCallback(() => {
    regAbortRef.current?.abort();
    regAbortRef.current = null;
    const next: PlateShifts = {};
    if (job) {
      for (const ink of job.inks) next[ink.name] = [0, 0];
    }
    setRegShifts(next);
    setRegFindings([]);
    setRegOverlayKey(null);
    setRegGapTiles([]);
    setRegHasAnalyzed(false);
    setRegStale(false);
    setRegAnalyzing(false);
    setSelectedFindingId(null);
    setStatusNote(null);
  }, [job, setSelectedFindingId, setStatusNote]);

  const handleUpdatePlateShift = useCallback((plate: string, axis: 0 | 1, mm: number) => {
    const clamped = Math.round(Math.max(-5, Math.min(5, mm)) * 100) / 100;
    setRegShifts((prev) => {
      const cur = prev[plate] ?? [0, 0];
      const nextPair: [number, number] = axis === 0 ? [clamped, cur[1]] : [cur[0], clamped];
      return { ...prev, [plate]: nextPair };
    });
    setRegOverlayKey(null);
    setRegGapTiles([]);
    setRegStale(true);
  }, []);

  const handleToggleLockPlate = useCallback((plate: string) => {
    setRegLockedPlates((prev) => ({ ...prev, [plate]: !prev[plate] }));
  }, []);

  const handleToggleRegHighlightGaps = useCallback(
    (checked: boolean) => {
      setRegHighlightGaps(checked);
      setRegViewMode((m) => (m === "split" ? m : checked ? "highlight" : "shifted"));
      if (checked && (regStale || !regOverlayKey) && regStats.shiftedCount > 0) {
        void executeRegAnalyze(regShifts, regMinGapMm, false);
      }
    },
    [regStale, regOverlayKey, regStats.shiftedCount, regShifts, regMinGapMm, executeRegAnalyze]
  );

  const handleChangeRegViewMode = useCallback(
    (mode: RegViewMode) => {
      setRegViewMode(mode);
      if (mode === "highlight") {
        setRegHighlightGaps(true);
        if ((regStale || !regOverlayKey) && regStats.shiftedCount > 0) {
          void executeRegAnalyze(regShifts, regMinGapMm, false);
        }
      } else if (mode === "shifted") {
        setRegHighlightGaps(false);
      }
    },
    [regStale, regOverlayKey, regStats.shiftedCount, regShifts, regMinGapMm, executeRegAnalyze]
  );

  const handleChangeRegMinGapMm = useCallback((mm: number) => {
    setRegMinGapMm(mm);
    setRegStale(true);
  }, []);

  const handleRunRegAnalyze = useCallback(() => {
    void executeRegAnalyze(regShifts, regMinGapMm, true);
  }, [executeRegAnalyze, regShifts, regMinGapMm]);

  useEffect(() => {
    regAbortRef.current?.abort();
    regAbortRef.current = null;
    setRegOverlayKey(null);
    setRegGapTiles([]);
    setRegFindings([]);
    setRegHasAnalyzed(false);
    setRegAnalyzing(false);
    setRegStale(regStats.shiftedCount > 0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pageIdx]);

  return {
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
    resetForJob,
    handleRandomizeReg,
    handleResetReg,
    handleUpdatePlateShift,
    handleToggleLockPlate,
    handleToggleRegHighlightGaps,
    handleChangeRegViewMode,
    handleChangeRegMinGapMm,
    handleRunRegAnalyze,
  };
}
