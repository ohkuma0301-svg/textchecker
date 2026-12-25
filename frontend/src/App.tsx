import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildBaseSimLayerUrl,
  buildPlateLayerUrl,
  cancelChecks,
  deletePreset,
  fetchJobProgress,
  fetchPresets,
  loadSampleJob,
  runPrintSim,
  savePreset,
  uploadFile,
} from "./api";
import { LeftPanel } from "./components/LeftPanel";
import { PreviewToolbar } from "./components/PreviewToolbar";
import { RightPanel } from "./components/RightPanel";
import { BASE_PX_PER_MM, useWorldTileCache } from "./hooks/useWorldTileCache";
import {
  getMessages,
  loadInitialLang,
  localizePreset,
  saveLang,
  type Lang,
} from "./i18n";
import type {
  Finding,
  JobSummary,
  NegativeRegion,
  PreviewMode,
  PrintPreset,
  SimParams,
} from "./types";

const DEFAULT_PARAMS: SimParams = {
  min_line_v_mm: 0.05,
  min_line_h_mm: 0.05,
  min_knockout_v_mm: 0.08,
  min_knockout_h_mm: 0.08,
  gain_v_mm: 0.015,
  gain_h_mm: 0.015,
  bleed_strength: 0.35,
};

// 論理座標: 1mm = 4px（scale = 15.0 で 1500%、最大 4000% まで無段階拡大）
const MIN_SCALE = 0.05;
const MAX_SCALE = 40.0;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function formatMm(v: number): string {
  return v < 1.0 ? v.toFixed(3) : v.toFixed(2);
}

function isWhiteLikeInk(ink: { name: string; display_rgb: [number, number, number] }): boolean {
  const low = ink.name.trim().toLowerCase();
  if (["w", "w1", "w2", "opw", "op-w"].includes(low)) return true;
  if (["white", "白", "シロ", "しろ", "ホワイト", "opaq"].some((tok) => low.includes(tok))) return true;
  const [r, g, b] = ink.display_rgb;
  return r >= 250 && g >= 250 && b >= 250;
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

  // プレビュー表示モード＆比較スライダー
  const [previewMode, setPreviewMode] = useState<PreviewMode>("before");
  const [splitRightMode, setSplitRightMode] = useState<"after" | "diff">("after");
  const [splitPct, setSplitPct] = useState(50);
  const splitDraggingRef = useRef(false);

  // 版別確認（CMYK + 特色 ON/OFF & カラー/モノクロ切替）＆シミュレーション対象版指定
  const [enabledPlates, setEnabledPlates] = useState<Record<string, boolean>>({});
  const [simPlates, setSimPlates] = useState<Record<string, boolean>>({});
  const [plateMono, setPlateMono] = useState(false);

  // 白抜き（ネガ）領域指定
  const [negativeRegions, setNegativeRegions] = useState<NegativeRegion[]>([]);
  const [drawNegMode, setDrawNegMode] = useState(false);
  const [draftNegBox, setDraftNegBox] = useState<[number, number, number, number] | null>(null);
  const negDragStartRef = useRef<{ xMm: number; yMm: number } | null>(null);

  // 定規ツール（実寸 mm 計測）
  const [rulerMode, setRulerMode] = useState(false);
  const [rulerLine, setRulerLine] = useState<{
    page: number;
    x1: number;
    y1: number;
    x2: number;
    y2: number;
  } | null>(null);
  const rulerDragRef = useRef<{ active: boolean; x1: number; y1: number }>({
    active: false,
    x1: 0,
    y1: 0,
  });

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

  const stageRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  // 初期プリセット取得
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

  // 固定 24mm 2400 dpi ワールドタイルキャッシュフック
  const {
    renderedWorldTiles,
    simConfigKey,
    diffConfigKey,
    isOverviewSim,
    tileLoading,
    showTileToast,
    tileProgress,
    clearWorldTiles,
    resetTileStatus,
  } = useWorldTileCache({
    job,
    pageIdx,
    stageRef,
    view,
    isPanning,
    previewMode,
    splitRightMode,
    plateMono,
    simParams,
    simPlateList,
    simPlateKey,
    activePlateList,
    pageNegBoxes,
  });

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
      setAnimateView(smooth);
      setView({ scale: s, panX: (sw - docW * s) / 2, panY: (sh - docH * s) / 2 });
    },
    [currentPage]
  );

  const handleFitView = useCallback(() => fitToStage(null, true), [fitToStage]);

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
      if (summary.pages[0]) {
        window.requestAnimationFrame(() => fitToStage(summary.pages[0], false));
      }
    },
    [fitToStage, clearWorldTiles, resetTileStatus]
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

  const toggleRulerMode = useCallback(() => {
    setRulerMode((v) => {
      const next = !v;
      if (next) setDrawNegMode(false);
      return next;
    });
  }, []);

  const clearRuler = useCallback(() => setRulerLine(null), []);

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

  // 広域ベースレイヤー URL 群
  const basePlateLayers = useMemo(() => {
    if (!job) return [];
    return job.inks.map((ink) => ({
      name: ink.name,
      colorUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, false),
      monoUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, true),
    }));
  }, [job, pageIdx]);

  const baseSimPlateLayers = useMemo(() => {
    if (!job || previewMode === "before") return [];
    const simSet = new Set(simPlateList);
    return job.inks.map((ink) => {
      if (!simSet.has(ink.name)) {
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
  }, [job, pageIdx, previewMode, simParams, pageNegBoxes, simPlateList]);

  const baseDiffUrl = useMemo(() => {
    const needDiff = previewMode === "diff" || (previewMode === "split" && splitRightMode === "diff");
    if (!job || !needDiff) return null;
    return buildBaseSimLayerUrl(job.job_id, pageIdx, simParams, pageNegBoxes, {
      mode: "diff",
      plates: activePlateList,
      simPlates: simPlateList,
      mono: plateMono,
    });
  }, [job, pageIdx, previewMode, splitRightMode, simParams, pageNegBoxes, activePlateList, simPlateList, plateMono]);

  const visibleFindings = useMemo(
    () =>
      findings.filter((f) => {
        if (f.page !== pageIdx) return false;
        return f.severity === "NG" ? visibleSeverities.NG : visibleSeverities.WARN;
      }),
    [findings, pageIdx, visibleSeverities]
  );

  const ngCount = useMemo(() => findings.filter((f) => f.severity === "NG").length, [findings]);
  const warnCount = useMemo(() => findings.filter((f) => f.severity !== "NG").length, [findings]);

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
      const boxW = Math.max(x1 - x0, 6.0) * 3.5;
      const boxH = Math.max(y1 - y0, 6.0) * 3.5;
      const targetScale = clamp(
        Math.min(sw / (boxW * BASE_PX_PER_MM), sh / (boxH * BASE_PX_PER_MM)),
        MIN_SCALE,
        Math.min(12.0, MAX_SCALE)
      );
      setAnimateView(true);
      setView({
        scale: targetScale,
        panX: sw * 0.5 - cx * BASE_PX_PER_MM * targetScale,
        panY: sh * 0.5 - cy * BASE_PX_PER_MM * targetScale,
      });
    },
    [job, pageIdx]
  );

  const focusBox = useCallback((bbox: [number, number, number, number]) => {
    const stage = stageRef.current;
    if (!stage) return;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    const [x0, y0, x1, y1] = bbox;
    const cx = (x0 + x1) * 0.5;
    const cy = (y0 + y1) * 0.5;
    const boxW = Math.max(x1 - x0, 5.0) * 2.2;
    const boxH = Math.max(y1 - y0, 5.0) * 2.2;
    const targetScale = clamp(
      Math.min(sw / (boxW * BASE_PX_PER_MM), sh / (boxH * BASE_PX_PER_MM)),
      MIN_SCALE,
      MAX_SCALE
    );
    setAnimateView(true);
    setView({
      scale: targetScale,
      panX: sw * 0.5 - cx * BASE_PX_PER_MM * targetScale,
      panY: sh * 0.5 - cy * BASE_PX_PER_MM * targetScale,
    });
  }, []);

  const stepFinding = useCallback(
    (delta: number) => {
      if (findings.length === 0) return;
      const curIdx = findings.findIndex((f) => f.id === selectedFindingId);
      const nextIdx =
        curIdx === -1
          ? delta > 0
            ? 0
            : findings.length - 1
          : (curIdx + delta + findings.length) % findings.length;
      focusFinding(findings[nextIdx]);
    },
    [findings, selectedFindingId, focusFinding]
  );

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
      return { scale: nextScale, panX: cx - docX * nextScale, panY: cy - docY * nextScale };
    });
  }, []);

  const handleZoomOut = useCallback(() => zoomByFactor(1 / 1.35), [zoomByFactor]);
  const handleZoomIn = useCallback(() => zoomByFactor(1.35), [zoomByFactor]);

  // マウスホイール: カーソル位置中心ズーム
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
        return { scale: nextScale, panX: mx - docX * nextScale, panY: my - docY * nextScale };
      });
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [job]);

  const clientToMm = (clientX: number, clientY: number): { xMm: number; yMm: number } | null => {
    const stage = stageRef.current;
    if (!stage || !currentPage) return null;
    const rect = stage.getBoundingClientRect();
    return {
      xMm: clamp((clientX - rect.left - view.panX) / (BASE_PX_PER_MM * view.scale), 0, currentPage.width_mm),
      yMm: clamp((clientY - rect.top - view.panY) / (BASE_PX_PER_MM * view.scale), 0, currentPage.height_mm),
    };
  };

  const handleStageMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!job || (e.button !== 0 && e.button !== 1) || splitDraggingRef.current) return;
    if (rulerMode && e.button === 0) {
      e.preventDefault();
      const pt = clientToMm(e.clientX, e.clientY);
      if (!pt) return;
      rulerDragRef.current = { active: true, x1: pt.xMm, y1: pt.yMm };
      setRulerLine({ page: pageIdx, x1: pt.xMm, y1: pt.yMm, x2: pt.xMm, y2: pt.yMm });
      return;
    }
    if (drawNegMode && e.button === 0) {
      e.preventDefault();
      const pt = clientToMm(e.clientX, e.clientY);
      if (!pt) return;
      negDragStartRef.current = pt;
      setDraftNegBox([pt.xMm, pt.yMm, pt.xMm, pt.yMm]);
      return;
    }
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
    if (splitDraggingRef.current && stageRef.current) {
      const rect = stageRef.current.getBoundingClientRect();
      setSplitPct(clamp(((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100, 2, 98));
      return;
    }
    if (rulerDragRef.current.active) {
      const pt = clientToMm(e.clientX, e.clientY);
      if (!pt) return;
      const { x1, y1 } = rulerDragRef.current;
      let { xMm: x2, yMm: y2 } = pt;
      if (e.shiftKey) {
        if (Math.abs(x2 - x1) >= Math.abs(y2 - y1)) y2 = y1;
        else x2 = x1;
      }
      setRulerLine({ page: pageIdx, x1, y1, x2, y2 });
      return;
    }
    if (negDragStartRef.current) {
      const pt = clientToMm(e.clientX, e.clientY);
      if (!pt) return;
      const s = negDragStartRef.current;
      setDraftNegBox([
        Math.min(s.xMm, pt.xMm),
        Math.min(s.yMm, pt.yMm),
        Math.max(s.xMm, pt.xMm),
        Math.max(s.yMm, pt.yMm),
      ]);
      return;
    }
    if (dragRef.current.active) {
      const dx = e.clientX - dragRef.current.startX;
      const dy = e.clientY - dragRef.current.startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) dragRef.current.moved = true;
      setView((prev) => ({
        ...prev,
        panX: dragRef.current.origPanX + dx,
        panY: dragRef.current.origPanY + dy,
      }));
    }
  };

  const endInteraction = () => {
    splitDraggingRef.current = false;
    rulerDragRef.current.active = false;
    if (negDragStartRef.current && draftNegBox) {
      const [x0, y0, x1, y1] = draftNegBox;
      if (x1 - x0 >= 0.5 && y1 - y0 >= 0.5) {
        setNegativeRegions((prev) => [
          ...prev,
          {
            id: `neg-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
            page: pageIdx,
            bbox: [
              Number(x0.toFixed(2)),
              Number(y0.toFixed(2)),
              Number(x1.toFixed(2)),
              Number(y1.toFixed(2)),
            ],
          },
        ]);
      }
      negDragStartRef.current = null;
      setDraftNegBox(null);
      setDrawNegMode(false);
    }
    if (dragRef.current.active) {
      dragRef.current.active = false;
      setIsPanning(false);
    }
  };

  // Esc / Photoshop 互換チャンネルショートカット (2=合成, 3-9=各版単版, M=カラー⇔モノクロ)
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

  const docW = currentPage ? currentPage.width_mm * BASE_PX_PER_MM : 0;
  const docH = currentPage ? currentPage.height_mm * BASE_PX_PER_MM : 0;

  const rulerStats = useMemo(() => {
    if (!rulerLine || rulerLine.page !== pageIdx) return null;
    const dx = Math.abs(rulerLine.x2 - rulerLine.x1);
    const dy = Math.abs(rulerLine.y2 - rulerLine.y1);
    return { dist: Math.hypot(dx, dy), dx, dy };
  }, [rulerLine, pageIdx]);

  const canvasTransform = `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`;

  return (
    <div className="app-shell">
      <LeftPanel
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
        onToggleDrawNegMode={toggleDrawNegMode}
        onFocusBox={focusBox}
        onRemoveNegRegion={removeNegRegion}
        simTargetCount={simPlateList.length}
        checking={checking}
        checkProgress={checkProgress}
        ngCount={ngCount}
        warnCount={warnCount}
        onRunSimulation={handleRunSimulation}
        onCancelChecks={handleCancelChecks}
      />

      <main className="preview-area">
        <PreviewToolbar
          t={t}
          job={job}
          pageIdx={pageIdx}
          zoomPct={Math.round(view.scale * 100)}
          rulerMode={rulerMode}
          hasRulerStats={Boolean(rulerStats)}
          previewMode={previewMode}
          splitRightMode={splitRightMode}
          isOverviewSim={isOverviewSim}
          tileLoading={tileLoading}
          tileProgress={tileProgress}
          onZoomOut={handleZoomOut}
          onZoomIn={handleZoomIn}
          onFitView={handleFitView}
          onToggleRuler={toggleRulerMode}
          onClearRuler={clearRuler}
          onChangeMode={setPreviewMode}
          onChangeSplitRight={setSplitRightMode}
          onChangePage={setPageIdx}
        />

        <div
          ref={stageRef}
          className={`stage ${job && !drawNegMode && !rulerMode ? "pannable" : ""} ${isPanning ? "panning" : ""} ${drawNegMode || rulerMode ? "drawing-neg" : ""}`}
          onMouseDown={handleStageMouseDown}
          onMouseMove={handleStageMouseMove}
          onMouseUp={endInteraction}
          onMouseLeave={endInteraction}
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
                        plateMono ? Boolean(tile.beforeMono[p]) : Boolean(tile.beforeColor[p])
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
                          if (isSim) return plateMono ? Boolean(tile.afterMono[p]) : Boolean(tile.afterColor[p]);
                          return plateMono ? Boolean(tile.beforeMono[p]) : Boolean(tile.beforeColor[p]);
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

              {/* 3) 差分（青=欠落/赤=潰れ）レイヤー */}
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
                    {baseDiffUrl && (
                      <img src={baseDiffUrl} alt="" className="page-img" draggable={false} />
                    )}
                    {!isOverviewSim &&
                      renderedWorldTiles.map((tile) => {
                        if (!tile.diffUrl || tile.diffKey !== diffConfigKey) return null;
                        return (
                          <img
                            key={tile.key}
                            src={tile.diffUrl}
                            alt=""
                            className="world-tile-img"
                            draggable={false}
                            style={{
                              left: tile.x0 * BASE_PX_PER_MM,
                              top: tile.y0 * BASE_PX_PER_MM,
                              width: (tile.x1 - tile.x0) * BASE_PX_PER_MM,
                              height: (tile.y1 - tile.y0) * BASE_PX_PER_MM,
                            }}
                          />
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
                          if (dragRef.current.moved) return;
                          focusFinding(f);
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
                      e.stopPropagation();
                      e.preventDefault();
                      splitDraggingRef.current = true;
                    }}
                  >
                    <div className="split-handle">◀ ▶</div>
                  </div>
                </>
              )}
            </>
          )}
        </div>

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
              {t.statusParams(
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
        lang={lang}
        t={t}
        job={job}
        currentPage={currentPage}
        plateMono={plateMono}
        onSetPlateMono={setPlateMono}
        enabledPlates={enabledPlates}
        simPlates={simPlates}
        activePlateList={activePlateList}
        simPlateListLength={simPlateList.length}
        onEnableAllPlates={enableAllPlates}
        onToggleAllSimPlates={toggleAllSimPlates}
        onTogglePlate={togglePlate}
        onSoloPlate={soloPlate}
        onToggleSimPlate={toggleSimPlate}
        visibleSeverities={visibleSeverities}
        onToggleSeverity={toggleSeverity}
        findings={findings}
        selectedFindingId={selectedFindingId}
        ngCount={ngCount}
        warnCount={warnCount}
        severityLabel={severityLabel}
        onStepFinding={stepFinding}
        onFocusFinding={focusFinding}
      />
    </div>
  );
}
