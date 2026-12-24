import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildBaseSimLayerUrl,
  buildPlateLayerUrl,
  buildWorldTileLayerUrl,
  cancelChecks,
  deletePreset,
  fetchJobProgress,
  fetchPresets,
  loadSampleJob,
  prepareWorldTiles,
  runPrintSim,
  savePreset,
  uploadFile,
} from "./api";
import {
  getMessages,
  loadInitialLang,
  localizeFinding,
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
const BASE_PX_PER_MM = 4;
const MIN_SCALE = 0.05;
const MAX_SCALE = 40.0;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function isWhiteLikeInk(ink: { name: string; display_rgb: [number, number, number] }): boolean {
  const low = ink.name.trim().toLowerCase();
  if (["w", "w1", "w2", "opw", "op-w"].includes(low)) return true;
  if (["white", "白", "シロ", "しろ", "ホワイト", "opaq"].some((tok) => low.includes(tok))) return true;
  const [r, g, b] = ink.display_rgb;
  return r >= 250 && g >= 250 && b >= 250;
}

const WORLD_TILE_MM = 24.0;
const MAX_BROWSER_WORLD_TILES = 64;

interface CachedWorldTile {
  key: string;
  tx: number;
  ty: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  activePlates: string[];
  beforeColor: Record<string, string>;
  beforeMono: Record<string, string>;
  afterKey: string;
  afterColor: Record<string, string>;
  afterMono: Record<string, string>;
  diffKey: string;
  diffUrl?: string;
  lastUsed: number;
}

function revokeWorldTileUrls(tile: CachedWorldTile): void {
  const seen = new Set<string>();
  const add = (m?: Record<string, string>) => {
    if (!m) return;
    for (const u of Object.values(m)) seen.add(u);
  };
  add(tile.beforeColor);
  add(tile.beforeMono);
  add(tile.afterColor);
  add(tile.afterMono);
  if (tile.diffUrl) seen.add(tile.diffUrl);
  for (const u of seen) URL.revokeObjectURL(u);
}

export function App() {
  const [lang, setLang] = useState<Lang>(loadInitialLang);
  const t = useMemo(() => getMessages(lang), [lang]);

  const handleChangeLang = (next: Lang) => {
    setLang(next);
    saveLang(next);
  };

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
  const [newPresetName, setNewPresetName] = useState("");
  const [showNewPresetInput, setShowNewPresetInput] = useState(false);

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

  // Google マップ方式 24mm 固定 2400 dpi ワールドタイルキャッシュ（拡大縮小・スクロール時の再計算をゼロ化）
  const worldTilesRef = useRef<Map<string, CachedWorldTile>>(new Map());
  const [worldTilesVer, setWorldTilesVer] = useState(0);
  const [tileLoading, setTileLoading] = useState(false);
  const [showTileToast, setShowTileToast] = useState(false);
  const [tileProgress, setTileProgress] = useState<{ percent: number; stage: string }>({
    percent: 100,
    stage: "done",
  });
  const [isOverviewSim, setIsOverviewSim] = useState(true);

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
  const [isDraggingFile, setIsDraggingFile] = useState(false);

  const stageRef = useRef<HTMLDivElement | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  const clearWorldTiles = useCallback(() => {
    for (const tile of worldTilesRef.current.values()) {
      revokeWorldTileUrls(tile);
    }
    worldTilesRef.current.clear();
    setWorldTilesVer((v) => v + 1);
  }, []);

  useEffect(() => {
    return () => {
      for (const tile of worldTilesRef.current.values()) {
        revokeWorldTileUrls(tile);
      }
      worldTilesRef.current.clear();
    };
  }, []);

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

  const pageNegBoxes = useMemo(
    () => pageNegRegions.map((r) => r.bbox),
    [pageNegRegions]
  );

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
      setNegativeRegions([]);
      setDrawNegMode(false);
      setDraftNegBox(null);
      setRulerMode(false);
      setRulerLine(null);
      setUploadError(null);
      setStatusNote(null);
      clearWorldTiles();
      setTileLoading(false);
      setShowTileToast(false);
      setTileProgress({ percent: 100, stage: "done" });
      setCheckProgress({ percent: 0, done: 0, total: 0, stage: "idle", completed: false });
      const nextPlates: Record<string, boolean> = {};
      const nextSimPlates: Record<string, boolean> = {};
      let hasDefaultSim = false;
      for (const ink of summary.inks) {
        nextPlates[ink.name] = true;
        // 初期状態: 文字に使われやすい Black と白以外の特色版のみシミュ対象（背景CMYK・白版は除外して超高速化）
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
    [fitToStage, clearWorldTiles]
  );

  // ページ切替時はワールドタイルキャッシュを初期化
  useEffect(() => {
    clearWorldTiles();
  }, [pageIdx, clearWorldTiles]);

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
          setUploadError(`${t.uploadFailed} (${e.message})`);
        } else {
          setUploadError(t.uploadFailed);
        }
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
      const res = await loadSampleJob();
      initJob(res);
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  }, [initJob]);

  const handlePresetChange = (presetId: string) => {
    setSelectedPresetId(presetId);
    const found = presets.find((p) => p.id === presetId);
    if (found) {
      setSimParams({ ...found.params });
      setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
    }
  };

  const handleSaveExistingPreset = async () => {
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
  };

  const handleCreatePreset = async () => {
    const trimmed = newPresetName.trim();
    if (!trimmed) return;
    try {
      const saved = await savePreset({
        name: trimmed,
        description: "",
        params: simParams,
      });
      setPresets((prev) => [...prev, saved]);
      setSelectedPresetId(saved.id);
      setNewPresetName("");
      setShowNewPresetInput(false);
      setStatusNote(t.presetAdded(saved.name));
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleDeletePreset = async () => {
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
  };

  const simPlateList = useMemo(() => {
    if (!job || job.inks.length === 0) return [];
    return job.inks.map((i) => i.name).filter((n) => simPlates[n] === true);
  }, [job, simPlates]);

  const simPlateKey = useMemo(() => simPlateList.join("\u0001"), [simPlateList]);

  const toggleSimPlate = useCallback((name: string) => {
    setSimPlates((prev) => ({ ...prev, [name]: !prev[name] }));
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
  }, []);

  const toggleAllSimPlates = useCallback(() => {
    if (!job) return;
    const allNames = job.inks.map((i) => i.name);
    const allSelected = allNames.every((n) => simPlates[n] === true);
    const next: Record<string, boolean> = {};
    for (const n of allNames) {
      next[n] = !allSelected;
    }
    setSimPlates(next);
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
  }, [job, simPlates]);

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

  const activePlateList = useMemo(() => {
    if (!job || job.inks.length === 0) return null;
    const allNames = job.inks.map((i) => i.name);
    const selected = allNames.filter((n) => enabledPlates[n] !== false);
    if (selected.length === allNames.length) return null;
    return selected;
  }, [job, enabledPlates]);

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
      for (const n of allNames) {
        next[n] = alreadySolo ? true : n === name;
      }
      setEnabledPlates(next);
    },
    [job, enabledPlates]
  );

  const enableAllPlates = useCallback(() => {
    if (!job) return;
    const next: Record<string, boolean> = {};
    for (const ink of job.inks) {
      next[ink.name] = true;
    }
    setEnabledPlates(next);
  }, [job]);

  // 全版の事前分版済みベースレイヤーURL（カラー＆モノクロ両方。初回読込後にブラウザ内キャッシュされ0ms切替）
  const basePlateLayers = useMemo(() => {
    if (!job) return [];
    return job.inks.map((ink) => ({
      name: ink.name,
      colorUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, false),
      monoUrl: buildPlateLayerUrl(job.job_id, pageIdx, ink.name, true),
    }));
  }, [job, pageIdx]);

  // 広域〜中倍率（5%〜280%）の「印刷シミュレーション」用フルページベース（シミュ対象版のみ事前シミュレート、非対象版は元データ再利用で0ms移動・ズーム）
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

  // 広域「差分」用フルページベース（ズーム・スクロール0ms）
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
        if (f.severity === "NG") return visibleSeverities.NG;
        return visibleSeverities.WARN;
      }),
    [findings, pageIdx, visibleSeverities]
  );

  const ngCount = useMemo(() => findings.filter((f) => f.severity === "NG").length, [findings]);
  const warnCount = useMemo(() => findings.filter((f) => f.severity !== "NG").length, [findings]);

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
      const boxW = Math.max(x1 - x0, 6.0) * 3.5;
      const boxH = Math.max(y1 - y0, 6.0) * 3.5;

      const targetScale = clamp(
        Math.min(sw / (boxW * BASE_PX_PER_MM), sh / (boxH * BASE_PX_PER_MM)),
        MIN_SCALE,
        Math.min(12.0, MAX_SCALE)
      );
      const targetPanX = sw * 0.5 - cx * BASE_PX_PER_MM * targetScale;
      const targetPanY = sh * 0.5 - cy * BASE_PX_PER_MM * targetScale;

      setAnimateView(true);
      setView({ scale: targetScale, panX: targetPanX, panY: targetPanY });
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
      return {
        scale: nextScale,
        panX: cx - docX * nextScale,
        panY: cy - docY * nextScale,
      };
    });
  }, []);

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

  const clientToMm = (clientX: number, clientY: number): { xMm: number; yMm: number } | null => {
    const stage = stageRef.current;
    if (!stage || !currentPage) return null;
    const rect = stage.getBoundingClientRect();
    const mx = clientX - rect.left;
    const my = clientY - rect.top;
    return {
      xMm: clamp((mx - view.panX) / (BASE_PX_PER_MM * view.scale), 0, currentPage.width_mm),
      yMm: clamp((my - view.panY) / (BASE_PX_PER_MM * view.scale), 0, currentPage.height_mm),
    };
  };

  const handleStageMouseDown = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!job) return;
    if (e.button !== 0 && e.button !== 1) return;
    if (splitDraggingRef.current) return;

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
      const pct = clamp(((e.clientX - rect.left) / Math.max(rect.width, 1)) * 100, 2, 98);
      setSplitPct(pct);
      return;
    }

    if (rulerDragRef.current.active) {
      const pt = clientToMm(e.clientX, e.clientY);
      if (!pt) return;
      const { x1, y1 } = rulerDragRef.current;
      let x2 = pt.xMm;
      let y2 = pt.yMm;
      // Shift キー押下で水平・垂直スナップ
      if (e.shiftKey) {
        if (Math.abs(x2 - x1) >= Math.abs(y2 - y1)) {
          y2 = y1;
        } else {
          x2 = x1;
        }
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
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) {
        dragRef.current.moved = true;
      }
      setView((prev) => ({
        ...prev,
        panX: dragRef.current.origPanX + dx,
        panY: dragRef.current.origPanY + dy,
      }));
    }
  };

  const endInteraction = () => {
    if (splitDraggingRef.current) {
      splitDraggingRef.current = false;
    }
    if (rulerDragRef.current.active) {
      rulerDragRef.current.active = false;
    }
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

  // 現在の表示領域が重なる離散 24mm ワールドタイル範囲（ズームや少しの移動でタイル範囲が変わらなければ再計算ゼロ！）
  const tileGridView = useMemo(() => {
    const stage = stageRef.current;
    if (!job || !currentPage || !stage) return null;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    if (sw <= 0 || sh <= 0) return null;
    const visX0 = Math.max(0, -view.panX / (BASE_PX_PER_MM * view.scale));
    const visY0 = Math.max(0, -view.panY / (BASE_PX_PER_MM * view.scale));
    const visX1 = Math.min(currentPage.width_mm, (sw - view.panX) / (BASE_PX_PER_MM * view.scale));
    const visY1 = Math.min(currentPage.height_mm, (sh - view.panY) / (BASE_PX_PER_MM * view.scale));
    if (visX1 - visX0 <= 0.2 || visY1 - visY0 <= 0.2) return null;

    const maxTx = Math.max(0, Math.floor((currentPage.width_mm - 1e-6) / WORLD_TILE_MM));
    const maxTy = Math.max(0, Math.floor((currentPage.height_mm - 1e-6) / WORLD_TILE_MM));
    const tx0 = clamp(Math.floor(visX0 / WORLD_TILE_MM), 0, maxTx);
    const ty0 = clamp(Math.floor(visY0 / WORLD_TILE_MM), 0, maxTy);
    const tx1 = clamp(Math.floor(Math.max(visX1 - 1e-6, visX0) / WORLD_TILE_MM), tx0, maxTx);
    const ty1 = clamp(Math.floor(Math.max(visY1 - 1e-6, visY0) / WORLD_TILE_MM), ty0, maxTy);
    const numTiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);

    const hasSpotInks = job.inks.some((i) => i.kind === "spot");
    const exactLimit = hasSpotInks ? 16 : 49;
    let isOverview = numTiles > exactLimit;

    // 元データモードで事前分版ベース画像（最大4200px・AA4）が画面実ピクセル以上の密度なら広域ベースをそのまま使う
    if (!isOverview && previewMode === "before") {
      const baseSize = job.base_plate_sizes?.[String(pageIdx)];
      const dpr = Math.min(2.0, window.devicePixelRatio || 1);
      const dispW = currentPage.width_mm * BASE_PX_PER_MM * view.scale * dpr;
      const dispH = currentPage.height_mm * BASE_PX_PER_MM * view.scale * dpr;
      if (baseSize && baseSize[0] >= dispW * 1.15 && baseSize[1] >= dispH * 1.15) {
        isOverview = true;
      }
    }

    return {
      tx0,
      ty0,
      tx1,
      ty1,
      numTiles,
      isOverview,
      gridKey: isOverview ? "overview" : `${tx0}_${ty0}_${tx1}_${ty1}`,
    };
  }, [job, currentPage, pageIdx, view, previewMode]);

  const simConfigKey = useMemo(() => {
    const negStr = pageNegBoxes.map((b) => b.map((n) => n.toFixed(2)).join(":")).join("|");
    return [
      simParams.min_line_v_mm,
      simParams.min_line_h_mm,
      simParams.min_knockout_v_mm,
      simParams.min_knockout_h_mm,
      simParams.gain_v_mm,
      simParams.gain_h_mm,
      simParams.bleed_strength,
      simPlateKey,
      negStr,
    ].join("#");
  }, [simParams, simPlateKey, pageNegBoxes]);

  const activePlateKey = useMemo(
    () => (activePlateList === null ? "__ALL__" : activePlateList.join("\u0001")),
    [activePlateList]
  );

  const diffConfigKey = useMemo(
    () => `${simConfigKey}@${activePlateKey}@${plateMono ? "M" : "C"}`,
    [simConfigKey, activePlateKey, plateMono]
  );

  // 元データ表示中は印刷条件変更で不要な再取得を起こさないための依存分離
  const effectiveSimKey = previewMode === "before" ? "" : simConfigKey;
  const effectiveDiffKey =
    previewMode === "diff" || (previewMode === "split" && splitRightMode === "diff")
      ? diffConfigKey
      : "";

  const simParamsRef = useRef(simParams);
  simParamsRef.current = simParams;
  const simPlateListRef = useRef(simPlateList);
  simPlateListRef.current = simPlateList;
  const activePlateListRef = useRef(activePlateList);
  activePlateListRef.current = activePlateList;
  const pageNegBoxesRef = useRef(pageNegBoxes);
  pageNegBoxesRef.current = pageNegBoxes;
  const tileGridViewRef = useRef(tileGridView);
  tileGridViewRef.current = tileGridView;
  const simConfigKeyRef = useRef(simConfigKey);
  simConfigKeyRef.current = simConfigKey;
  const diffConfigKeyRef = useRef(diffConfigKey);
  diffConfigKeyRef.current = diffConfigKey;

  const gridKey = tileGridView?.gridKey ?? "";

  useEffect(() => {
    setIsOverviewSim(tileGridView?.isOverview ?? true);
  }, [tileGridView?.isOverview]);

  // 固定 24mm ワールドタイルキャッシュ取得（未キャッシュの新規タイルだけを取得・既存領域の拡大縮小/移動は 0ms 通信ゼロ！）
  useEffect(() => {
    const gv = tileGridViewRef.current;
    if (!job || !currentPage || !gv || gv.isOverview || isPanning) {
      if (gv?.isOverview) {
        setTileLoading(false);
        setShowTileToast(false);
        setTileProgress({ percent: 100, stage: "done" });
      }
      return;
    }

    const needBefore = previewMode === "before" || previewMode === "split";
    const needAfter =
      previewMode === "after" || (previewMode === "split" && splitRightMode === "after");
    const needDiff =
      previewMode === "diff" || (previewMode === "split" && splitRightMode === "diff");
    const curSimPlates = simPlateListRef.current;
    const simSet = new Set(curSimPlates);
    const monoFlag = plateMono;

    const visibleKeys: string[] = [];
    const missingKeys: string[] = [];
    const now = Date.now();
    const cache = worldTilesRef.current;

    const curSimKey = simConfigKeyRef.current;
    const curDiffKey = diffConfigKeyRef.current;

    for (let ty = gv.ty0; ty <= gv.ty1; ty++) {
      for (let tx = gv.tx0; tx <= gv.tx1; tx++) {
        const k = `${tx}_${ty}`;
        visibleKeys.push(k);
        const existing = cache.get(k);
        if (!existing) {
          missingKeys.push(k);
          continue;
        }
        existing.lastUsed = now;
        const bMap = monoFlag ? existing.beforeMono : existing.beforeColor;
        const aMap = monoFlag ? existing.afterMono : existing.afterColor;
        let tileMissing = false;

        if (needBefore) {
          for (const pname of existing.activePlates) {
            if (!bMap[pname]) {
              tileMissing = true;
              break;
            }
          }
        }
        if (!tileMissing && needAfter) {
          const afterKeyMatch = existing.afterKey === curSimKey;
          for (const pname of existing.activePlates) {
            if (simSet.has(pname)) {
              if (!afterKeyMatch || !aMap[pname]) {
                tileMissing = true;
                break;
              }
            } else if (!bMap[pname]) {
              tileMissing = true;
              break;
            }
          }
        }
        if (!tileMissing && needDiff) {
          if (existing.diffKey !== curDiffKey || !existing.diffUrl) {
            tileMissing = true;
          }
        }
        if (tileMissing) {
          missingKeys.push(k);
        }
      }
    }

    // 全表示タイルがブラウザキャッシュに揃っている場合は通信ゼロ・再計算ゼロで即終了！
    if (missingKeys.length === 0) {
      setTileLoading(false);
      setShowTileToast(false);
      setTileProgress({ percent: 100, stage: "done" });
      return;
    }

    let cancelled = false;
    const ac = new AbortController();
    let pollTimer: number | null = null;
    let toastTimer: number | null = null;

    const debounceTimer = window.setTimeout(async () => {
      if (cancelled) return;
      const curParams = simParamsRef.current;
      const curNegBoxes = pageNegBoxesRef.current;
      const curActivePlates = activePlateListRef.current;
      const prepMode: "before" | "after" | "diff" = needDiff ? "diff" : needAfter ? "after" : "before";

      setTileLoading(true);
      setTileProgress({ percent: 10, stage: "prepare" });
      // 高速キャッシュヒット（~50ms）では邪魔なポップアップを出さず、280ms 超の計算時だけ進捗トーストを表示
      toastTimer = window.setTimeout(() => {
        if (!cancelled) setShowTileToast(true);
      }, 280);

      pollTimer = window.setInterval(async () => {
        if (cancelled) return;
        try {
          const prog = await fetchJobProgress(job.job_id);
          if (cancelled) return;
          if (prog.tile.running) {
            setTileProgress((prev) => ({
              percent: Math.max(prev.percent, Math.min(84, prog.tile.percent)),
              stage: prog.tile.stage || prev.stage,
            }));
          }
        } catch {
          // ignore
        }
      }, 180);

      const createdUrls: string[] = [];
      const fetchBlobUrl = async (url: string): Promise<string> => {
        const resp = await fetch(url, { signal: ac.signal });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const blob = await resp.blob();
        const u = URL.createObjectURL(blob);
        createdUrls.push(u);
        return u;
      };

      try {
        const prep = await prepareWorldTiles(
          job.job_id,
          pageIdx,
          missingKeys,
          curParams,
          curNegBoxes,
          { mode: prepMode, simPlates: curSimPlates },
          ac.signal
        );
        if (pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
        if (cancelled) return;
        setTileProgress({ percent: 85, stage: "render" });

        // 不足している版画像だけを並列取得（キャッシュ済みの Before や非シミュ版は再取得しない）
        const tasks: Promise<void>[] = [];
        let totalTasks = 0;
        let doneTasks = 0;

        const tileUpdates: {
          key: string;
          meta: { tx: number; ty: number; x0: number; y0: number; x1: number; y1: number; active_plates: string[] };
          newBefore: Record<string, string>;
          newAfter: Record<string, string>;
          newDiff?: string;
        }[] = [];

        for (const k of missingKeys) {
          const meta = prep.tiles[k];
          if (!meta) continue;
          const existing = cache.get(k);
          const bExisting = existing ? (monoFlag ? existing.beforeMono : existing.beforeColor) : {};
          const aExisting =
            existing && existing.afterKey === curSimKey
              ? monoFlag
                ? existing.afterMono
                : existing.afterColor
              : {};

          const upd = {
            key: k,
            meta,
            newBefore: {} as Record<string, string>,
            newAfter: {} as Record<string, string>,
            newDiff: undefined as string | undefined,
          };
          tileUpdates.push(upd);

          for (const pname of meta.active_plates) {
            const isSim = simSet.has(pname);
            const wantBefore = (needBefore || (needAfter && !isSim)) && !bExisting[pname];
            const wantAfter = needAfter && isSim && !aExisting[pname];
            if (wantBefore) totalTasks += 1;
            if (wantAfter) totalTasks += 1;
          }
          if (needDiff && (!existing || existing.diffKey !== curDiffKey || !existing.diffUrl)) {
            totalTasks += 1;
          }
        }

        const markDone = () => {
          if (cancelled || totalTasks <= 0) return;
          doneTasks += 1;
          const pct = Math.min(99, 85 + Math.round((doneTasks / totalTasks) * 14));
          setTileProgress({ percent: pct, stage: "render" });
        };

        for (const upd of tileUpdates) {
          const { tx, ty, active_plates } = upd.meta;
          const existing = cache.get(upd.key);
          const bExisting = existing ? (monoFlag ? existing.beforeMono : existing.beforeColor) : {};
          const aExisting =
            existing && existing.afterKey === curSimKey
              ? monoFlag
                ? existing.afterMono
                : existing.afterColor
              : {};

          for (const pname of active_plates) {
            const isSim = simSet.has(pname);
            const wantBefore = (needBefore || (needAfter && !isSim)) && !bExisting[pname];
            const wantAfter = needAfter && isSim && !aExisting[pname];

            if (wantBefore) {
              const uB = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "before", curParams, curNegBoxes, {
                plates: [pname],
                simPlates: curSimPlates,
                mono: monoFlag,
                maxPx: 1536,
              });
              tasks.push(
                fetchBlobUrl(uB).then((blobUrl) => {
                  upd.newBefore[pname] = blobUrl;
                  markDone();
                })
              );
            }
            if (wantAfter) {
              const uA = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "after", curParams, curNegBoxes, {
                plates: [pname],
                simPlates: curSimPlates,
                mono: monoFlag,
                maxPx: 1536,
              });
              tasks.push(
                fetchBlobUrl(uA).then((blobUrl) => {
                  upd.newAfter[pname] = blobUrl;
                  markDone();
                })
              );
            }
          }

          if (needDiff && (!existing || existing.diffKey !== curDiffKey || !existing.diffUrl)) {
            const uD = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "diff", curParams, curNegBoxes, {
              plates: curActivePlates,
              simPlates: curSimPlates,
              mono: monoFlag,
              maxPx: 1536,
            });
            tasks.push(
              fetchBlobUrl(uD).then((blobUrl) => {
                upd.newDiff = blobUrl;
                markDone();
              })
            );
          }
        }

        await Promise.all(tasks);
        if (cancelled) {
          for (const u of createdUrls) URL.revokeObjectURL(u);
          return;
        }

        const commitTs = Date.now();
        for (const upd of tileUpdates) {
          const prev = cache.get(upd.key);
          const tile: CachedWorldTile = prev
            ? {
                ...prev,
                activePlates: upd.meta.active_plates,
                beforeColor: { ...prev.beforeColor },
                beforeMono: { ...prev.beforeMono },
                afterColor: prev.afterKey === curSimKey ? { ...prev.afterColor } : {},
                afterMono: prev.afterKey === curSimKey ? { ...prev.afterMono } : {},
                lastUsed: commitTs,
              }
            : {
                key: upd.key,
                tx: upd.meta.tx,
                ty: upd.meta.ty,
                x0: upd.meta.x0,
                y0: upd.meta.y0,
                x1: upd.meta.x1,
                y1: upd.meta.y1,
                activePlates: upd.meta.active_plates,
                beforeColor: {},
                beforeMono: {},
                afterKey: "",
                afterColor: {},
                afterMono: {},
                diffKey: "",
                lastUsed: commitTs,
              };

          // 旧条件の After URL を安全に解放
          if (prev && prev.afterKey && prev.afterKey !== curSimKey && needAfter) {
            const oldAfter = [
              ...Object.values(prev.afterColor),
              ...Object.values(prev.afterMono),
            ];
            window.setTimeout(() => {
              for (const u of oldAfter) URL.revokeObjectURL(u);
            }, 500);
          }

          if (monoFlag) {
            Object.assign(tile.beforeMono, upd.newBefore);
            if (needAfter) {
              Object.assign(tile.afterMono, upd.newAfter);
              tile.afterKey = curSimKey;
            }
          } else {
            Object.assign(tile.beforeColor, upd.newBefore);
            if (needAfter) {
              Object.assign(tile.afterColor, upd.newAfter);
              tile.afterKey = curSimKey;
            }
          }

          if (upd.newDiff) {
            const oldDiff = prev?.diffUrl;
            tile.diffUrl = upd.newDiff;
            tile.diffKey = curDiffKey;
            if (oldDiff && oldDiff !== upd.newDiff) {
              window.setTimeout(() => URL.revokeObjectURL(oldDiff), 500);
            }
          }

          cache.set(upd.key, tile);
        }

        // LRU 上限（64 タイル ≒ 192×192mm）を超えた古いタイルだけ解放
        if (cache.size > MAX_BROWSER_WORLD_TILES) {
          const visSet = new Set(visibleKeys);
          const evictable = Array.from(cache.values())
            .filter((t) => !visSet.has(t.key))
            .sort((a, b) => a.lastUsed - b.lastUsed);
          let toDrop = cache.size - MAX_BROWSER_WORLD_TILES;
          for (const old of evictable) {
            if (toDrop <= 0) break;
            cache.delete(old.key);
            window.setTimeout(() => revokeWorldTileUrls(old), 500);
            toDrop -= 1;
          }
        }

        setWorldTilesVer((v) => v + 1);
        setTileProgress({ percent: 100, stage: "done" });
        setTileLoading(false);
        setShowTileToast(false);
      } catch {
        for (const u of createdUrls) URL.revokeObjectURL(u);
        if (!cancelled) {
          setTileLoading(false);
          setShowTileToast(false);
          setTileProgress({ percent: 100, stage: "done" });
        }
      } finally {
        if (pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
        if (toastTimer !== null) {
          window.clearTimeout(toastTimer);
          toastTimer = null;
        }
      }
    }, 120);

    return () => {
      cancelled = true;
      ac.abort();
      window.clearTimeout(debounceTimer);
      if (pollTimer !== null) window.clearInterval(pollTimer);
      if (toastTimer !== null) window.clearTimeout(toastTimer);
    };
  }, [
    job,
    currentPage,
    pageIdx,
    gridKey,
    isPanning,
    previewMode,
    splitRightMode,
    plateMono,
    effectiveSimKey,
    effectiveDiffKey,
  ]);

  // DOM 描画対象は現在表示範囲 ±1 タイル以内のキャッシュ済みタイルのみ（軽量60fps）
  const renderedWorldTiles = useMemo(() => {
    void worldTilesVer;
    if (!tileGridView || tileGridView.isOverview) return [];
    const list: CachedWorldTile[] = [];
    for (const tile of worldTilesRef.current.values()) {
      if (
        tile.tx >= tileGridView.tx0 - 1 &&
        tile.tx <= tileGridView.tx1 + 1 &&
        tile.ty >= tileGridView.ty0 - 1 &&
        tile.ty <= tileGridView.ty1 + 1
      ) {
        list.push(tile);
      }
    }
    return list;
  }, [tileGridView, worldTilesVer]);

  const simPlateSet = useMemo(() => new Set(simPlateList), [simPlateList]);

  const docW = currentPage ? currentPage.width_mm * BASE_PX_PER_MM : 0;
  const docH = currentPage ? currentPage.height_mm * BASE_PX_PER_MM : 0;

  const updateParam = (key: keyof SimParams, value: number) => {
    setSimParams((prev) => ({ ...prev, [key]: Number.isFinite(value) ? value : 0 }));
    setCheckProgress((prev) => (prev.completed ? { ...prev, completed: false } : prev));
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
        if (idx >= 0 && idx < job.inks.length) {
          soloPlate(job.inks[idx].name);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [rulerMode, drawNegMode, job, enableAllPlates, soloPlate]);

  const formatMm = (v: number): string => (v < 1.0 ? v.toFixed(3) : v.toFixed(2));

  const rulerStats = useMemo(() => {
    if (!rulerLine || rulerLine.page !== pageIdx) return null;
    const dx = Math.abs(rulerLine.x2 - rulerLine.x1);
    const dy = Math.abs(rulerLine.y2 - rulerLine.y1);
    const dist = Math.hypot(dx, dy);
    return { dist, dx, dy };
  }, [rulerLine, pageIdx]);

  return (
    <div className="app-shell">
      {/* 左サイドパネル: アップロード & 印刷条件プリセット & パラメータ */}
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
                onClick={() => handleChangeLang(code)}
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
            if (f) handleFile(f);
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
                  if (f) handleFile(f);
                  e.target.value = "";
                }}
              />
            </label>
            <button className="btn btn-secondary" onClick={handleSample} disabled={busy}>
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
            onChange={(e) => handlePresetChange(e.target.value)}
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
            <button className="btn btn-sm" onClick={handleSaveExistingPreset} disabled={!currentPreset}>
              {t.overwriteSave}
            </button>
            <button className="btn btn-sm" onClick={() => setShowNewPresetInput((v) => !v)}>
              {t.addNew}
            </button>
            <button className="btn btn-sm" onClick={handleDeletePreset} disabled={!currentPreset}>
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
              <button className="btn btn-primary btn-sm" onClick={handleCreatePreset}>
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
                    onChange={(e) => updateParam("min_line_v_mm", parseFloat(e.target.value))}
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
                    onChange={(e) => updateParam("min_line_h_mm", parseFloat(e.target.value))}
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
                    onChange={(e) => updateParam("min_knockout_v_mm", parseFloat(e.target.value))}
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
                    onChange={(e) => updateParam("min_knockout_h_mm", parseFloat(e.target.value))}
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
                    onChange={(e) => updateParam("gain_v_mm", parseFloat(e.target.value))}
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
                    onChange={(e) => updateParam("gain_h_mm", parseFloat(e.target.value))}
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
                onChange={(e) => updateParam("bleed_strength", parseFloat(e.target.value))}
                className="bleed-slider"
              />
            </div>
          </div>
        </section>

        {/* 白抜き（ネガ）領域指定 */}
        <section className="section">
          <div className="section-header">
            <h2>{t.negSection(pageNegRegions.length)}</h2>
            <button
              className={`btn btn-sm ${drawNegMode ? "btn-primary" : ""}`}
              disabled={!job}
              onClick={() => {
                setDrawNegMode((v) => {
                  const next = !v;
                  if (next) setRulerMode(false);
                  return next;
                });
              }}
            >
              {drawNegMode ? t.negEndMode : t.negAddBox}
            </button>
          </div>
          {drawNegMode && <div className="neg-hint">{t.negHint}</div>}
          {pageNegRegions.length === 0 ? (
            <div className="muted-sm">{t.negNone}</div>
          ) : (
            <ul className="neg-list">
              {pageNegRegions.map((r, idx) => (
                <li key={r.id} className="neg-item">
                  <button className="neg-focus-btn" onClick={() => focusBox(r.bbox)}>
                    {t.negLabel(idx + 1)} ({(r.bbox[2] - r.bbox[0]).toFixed(1)}×
                    {(r.bbox[3] - r.bbox[1]).toFixed(1)}mm)
                  </button>
                  <button
                    className="btn btn-sm"
                    onClick={() =>
                      setNegativeRegions((prev) => prev.filter((item) => item.id !== r.id))
                    }
                  >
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
              {t.simTargetCount(simPlateList.length, job.inks.length)}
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
              <button className="btn btn-danger btn-block" onClick={handleCancelChecks}>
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
                onClick={handleRunSimulation}
              >
                {t.runBtn}
              </button>
            </>
          )}
        </div>
      </aside>

      {/* 中央プレビュー */}
      <main className="preview-area">
        <header className="toolbar">
          <div className="tool-group">
            <button className="btn btn-sm" onClick={() => zoomByFactor(1 / 1.35)} disabled={!job}>
              −
            </button>
            <span className="zoom-val">{Math.round(view.scale * 100)}%</span>
            <button className="btn btn-sm" onClick={() => zoomByFactor(1.35)} disabled={!job}>
              ＋
            </button>
            <button className="btn btn-sm" onClick={() => fitToStage(null, true)} disabled={!job}>
              {t.fitView}
            </button>
            <button
              className={`btn btn-sm ${rulerMode ? "btn-ruler-active" : ""}`}
              disabled={!job}
              title={t.rulerHint}
              onClick={() => {
                setRulerMode((v) => {
                  const next = !v;
                  if (next) setDrawNegMode(false);
                  return next;
                });
              }}
            >
              📏 {t.rulerBtn}
            </button>
            {rulerStats && (
              <button
                className="btn btn-sm"
                onClick={() => setRulerLine(null)}
              >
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
                onClick={() => setPreviewMode(m)}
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
                onClick={() => setSplitRightMode("after")}
              >
                {t.splitAfterShort}
              </button>
              <button
                className={`btn btn-sm ${splitRightMode === "diff" ? "btn-primary" : ""}`}
                onClick={() => setSplitRightMode("diff")}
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

          {job && (
            tileLoading ? (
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
            )
          )}

          {job && job.pages.length > 1 && (
            <div className="tool-group">
              <span>{t.pageLabel}</span>
              {job.pages.map((p) => (
                <button
                  key={p.index}
                  className={`btn btn-sm ${p.index === pageIdx ? "btn-primary" : ""}`}
                  onClick={() => setPageIdx(p.index)}
                >
                  {p.index + 1}
                </button>
              ))}
            </div>
          )}
        </header>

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
              {/* 1) 元データ（Before）レイヤー: 広域ベース＋キャッシュ済み 24mm 2400dpi ワールドタイル */}
              {(previewMode === "before" || previewMode === "split") && (
                <div
                  className={`canvas-wrap ${animateView ? "smooth-transform" : ""}`}
                  style={{
                    width: docW,
                    height: docH,
                    transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
                  }}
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

              {/* 2) 印刷シミュレーション（After）レイヤー: 広域シミュベース＋24mm 2400dpi キャッシュタイル */}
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
                    style={{
                      width: docW,
                      height: docH,
                      transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
                    }}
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

              {/* 3) 差分（青=欠落/赤=潰れ）レイヤー: 広域ベース＋24mm 2400dpi キャッシュタイル */}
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
                    style={{
                      width: docW,
                      height: docH,
                      transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
                    }}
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

              {/* 指摘枠・白抜き領域オーバーレイ（常に最前面に鮮明表示） */}
              <div
                className={`overlay-wrap ${animateView ? "smooth-transform" : ""}`}
                style={{
                  width: docW,
                  height: docH,
                  transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
                }}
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

                  {/* 定規ツール（mm 実寸計測ライン＆数値ラベル） */}
                  {rulerLine && rulerLine.page === pageIdx && rulerStats && (() => {
                    const { x1, y1, x2, y2 } = rulerLine;
                    const inv = 1 / (BASE_PX_PER_MM * view.scale); // 1 スクリーン px あたりの mm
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
                        {/* 見やすい黒縁＋鮮やかな黄色ライン */}
                        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#0f172a" strokeWidth={outlineSw} />
                        <line x1={x1} y1={y1} x2={x2} y2={y2} stroke="#facc15" strokeWidth={sw} />
                        {/* 始点・終点の端バー */}
                        <line
                          x1={x1 - nx * tickLen}
                          y1={y1 - ny * tickLen}
                          x2={x1 + nx * tickLen}
                          y2={y1 + ny * tickLen}
                          stroke="#0f172a"
                          strokeWidth={outlineSw}
                        />
                        <line
                          x1={x1 - nx * tickLen}
                          y1={y1 - ny * tickLen}
                          x2={x1 + nx * tickLen}
                          y2={y1 + ny * tickLen}
                          stroke="#facc15"
                          strokeWidth={sw}
                        />
                        <line
                          x1={x2 - nx * tickLen}
                          y1={y2 - ny * tickLen}
                          x2={x2 + nx * tickLen}
                          y2={y2 + ny * tickLen}
                          stroke="#0f172a"
                          strokeWidth={outlineSw}
                        />
                        <line
                          x1={x2 - nx * tickLen}
                          y1={y2 - ny * tickLen}
                          x2={x2 + nx * tickLen}
                          y2={y2 + ny * tickLen}
                          stroke="#facc15"
                          strokeWidth={sw}
                        />
                        {/* 実寸ラベル */}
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
                        <text
                          x={mx}
                          y={labelY + fontSize * 0.35}
                          textAnchor="middle"
                          fontSize={fontSize}
                          fill="#fef08a"
                          fontWeight="bold"
                        >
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
                        <text
                          x={x0}
                          y={y0 + badgeR * 0.36}
                          textAnchor="middle"
                          fontSize={badgeR * 1.1}
                          fill="#fff"
                          fontWeight="bold"
                        >
                          {idx + 1}
                        </text>
                      </g>
                    );
                  })}
                </svg>
              </div>

              {/* Before / After 縦分割比較スライダーハンドル */}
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
                📏{" "}
                {t.rulerReadout(
                  formatMm(rulerStats.dist),
                  formatMm(rulerStats.dx),
                  formatMm(rulerStats.dy)
                )}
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

      {/* 右サイドパネル: Photoshop風チャンネルパネル・データ情報・フィルタ・検出結果一覧 */}
      <aside className="panel panel-right">
        {job && job.inks.length > 0 && (
          <section className="section ps-channels-section">
            <div className="section-header">
              <h2>{t.channelsTitle}</h2>
              <div className="mode-tabs color-mono-switch">
                <button
                  className={`mode-tab ${!plateMono ? "active" : ""}`}
                  onClick={() => setPlateMono(false)}
                >
                  {t.plateColorMode}
                </button>
                <button
                  className={`mode-tab ${plateMono ? "active" : ""}`}
                  onClick={() => setPlateMono(true)}
                >
                  {t.plateMonoMode}
                </button>
              </div>
            </div>

            <div className="ps-channel-list">
              {/* 列見出し: 表示 / 版名 / シミュ対象 */}
              <div className="ps-channel-head">
                <span className="ps-head-eye">{t.channelsColView}</span>
                <span className="ps-head-name">{t.channelsColName}</span>
                <span className="ps-head-sim">{t.channelsColSim}</span>
              </div>

              {/* 最上段: 合成（全版）行 — Photoshop の CMYK 合成チャンネル相当 */}
              <div
                className={`ps-channel-row ps-composite-row ${activePlateList === null ? "selected" : ""}`}
              >
                <button
                  className={`ps-eye-btn ${activePlateList === null ? "on" : ""}`}
                  onClick={enableAllPlates}
                  title={t.channelsComposite}
                >
                  {activePlateList === null ? "👁" : ""}
                </button>
                <button className="ps-row-main" onClick={enableAllPlates}>
                  <span className="ps-swatch ps-swatch-composite" />
                  <span className="ps-ch-name">{t.channelsComposite}</span>
                  <span className="ps-key-hint">2</span>
                </button>
                <label className="ps-sim-cell" title={t.channelsSimAllTip}>
                  <input
                    type="checkbox"
                    checked={job.inks.length > 0 && simPlateList.length === job.inks.length}
                    onChange={toggleAllSimPlates}
                    aria-label={t.channelsSimAllTip}
                  />
                </label>
              </div>

              {/* 各版チャンネル行（CMYK + 特色） */}
              {job.inks.map((ink, idx) => {
                const isOn = enabledPlates[ink.name] !== false;
                const isSim = simPlates[ink.name] === true;
                const isSolo =
                  activePlateList !== null &&
                  activePlateList.length === 1 &&
                  activePlateList[0] === ink.name;
                const [r, g, b] = ink.display_rgb;
                const keyNum = idx < 7 ? String(idx + 3) : null;
                return (
                  <div
                    key={ink.name}
                    className={`ps-channel-row ${isSolo ? "selected" : ""} ${isOn ? "visible" : "hidden"} ${isSim ? "sim-target" : ""}`}
                  >
                    <button
                      className={`ps-eye-btn ${isOn ? "on" : ""}`}
                      onClick={() => togglePlate(ink.name)}
                      aria-label={`Toggle ${ink.name}`}
                    >
                      {isOn ? "👁" : ""}
                    </button>
                    <button
                      className="ps-row-main"
                      title={t.plateSoloTip}
                      onClick={() => soloPlate(ink.name)}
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
                    <label className="ps-sim-cell" title={t.channelsSimTip}>
                      <input
                        type="checkbox"
                        checked={isSim}
                        onChange={() => toggleSimPlate(ink.name)}
                        aria-label={`Simulate ${ink.name}`}
                      />
                    </label>
                  </div>
                );
              })}
            </div>
            <div className="ps-channels-hint">{t.channelsHint}</div>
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
              onChange={(e) => setVisibleSeverities((s) => ({ ...s, NG: e.target.checked }))}
            />
            <span className="dot" style={{ background: "#ef4444" }} />
            <span>{t.filterNg(ngCount)}</span>
          </label>
          <label className="overlay-toggle">
            <input
              type="checkbox"
              checked={visibleSeverities.WARN}
              onChange={(e) => setVisibleSeverities((s) => ({ ...s, WARN: e.target.checked }))}
            />
            <span className="dot" style={{ background: "#f59e0b" }} />
            <span>{t.filterWarn(warnCount)}</span>
          </label>
        </section>

        <section className="section findings-section">
          <div className="section-header">
            <h2>{t.findingsSection(findings.length)}</h2>
            {job && (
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
              <button className="btn btn-sm" onClick={() => stepFinding(-1)}>
                {t.prevFinding}
              </button>
              <button className="btn btn-sm" onClick={() => stepFinding(1)}>
                {t.nextFinding}
              </button>
            </div>
          )}
          {findings.length === 0 ? (
            <div className="empty-findings">
              {job ? t.emptyFindingsLoaded : t.emptyFindingsIdle}
            </div>
          ) : (
            <ul className="findings-list">
              {findings.map((f, idx) => {
                const color = f.severity === "NG" ? "#ef4444" : "#f59e0b";
                const active = f.id === selectedFindingId;
                const loc = localizeFinding(f, lang);
                return (
                  <li
                    key={f.id}
                    className={`finding-card ${active ? "active" : ""}`}
                    style={{ borderLeftColor: color }}
                    onClick={() => focusFinding(f)}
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
    </div>
  );
}
