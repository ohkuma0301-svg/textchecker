import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ApiError,
  buildRenderUrl,
  buildSimCropUrl,
  cancelChecks,
  deletePreset,
  fetchPresets,
  loadSampleJob,
  runPrintSim,
  savePreset,
  uploadFile,
} from "./api";
import type {
  Finding,
  JobSummary,
  NegativeRegion,
  PreviewMode,
  PrintPreset,
  SimParams,
} from "./types";

const SEVERITY_LABEL: Record<Finding["severity"], string> = {
  NG: "NG",
  WARN: "予兆",
  REVIEW: "要確認",
  INFO: "情報",
};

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

interface TileBox {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  beforeUrl?: string;
  simUrl?: string;
}

export function App() {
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

  // 白抜き（ネガ）領域指定
  const [negativeRegions, setNegativeRegions] = useState<NegativeRegion[]>([]);
  const [drawNegMode, setDrawNegMode] = useState(false);
  const [draftNegBox, setDraftNegBox] = useState<[number, number, number, number] | null>(null);
  const negDragStartRef = useRef<{ xMm: number; yMm: number } | null>(null);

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

  // 1500%+ 鮮明タイル（非スケール独立レイヤーで描画）
  const [tile, setTile] = useState<TileBox | null>(null);
  const [tileLoading, setTileLoading] = useState(false);
  const [isOverviewSim, setIsOverviewSim] = useState(false);

  const [uploadError, setUploadError] = useState<string | null>(null);
  const [statusNote, setStatusNote] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [checking, setChecking] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);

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
      setUploadError(null);
      setStatusNote(null);
      setTile(null);
      if (summary.pages[0]) {
        window.requestAnimationFrame(() => fitToStage(summary.pages[0], false));
      }
    },
    [fitToStage]
  );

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
      setStatusNote(`プリセット「${saved.name}」を更新しました。`);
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
        description: "カスタム印刷条件",
        params: simParams,
      });
      setPresets((prev) => [...prev, saved]);
      setSelectedPresetId(saved.id);
      setNewPresetName("");
      setShowNewPresetInput(false);
      setStatusNote(`プリセット「${saved.name}」を追加しました。`);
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
      setStatusNote(
        currentPreset.builtin
          ? `「${currentPreset.name}」を初期値へ戻しました。`
          : `プリセット「${currentPreset.name}」を削除しました。`
      );
    } catch (e) {
      setUploadError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleRunSimulation = useCallback(async () => {
    if (!job) return;
    setChecking(true);
    setUploadError(null);
    setStatusNote(null);
    const ac = new AbortController();
    abortRef.current = ac;
    try {
      const res = await runPrintSim(job.job_id, simParams, negativeRegions, ac.signal);
      if (res.cancelled) {
        setStatusNote("シミュレーションをキャンセルしました。");
      } else {
        setFindings(res.findings);
        setSelectedFindingId(null);
        const ngCount = res.findings.filter((f) => f.severity === "NG").length;
        const warnCount = res.findings.filter((f) => f.severity === "WARN").length;
        setStatusNote(
          res.findings.length === 0
            ? "問題箇所は検出されませんでした（印刷可能）。"
            : `検出完了: NG ${ngCount}件 / 予兆 ${warnCount}件`
        );
        // 結果を見やすいよう、元データ表示中なら自動で比較スライダーへ切替
        setPreviewMode((m) => (m === "before" ? "split" : m));
      }
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") {
        setStatusNote("シミュレーションをキャンセルしました。");
      } else {
        setUploadError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      abortRef.current = null;
      setChecking(false);
    }
  }, [job, simParams, negativeRegions]);

  const handleCancelChecks = useCallback(async () => {
    if (!job) return;
    setStatusNote("キャンセルしています...");
    abortRef.current?.abort();
    await cancelChecks(job.job_id);
  }, [job]);

  const renderUrl = useMemo(() => {
    if (!job) return null;
    return buildRenderUrl(job.job_id, pageIdx, 150);
  }, [job, pageIdx]);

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
      const boxW = Math.max(x1 - x0, 4.0) * 3.0;
      const boxH = Math.max(y1 - y0, 4.0) * 3.0;

      const targetScale = clamp(
        Math.min(sw / (boxW * BASE_PX_PER_MM), sh / (boxH * BASE_PX_PER_MM)),
        MIN_SCALE,
        MAX_SCALE
      );
      const targetPanX = sw * 0.5 - cx * BASE_PX_PER_MM * targetScale;
      const targetPanY = sh * 0.5 - cy * BASE_PX_PER_MM * targetScale;

      setAnimateView(true);
      setView({ scale: targetScale, panX: targetPanX, panY: targetPanY });
    },
    [job, pageIdx]
  );

  const focusBox = useCallback(
    (bbox: [number, number, number, number]) => {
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
    },
    []
  );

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

    // 白抜き枠ドラッグ指定モード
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

  // オンデマンド高精細タイル取得（1500%+ 鮮明表示 & リアルタイム物理シミュレーション表示）
  useEffect(() => {
    if (!job || !currentPage || !stageRef.current) {
      setTile(null);
      return;
    }
    const sw = stageRef.current.clientWidth;
    const sh = stageRef.current.clientHeight;
    if (sw <= 0 || sh <= 0) return;

    const visX0 = Math.max(0, -view.panX / (BASE_PX_PER_MM * view.scale));
    const visY0 = Math.max(0, -view.panY / (BASE_PX_PER_MM * view.scale));
    const visX1 = Math.min(currentPage.width_mm, (sw - view.panX) / (BASE_PX_PER_MM * view.scale));
    const visY1 = Math.min(currentPage.height_mm, (sh - view.panY) / (BASE_PX_PER_MM * view.scale));

    const visW = visX1 - visX0;
    const visH = visY1 - visY0;
    if (visW <= 0.2 || visH <= 0.2) {
      setTile(null);
      return;
    }

    // 24mm ワールドタイル数（49タイル以下なら完全固定 2400 dpi 精密シミュレーション）
    const tx0 = Math.floor(visX0 / 24.0);
    const ty0 = Math.floor(visY0 / 24.0);
    const tx1 = Math.floor(Math.max(visX1 - 1e-6, visX0) / 24.0);
    const ty1 = Math.floor(Math.max(visY1 - 1e-6, visY0) / 24.0);
    setIsOverviewSim((tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 49);

    // 「元データ」モードで全体表示に近いときはベース画像だけで十分
    if (
      previewMode === "before" &&
      visW > currentPage.width_mm * 0.9 &&
      visH > currentPage.height_mm * 0.9
    ) {
      setTile(null);
      return;
    }

    let cancelled = false;
    const delayMs = previewMode === "before" ? 140 : 220;
    const timer = window.setTimeout(() => {
      const padX = visW * 0.05;
      const padY = visH * 0.05;
      const box = {
        x0: Math.max(0, visX0 - padX),
        y0: Math.max(0, visY0 - padY),
        x1: Math.min(currentPage.width_mm, visX1 + padX),
        y1: Math.min(currentPage.height_mm, visY1 + padY),
      };
      const dpr = Math.min(2.0, window.devicePixelRatio || 1);
      const reqMaxPx = clamp(Math.round(Math.max(sw, sh) * dpr * 1.05), 1000, 2200);

      const loadImg = (url: string) =>
        new Promise<string>((resolve, reject) => {
          const img = new Image();
          img.onload = () => resolve(url);
          img.onerror = reject;
          img.src = url;
        });

      setTileLoading(true);
      if (previewMode === "before") {
        const u = buildSimCropUrl(job.job_id, pageIdx, box, "before", simParams, pageNegBoxes, reqMaxPx);
        loadImg(u)
          .then((loaded) => {
            if (!cancelled) setTile({ ...box, beforeUrl: loaded });
          })
          .catch(() => {})
          .finally(() => {
            if (!cancelled) setTileLoading(false);
          });
      } else if (previewMode === "after" || previewMode === "diff") {
        const u = buildSimCropUrl(job.job_id, pageIdx, box, previewMode, simParams, pageNegBoxes, reqMaxPx);
        loadImg(u)
          .then((loaded) => {
            if (!cancelled) setTile({ ...box, simUrl: loaded });
          })
          .catch(() => {})
          .finally(() => {
            if (!cancelled) setTileLoading(false);
          });
      } else {
        // split: Before と After/Diff の両方を同一矩形でプリロード
        const uBefore = buildSimCropUrl(job.job_id, pageIdx, box, "before", simParams, pageNegBoxes, reqMaxPx);
        const uSim = buildSimCropUrl(
          job.job_id,
          pageIdx,
          box,
          splitRightMode,
          simParams,
          pageNegBoxes,
          reqMaxPx
        );
        Promise.all([loadImg(uBefore), loadImg(uSim)])
          .then(([lb, ls]) => {
            if (!cancelled) setTile({ ...box, beforeUrl: lb, simUrl: ls });
          })
          .catch(() => {})
          .finally(() => {
            if (!cancelled) setTileLoading(false);
          });
      }
    }, delayMs);

    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [job, currentPage, pageIdx, view, previewMode, splitRightMode, simParams, pageNegBoxes]);

  const docW = currentPage ? currentPage.width_mm * BASE_PX_PER_MM : 0;
  const docH = currentPage ? currentPage.height_mm * BASE_PX_PER_MM : 0;

  // 非スケール高精細タイルのスクリーン座標
  const tileStyle = useMemo(() => {
    if (!tile) return null;
    return {
      left: view.panX + tile.x0 * BASE_PX_PER_MM * view.scale,
      top: view.panY + tile.y0 * BASE_PX_PER_MM * view.scale,
      width: (tile.x1 - tile.x0) * BASE_PX_PER_MM * view.scale,
      height: (tile.y1 - tile.y0) * BASE_PX_PER_MM * view.scale,
    };
  }, [tile, view]);

  // split モードのクリップ位置（タイル基準の % に変換）
  const splitTileClipLeftPct = useMemo(() => {
    if (!tileStyle || !stageRef.current || tileStyle.width <= 0) return 50;
    const sw = stageRef.current.clientWidth;
    const dividerX = (splitPct / 100) * sw;
    return clamp(((dividerX - tileStyle.left) / tileStyle.width) * 100, 0, 100);
  }, [tileStyle, splitPct]);

  const updateParam = (key: keyof SimParams, value: number) => {
    setSimParams((prev) => ({ ...prev, [key]: Number.isFinite(value) ? value : 0 }));
  };

  return (
    <div className="app-shell">
      {/* 左サイドパネル: アップロード & 印刷条件プリセット & パラメータ */}
      <aside className="panel panel-left">
        <div className="brand">
          <h1>印刷結果シミュレーター</h1>
          <span className="badge-phase">2400 dpi</span>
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
          <p className="drop-title">PDF / .ai をドラッグ＆ドロップ</p>
          <p className="drop-sub">正規化PDF(PackEdge)・PDF互換あり.ai対応</p>
          <div className="drop-actions">
            <label className="btn btn-primary">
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
            <button className="btn btn-secondary" onClick={handleSample} disabled={busy}>
              サンプル読込
            </button>
          </div>
        </div>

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
            <h2>印刷方式プリセット</h2>
          </div>
          <select
            className="preset-select"
            value={selectedPresetId}
            onChange={(e) => handlePresetChange(e.target.value)}
          >
            {presets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name} {p.builtin ? "" : "(カスタム)"}
              </option>
            ))}
          </select>
          {currentPreset?.description && (
            <div className="preset-desc">{currentPreset.description}</div>
          )}
          <div className="preset-actions">
            <button className="btn btn-sm" onClick={handleSaveExistingPreset} disabled={!currentPreset}>
              上書き保存
            </button>
            <button
              className="btn btn-sm"
              onClick={() => setShowNewPresetInput((v) => !v)}
            >
              新規追加
            </button>
            <button className="btn btn-sm" onClick={handleDeletePreset} disabled={!currentPreset}>
              {currentPreset?.builtin ? "初期化" : "削除"}
            </button>
          </div>
          {showNewPresetInput && (
            <div className="preset-new-row">
              <input
                type="text"
                className="preset-name-input"
                placeholder="例: 自社UVフレキソ"
                value={newPresetName}
                onChange={(e) => setNewPresetName(e.target.value)}
              />
              <button className="btn btn-primary btn-sm" onClick={handleCreatePreset}>
                追加
              </button>
            </div>
          )}
        </section>

        {/* 物理条件パラメータ入力 (mm) */}
        <section className="section">
          <div className="section-header">
            <h2>印刷条件（mm）</h2>
          </div>
          <div className="sim-param-grid">
            <div className="sim-param-group">
              <div className="sim-param-title">最小再現線幅（これ未満で欠落・カスレ）</div>
              <div className="sim-param-pair">
                <label>
                  <span>縦</span>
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
                  <span>横</span>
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
              <div className="sim-param-title">最小再現抜き幅（白抜き文字が埋まる基準）</div>
              <div className="sim-param-pair">
                <label>
                  <span>縦</span>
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
                  <span>横</span>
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
              <div className="sim-param-title">印刷太り・滲み量（片側）</div>
              <div className="sim-param-pair">
                <label>
                  <span>縦</span>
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
                  <span>横</span>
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
                滲みの強さ（角丸まり）: <strong>{simParams.bleed_strength.toFixed(2)}</strong>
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
            <h2>白抜き（ネガ）領域 ({pageNegRegions.length})</h2>
            <button
              className={`btn btn-sm ${drawNegMode ? "btn-primary" : ""}`}
              disabled={!job}
              onClick={() => setDrawNegMode((v) => !v)}
            >
              {drawNegMode ? "枠指定を終了" : "＋ 枠を追加"}
            </button>
          </div>
          {drawNegMode && (
            <div className="neg-hint">プレビュー上をドラッグして白抜き文字の範囲を囲んでください</div>
          )}
          {pageNegRegions.length === 0 ? (
            <div className="muted-sm">指定なし（すべてポジ文字として判定）</div>
          ) : (
            <ul className="neg-list">
              {pageNegRegions.map((r, idx) => (
                <li key={r.id} className="neg-item">
                  <button className="neg-focus-btn" onClick={() => focusBox(r.bbox)}>
                    白抜き #{idx + 1} ({(r.bbox[2] - r.bbox[0]).toFixed(1)}×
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
          {checking ? (
            <>
              <div className="checking-banner">2400 dpi シミュレーション＆OCR比較中...</div>
              <button className="btn btn-danger btn-block" onClick={handleCancelChecks}>
                処理をキャンセル
              </button>
            </>
          ) : (
            <button
              className="btn btn-primary btn-block"
              disabled={!job || busy}
              onClick={handleRunSimulation}
            >
              シミュレーション判定を実行
            </button>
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
              全体表示
            </button>
          </div>

          <div className="mode-tabs">
            {(
              [
                ["before", "元データ"],
                ["after", "印刷シミュレーション"],
                ["diff", "差分 (青=欠落/赤=潰れ)"],
                ["split", "Before/After 比較"],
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
              <span className="muted-sm">右側:</span>
              <button
                className={`btn btn-sm ${splitRightMode === "after" ? "btn-primary" : ""}`}
                onClick={() => setSplitRightMode("after")}
              >
                印刷結果
              </button>
              <button
                className={`btn btn-sm ${splitRightMode === "diff" ? "btn-primary" : ""}`}
                onClick={() => setSplitRightMode("diff")}
              >
                差分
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
              {isOverviewSim ? "広域概略（拡大で2400dpi精密表示）" : "2400dpi 固定精密表示"}
            </span>
          )}

          {tileLoading && <span className="tile-loading">計算中...</span>}

          {job && job.pages.length > 1 && (
            <div className="tool-group">
              <span>ページ:</span>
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
          className={`stage ${job && !drawNegMode ? "pannable" : ""} ${isPanning ? "panning" : ""} ${drawNegMode ? "drawing-neg" : ""}`}
          onMouseDown={handleStageMouseDown}
          onMouseMove={handleStageMouseMove}
          onMouseUp={endInteraction}
          onMouseLeave={endInteraction}
        >
          {!job && (
            <div className="empty-stage">
              <p>左側のエリアから製版データ（PDF / .ai）を読み込むか、「サンプル読込」を押してください。</p>
            </div>
          )}

          {job && currentPage && renderUrl && (
            <>
              {/* ベースドキュメント（軽量 PyMuPDF 全体画像） */}
              <div
                className={`canvas-wrap ${animateView ? "smooth-transform" : ""}`}
                style={{
                  width: docW,
                  height: docH,
                  transform: `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`,
                }}
              >
                <img src={renderUrl} alt="製版プレビュー" className="page-img" draggable={false} />
              </div>

              {/* 1500%+ 鮮明表示＆物理シミュレーション表示タイル（非スケール独立レイヤー） */}
              {tile && tileStyle && (
                <>
                  {previewMode === "before" && tile.beforeUrl && (
                    <img
                      src={tile.beforeUrl}
                      alt=""
                      className={`hires-tile-screen ${animateView ? "smooth-pos" : ""}`}
                      draggable={false}
                      style={tileStyle}
                    />
                  )}
                  {(previewMode === "after" || previewMode === "diff") && tile.simUrl && (
                    <img
                      src={tile.simUrl}
                      alt=""
                      className={`hires-tile-screen ${animateView ? "smooth-pos" : ""}`}
                      draggable={false}
                      style={tileStyle}
                    />
                  )}
                  {previewMode === "split" && tile.beforeUrl && tile.simUrl && (
                    <>
                      <img
                        src={tile.beforeUrl}
                        alt=""
                        className={`hires-tile-screen ${animateView ? "smooth-pos" : ""}`}
                        draggable={false}
                        style={tileStyle}
                      />
                      <img
                        src={tile.simUrl}
                        alt=""
                        className={`hires-tile-screen ${animateView ? "smooth-pos" : ""}`}
                        draggable={false}
                        style={{
                          ...tileStyle,
                          clipPath: `inset(0 0 0 ${splitTileClipLeftPct}%)`,
                        }}
                      />
                    </>
                  )}
                </>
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
                  {/* 白抜き（ネガ）登録枠 */}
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
                          白抜き #{i + 1}
                        </text>
                      </g>
                    );
                  })}

                  {/* ドラッグ中の白抜き仮枠 */}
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

                  {/* 検出された NG / WARN 指摘枠 */}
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
                  <div className="split-badge split-badge-left">元データ (Before)</div>
                  <div className="split-badge split-badge-right">
                    {splitRightMode === "after" ? "印刷シミュレーション (After)" : "差分 (青=欠落 / 赤=潰れ)"}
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
            ホイール: カーソル中心ズーム ／ ドラッグ: 画面移動 ／ 右一覧クリック: 該当箇所へ自動ズーム
          </div>
          <div className="status-right">
            <span>
              太り: 縦{simParams.gain_v_mm} / 横{simParams.gain_h_mm}mm ・ 最小線幅: 縦
              {simParams.min_line_v_mm} / 横{simParams.min_line_h_mm}mm
            </span>
          </div>
        </footer>
      </main>

      {/* 右サイドパネル: データ情報・フィルタ・検出結果一覧 */}
      <aside className="panel panel-right">
        {job && currentPage && (
          <section className="section">
            <h2>データ情報</h2>
            <dl className="meta-list">
              <dt>ファイル</dt>
              <dd>{job.source_name}</dd>
              <dt>形式</dt>
              <dd>{job.source_format.toUpperCase()}</dd>
              <dt>サイズ</dt>
              <dd>
                {currentPage.width_mm.toFixed(1)} × {currentPage.height_mm.toFixed(1)} mm
              </dd>
              <dt>パス数</dt>
              <dd>{currentPage.object_count}</dd>
            </dl>
          </section>
        )}

        <section className="section">
          <h2>表示フィルタ</h2>
          <label className="overlay-toggle">
            <input
              type="checkbox"
              checked={visibleSeverities.NG}
              onChange={(e) => setVisibleSeverities((s) => ({ ...s, NG: e.target.checked }))}
            />
            <span className="dot" style={{ background: "#ef4444" }} />
            <span>NG：印刷不可・OCR誤読 ({ngCount})</span>
          </label>
          <label className="overlay-toggle">
            <input
              type="checkbox"
              checked={visibleSeverities.WARN}
              onChange={(e) => setVisibleSeverities((s) => ({ ...s, WARN: e.target.checked }))}
            />
            <span className="dot" style={{ background: "#f59e0b" }} />
            <span>予兆：画線分断・白抜き穴潰れ ({warnCount})</span>
          </label>
        </section>

        <section className="section findings-section">
          <div className="section-header">
            <h2>検出一覧 ({findings.length})</h2>
            {job && (
              <a
                className="btn btn-primary btn-sm"
                href={`/api/jobs/${job.job_id}/report.pdf`}
                target="_blank"
                rel="noreferrer"
              >
                PDFレポート
              </a>
            )}
          </div>
          {findings.length > 0 && (
            <div className="nav-row">
              <button className="btn btn-sm" onClick={() => stepFinding(-1)}>
                ◀ 前の指摘
              </button>
              <button className="btn btn-sm" onClick={() => stepFinding(1)}>
                次の指摘 ▶
              </button>
            </div>
          )}
          {findings.length === 0 ? (
            <div className="empty-findings">
              {job
                ? "左の「シミュレーション判定を実行」を押すと、印刷で壊れる箇所だけを抽出します。"
                : "データを読み込んでください。"}
            </div>
          ) : (
            <ul className="findings-list">
              {findings.map((f, idx) => {
                const color = f.severity === "NG" ? "#ef4444" : "#f59e0b";
                const active = f.id === selectedFindingId;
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
                      <span className={`sev sev-${f.severity}`}>{SEVERITY_LABEL[f.severity]}</span>
                      <span className="finding-title">{f.title}</span>
                    </div>
                    <p className="finding-reason">{f.reason}</p>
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
