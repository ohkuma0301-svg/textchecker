import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { fetchJobProgress, fetchWorldTilesBundle } from "../api";
import type { AppMode, JobSummary, PreviewMode, SimParams } from "../types";
import { createPlatePairFromPngBytes, isWhiteLikeInk } from "../utils/platePng";

export const BASE_PX_PER_MM = 4;
export const WORLD_TILE_MM = 24.0;
const MAX_BROWSER_WORLD_TILES = 128;

export type TileStatus = "loading" | "hd" | "overview" | "error";

export interface CachedWorldTile {
  key: string;
  tx: number;
  ty: number;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  beforeDpi: number;
  activePlates: string[];
  beforeColor: Record<string, string>;
  beforeMono: Record<string, string>;
  afterKey: string;
  afterColor: Record<string, string>;
  afterMono: Record<string, string>;
  diffKey: string;
  diffMarks: Record<string, string>;
  lastUsed: number;
}

export interface TileGridView {
  tx0: number;
  ty0: number;
  tx1: number;
  ty1: number;
  numTiles: number;
  isOverview: boolean;
  targetBeforeDpi: 600 | 1200;
  gridKey: string;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function revokeWorldTileUrls(tile: CachedWorldTile): void {
  const seen = new Set<string>();
  const add = (m?: Record<string, string>) => {
    if (!m) return;
    for (const u of Object.values(m)) {
      if (u) seen.add(u);
    }
  };
  add(tile.beforeColor);
  add(tile.beforeMono);
  add(tile.afterColor);
  add(tile.afterMono);
  add(tile.diffMarks);
  for (const u of seen) URL.revokeObjectURL(u);
}

interface UseWorldTileCacheArgs {
  appMode: AppMode;
  regPadMm: number;
  job: JobSummary | null;
  pageIdx: number;
  stageRef: React.RefObject<HTMLDivElement | null>;
  view: { scale: number; panX: number; panY: number };
  isPanning: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  simParams: SimParams;
  simPlateList: string[];
  simPlateKey: string;
  pageNegBoxes: [number, number, number, number][];
}

export function useWorldTileCache({
  appMode,
  regPadMm,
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
}: UseWorldTileCacheArgs) {
  const currentPage = job?.pages[pageIdx] ?? null;

  const whiteInkSet = useMemo(() => {
    const s = new Set<string>();
    if (job) {
      for (const ink of job.inks) {
        if (isWhiteLikeInk(ink)) s.add(ink.name);
      }
    }
    return s;
  }, [job]);

  const worldTilesRef = useRef<Map<string, CachedWorldTile>>(new Map());
  const [worldTilesVer, setWorldTilesVer] = useState(0);
  const [tileLoading, setTileLoading] = useState(false);
  const [showTileToast, setShowTileToast] = useState(false);
  const [tileStatus, setTileStatus] = useState<TileStatus>("overview");
  const [activeTileDpi, setActiveTileDpi] = useState<number>(600);
  const [tileProgress, setTileProgress] = useState<{ percent: number; stage: string }>({
    percent: 100,
    stage: "done",
  });
  const [isOverviewSim, setIsOverviewSim] = useState(true);
  const [forceHighRes, setForceHighRes] = useState(false);
  const [reloadNonce, setReloadNonce] = useState(0);
  const pendingForceBackendRef = useRef(false);

  const clearWorldTiles = useCallback(() => {
    for (const tile of worldTilesRef.current.values()) {
      revokeWorldTileUrls(tile);
    }
    worldTilesRef.current.clear();
    setForceHighRes(false);
    pendingForceBackendRef.current = false;
    setWorldTilesVer((v) => v + 1);
  }, []);

  const clearForceHighRes = useCallback(() => {
    setForceHighRes(false);
  }, []);

  const resetTileStatus = useCallback(() => {
    setTileLoading(false);
    setShowTileToast(false);
    setTileStatus("overview");
    setTileProgress({ percent: 100, stage: "done" });
  }, []);

  const forceReloadTiles = useCallback(() => {
    pendingForceBackendRef.current = true;
    setForceHighRes(true);
    setReloadNonce((n) => n + 1);
  }, []);

  useEffect(() => {
    return () => {
      for (const tile of worldTilesRef.current.values()) {
        revokeWorldTileUrls(tile);
      }
      worldTilesRef.current.clear();
    };
  }, []);

  useEffect(() => {
    clearWorldTiles();
  }, [pageIdx, clearWorldTiles]);

  const tileGridView = useMemo<TileGridView | null>(() => {
    const stage = stageRef.current;
    if (!job || !currentPage || !stage) return null;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    if (sw <= 0 || sh <= 0) return null;
    const padMm = appMode === "registration" ? Math.min(6.0, Math.max(0, regPadMm)) : 0;
    const visX0 = Math.max(0, -view.panX / (BASE_PX_PER_MM * view.scale) - padMm);
    const visY0 = Math.max(0, -view.panY / (BASE_PX_PER_MM * view.scale) - padMm);
    const visX1 = Math.min(currentPage.width_mm, (sw - view.panX) / (BASE_PX_PER_MM * view.scale) + padMm);
    const visY1 = Math.min(currentPage.height_mm, (sh - view.panY) / (BASE_PX_PER_MM * view.scale) + padMm);
    if (visX1 - visX0 <= 0.2 || visY1 - visY0 <= 0.2) return null;

    const maxTx = Math.max(0, Math.floor((currentPage.width_mm - 1e-6) / WORLD_TILE_MM));
    const maxTy = Math.max(0, Math.floor((currentPage.height_mm - 1e-6) / WORLD_TILE_MM));
    const tx0 = clamp(Math.floor(visX0 / WORLD_TILE_MM), 0, maxTx);
    const ty0 = clamp(Math.floor(visY0 / WORLD_TILE_MM), 0, maxTy);
    const tx1 = clamp(Math.floor(Math.max(visX1 - 1e-6, visX0) / WORLD_TILE_MM), tx0, maxTx);
    const ty1 = clamp(Math.floor(Math.max(visY1 - 1e-6, visY0) / WORLD_TILE_MM), ty0, maxTy);
    const numTiles = (tx1 - tx0 + 1) * (ty1 - ty0 + 1);

    const isBeforeOrReg = previewMode === "before" || appMode === "registration";
    const hasSpotInks = job.inks.some((i) => i.kind === "spot");
    // MuPDF C-native スーパータイル + 単一バイナリバンドルにより、中倍率(200%前後=25タイル等)も自動高精細化
    const autoLimit = isBeforeOrReg ? 64 : hasSpotInks ? 25 : 49;
    const manualLimit = isBeforeOrReg ? 100 : 64;
    const exactLimit = forceHighRes ? manualLimit : autoLimit;
    let isOverview = numTiles > exactLimit;

    if (!isOverview && !forceHighRes && isBeforeOrReg) {
      const baseSize = job.base_plate_sizes?.[String(pageIdx)];
      const dpr = Math.min(2.0, window.devicePixelRatio || 1);
      const dispW = currentPage.width_mm * BASE_PX_PER_MM * view.scale * dpr;
      const dispH = currentPage.height_mm * BASE_PX_PER_MM * view.scale * dpr;
      if (baseSize && baseSize[0] >= dispW * 1.15 && baseSize[1] >= dispH * 1.15) {
        isOverview = true;
      }
    }

    const targetBeforeDpi: 600 | 1200 =
      numTiles <= 16 || (forceHighRes && numTiles <= 36) ? 1200 : 600;
    const dpiTag = isBeforeOrReg ? targetBeforeDpi : 2400;

    return {
      tx0,
      ty0,
      tx1,
      ty1,
      numTiles,
      isOverview,
      targetBeforeDpi,
      gridKey: isOverview ? "overview" : `${tx0}_${ty0}_${tx1}_${ty1}_${dpiTag}`,
    };
  }, [appMode, regPadMm, job, currentPage, pageIdx, stageRef, view, previewMode, forceHighRes]);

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

  const effectiveMode: PreviewMode = appMode === "registration" ? "before" : previewMode;
  const effectiveSimKey = effectiveMode === "before" ? "" : simConfigKey;

  const simParamsRef = useRef(simParams);
  simParamsRef.current = simParams;
  const simPlateListRef = useRef(simPlateList);
  simPlateListRef.current = simPlateList;
  const pageNegBoxesRef = useRef(pageNegBoxes);
  pageNegBoxesRef.current = pageNegBoxes;
  const tileGridViewRef = useRef(tileGridView);
  tileGridViewRef.current = tileGridView;
  const simConfigKeyRef = useRef(simConfigKey);
  simConfigKeyRef.current = simConfigKey;
  const whiteInkSetRef = useRef(whiteInkSet);
  whiteInkSetRef.current = whiteInkSet;

  const gridKey = tileGridView?.gridKey ?? "";

  useEffect(() => {
    setIsOverviewSim(tileGridView?.isOverview ?? true);
  }, [tileGridView?.isOverview]);

  // 固定 24mm ワールドタイルキャッシュ取得（単一バイナリバンドル通信で 100→1 リクエスト化）
  // - 1 回の単版 PNG 取得から PLTE 差し替えでカラー＆モノクロ両方を 0.01ms 生成（M キー切替 0ms）
  // - 中倍率 (17〜64 タイル) は 600dpi スーパータイルで即座に鮮明化し、深拡大 (≤16 タイル) で 1200dpi へ無停止昇格
  // - 差分モードは既存 before 層 + 版別透過 diff_marks PNG を重ねる（版 ON/OFF・カラー/モノクロ切替 0ms）
  useEffect(() => {
    const gv = tileGridViewRef.current;
    const isForceBackend = pendingForceBackendRef.current;
    if (!job || !currentPage || !gv || gv.isOverview || (isPanning && !isForceBackend)) {
      if (gv?.isOverview) {
        pendingForceBackendRef.current = false;
        setForceHighRes(false);
        setTileLoading(false);
        setShowTileToast(false);
        setTileStatus("overview");
        setTileProgress({ percent: 100, stage: "done" });
      }
      return;
    }

    const needDiff =
      effectiveMode === "diff" || (effectiveMode === "split" && splitRightMode === "diff");
    const needBefore = effectiveMode === "before" || effectiveMode === "split" || needDiff;
    const needAfter =
      effectiveMode === "after" || (effectiveMode === "split" && splitRightMode === "after");
    const curSimPlates = simPlateListRef.current;
    const simSet = new Set(curSimPlates);
    const curSimKey = simConfigKeyRef.current;
    const desiredBeforeDpi = needAfter || needDiff ? 1200 : gv.targetBeforeDpi;

    const visibleKeys: string[] = [];
    const missingKeys: string[] = [];
    const now = Date.now();
    const cache = worldTilesRef.current;

    const hasBeforePlate = (tile: CachedWorldTile, pname: string) =>
      Boolean(tile.beforeMono[pname] || tile.beforeColor[pname]);
    const hasAfterPlate = (tile: CachedWorldTile, pname: string) =>
      tile.afterKey === curSimKey && Boolean(tile.afterMono[pname] || tile.afterColor[pname]);

    let minCachedDpi = 2400;
    for (let ty = gv.ty0; ty <= gv.ty1; ty++) {
      for (let tx = gv.tx0; tx <= gv.tx1; tx++) {
        const k = `${tx}_${ty}`;
        visibleKeys.push(k);
        if (isForceBackend) {
          missingKeys.push(k);
          continue;
        }
        const existing = cache.get(k);
        if (!existing) {
          missingKeys.push(k);
          continue;
        }
        existing.lastUsed = now;
        if (existing.beforeDpi > 0) {
          minCachedDpi = Math.min(minCachedDpi, existing.beforeDpi);
        }
        let tileMissing = false;

        if (needBefore) {
          if (existing.beforeDpi < desiredBeforeDpi) {
            tileMissing = true;
          } else {
            for (const pname of existing.activePlates) {
              if (!hasBeforePlate(existing, pname)) {
                tileMissing = true;
                break;
              }
            }
          }
        }
        if (!tileMissing && needAfter) {
          for (const pname of existing.activePlates) {
            if (simSet.has(pname)) {
              if (!hasAfterPlate(existing, pname)) {
                tileMissing = true;
                break;
              }
            } else if (!hasBeforePlate(existing, pname)) {
              tileMissing = true;
              break;
            }
          }
        }
        if (!tileMissing && needDiff) {
          const diffKeyMatch = existing.diffKey === curSimKey;
          for (const pname of existing.activePlates) {
            if (simSet.has(pname) && (!diffKeyMatch || !existing.diffMarks[pname])) {
              tileMissing = true;
              break;
            }
          }
        }
        if (tileMissing) {
          missingKeys.push(k);
        }
      }
    }

    if (missingKeys.length === 0) {
      setTileLoading(false);
      setShowTileToast(false);
      setTileStatus("hd");
      setActiveTileDpi(needAfter || needDiff ? 2400 : minCachedDpi);
      setTileProgress({ percent: 100, stage: "done" });
      return;
    }

    let cancelled = false;
    const ac = new AbortController();
    let pollTimer: number | null = null;
    let toastTimer: number | null = null;
    const delayMs = isForceBackend ? 0 : 40;

    const debounceTimer = window.setTimeout(async () => {
      if (cancelled) return;
      pendingForceBackendRef.current = false;
      const curParams = simParamsRef.current;
      const curNegBoxes = pageNegBoxesRef.current;
      const whites = whiteInkSetRef.current;

      const reqLayers: ("before" | "after" | "diff_marks")[] = [];
      if (needBefore) reqLayers.push("before");
      if (needAfter) reqLayers.push("after");
      if (needDiff) reqLayers.push("diff_marks");
      if (reqLayers.length === 0) reqLayers.push("before");

      setTileLoading(true);
      setTileStatus("loading");
      setTileProgress({ percent: 12, stage: "prepare" });
      toastTimer = window.setTimeout(() => {
        if (!cancelled) setShowTileToast(true);
      }, 260);

      pollTimer = window.setInterval(async () => {
        if (cancelled) return;
        try {
          const prog = await fetchJobProgress(job.job_id);
          if (cancelled) return;
          if (prog.tile.running) {
            setTileProgress((prev) => ({
              percent: Math.max(prev.percent, Math.min(95, prog.tile.percent)),
              stage: prog.tile.stage || prev.stage,
            }));
          }
        } catch {
          // ignore
        }
      }, 180);

      const createdUrls: string[] = [];

      try {
        const bundle = await fetchWorldTilesBundle(
          job.job_id,
          pageIdx,
          missingKeys,
          curParams,
          curNegBoxes,
          {
            layers: reqLayers,
            simPlates: curSimPlates,
            beforeDpi: gv.targetBeforeDpi,
            maxPx: 1536,
            force: isForceBackend,
          },
          ac.signal
        );
        if (pollTimer !== null) {
          window.clearInterval(pollTimer);
          pollTimer = null;
        }
        if (cancelled) return;

        const commitTs = Date.now();
        const urlsToRevokeLater: string[] = [];
        let resultMinDpi = bundle.dpi || (needAfter || needDiff ? 2400 : gv.targetBeforeDpi);

        for (const k of missingKeys) {
          const entry = bundle.tiles[k];
          if (!entry) continue;
          const prev = cache.get(k);
          const keepAfter = Boolean(!isForceBackend && prev && prev.afterKey === curSimKey);
          const keepDiff = Boolean(!isForceBackend && prev && prev.diffKey === curSimKey);
          const gotFullBefore =
            needBefore && (Object.keys(entry.before).length > 0 || entry.active_plates.length === 0);
          const replaceAllBefore =
            (gotFullBefore && (isForceBackend || !prev || entry.dpi > prev.beforeDpi)) ||
            (isForceBackend && !needBefore);

          const newBeforeColor: Record<string, string> =
            prev && !replaceAllBefore ? { ...prev.beforeColor } : {};
          const newBeforeMono: Record<string, string> =
            prev && !replaceAllBefore ? { ...prev.beforeMono } : {};

          if (prev) {
            if (replaceAllBefore) {
              for (const u of Object.values(prev.beforeColor)) if (u) urlsToRevokeLater.push(u);
              for (const u of Object.values(prev.beforeMono)) if (u) urlsToRevokeLater.push(u);
            } else {
              for (const pname of Object.keys(entry.before)) {
                if (prev.beforeColor[pname]) urlsToRevokeLater.push(prev.beforeColor[pname]);
                if (prev.beforeMono[pname]) urlsToRevokeLater.push(prev.beforeMono[pname]);
              }
            }
          }

          for (const [pname, ab] of Object.entries(entry.before)) {
            const pair = createPlatePairFromPngBytes(ab, whites.has(pname));
            createdUrls.push(...pair.createdUrls);
            if (pair.colorUrl) newBeforeColor[pname] = pair.colorUrl;
            newBeforeMono[pname] = pair.monoUrl;
          }

          const newAfterColor: Record<string, string> = keepAfter && prev ? { ...prev.afterColor } : {};
          const newAfterMono: Record<string, string> = keepAfter && prev ? { ...prev.afterMono } : {};
          if (prev && (!keepAfter || isForceBackend) && (needAfter || needDiff)) {
            for (const u of Object.values(prev.afterColor)) if (u) urlsToRevokeLater.push(u);
            for (const u of Object.values(prev.afterMono)) if (u) urlsToRevokeLater.push(u);
          }
          for (const [pname, ab] of Object.entries(entry.after)) {
            const pair = createPlatePairFromPngBytes(ab, whites.has(pname));
            createdUrls.push(...pair.createdUrls);
            if (pair.colorUrl) newAfterColor[pname] = pair.colorUrl;
            newAfterMono[pname] = pair.monoUrl;
          }

          const newDiffMarks: Record<string, string> = keepDiff && prev ? { ...prev.diffMarks } : {};
          if (prev && (!keepDiff || isForceBackend) && needDiff) {
            for (const u of Object.values(prev.diffMarks)) if (u) urlsToRevokeLater.push(u);
          }
          for (const [pname, ab] of Object.entries(entry.diff_marks)) {
            const blobUrl = URL.createObjectURL(new Blob([ab], { type: "image/png" }));
            createdUrls.push(blobUrl);
            newDiffMarks[pname] = blobUrl;
          }

          const nextBeforeDpi = gotFullBefore
            ? Math.max(isForceBackend ? 0 : prev?.beforeDpi ?? 0, entry.dpi)
            : isForceBackend
              ? 0
              : prev?.beforeDpi ?? 0;
          if (nextBeforeDpi > 0) {
            resultMinDpi = Math.min(resultMinDpi, nextBeforeDpi);
          }

          const tile: CachedWorldTile = {
            key: k,
            tx: entry.tx,
            ty: entry.ty,
            x0: entry.x0,
            y0: entry.y0,
            x1: entry.x1,
            y1: entry.y1,
            beforeDpi: nextBeforeDpi,
            activePlates: entry.active_plates,
            beforeColor: newBeforeColor,
            beforeMono: newBeforeMono,
            afterKey: needAfter ? curSimKey : keepAfter && prev ? prev.afterKey : "",
            afterColor: newAfterColor,
            afterMono: newAfterMono,
            diffKey: needDiff ? curSimKey : keepDiff && prev ? prev.diffKey : "",
            diffMarks: newDiffMarks,
            lastUsed: commitTs,
          };
          cache.set(k, tile);
        }

        if (cancelled) {
          for (const u of createdUrls) URL.revokeObjectURL(u);
          return;
        }

        if (urlsToRevokeLater.length > 0) {
          const uniqueOld = Array.from(new Set(urlsToRevokeLater));
          window.setTimeout(() => {
            for (const u of uniqueOld) URL.revokeObjectURL(u);
          }, 500);
        }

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
        setActiveTileDpi(needAfter || needDiff ? 2400 : resultMinDpi);
        setTileStatus("hd");
        setTileProgress({ percent: 100, stage: "done" });
        setTileLoading(false);
        setShowTileToast(false);
      } catch (err) {
        for (const u of createdUrls) URL.revokeObjectURL(u);
        const isAbort = err instanceof DOMException && err.name === "AbortError";
        if (!cancelled && !isAbort) {
          setTileLoading(false);
          setShowTileToast(false);
          setTileStatus("error");
          setTileProgress({ percent: 0, stage: "error" });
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
    }, delayMs);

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
    effectiveMode,
    splitRightMode,
    effectiveSimKey,
    reloadNonce,
  ]);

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

  return {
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
  };
}
