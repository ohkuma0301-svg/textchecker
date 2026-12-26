import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  buildWorldTileLayerUrl,
  fetchJobProgress,
  prepareWorldTiles,
} from "../api";
import type { AppMode, JobSummary, PreviewMode, SimParams } from "../types";
import { createPlatePairFromPngBytes, isWhiteLikeInk } from "../utils/platePng";

export const BASE_PX_PER_MM = 4;
export const WORLD_TILE_MM = 24.0;
const MAX_BROWSER_WORLD_TILES = 64;

export interface CachedWorldTile {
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
  const [tileProgress, setTileProgress] = useState<{ percent: number; stage: string }>({
    percent: 100,
    stage: "done",
  });
  const [isOverviewSim, setIsOverviewSim] = useState(true);

  const clearWorldTiles = useCallback(() => {
    for (const tile of worldTilesRef.current.values()) {
      revokeWorldTileUrls(tile);
    }
    worldTilesRef.current.clear();
    setWorldTilesVer((v) => v + 1);
  }, []);

  const resetTileStatus = useCallback(() => {
    setTileLoading(false);
    setShowTileToast(false);
    setTileProgress({ percent: 100, stage: "done" });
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

    const hasSpotInks = job.inks.some((i) => i.kind === "spot");
    const exactLimit = hasSpotInks ? 16 : 49;
    let isOverview = numTiles > exactLimit;

    if (!isOverview && (previewMode === "before" || appMode === "registration")) {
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
  }, [appMode, regPadMm, job, currentPage, pageIdx, stageRef, view, previewMode]);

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

  // 固定 24mm ワールドタイルキャッシュ取得
  // - 1 回の単版 PNG 取得から PLTE 差し替えでカラー＆モノクロ両方を 0.01ms 生成（M キー切替 0ms）
  // - 差分モードは既存 before 層 + 版別透過 diff_marks PNG を重ねる（版 ON/OFF・カラー/モノクロ切替 0ms）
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

    const needDiff =
      effectiveMode === "diff" || (effectiveMode === "split" && splitRightMode === "diff");
    const needBefore = effectiveMode === "before" || effectiveMode === "split" || needDiff;
    const needAfter =
      effectiveMode === "after" || (effectiveMode === "split" && splitRightMode === "after");
    const curSimPlates = simPlateListRef.current;
    const simSet = new Set(curSimPlates);
    const curSimKey = simConfigKeyRef.current;

    const visibleKeys: string[] = [];
    const missingKeys: string[] = [];
    const now = Date.now();
    const cache = worldTilesRef.current;

    const hasBeforePlate = (tile: CachedWorldTile, pname: string) =>
      Boolean(tile.beforeMono[pname] || tile.beforeColor[pname]);
    const hasAfterPlate = (tile: CachedWorldTile, pname: string) =>
      tile.afterKey === curSimKey && Boolean(tile.afterMono[pname] || tile.afterColor[pname]);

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
        let tileMissing = false;

        if (needBefore) {
          for (const pname of existing.activePlates) {
            if (!hasBeforePlate(existing, pname)) {
              tileMissing = true;
              break;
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
      const whites = whiteInkSetRef.current;
      const prepMode: "before" | "after" | "diff_marks" = needDiff
        ? "diff_marks"
        : needAfter
          ? "after"
          : "before";

      setTileLoading(true);
      setTileProgress({ percent: 10, stage: "prepare" });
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

      const fetchPlatePair = async (
        url: string,
        isWhite: boolean
      ): Promise<{ colorUrl: string; monoUrl: string }> => {
        const resp = await fetch(url, { signal: ac.signal });
        if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
        const buf = await resp.arrayBuffer();
        const pair = createPlatePairFromPngBytes(buf, isWhite);
        createdUrls.push(...pair.createdUrls);
        return { colorUrl: pair.colorUrl, monoUrl: pair.monoUrl };
      };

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

        const tasks: Promise<void>[] = [];
        let totalTasks = 0;
        let doneTasks = 0;

        const tileUpdates: {
          key: string;
          meta: { tx: number; ty: number; x0: number; y0: number; x1: number; y1: number; active_plates: string[] };
          newBeforeColor: Record<string, string>;
          newBeforeMono: Record<string, string>;
          newAfterColor: Record<string, string>;
          newAfterMono: Record<string, string>;
          newDiffMarks: Record<string, string>;
        }[] = [];

        for (const k of missingKeys) {
          const meta = prep.tiles[k];
          if (!meta) continue;
          const existing = cache.get(k);
          const upd = {
            key: k,
            meta,
            newBeforeColor: {} as Record<string, string>,
            newBeforeMono: {} as Record<string, string>,
            newAfterColor: {} as Record<string, string>,
            newAfterMono: {} as Record<string, string>,
            newDiffMarks: {} as Record<string, string>,
          };
          tileUpdates.push(upd);

          for (const pname of meta.active_plates) {
            const isSim = simSet.has(pname);
            const hasB = existing ? hasBeforePlate(existing, pname) : false;
            const hasA = existing ? hasAfterPlate(existing, pname) : false;
            const hasD = Boolean(existing && existing.diffKey === curSimKey && existing.diffMarks[pname]);

            if ((needBefore || (needAfter && !isSim)) && !hasB) totalTasks += 1;
            if (needAfter && isSim && !hasA) totalTasks += 1;
            if (needDiff && isSim && !hasD) totalTasks += 1;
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

          for (const pname of active_plates) {
            const isSim = simSet.has(pname);
            const isWhite = whites.has(pname);
            const hasB = existing ? hasBeforePlate(existing, pname) : false;
            const hasA = existing ? hasAfterPlate(existing, pname) : false;
            const hasD = Boolean(existing && existing.diffKey === curSimKey && existing.diffMarks[pname]);

            if ((needBefore || (needAfter && !isSim)) && !hasB) {
              // 白版は mono=true を 1 回取得、それ以外はカラー(8bit PLTE)を 1 回取得して 0.01ms でモノクロ派生
              const uB = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "before", curParams, curNegBoxes, {
                plates: [pname],
                simPlates: curSimPlates,
                mono: isWhite,
                maxPx: 1536,
              });
              tasks.push(
                fetchPlatePair(uB, isWhite).then(({ colorUrl, monoUrl }) => {
                  if (colorUrl) upd.newBeforeColor[pname] = colorUrl;
                  upd.newBeforeMono[pname] = monoUrl;
                  markDone();
                })
              );
            }

            if (needAfter && isSim && !hasA) {
              const uA = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "after", curParams, curNegBoxes, {
                plates: [pname],
                simPlates: curSimPlates,
                mono: isWhite,
                maxPx: 1536,
              });
              tasks.push(
                fetchPlatePair(uA, isWhite).then(({ colorUrl, monoUrl }) => {
                  if (colorUrl) upd.newAfterColor[pname] = colorUrl;
                  upd.newAfterMono[pname] = monoUrl;
                  markDone();
                })
              );
            }

            if (needDiff && isSim && !hasD) {
              const uD = buildWorldTileLayerUrl(job.job_id, pageIdx, tx, ty, "diff_marks", curParams, curNegBoxes, {
                plates: [pname],
                simPlates: curSimPlates,
                mono: false,
                maxPx: 1536,
              });
              tasks.push(
                fetchBlobUrl(uD).then((blobUrl) => {
                  upd.newDiffMarks[pname] = blobUrl;
                  markDone();
                })
              );
            }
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
          const keepAfter = Boolean(prev && prev.afterKey === curSimKey);
          const keepDiff = Boolean(prev && prev.diffKey === curSimKey);

          const tile: CachedWorldTile = prev
            ? {
                ...prev,
                activePlates: upd.meta.active_plates,
                beforeColor: { ...prev.beforeColor },
                beforeMono: { ...prev.beforeMono },
                afterKey: keepAfter ? prev.afterKey : "",
                afterColor: keepAfter ? { ...prev.afterColor } : {},
                afterMono: keepAfter ? { ...prev.afterMono } : {},
                diffKey: keepDiff ? prev.diffKey : "",
                diffMarks: keepDiff ? { ...prev.diffMarks } : {},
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
                diffMarks: {},
                lastUsed: commitTs,
              };

          if (prev && !keepAfter && (needAfter || needDiff)) {
            const oldAfter = [
              ...Object.values(prev.afterColor),
              ...Object.values(prev.afterMono),
            ].filter(Boolean);
            if (oldAfter.length > 0) {
              window.setTimeout(() => {
                for (const u of new Set(oldAfter)) URL.revokeObjectURL(u);
              }, 500);
            }
          }
          if (prev && !keepDiff && needDiff) {
            const oldDiffs = Object.values(prev.diffMarks).filter(Boolean);
            if (oldDiffs.length > 0) {
              window.setTimeout(() => {
                for (const u of new Set(oldDiffs)) URL.revokeObjectURL(u);
              }, 500);
            }
          }

          Object.assign(tile.beforeColor, upd.newBeforeColor);
          Object.assign(tile.beforeMono, upd.newBeforeMono);
          if (needAfter) {
            Object.assign(tile.afterColor, upd.newAfterColor);
            Object.assign(tile.afterMono, upd.newAfterMono);
            tile.afterKey = curSimKey;
          }
          if (needDiff) {
            Object.assign(tile.diffMarks, upd.newDiffMarks);
            tile.diffKey = curSimKey;
          }

          cache.set(upd.key, tile);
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
    }, 100);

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
    showTileToast,
    tileProgress,
    clearWorldTiles,
    resetTileStatus,
  };
}
