import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  buildWorldTileLayerUrl,
  fetchJobProgress,
  prepareWorldTiles,
} from "../api";
import type { JobSummary, PreviewMode, SimParams } from "../types";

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
  diffUrl?: string;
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
    for (const u of Object.values(m)) seen.add(u);
  };
  add(tile.beforeColor);
  add(tile.beforeMono);
  add(tile.afterColor);
  add(tile.afterMono);
  if (tile.diffUrl) seen.add(tile.diffUrl);
  for (const u of seen) URL.revokeObjectURL(u);
}

interface UseWorldTileCacheArgs {
  job: JobSummary | null;
  pageIdx: number;
  stageRef: React.RefObject<HTMLDivElement | null>;
  view: { scale: number; panX: number; panY: number };
  isPanning: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  plateMono: boolean;
  simParams: SimParams;
  simPlateList: string[];
  simPlateKey: string;
  activePlateList: string[] | null;
  pageNegBoxes: [number, number, number, number][];
}

export function useWorldTileCache({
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
}: UseWorldTileCacheArgs) {
  const currentPage = job?.pages[pageIdx] ?? null;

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

  // ページ切替時はワールドタイルキャッシュを初期化
  useEffect(() => {
    clearWorldTiles();
  }, [pageIdx, clearWorldTiles]);

  // 現在の表示領域が重なる離散 24mm ワールドタイル範囲
  const tileGridView = useMemo<TileGridView | null>(() => {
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

    // 元データモードで事前分版ベース画像（最大4200px）が画面実ピクセル以上の密度なら広域ベースをそのまま使う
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
  }, [job, currentPage, pageIdx, stageRef, view, previewMode]);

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

  // 固定 24mm ワールドタイルキャッシュ取得（未キャッシュの新規タイルだけを取得）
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
    renderedWorldTiles,
    simConfigKey,
    diffConfigKey,
    isOverviewSim,
    tileLoading,
    showTileToast,
    tileProgress,
    clearWorldTiles,
    resetTileStatus,
  };
}
