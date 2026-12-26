import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { buildRegOverlayUrl, buildRegTileOverlayUrl } from "../api";
import type { Messages } from "../i18n";
import type {
  AppMode,
  Finding,
  JobSummary,
  NegativeRegion,
  PlateShifts,
  PreviewMode,
  RegViewMode,
} from "../types";
import type { RulerLineState } from "../hooks/useViewport";
import {
  BASE_PX_PER_MM,
  WORLD_TILE_MM,
  type CachedWorldTile,
  type TileGridView,
} from "../hooks/useWorldTileCache";
import { CanvasImageCache } from "../utils/canvasImageCache";

export interface PlateLayerPair {
  name: string;
  colorUrl: string;
  monoUrl: string;
}

export interface DiffMarkLayer {
  name: string;
  url: string;
}

interface PreviewCanvasProps {
  appMode: AppMode;
  t: Messages;
  stageRef: React.RefObject<HTMLDivElement | null>;
  job: JobSummary | null;
  pageIdx: number;
  view: { scale: number; panX: number; panY: number };
  animateView: boolean;
  isPanning: boolean;
  drawNegMode: boolean;
  rulerMode: boolean;
  previewMode: PreviewMode;
  splitRightMode: "after" | "diff";
  splitPct: number;
  regViewMode: RegViewMode;
  regShifts: PlateShifts;
  regHighlightGaps: boolean;
  regOverlayKey: string | null;
  regGapTiles: string[];
  plateMono: boolean;
  enabledPlates: Record<string, boolean>;
  simPlateSet: Set<string>;
  simConfigKey: string;
  isOverviewSim: boolean;
  tileGridView: TileGridView | null;
  tileLoading: boolean;
  showTileToast: boolean;
  tileProgress: { percent: number; stage: string };
  basePlateLayers: PlateLayerPair[];
  baseSimPlateLayers: PlateLayerPair[];
  baseDiffMarkLayers: DiffMarkLayer[];
  renderedWorldTiles: CachedWorldTile[];
  pageNegRegions: NegativeRegion[];
  draftNegBox: [number, number, number, number] | null;
  rulerLine: RulerLineState | null;
  rulerStats: { dist: number; dx: number; dy: number } | null;
  visibleFindings: Finding[];
  selectedFindingId: string | null;
  onMouseDown: (e: React.MouseEvent<HTMLDivElement>) => void;
  onMouseMove: (e: React.MouseEvent<HTMLDivElement>) => void;
  onEndInteraction: () => void;
  onStartSplitDrag: (e: React.MouseEvent) => void;
  wasDragged: () => boolean;
  onFocusFinding: (f: Finding) => void;
}

function formatMm(v: number): string {
  return v < 1.0 ? v.toFixed(3) : v.toFixed(2);
}

export const PreviewCanvas = React.memo(function PreviewCanvas({
  appMode,
  t,
  stageRef,
  job,
  pageIdx,
  view,
  animateView,
  isPanning,
  drawNegMode,
  rulerMode,
  previewMode,
  splitRightMode,
  splitPct,
  regViewMode,
  regShifts,
  regHighlightGaps,
  regOverlayKey,
  regGapTiles,
  plateMono,
  enabledPlates,
  simPlateSet,
  simConfigKey,
  isOverviewSim,
  tileGridView,
  tileLoading,
  showTileToast,
  tileProgress,
  basePlateLayers,
  baseSimPlateLayers,
  baseDiffMarkLayers,
  renderedWorldTiles,
  pageNegRegions,
  draftNegBox,
  rulerLine,
  rulerStats,
  visibleFindings,
  selectedFindingId,
  onMouseDown,
  onMouseMove,
  onEndInteraction,
  onStartSplitDrag,
  wasDragged,
  onFocusFinding,
}: PreviewCanvasProps) {
  const currentPage = job?.pages[pageIdx] ?? null;
  const docW = currentPage ? currentPage.width_mm * BASE_PX_PER_MM : 0;
  const docH = currentPage ? currentPage.height_mm * BASE_PX_PER_MM : 0;
  const canvasTransform = `translate(${view.panX}px, ${view.panY}px) scale(${view.scale})`;
  const isReg = appMode === "registration";
  const showRegHighlight =
    isReg &&
    Boolean(regOverlayKey) &&
    (regViewMode === "highlight" || (regViewMode === "split" && regHighlightGaps));

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [stageSize, setStageSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 });
  const [imgTick, setImgTick] = useState(0);
  const tickRafRef = useRef<number | null>(null);

  const scheduleImgRedraw = useCallback(() => {
    if (tickRafRef.current !== null) return;
    tickRafRef.current = window.requestAnimationFrame(() => {
      tickRafRef.current = null;
      setImgTick((n) => n + 1);
    });
  }, []);

  const imgCacheRef = useRef<CanvasImageCache | null>(null);
  if (!imgCacheRef.current) {
    imgCacheRef.current = new CanvasImageCache(scheduleImgRedraw, 960);
  }

  useEffect(() => {
    const cache = imgCacheRef.current;
    return () => {
      if (tickRafRef.current !== null) window.cancelAnimationFrame(tickRafRef.current);
      cache?.clear();
    };
  }, []);

  // ステージのリサイズに追従して単一ビューポート <canvas> の解像度を厳密更新
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const syncSize = () => {
      const w = el.clientWidth;
      const h = el.clientHeight;
      setStageSize((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };
    syncSize();
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(syncSize);
      ro.observe(el);
      return () => ro.disconnect();
    }
    window.addEventListener("resize", syncSize);
    return () => window.removeEventListener("resize", syncSize);
  }, [stageRef]);

  // 高倍率時の 1200 dpi 白フチ強調タイル一覧
  const visibleRegGapTileRects = useMemo(() => {
    if (!showRegHighlight || !regOverlayKey || isOverviewSim || !tileGridView || !currentPage) {
      return [];
    }
    const list: { key: string; tx: number; ty: number; x0: number; y0: number; x1: number; y1: number }[] = [];
    for (const k of regGapTiles) {
      const [txS, tyS] = k.split("_");
      const tx = Number(txS);
      const ty = Number(tyS);
      if (!Number.isInteger(tx) || !Number.isInteger(ty)) continue;
      if (
        tx >= tileGridView.tx0 - 1 &&
        tx <= tileGridView.tx1 + 1 &&
        ty >= tileGridView.ty0 - 1 &&
        ty <= tileGridView.ty1 + 1
      ) {
        list.push({
          key: k,
          tx,
          ty,
          x0: tx * WORLD_TILE_MM,
          y0: ty * WORLD_TILE_MM,
          x1: Math.min(currentPage.width_mm, (tx + 1) * WORLD_TILE_MM),
          y1: Math.min(currentPage.height_mm, (ty + 1) * WORLD_TILE_MM),
        });
      }
    }
    return list;
  }, [showRegHighlight, regOverlayKey, isOverviewSim, tileGridView, currentPage, regGapTiles]);

  // 単一ビューポート HTML5 <canvas> コンポジタ描画
  // - CSS mix-blend-mode × 巨大 transform:scale() による Chromium GPU タイル破損・帯状欠けを 100% 根絶
  // - 画面サイズ固定 VRAM (~4MB) で 50%〜4000%・多版特色・版ズレ移動・カラー/モノクロ切替を滑らか描画
  useEffect(() => {
    void imgTick;
    const canvas = canvasRef.current;
    const cache = imgCacheRef.current;
    if (!canvas || !cache) return;
    const sw = stageSize.w;
    const sh = stageSize.h;
    if (sw <= 0 || sh <= 0) return;

    const dpr = Math.min(2.0, window.devicePixelRatio || 1);
    const targetW = Math.max(1, Math.round(sw * dpr));
    const targetH = Math.max(1, Math.round(sh * dpr));
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, sw, sh);

    if (!job || !currentPage || basePlateLayers.length === 0) return;

    const scalePx = BASE_PX_PER_MM * view.scale;
    const pageX = view.panX;
    const pageY = view.panY;
    const pageW = docW * view.scale;
    const pageH = docH * view.scale;
    const activeUrls = new Set<string>();

    const loadImg = (url: string | undefined | null): HTMLImageElement | null => {
      if (!url) return null;
      activeUrls.add(url);
      return cache.get(url);
    };

    // 4000% 等の極端な拡大でも Skia/D3D11 座標オーバーフローや過剰描画を防ぐ可視領域ソースクロップ描画
    const drawClipped = (
      img: HTMLImageElement,
      dx: number,
      dy: number,
      dw: number,
      dh: number
    ) => {
      if (dw <= 0 || dh <= 0) return;
      const vx0 = Math.max(0, dx);
      const vy0 = Math.max(0, dy);
      const vx1 = Math.min(sw, dx + dw);
      const vy1 = Math.min(sh, dy + dh);
      if (vx1 <= vx0 || vy1 <= vy0) return;
      const nw = img.naturalWidth;
      const nh = img.naturalHeight;
      if (nw <= 0 || nh <= 0) return;
      const sx = ((vx0 - dx) / dw) * nw;
      const sy = ((vy0 - dy) / dh) * nh;
      const sWidth = ((vx1 - vx0) / dw) * nw;
      const sHeight = ((vy1 - vy0) / dh) * nh;
      ctx.drawImage(img, sx, sy, sWidth, sHeight, vx0, vy0, vx1 - vx0, vy1 - vy0);
    };

    const drawBasePlates = (
      layers: PlateLayerPair[],
      shifts?: PlateShifts | null
    ) => {
      ctx.globalCompositeOperation = "multiply";
      for (const layer of layers) {
        if (enabledPlates[layer.name] === false) continue;
        const url = plateMono ? layer.monoUrl : layer.colorUrl;
        const img = loadImg(url);
        if (!img) continue;
        let dx = 0;
        let dy = 0;
        if (shifts) {
          const pair = shifts[layer.name];
          if (pair) {
            dx = pair[0] * scalePx;
            dy = pair[1] * scalePx;
          }
        }
        drawClipped(img, pageX + dx, pageY + dy, pageW, pageH);
      }
    };

    const fillVisiblePageWhite = () => {
      const vx0 = Math.max(0, pageX);
      const vy0 = Math.max(0, pageY);
      const vx1 = Math.min(sw, pageX + pageW);
      const vy1 = Math.min(sh, pageY + pageH);
      if (vx1 > vx0 && vy1 > vy0) {
        ctx.fillRect(vx0, vy0, vx1 - vx0, vy1 - vy0);
      }
    };

    const drawBeforePane = (clipX: number, clipW: number) => {
      if (clipW <= 0) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(clipX, 0, clipW, sh);
      ctx.clip();
      ctx.beginPath();
      ctx.rect(pageX, pageY, pageW, pageH);
      ctx.clip();

      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#ffffff";
      fillVisiblePageWhite();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      drawBasePlates(basePlateLayers, null);

      if (!isOverviewSim) {
        for (const tile of renderedWorldTiles) {
          const imgs: HTMLImageElement[] = [];
          let ready = true;
          for (const pname of tile.activePlates) {
            const hasAny = Boolean(tile.beforeMono[pname] || tile.beforeColor[pname]);
            if (!hasAny) {
              ready = false;
              break;
            }
            if (enabledPlates[pname] === false) continue;
            const url = plateMono ? tile.beforeMono[pname] : tile.beforeColor[pname];
            if (!url) continue;
            const im = loadImg(url);
            if (!im) {
              ready = false;
              break;
            }
            imgs.push(im);
          }
          if (!ready) continue;
          const rx0 = Math.round(pageX + tile.x0 * scalePx);
          const ry0 = Math.round(pageY + tile.y0 * scalePx);
          const rx1 = Math.round(pageX + tile.x1 * scalePx);
          const ry1 = Math.round(pageY + tile.y1 * scalePx);
          const rw = rx1 - rx0;
          const rh = ry1 - ry0;
          if (rw <= 0 || rh <= 0 || rx1 <= 0 || ry1 <= 0 || rx0 >= sw || ry0 >= sh) continue;
          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(rx0, ry0, rw, rh);
          ctx.globalCompositeOperation = "multiply";
          for (const im of imgs) {
            drawClipped(im, rx0, ry0, rw, rh);
          }
        }
      }
      ctx.restore();
    };

    const drawAfterPane = (clipX: number, clipW: number) => {
      if (clipW <= 0) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(clipX, 0, clipW, sh);
      ctx.clip();
      ctx.beginPath();
      ctx.rect(pageX, pageY, pageW, pageH);
      ctx.clip();

      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#ffffff";
      fillVisiblePageWhite();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      drawBasePlates(baseSimPlateLayers.length > 0 ? baseSimPlateLayers : basePlateLayers, null);

      if (!isOverviewSim) {
        for (const tile of renderedWorldTiles) {
          if (tile.afterKey !== simConfigKey) continue;
          const imgs: HTMLImageElement[] = [];
          let ready = true;
          for (const pname of tile.activePlates) {
            const isSim = simPlateSet.has(pname);
            const hasAny = isSim
              ? Boolean(tile.afterMono[pname] || tile.afterColor[pname])
              : Boolean(tile.beforeMono[pname] || tile.beforeColor[pname]);
            if (!hasAny) {
              ready = false;
              break;
            }
            if (enabledPlates[pname] === false) continue;
            const url = isSim
              ? plateMono
                ? tile.afterMono[pname]
                : tile.afterColor[pname]
              : plateMono
                ? tile.beforeMono[pname]
                : tile.beforeColor[pname];
            if (!url) continue;
            const im = loadImg(url);
            if (!im) {
              ready = false;
              break;
            }
            imgs.push(im);
          }
          if (!ready) continue;
          const rx0 = Math.round(pageX + tile.x0 * scalePx);
          const ry0 = Math.round(pageY + tile.y0 * scalePx);
          const rx1 = Math.round(pageX + tile.x1 * scalePx);
          const ry1 = Math.round(pageY + tile.y1 * scalePx);
          const rw = rx1 - rx0;
          const rh = ry1 - ry0;
          if (rw <= 0 || rh <= 0 || rx1 <= 0 || ry1 <= 0 || rx0 >= sw || ry0 >= sh) continue;
          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(rx0, ry0, rw, rh);
          ctx.globalCompositeOperation = "multiply";
          for (const im of imgs) {
            drawClipped(im, rx0, ry0, rw, rh);
          }
        }
      }
      ctx.restore();
    };

    const drawDiffPane = (clipX: number, clipW: number) => {
      if (clipW <= 0) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(clipX, 0, clipW, sh);
      ctx.clip();
      ctx.beginPath();
      ctx.rect(pageX, pageY, pageW, pageH);
      ctx.clip();

      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#ffffff";
      fillVisiblePageWhite();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      drawBasePlates(basePlateLayers, null);
      // 淡色背景（opacity: 0.55 on #fff と等価）
      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
      fillVisiblePageWhite();
      for (const layer of baseDiffMarkLayers) {
        if (enabledPlates[layer.name] === false) continue;
        const im = loadImg(layer.url);
        if (im) drawClipped(im, pageX, pageY, pageW, pageH);
      }

      if (!isOverviewSim) {
        for (const tile of renderedWorldTiles) {
          if (tile.diffKey !== simConfigKey) continue;
          const bgImgs: HTMLImageElement[] = [];
          const dmImgs: HTMLImageElement[] = [];
          let ready = true;
          for (const pname of tile.activePlates) {
            if (!tile.beforeMono[pname] && !tile.beforeColor[pname]) {
              ready = false;
              break;
            }
            if (enabledPlates[pname] === false) continue;
            const bUrl = plateMono ? tile.beforeMono[pname] : tile.beforeColor[pname];
            if (bUrl) {
              const im = loadImg(bUrl);
              if (!im) {
                ready = false;
                break;
              }
              bgImgs.push(im);
            }
            if (simPlateSet.has(pname) && tile.diffMarks[pname]) {
              const dm = loadImg(tile.diffMarks[pname]);
              if (!dm) {
                ready = false;
                break;
              }
              dmImgs.push(dm);
            }
          }
          if (!ready) continue;
          const rx0 = Math.round(pageX + tile.x0 * scalePx);
          const ry0 = Math.round(pageY + tile.y0 * scalePx);
          const rx1 = Math.round(pageX + tile.x1 * scalePx);
          const ry1 = Math.round(pageY + tile.y1 * scalePx);
          const rw = rx1 - rx0;
          const rh = ry1 - ry0;
          if (rw <= 0 || rh <= 0 || rx1 <= 0 || ry1 <= 0 || rx0 >= sw || ry0 >= sh) continue;
          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = "#ffffff";
          ctx.fillRect(rx0, ry0, rw, rh);
          ctx.globalCompositeOperation = "multiply";
          for (const im of bgImgs) {
            drawClipped(im, rx0, ry0, rw, rh);
          }
          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
          ctx.fillRect(rx0, ry0, rw, rh);
          for (const dm of dmImgs) {
            drawClipped(dm, rx0, ry0, rw, rh);
          }
        }
      }
      ctx.restore();
    };

    const drawRegPane = (clipX: number, clipW: number, withHighlight: boolean) => {
      if (clipW <= 0) return;
      ctx.save();
      ctx.beginPath();
      ctx.rect(clipX, 0, clipW, sh);
      ctx.clip();
      ctx.beginPath();
      ctx.rect(pageX, pageY, pageW, pageH);
      ctx.clip();

      ctx.globalCompositeOperation = "source-over";
      ctx.fillStyle = "#ffffff";
      fillVisiblePageWhite();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = "high";
      drawBasePlates(basePlateLayers, regShifts);

      if (!isOverviewSim && tileGridView) {
        const readyTiles: CachedWorldTile[] = [];
        const readyKeySet = new Set<string>();
        const tileImgLookup = new Map<string, HTMLImageElement>();

        for (const tile of renderedWorldTiles) {
          let ok = true;
          for (const pname of tile.activePlates) {
            if (!tile.beforeMono[pname] && !tile.beforeColor[pname]) {
              ok = false;
              break;
            }
            if (enabledPlates[pname] === false) continue;
            const url = plateMono ? tile.beforeMono[pname] : tile.beforeColor[pname];
            if (!url) continue;
            const im = loadImg(url);
            if (!im) {
              ok = false;
              break;
            }
            tileImgLookup.set(`${tile.key}\u0000${pname}`, im);
          }
          if (ok) {
            readyTiles.push(tile);
            readyKeySet.add(tile.key);
          }
        }

        if (readyTiles.length > 0) {
          let allVisibleReady = true;
          for (let ty = tileGridView.ty0; ty <= tileGridView.ty1; ty++) {
            for (let tx = tileGridView.tx0; tx <= tileGridView.tx1; tx++) {
              if (!readyKeySet.has(`${tx}_${ty}`)) {
                allVisibleReady = false;
                break;
              }
            }
            if (!allVisibleReady) break;
          }

          ctx.save();
          ctx.beginPath();
          if (allVisibleReady) {
            const gx0 = Math.round(pageX + tileGridView.tx0 * WORLD_TILE_MM * scalePx);
            const gy0 = Math.round(pageY + tileGridView.ty0 * WORLD_TILE_MM * scalePx);
            const gx1 = Math.round(
              pageX + Math.min(currentPage.width_mm, (tileGridView.tx1 + 1) * WORLD_TILE_MM) * scalePx
            );
            const gy1 = Math.round(
              pageY + Math.min(currentPage.height_mm, (tileGridView.ty1 + 1) * WORLD_TILE_MM) * scalePx
            );
            ctx.rect(gx0, gy0, gx1 - gx0, gy1 - gy0);
          } else {
            for (const tile of readyTiles) {
              const rx0 = Math.round(pageX + tile.x0 * scalePx);
              const ry0 = Math.round(pageY + tile.y0 * scalePx);
              const rx1 = Math.round(pageX + tile.x1 * scalePx);
              const ry1 = Math.round(pageY + tile.y1 * scalePx);
              ctx.rect(rx0, ry0, rx1 - rx0, ry1 - ry0);
            }
          }
          ctx.clip();

          ctx.globalCompositeOperation = "source-over";
          ctx.fillStyle = "#ffffff";
          fillVisiblePageWhite();
          ctx.globalCompositeOperation = "multiply";

          for (const ink of job.inks) {
            if (enabledPlates[ink.name] === false) continue;
            const [dxMm, dyMm] = regShifts[ink.name] ?? [0, 0];
            const sdx = dxMm * scalePx;
            const sdy = dyMm * scalePx;
            for (const tile of readyTiles) {
              const im = tileImgLookup.get(`${tile.key}\u0000${ink.name}`);
              if (!im) continue;
              const rx0 = Math.round(pageX + tile.x0 * scalePx + sdx);
              const ry0 = Math.round(pageY + tile.y0 * scalePx + sdy);
              const rx1 = Math.round(pageX + tile.x1 * scalePx + sdx);
              const ry1 = Math.round(pageY + tile.y1 * scalePx + sdy);
              if (rx1 > rx0 && ry1 > ry0) {
                drawClipped(im, rx0, ry0, rx1 - rx0, ry1 - ry0);
              }
            }
          }
          ctx.restore();
        }
      }

      if (withHighlight && regOverlayKey) {
        ctx.save();
        ctx.globalCompositeOperation = "source-over";
        if (isOverviewSim) {
          const ovImg = loadImg(buildRegOverlayUrl(job.job_id, pageIdx, regOverlayKey));
          if (ovImg) {
            ctx.imageSmoothingEnabled = true;
            drawClipped(ovImg, pageX, pageY, pageW, pageH);
          }
        } else {
          ctx.imageSmoothingEnabled = false;
          for (const tr of visibleRegGapTileRects) {
            const ovImg = loadImg(buildRegTileOverlayUrl(job.job_id, pageIdx, tr.tx, tr.ty, regOverlayKey));
            if (!ovImg) continue;
            const rx0 = Math.round(pageX + tr.x0 * scalePx);
            const ry0 = Math.round(pageY + tr.y0 * scalePx);
            const rx1 = Math.round(pageX + tr.x1 * scalePx);
            const ry1 = Math.round(pageY + tr.y1 * scalePx);
            if (rx1 > rx0 && ry1 > ry0) {
              drawClipped(ovImg, rx0, ry0, rx1 - rx0, ry1 - ry0);
            }
          }
        }
        ctx.restore();
      }
      ctx.restore();
    };

    // ページ背面のドロップシャドウを描画（極端な高倍率時はビューポート近傍へクランプ）
    const shX0 = Math.max(-48, pageX);
    const shY0 = Math.max(-48, pageY);
    const shX1 = Math.min(sw + 48, pageX + pageW);
    const shY1 = Math.min(sh + 48, pageY + pageH);
    if (shX1 > shX0 && shY1 > shY0) {
      ctx.save();
      ctx.shadowColor = "rgba(0, 0, 0, 0.65)";
      ctx.shadowBlur = 24;
      ctx.shadowOffsetY = 6;
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(shX0, shY0, shX1 - shX0, shY1 - shY0);
      ctx.restore();
    }

    const splitX = Math.round((sw * splitPct) / 100);
    if (!isReg) {
      if (previewMode === "before") {
        drawBeforePane(0, sw);
      } else if (previewMode === "after") {
        drawAfterPane(0, sw);
      } else if (previewMode === "diff") {
        drawDiffPane(0, sw);
      } else {
        drawBeforePane(0, splitX);
        if (splitRightMode === "after") {
          drawAfterPane(splitX, sw - splitX);
        } else {
          drawDiffPane(splitX, sw - splitX);
        }
      }
    } else if (regViewMode === "split") {
      drawBeforePane(0, splitX);
      drawRegPane(splitX, sw - splitX, showRegHighlight);
    } else {
      drawRegPane(0, sw, showRegHighlight);
    }

    cache.pruneExcept(activeUrls);
  }, [
    imgTick,
    stageSize,
    job,
    currentPage,
    pageIdx,
    docW,
    docH,
    view,
    isReg,
    previewMode,
    splitRightMode,
    splitPct,
    regViewMode,
    regShifts,
    showRegHighlight,
    regOverlayKey,
    visibleRegGapTileRects,
    plateMono,
    enabledPlates,
    simPlateSet,
    simConfigKey,
    isOverviewSim,
    tileGridView,
    basePlateLayers,
    baseSimPlateLayers,
    baseDiffMarkLayers,
    renderedWorldTiles,
  ]);

  return (
    <div
      ref={stageRef}
      className={`stage ${job && !drawNegMode && !rulerMode ? "pannable" : ""} ${isPanning ? "panning" : ""} ${drawNegMode || rulerMode ? "drawing-neg" : ""}`}
      onMouseDown={onMouseDown}
      onMouseMove={onMouseMove}
      onMouseUp={onEndInteraction}
      onMouseLeave={onEndInteraction}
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

      <canvas ref={canvasRef} className="preview-stage-canvas" />

      {job && currentPage && basePlateLayers.length > 0 && (
        <>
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
              {!isReg && pageNegRegions.map((r, i) => {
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

              {!isReg && draftNegBox && (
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
                const color = isReg
                  ? f.severity === "NG"
                    ? "#ec4899"
                    : "#f97316"
                  : f.severity === "NG"
                    ? "#ef4444"
                    : "#f59e0b";
                const selected = f.id === selectedFindingId;
                const sw = Math.max(0.12, (selected ? 0.9 : 0.45) / Math.sqrt(view.scale));
                const badgeR = Math.max(0.9, 2.4 / Math.sqrt(view.scale));
                return (
                  <g
                    key={f.id}
                    className="finding-box"
                    onClick={(ev) => {
                      ev.stopPropagation();
                      if (wasDragged()) return;
                      onFocusFinding(f);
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

          {((!isReg && previewMode === "split") || (isReg && regViewMode === "split")) && (
            <>
              <div className="split-badge split-badge-left">
                {isReg ? t.regSplitLeft : t.splitBadgeLeft}
              </div>
              <div className="split-badge split-badge-right">
                {isReg
                  ? t.regSplitRight
                  : splitRightMode === "after"
                    ? t.splitBadgeRightAfter
                    : t.splitBadgeRightDiff}
              </div>
              <div
                className="split-divider"
                style={{ left: `${splitPct}%` }}
                onMouseDown={(e) => {
                  e.preventDefault();
                  onStartSplitDrag(e);
                }}
              >
                <div className="split-handle">◀ ▶</div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  );
});
