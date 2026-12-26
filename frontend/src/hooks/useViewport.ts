import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Finding, JobSummary, NegativeRegion } from "../types";
import { BASE_PX_PER_MM } from "./useWorldTileCache";

// 論理座標: 1mm = 4px（scale = 15.0 で 1500%、最大 4000% まで無段階拡大）
const MIN_SCALE = 0.05;
const MAX_SCALE = 40.0;

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

export interface RulerLineState {
  page: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

interface UseViewportArgs {
  job: JobSummary | null;
  pageIdx: number;
  setPageIdx: React.Dispatch<React.SetStateAction<number>>;
  drawNegMode: boolean;
  setDrawNegMode: React.Dispatch<React.SetStateAction<boolean>>;
  rulerMode: boolean;
  setNegativeRegions: React.Dispatch<React.SetStateAction<NegativeRegion[]>>;
  setSelectedFindingId: React.Dispatch<React.SetStateAction<string | null>>;
}

export function useViewport({
  job,
  pageIdx,
  setPageIdx,
  drawNegMode,
  setDrawNegMode,
  rulerMode,
  setNegativeRegions,
  setSelectedFindingId,
}: UseViewportArgs) {
  const currentPage = job?.pages[pageIdx] ?? null;

  const stageRef = useRef<HTMLDivElement | null>(null);
  const [view, setView] = useState({ scale: 1.0, panX: 24, panY: 24 });
  const [animateView, setAnimateView] = useState(false);
  const [isPanning, setIsPanning] = useState(false);
  const [splitPct, setSplitPct] = useState(50);
  const splitDraggingRef = useRef(false);

  const [draftNegBox, setDraftNegBox] = useState<[number, number, number, number] | null>(null);
  const negDragStartRef = useRef<{ xMm: number; yMm: number } | null>(null);

  const [rulerLine, setRulerLine] = useState<RulerLineState | null>(null);
  const rulerDragRef = useRef<{ active: boolean; x1: number; y1: number }>({
    active: false,
    x1: 0,
    y1: 0,
  });

  const dragRef = useRef<{
    active: boolean;
    startX: number;
    startY: number;
    origPanX: number;
    origPanY: number;
    moved: boolean;
  }>({ active: false, startX: 0, startY: 0, origPanX: 0, origPanY: 0, moved: false });
  const panRafRef = useRef<number | null>(null);
  const pendingPanRef = useRef<{ panX: number; panY: number } | null>(null);
  const wheelRafRef = useRef<number | null>(null);
  const pendingWheelRef = useRef<{ factor: number; mx: number; my: number } | null>(null);
  const tweenRafRef = useRef<number | null>(null);
  const viewRef = useRef(view);
  viewRef.current = view;

  const cancelTween = useCallback(() => {
    if (tweenRafRef.current !== null) {
      window.cancelAnimationFrame(tweenRafRef.current);
      tweenRafRef.current = null;
    }
  }, []);

  const transitionViewTo = useCallback(
    (target: { scale: number; panX: number; panY: number }, smooth: boolean) => {
      cancelTween();
      setAnimateView(false);
      if (!smooth) {
        setView(target);
        return;
      }
      const start = { ...viewRef.current };
      const t0 = performance.now();
      const durationMs = 175;
      const step = (now: number) => {
        const u = Math.min(1, (now - t0) / durationMs);
        const ease = 1 - Math.pow(1 - u, 3);
        setView({
          scale: start.scale + (target.scale - start.scale) * ease,
          panX: start.panX + (target.panX - start.panX) * ease,
          panY: start.panY + (target.panY - start.panY) * ease,
        });
        if (u < 1) {
          tweenRafRef.current = window.requestAnimationFrame(step);
        } else {
          tweenRafRef.current = null;
        }
      };
      tweenRafRef.current = window.requestAnimationFrame(step);
    },
    [cancelTween]
  );

  useEffect(() => {
    return () => {
      if (panRafRef.current !== null) window.cancelAnimationFrame(panRafRef.current);
      if (wheelRafRef.current !== null) window.cancelAnimationFrame(wheelRafRef.current);
      if (tweenRafRef.current !== null) window.cancelAnimationFrame(tweenRafRef.current);
    };
  }, []);

  const clearRuler = useCallback(() => setRulerLine(null), []);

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
      transitionViewTo({ scale: s, panX: (sw - docW * s) / 2, panY: (sh - docH * s) / 2 }, smooth);
    },
    [currentPage, transitionViewTo]
  );

  const handleFitView = useCallback(() => fitToStage(null, true), [fitToStage]);

  const zoomByFactor = useCallback(
    (factor: number) => {
      const stage = stageRef.current;
      if (!stage) return;
      const cx = stage.clientWidth / 2;
      const cy = stage.clientHeight / 2;
      const prev = viewRef.current;
      const nextScale = clamp(prev.scale * factor, MIN_SCALE, MAX_SCALE);
      const docX = (cx - prev.panX) / prev.scale;
      const docY = (cy - prev.panY) / prev.scale;
      transitionViewTo(
        { scale: nextScale, panX: cx - docX * nextScale, panY: cy - docY * nextScale },
        true
      );
    },
    [transitionViewTo]
  );

  const handleZoomOut = useCallback(() => zoomByFactor(1 / 1.35), [zoomByFactor]);
  const handleZoomIn = useCallback(() => zoomByFactor(1.35), [zoomByFactor]);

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
      transitionViewTo(
        {
          scale: targetScale,
          panX: sw * 0.5 - cx * BASE_PX_PER_MM * targetScale,
          panY: sh * 0.5 - cy * BASE_PX_PER_MM * targetScale,
        },
        true
      );
    },
    [job, pageIdx, setPageIdx, setSelectedFindingId, transitionViewTo]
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
      transitionViewTo(
        {
          scale: targetScale,
          panX: sw * 0.5 - cx * BASE_PX_PER_MM * targetScale,
          panY: sh * 0.5 - cy * BASE_PX_PER_MM * targetScale,
        },
        true
      );
    },
    [transitionViewTo]
  );

  // マウスホイール: カーソル位置中心ズーム（rAF コアレスで高速スクロール時も 60/120fps を維持）
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      if (!job) return;
      e.preventDefault();
      cancelTween();
      const rect = el.getBoundingClientRect();
      const mx = e.clientX - rect.left;
      const my = e.clientY - rect.top;
      const factor = e.deltaY < 0 ? 1.25 : 1 / 1.25;
      const prevPending = pendingWheelRef.current;
      pendingWheelRef.current = {
        factor: prevPending ? prevPending.factor * factor : factor,
        mx,
        my,
      };
      if (wheelRafRef.current === null) {
        wheelRafRef.current = window.requestAnimationFrame(() => {
          wheelRafRef.current = null;
          const req = pendingWheelRef.current;
          pendingWheelRef.current = null;
          if (!req) return;
          setAnimateView(false);
          setView((prev) => {
            const nextScale = clamp(prev.scale * req.factor, MIN_SCALE, MAX_SCALE);
            const docX = (req.mx - prev.panX) / prev.scale;
            const docY = (req.my - prev.panY) / prev.scale;
            return {
              scale: nextScale,
              panX: req.mx - docX * nextScale,
              panY: req.my - docY * nextScale,
            };
          });
        });
      }
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => {
      el.removeEventListener("wheel", onWheel);
      if (wheelRafRef.current !== null) {
        window.cancelAnimationFrame(wheelRafRef.current);
        wheelRafRef.current = null;
      }
      pendingWheelRef.current = null;
    };
  }, [job]);

  const clientToMm = useCallback(
    (clientX: number, clientY: number): { xMm: number; yMm: number } | null => {
      const stage = stageRef.current;
      if (!stage || !currentPage) return null;
      const rect = stage.getBoundingClientRect();
      return {
        xMm: clamp((clientX - rect.left - view.panX) / (BASE_PX_PER_MM * view.scale), 0, currentPage.width_mm),
        yMm: clamp((clientY - rect.top - view.panY) / (BASE_PX_PER_MM * view.scale), 0, currentPage.height_mm),
      };
    },
    [currentPage, view]
  );

  const handleStageMouseDown = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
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
      cancelTween();
      setAnimateView(false);
      setIsPanning(true);
      dragRef.current = {
        active: true,
        startX: e.clientX,
        startY: e.clientY,
        origPanX: viewRef.current.panX,
        origPanY: viewRef.current.panY,
        moved: false,
      };
    },
    [job, rulerMode, drawNegMode, clientToMm, pageIdx, cancelTween]
  );

  const handleStageMouseMove = useCallback(
    (e: React.MouseEvent<HTMLDivElement>) => {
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
        pendingPanRef.current = {
          panX: dragRef.current.origPanX + dx,
          panY: dragRef.current.origPanY + dy,
        };
        if (panRafRef.current === null) {
          panRafRef.current = window.requestAnimationFrame(() => {
            panRafRef.current = null;
            const nextPan = pendingPanRef.current;
            pendingPanRef.current = null;
            if (!nextPan) return;
            setView((prev) => ({
              ...prev,
              panX: nextPan.panX,
              panY: nextPan.panY,
            }));
          });
        }
      }
    },
    [clientToMm, pageIdx]
  );

  const endInteraction = useCallback(() => {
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
      if (panRafRef.current !== null) {
        window.cancelAnimationFrame(panRafRef.current);
        panRafRef.current = null;
      }
      const flushPan = pendingPanRef.current;
      pendingPanRef.current = null;
      if (flushPan) {
        setView((prev) => ({ ...prev, panX: flushPan.panX, panY: flushPan.panY }));
      }
      setIsPanning(false);
    }
  }, [draftNegBox, pageIdx, setDrawNegMode, setNegativeRegions]);

  const startSplitDrag = useCallback((e: React.MouseEvent) => {
    e.stopPropagation();
    splitDraggingRef.current = true;
  }, []);

  const wasDragged = useCallback(() => dragRef.current.moved, []);

  const rulerStats = useMemo(() => {
    if (!rulerLine || rulerLine.page !== pageIdx) return null;
    const dx = Math.abs(rulerLine.x2 - rulerLine.x1);
    const dy = Math.abs(rulerLine.y2 - rulerLine.y1);
    return { dist: Math.hypot(dx, dy), dx, dy };
  }, [rulerLine, pageIdx]);

  return {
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
  };
}
