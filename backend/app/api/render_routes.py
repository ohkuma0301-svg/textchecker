"""プレビュー・版別分版・24mm ワールドタイル・白抜き自動検出用 FastAPI ルーター。"""

from __future__ import annotations

import io
from typing import Any, Literal

import anyio
import cv2
import numpy as np
import pymupdf
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field

from ..checks.print_sim import detect_negative_text_regions
from ..render import (
    compose_plates,
    encode_fast_png,
    encode_single_plate_png,
    find_ghostscript,
    sample_ink_values,
)
from ..sim import (
    build_world_tiles_bundle,
    prepare_viewport_sim,
    prepare_world_tiles,
    render_base_sim_layer_png,
    render_viewport_sim,
    render_world_tile_layer_png,
)
from ..sim.tile_renderer import try_get_cached_world_tile_layer_png
from ..sim.registration import (
    analyze_registration_white_gaps,
    encode_reg_gap_overlay_png,
    get_reg_tile_overlay_png,
)
from .job_store import (
    JobStore,
    build_sim_params,
    effective_dpi,
    ensure_base_plates,
    ensure_sep,
    parse_neg_boxes,
    parse_plate_list,
    plate_display_rgb,
)


class RegistrationAnalyzeRequest(BaseModel):
    shifts: dict[str, tuple[float, float]] = Field(default_factory=dict)
    enabled_plates: list[str] | None = None
    min_gap_mm: float = Field(default=0.03, ge=0.01, le=2.0)


def build_render_router(jobs: JobStore, max_preview_px: int) -> APIRouter:
    router = APIRouter()

    def _require_job_page(job_id: str, page_idx: int):
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        return job, job.doc.pages[page_idx]

    @router.post("/api/jobs/{job_id}/pages/{page_idx}/registration/analyze")
    def analyze_registration(
        job_id: str,
        page_idx: int,
        req: RegistrationAnalyzeRequest,
    ) -> dict[str, Any]:
        """見当ズレ（版ズレ）設定に対する白フチ（隙間・トラッピング不足）を適応 DPI (254/600 dpi) で自動検出しハイライトを生成する。"""
        job, pg = _require_job_page(job_id, page_idx)
        covs = ensure_base_plates(job, page_idx)
        clamped_shifts = {
            str(k): (
                max(-10.0, min(10.0, float(v[0]))),
                max(-10.0, min(10.0, float(v[1]))),
            )
            for k, v in req.shifts.items()
            if len(v) == 2
        }
        return analyze_registration_white_gaps(
            pdf_path=job.pdf_path,
            page_idx=page_idx,
            page_w_mm=pg.width_mm,
            page_h_mm=pg.height_mm,
            inks=job.doc.inks,
            base_covs=covs,
            shifts_mm=clamped_shifts,
            enabled_plates=req.enabled_plates,
            min_gap_mm=req.min_gap_mm,
            reg_cache=job.reg_cache,
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/registration/overlay")
    async def get_registration_overlay(
        job_id: str,
        page_idx: int,
        key: str = Query(...),
    ) -> Response:
        """フルページ用の白フチ強調透過 PNG を返す。"""
        job, _ = _require_job_page(job_id, page_idx)
        entry = job.reg_cache.get_overlay(key)
        if entry is None or entry.page_idx != page_idx:
            return Response(
                content=encode_reg_gap_overlay_png(np.zeros((16, 16), dtype=np.uint8)),
                media_type="image/png",
            )
        return Response(
            content=entry.overview_png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/registration/tile-overlay/{tx}/{ty}")
    async def get_registration_tile_overlay(
        job_id: str,
        page_idx: int,
        tx: int,
        ty: int,
        key: str = Query(...),
    ) -> Response:
        """高解像度 24mm タイル単位の白フチ強調透過 PNG を返す。"""
        job, _ = _require_job_page(job_id, page_idx)
        png = get_reg_tile_overlay_png(job.reg_cache, key, tx, ty)
        if png is None:
            png = encode_reg_gap_overlay_png(np.zeros((16, 16), dtype=np.uint8))
        return Response(
            content=png,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.post("/api/jobs/{job_id}/pages/{page_idx}/detect-negative-regions")
    def auto_detect_negative_regions(
        job_id: str,
        page_idx: int,
        plates: str | None = Query(None, description="対象版名（カンマ区切り）。省略時は全版"),
    ) -> dict[str, Any]:
        """ベタ領域内に抜かれた白抜き文字（ネガ領域）候補を自動検出し bbox 一覧を返す。"""
        job, pg = _require_job_page(job_id, page_idx)
        covs = ensure_base_plates(job, page_idx)
        target_list = parse_plate_list(plates)
        regions = detect_negative_text_regions(
            covs, pg.width_mm, pg.height_mm, target_plates=target_list
        )
        return {"page": page_idx, "regions": regions}

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/render")
    def render_page(
        job_id: str,
        page_idx: int,
        overprint: bool = Query(True),
        plates: str | None = Query(None, description="カンマ区切りの版名。省略時は全版"),
        grayscale: bool = Query(False),
        dpi: int = Query(150, ge=72, le=600),
    ) -> Response:
        job, pg = _require_job_page(job_id, page_idx)

        if plates is None and not grayscale and overprint:
            eff_dpi = effective_dpi(pg.width_mm, pg.height_mm, dpi, max_preview_px)
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(dpi=eff_dpi, alpha=False)
                return Response(content=pix.tobytes("png"), media_type="image/png")

        enabled = parse_plate_list(plates)
        has_spots = any(i.kind == "spot" for i in job.doc.inks.values())

        if (not has_spots or find_ghostscript() is None) and overprint:
            eff_dpi = effective_dpi(pg.width_mm, pg.height_mm, dpi, max_preview_px)
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(dpi=eff_dpi, colorspace=pymupdf.csCMYK, alpha=False)
                cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 4)
            cmyk_names = ("Cyan", "Magenta", "Yellow", "Black")
            sel = list(cmyk_names) if enabled is None else [p for p in enabled if p in cmyk_names]
            h, w, _ = cmyk.shape
            if not sel:
                rgb_out = np.full((h, w, 3), 255, dtype=np.uint8)
            elif grayscale:
                white_rem = np.ones((h, w), dtype=np.float32)
                for pname in sel:
                    idx_ch = cmyk_names.index(pname)
                    white_rem *= 1.0 - (cmyk[:, :, idx_ch].astype(np.float32) / 255.0)
                g_u8 = np.clip(white_rem * 255.0, 0, 255).astype(np.uint8)
                rgb_out = np.repeat(g_u8[:, :, None], 3, axis=2)
            else:
                canvas = np.ones((h, w, 3), dtype=np.float32)
                for pname in sel:
                    idx_ch = cmyk_names.index(pname)
                    cov = cmyk[:, :, idx_ch].astype(np.float32) / 255.0
                    r, g, b = plate_display_rgb(job.doc.inks, pname)
                    canvas[:, :, 0] *= 1.0 - cov * (1.0 - r / 255.0)
                    canvas[:, :, 1] *= 1.0 - cov * (1.0 - g / 255.0)
                    canvas[:, :, 2] *= 1.0 - cov * (1.0 - b / 255.0)
                rgb_out = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
            ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))
            if not ok:
                raise HTTPException(status_code=500, detail="分版プレビューのエンコードに失敗しました。")
            return Response(content=enc.tobytes(), media_type="image/png")

        sep = ensure_sep(job, page_idx, dpi, overprint, max_preview_px)
        img = compose_plates(sep, job.doc.inks, enabled_plates=enabled, single_grayscale=grayscale)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/crop")
    def render_page_crop(
        job_id: str,
        page_idx: int,
        x0: float = Query(...),
        y0: float = Query(...),
        x1: float = Query(...),
        y1: float = Query(...),
        max_px: int = Query(1800, ge=256, le=3200),
    ) -> Response:
        """拡大表示中の領域だけをベクターから直接高解像度（最大 6000dpi）レンダリングして返す。"""
        job, pg = _require_job_page(job_id, page_idx)
        cx0 = max(0.0, min(pg.width_mm, x0))
        cy0 = max(0.0, min(pg.height_mm, y0))
        cx1 = max(cx0 + 0.2, min(pg.width_mm, x1))
        cy1 = max(cy0 + 0.2, min(pg.height_mm, y1))

        mm_to_pt = 72.0 / 25.4
        long_mm = max(cx1 - cx0, cy1 - cy0, 0.2)
        dpi = max(150, min(6000, int((max_px * 25.4) / long_mm)))
        clip = pymupdf.Rect(cx0 * mm_to_pt, cy0 * mm_to_pt, cx1 * mm_to_pt, cy1 * mm_to_pt)

        with pymupdf.open(job.pdf_path) as src:
            pix = src[page_idx].get_pixmap(clip=clip, dpi=dpi, alpha=False)
            png_bytes = pix.tobytes("png")
        return Response(content=png_bytes, media_type="image/png")

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/sim-crop")
    def render_sim_crop(
        job_id: str,
        page_idx: int,
        x0: float = Query(...),
        y0: float = Query(...),
        x1: float = Query(...),
        y1: float = Query(...),
        mode: Literal["before", "after", "diff"] = Query("after"),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None, description="JSON 配列 [[x0,y0,x1,y1], ...]"),
        plates: str | None = Query(None, description="カンマ区切りの版名。省略時は全版"),
        sim_plates: str | None = Query(None, description="シミュレーション対象の版名（カンマ区切り）。省略時は全版"),
        mono: bool = Query(False, description="True のとき選択版をモノクロ版表示"),
        max_px: int = Query(1600, ge=256, le=2400),
    ) -> Response:
        """表示領域だけをオンデマンドで固定 2400 dpi 版別物理シミュレーションして PNG で返す。"""
        job, pg = _require_job_page(job_id, page_idx)
        cx0 = max(0.0, min(pg.width_mm, x0))
        cy0 = max(0.0, min(pg.height_mm, y0))
        cx1 = max(cx0 + 0.2, min(pg.width_mm, x1))
        cy1 = max(cy0 + 0.2, min(pg.height_mm, y1))

        enabled_plates = parse_plate_list(plates)
        target_sim_plates = parse_plate_list(sim_plates)

        if mode == "before" and enabled_plates is None and not mono:
            mm_to_pt = 72.0 / 25.4
            long_mm = max(cx1 - cx0, cy1 - cy0, 0.2)
            dpi = max(150, min(2400, int((max_px * 25.4) / long_mm)))
            clip = pymupdf.Rect(cx0 * mm_to_pt, cy0 * mm_to_pt, cx1 * mm_to_pt, cy1 * mm_to_pt)
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(clip=clip, dpi=dpi, alpha=False)
                return Response(content=pix.tobytes("png"), media_type="image/png")

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)

        out_rgb, used_dpi, is_overview = render_viewport_sim(
            pdf_path=job.pdf_path,
            page_idx=page_idx,
            page_w_mm=pg.width_mm,
            page_h_mm=pg.height_mm,
            cx0=cx0,
            cy0=cy0,
            cx1=cx1,
            cy1=cy1,
            mode=mode,
            sim_params=sim_params,
            neg_boxes=parsed_neg,
            max_px=max_px,
            tile_cache=job.sim_tile_cache,
            inks=job.doc.inks,
            enabled_plates=enabled_plates,
            sim_plates=target_sim_plates,
            mono=mono,
        )

        png_bytes = encode_fast_png(out_rgb, color_type=2)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={
                "X-Sim-Dpi": str(int(round(used_dpi))),
                "X-Sim-Overview": "1" if is_overview else "0",
            },
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/plate-layer")
    async def get_base_plate_layer(
        job_id: str,
        page_idx: int,
        plate: str = Query(...),
        mono: bool = Query(False),
    ) -> Response:
        """事前分版済み1版分の乗算合成用PNGをメモリから即座に返す（Photoshop風0ms切替用）。"""
        job, _ = _require_job_page(job_id, page_idx)
        cache_key = (page_idx, plate, bool(mono))
        cached_png = job.base_plate_png_cache.get(cache_key)
        if cached_png is not None:
            return Response(
                content=cached_png,
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=3600"},
            )

        def _build_miss() -> bytes:
            covs = ensure_base_plates(job, page_idx)
            hit = job.base_plate_png_cache.get(cache_key)
            if hit is not None:
                return hit
            w, h = job.base_plate_size.get(page_idx, (16, 16))
            cov_u8 = covs.get(plate)
            if cov_u8 is None:
                out = encode_single_plate_png(np.zeros((h, w), dtype=np.uint8), (255, 255, 255), mono=mono)
            else:
                disp_rgb = plate_display_rgb(job.doc.inks, plate)
                out = encode_single_plate_png(cov_u8, disp_rgb, mono=mono)
            job.base_plate_png_cache[cache_key] = out
            return out

        png_bytes = await anyio.to_thread.run_sync(_build_miss)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/base-sim-layer")
    def get_base_sim_layer(
        job_id: str,
        page_idx: int,
        mode: Literal["after", "diff", "diff_marks"] = Query("after"),
        plate: str | None = Query(None),
        plates: str | None = Query(None),
        sim_plates: str | None = Query(None),
        mono: bool = Query(False),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
    ) -> Response:
        """広域プレビュー用の事前シミュレート版／差分／透過差分マーク PNG を返す。"""
        job, pg = _require_job_page(job_id, page_idx)
        covs = ensure_base_plates(job, page_idx)

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)
        enabled_list = parse_plate_list(plates)
        sim_list = parse_plate_list(sim_plates)

        cache_key = (
            page_idx,
            mode,
            plate or "",
            tuple(enabled_list) if enabled_list is not None else None,
            tuple(sim_list) if sim_list is not None else None,
            bool(mono),
            round(sim_params.min_line_v_mm, 4),
            round(sim_params.min_line_h_mm, 4),
            round(sim_params.min_knockout_v_mm, 4),
            round(sim_params.min_knockout_h_mm, 4),
            round(sim_params.gain_v_mm, 4),
            round(sim_params.gain_h_mm, 4),
            round(sim_params.bleed_strength, 4),
            tuple(sorted((round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)) for b in parsed_neg)),
        )
        with job.base_sim_lock:
            cached_png = job.base_sim_png_cache.get(cache_key)
            if cached_png is not None:
                job.base_sim_png_cache.move_to_end(cache_key)
                return Response(
                    content=cached_png,
                    media_type="image/png",
                    headers={"Cache-Control": "public, max-age=3600"},
                )

        png_bytes = render_base_sim_layer_png(
            base_covs=covs,
            page_w_mm=pg.width_mm,
            page_h_mm=pg.height_mm,
            inks=job.doc.inks,
            sim_params=sim_params,
            neg_boxes=parsed_neg,
            mode=mode,
            plate=plate,
            enabled_plates=enabled_list,
            sim_plates=sim_list,
            mono=mono,
            page_idx=page_idx,
            sim_slice_cache=job.base_sim_slice_cache,
            sim_slice_lock=job.base_sim_lock,
        )
        with job.base_sim_lock:
            job.base_sim_png_cache[cache_key] = png_bytes
            job.base_sim_png_cache.move_to_end(cache_key)
            while len(job.base_sim_png_cache) > 48:
                job.base_sim_png_cache.popitem(last=False)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/world-tiles/prepare")
    def prepare_page_world_tiles(
        job_id: str,
        page_idx: int,
        tiles: str = Query(..., description="カンマ区切りの tx_ty 座標一覧（例: 3_5,4_5）"),
        mode: Literal["before", "after", "diff", "diff_marks"] = Query("after"),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
        sim_plates: str | None = Query(None),
        before_dpi: int = Query(1200, ge=300, le=2400),
        force: bool = Query(False),
    ) -> dict[str, Any]:
        """未キャッシュの 24mm 固定ワールドタイル群だけを一括分版＆並列シミュレートする。"""
        job, pg = _require_job_page(job_id, page_idx)

        coords: list[tuple[int, int]] = []
        for tok in tiles.split(","):
            tok = tok.strip()
            if "_" not in tok:
                continue
            try:
                tx_s, ty_s = tok.split("_", 1)
                coords.append((int(tx_s), int(ty_s)))
            except ValueError:
                continue

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)
        target_sim_plates = parse_plate_list(sim_plates)

        def _on_tile_progress(percent: int, stage: str) -> None:
            with job.progress_lock:
                job.tile_progress = {"running": True, "percent": percent, "stage": stage}

        _on_tile_progress(5, "prepare")
        try:
            res = prepare_world_tiles(
                pdf_path=job.pdf_path,
                page_idx=page_idx,
                page_w_mm=pg.width_mm,
                page_h_mm=pg.height_mm,
                tile_coords=coords,
                sim_params=sim_params,
                neg_boxes=parsed_neg,
                tile_cache=job.sim_tile_cache,
                inks=job.doc.inks,
                mode=mode,
                sim_plates=target_sim_plates,
                progress_cb=_on_tile_progress,
                base_plate_covs=job.base_plate_covs.get(page_idx),
                before_dpi=float(before_dpi),
                force=force,
            )
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 85, "stage": "render"}
            return res
        except Exception:
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 0, "stage": "error"}
            raise

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/world-tiles/bundle")
    async def get_world_tiles_bundle(
        job_id: str,
        page_idx: int,
        tiles: str = Query(..., description="カンマ区切りの tx_ty 座標一覧（例: 3_5,4_5）"),
        layers: str = Query("before", description="カンマ区切りの必要レイヤー種別（before,after,diff_marks）"),
        before_dpi: int = Query(1200, ge=300, le=2400),
        max_px: int = Query(1536, ge=256, le=2400),
        force: bool = Query(False),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
        sim_plates: str | None = Query(None),
    ) -> Response:
        """複数 24mm ワールドタイルの全 PNG レイヤーを 1 回の HTTP レスポンスにバイナリバンドルして返す。"""
        job, pg = _require_job_page(job_id, page_idx)

        coords: list[tuple[int, int]] = []
        for tok in tiles.split(","):
            tok = tok.strip()
            if "_" not in tok:
                continue
            try:
                tx_s, ty_s = tok.split("_", 1)
                coords.append((int(tx_s), int(ty_s)))
            except ValueError:
                continue

        layer_set = {tok.strip() for tok in layers.split(",") if tok.strip() in ("before", "after", "diff_marks")}
        if not layer_set:
            layer_set = {"before"}

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)
        target_sim_plates = parse_plate_list(sim_plates)

        def _on_tile_progress(percent: int, stage: str) -> None:
            with job.progress_lock:
                job.tile_progress = {"running": True, "percent": percent, "stage": stage}

        _on_tile_progress(5, "prepare")
        try:
            payload = await anyio.to_thread.run_sync(
                lambda: build_world_tiles_bundle(
                    pdf_path=job.pdf_path,
                    page_idx=page_idx,
                    page_w_mm=pg.width_mm,
                    page_h_mm=pg.height_mm,
                    tile_coords=coords,
                    sim_params=sim_params,
                    neg_boxes=parsed_neg,
                    tile_cache=job.sim_tile_cache,
                    inks=job.doc.inks,
                    layers=layer_set,
                    sim_plates=target_sim_plates,
                    before_dpi=float(before_dpi),
                    max_px=max_px,
                    force=force,
                    progress_cb=_on_tile_progress,
                    base_plate_covs=job.base_plate_covs.get(page_idx),
                )
            )
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 100, "stage": "done"}
            return Response(
                content=payload,
                media_type="application/octet-stream",
                headers={"Cache-Control": "no-store"},
            )
        except Exception:
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 0, "stage": "error"}
            raise

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/world-tiles/{tx}/{ty}/layer")
    async def get_world_tile_layer(
        job_id: str,
        page_idx: int,
        tx: int,
        ty: int,
        mode: Literal["before", "after", "diff", "diff_marks"] = Query("after"),
        plates: str | None = Query(None),
        sim_plates: str | None = Query(None),
        mono: bool = Query(False),
        max_px: int = Query(1536, ge=256, le=2400),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
    ) -> Response:
        """キャッシュ済み 24mm ワールドタイル (tx, ty) の 1 版または差分／透過差分マーク PNG を返す。"""
        job, pg = _require_job_page(job_id, page_idx)
        enabled_list = parse_plate_list(plates)

        cached_png = try_get_cached_world_tile_layer_png(
            job.sim_tile_cache, page_idx, tx, ty, mode, job.doc.inks, enabled_list, mono, max_px
        )
        if cached_png is not None:
            return Response(
                content=cached_png,
                media_type="image/png",
                headers={"Cache-Control": "public, max-age=3600"},
            )

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)
        target_sim_plates = parse_plate_list(sim_plates)

        png_bytes = await anyio.to_thread.run_sync(
            lambda: render_world_tile_layer_png(
                pdf_path=job.pdf_path,
                page_idx=page_idx,
                page_w_mm=pg.width_mm,
                page_h_mm=pg.height_mm,
                tx=tx,
                ty=ty,
                mode=mode,
                sim_params=sim_params,
                neg_boxes=parsed_neg,
                tile_cache=job.sim_tile_cache,
                inks=job.doc.inks,
                enabled_plates=enabled_list,
                sim_plates=target_sim_plates,
                mono=mono,
                max_px=max_px,
                base_plate_covs=job.base_plate_covs.get(page_idx),
            )
        )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/sim-prepare")
    def prepare_sim_viewport(
        job_id: str,
        page_idx: int,
        x0: float = Query(...),
        y0: float = Query(...),
        x1: float = Query(...),
        y1: float = Query(...),
        mode: Literal["before", "after", "diff"] = Query("after"),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
        sim_plates: str | None = Query(None, description="シミュレーション対象の版名（カンマ区切り）。省略時は全版"),
        max_px: int = Query(1600, ge=256, le=2400),
    ) -> dict[str, Any]:
        """表示領域の生分版キャッシュを準備し、mode!='before' のときのみ sim_plates を並列シミュレートする。"""
        job, pg = _require_job_page(job_id, page_idx)
        cx0 = max(0.0, min(pg.width_mm, x0))
        cy0 = max(0.0, min(pg.height_mm, y0))
        cx1 = max(cx0 + 0.2, min(pg.width_mm, x1))
        cy1 = max(cy0 + 0.2, min(pg.height_mm, y1))

        sim_params = build_sim_params(
            min_line_v_mm, min_line_h_mm, min_knockout_v_mm, min_knockout_h_mm,
            gain_v_mm, gain_h_mm, bleed_strength,
        )
        parsed_neg = parse_neg_boxes(neg_boxes)
        target_sim_plates = parse_plate_list(sim_plates)

        def _on_tile_progress(percent: int, stage: str) -> None:
            with job.progress_lock:
                job.tile_progress = {"running": True, "percent": percent, "stage": stage}

        _on_tile_progress(5, "prepare")
        try:
            res = prepare_viewport_sim(
                pdf_path=job.pdf_path,
                page_idx=page_idx,
                page_w_mm=pg.width_mm,
                page_h_mm=pg.height_mm,
                cx0=cx0,
                cy0=cy0,
                cx1=cx1,
                cy1=cy1,
                sim_params=sim_params,
                neg_boxes=parsed_neg,
                max_px=max_px,
                tile_cache=job.sim_tile_cache,
                inks=job.doc.inks,
                mode=mode,
                sim_plates=target_sim_plates,
                progress_cb=_on_tile_progress,
            )
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 80, "stage": "render"}
            return res
        except Exception:
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 0, "stage": "error"}
            raise

    @router.get("/api/jobs/{job_id}/pages/{page_idx}/ink")
    def get_ink_at(
        job_id: str,
        page_idx: int,
        x_mm: float = Query(...),
        y_mm: float = Query(...),
        overprint: bool = Query(True),
        dpi: int = Query(150, ge=72, le=600),
    ) -> dict[str, Any]:
        job, _ = _require_job_page(job_id, page_idx)
        sep = ensure_sep(job, page_idx, dpi, overprint, max_preview_px)
        with job.sep_lock:
            inks = sample_ink_values(sep, job.doc, x_mm, y_mm)
        return {"x_mm": round(x_mm, 2), "y_mm": round(y_mm, 2), "overprint": overprint, "inks": inks}

    return router
