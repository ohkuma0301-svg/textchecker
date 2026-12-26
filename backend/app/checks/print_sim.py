"""印刷結果シミュレーター判定プラグイン（WYSIWYG 2400 dpi 分版ラスター直接・個別ピンポイント判定）。

実体モジュール:
- `print_sim_metrics.py`: 物理異常メトリクス（分断・消滅・白抜き穴潰れ・画線癒着）、文字抽出、白抜き自動検出
- `print_sim_vector.py` : pdf_path 非提供の単体テスト向けベクターパス経路
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..model import DocumentModel, Finding
from ..ocr import OcrAdapter, get_default_ocr
from ..render import is_mupdf_spot_available
from ..render.separations import find_ghostscript, is_white_ink_name
from ..sim import SIM_DPI, SimParams
from ..sim.engine import cv2_single_thread_pool_guard
from ..sim.tile_renderer import (
    WORLD_TILE_MM,
    PlateTileSlice,
    SimTileCache,
    _ensure_exact_raw_tiles,
    _extract_raw_rect_tile,
    _normalize_neg_and_params,
    _warm_sim_slices_parallel,
)
from ..text_layout import GlyphCandidate
from .base import CheckContext, CheckPlugin, ParamSpec
from .print_sim_metrics import (
    _GlyphSimBundle,
    _build_before_hole_meta,
    _check_breakup_or_disappearance,
    _check_hole_collapse,
    _check_stroke_bridging,
    _emit_line_findings,
    _find_active_world_tiles,
    _page_neg_boxes,
    _point_in_negative_regions,
    _segment_glyph_boxes_from_raster,
    _stitch_tile_with_collar,
    detect_negative_text_regions,
)
from .print_sim_vector import run_vector_check

__all__ = ["PrintSimCheck", "detect_negative_text_regions"]


class PrintSimCheck(CheckPlugin):
    id = "print_sim"
    name = "印刷結果シミュレーション判定"
    category = "print_sim"
    color = "#DC2626"
    description = (
        "2400 dpi の物理印刷シミュレーション（欠落・カスレ・インキ太り）を実行し、"
        "Before/After 比較で重大な潰れ・欠落（NG）および画線分断・白抜き穴潰れ（品質注意）を検出します。"
    )
    implemented = True
    phase = 1
    param_specs = (
        ParamSpec("min_line_v_mm", "最小再現線幅（縦）", "mm", 0.05, 0.0, 5.0, 0.01),
        ParamSpec("min_line_h_mm", "最小再現線幅（横）", "mm", 0.05, 0.0, 5.0, 0.01),
        ParamSpec("min_knockout_v_mm", "最小再現抜き幅（縦）", "mm", 0.08, 0.0, 5.0, 0.01),
        ParamSpec("min_knockout_h_mm", "最小再現抜き幅（横）", "mm", 0.08, 0.0, 5.0, 0.01),
        ParamSpec("gain_v_mm", "印刷太り量（縦）", "mm", 0.015, 0.0, 2.0, 0.005),
        ParamSpec("gain_h_mm", "印刷太り量（横）", "mm", 0.015, 0.0, 2.0, 0.005),
        ParamSpec("bleed_strength", "滲みの強さ", "", 0.35, 0.0, 1.0, 0.05),
    )

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        params = SimParams.from_dict(ctx.params)
        negative_regions: list[dict[str, Any]] = list(ctx.params.get("negative_regions") or [])
        enable_ocr: bool = bool(ctx.params.get("enable_ocr", True))
        raw_target_plates = ctx.params.get("target_plates")
        target_plate_set: set[str] | None = (
            None if raw_target_plates is None else {str(p) for p in raw_target_plates if p}
        )
        if target_plate_set is not None and len(target_plate_set) == 0:
            ctx.report_progress(100, 0, 0, "done")
            return []

        pdf_path = ctx.shared.get("pdf_path")
        if pdf_path is not None and Path(pdf_path).is_file():
            return self._run_plate_raster_check(
                doc=doc,
                ctx=ctx,
                pdf_path=Path(pdf_path),
                params=params,
                negative_regions=negative_regions,
                target_plate_set=target_plate_set,
            )

        ocr: OcrAdapter | None = None
        if enable_ocr:
            ocr = ctx.shared.get("ocr_adapter")
            if ocr is None:
                try:
                    ocr = get_default_ocr()
                except Exception:  # noqa: BLE001
                    ocr = None

        return run_vector_check(
            check_id=self.id,
            doc=doc,
            ctx=ctx,
            params=params,
            negative_regions=negative_regions,
            target_plate_set=target_plate_set,
            ocr=ocr,
        )

    def _run_plate_raster_check(
        self,
        *,
        doc: DocumentModel,
        ctx: CheckContext,
        pdf_path: Path,
        params: SimParams,
        negative_regions: list[dict[str, Any]],
        target_plate_set: set[str] | None,
    ) -> list[Finding]:
        """プレビューと同一の 24mm ワールドタイルキャッシュ上で 2400 dpi ピンポイント物理判定を実行する。"""
        ctx.report_progress(3, 0, 0, "extract")
        base_plate_covs: dict[int, dict[str, np.ndarray]] = ctx.shared.get("base_plate_covs") or {}
        tile_cache: SimTileCache = ctx.shared.get("tile_cache") or SimTileCache()
        known_spots = [name for name, info in doc.inks.items() if info.kind == "spot"]
        use_gs = bool(known_spots and find_ghostscript())

        if target_plate_set is not None:
            plates_to_check = [n for n in doc.inks.keys() if n in target_plate_set]
        else:
            plates_to_check = [n for n in doc.inks.keys() if not is_white_ink_name(n)]
            if not plates_to_check:
                plates_to_check = list(doc.inks.keys())

        page_tile_jobs: list[
            tuple[int, list[tuple[int, int, float, float, float, float, tuple, tuple]], dict[tuple[int, int], list[str]]]
        ] = []
        total_tile_plate_steps = 0

        for pg in doc.pages:
            ctx.check_cancelled()
            cov_map = base_plate_covs.get(pg.index)
            if not cov_map:
                raw_low = _extract_raw_rect_tile(
                    pdf_path, pg.index, pg.width_mm, pg.height_mm, 0.0, 0.0, pg.width_mm, pg.height_mm, 120.0, known_spots
                )
                cov_map = {k: v for k, v in raw_low.before_crops.items() if v is not None}

            neg_boxes = _page_neg_boxes(pg.index, negative_regions)
            norm_neg, _ = _normalize_neg_and_params(params, neg_boxes)

            # reg_mask はアクティブタイルキャッシュミス時のみ遅延構築（W7 再検査で 5 回分の全面 threshold を回避）
            reg_mask_built = False
            reg_mask: np.ndarray | None = None

            def _get_reg_mask() -> np.ndarray | None:
                nonlocal reg_mask_built, reg_mask
                if not reg_mask_built:
                    reg_mask_built = True
                    valid_covs = [arr for arr in cov_map.values() if arr is not None and arr.size > 0]
                    if len(valid_covs) >= 4:
                        ref_shape = valid_covs[0].shape
                        stack_cnt = np.zeros(ref_shape, dtype=np.uint8)
                        for arr in valid_covs:
                            if arr.shape == ref_shape:
                                _, m200 = cv2.threshold(arr, 199, 1, cv2.THRESH_BINARY)
                                cv2.add(stack_cnt, m200, dst=stack_cnt)
                        reg_mask = stack_cnt >= 4
                return reg_mask

            coord_to_plates: dict[tuple[int, int], list[str]] = {}
            has_base_covs = pg.index in base_plate_covs
            for pname in plates_to_check:
                cov = cov_map.get(pname)
                if cov is None or cv2.minMaxLoc(cov)[1] < 40:
                    continue
                if has_base_covs:
                    at_key = (pg.index, pname, norm_neg)
                    cached_at = tile_cache.get_active_tiles(at_key)
                    if cached_at is not None:
                        coords = cached_at
                    else:
                        coords = _find_active_world_tiles(cov, pg.width_mm, pg.height_mm, _get_reg_mask(), neg_boxes)
                        tile_cache.put_active_tiles(at_key, coords)
                else:
                    coords = _find_active_world_tiles(cov, pg.width_mm, pg.height_mm, _get_reg_mask(), neg_boxes)
                for tx, ty in coords:
                    coord_to_plates.setdefault((tx, ty), []).append(pname)

            if not coord_to_plates:
                continue

            jobs_here: list[tuple[int, int, float, float, float, float, tuple, tuple]] = []
            for tx, ty in sorted(coord_to_plates.keys(), key=lambda c: (c[1], c[0])):
                tile_x0 = tx * WORLD_TILE_MM
                tile_y0 = ty * WORLD_TILE_MM
                tile_x1 = min(pg.width_mm, (tx + 1) * WORLD_TILE_MM)
                tile_y1 = min(pg.height_mm, (ty + 1) * WORLD_TILE_MM)
                if tile_x1 <= tile_x0 or tile_y1 <= tile_y0:
                    continue
                local_neg = tuple(
                    b
                    for b in norm_neg
                    if b[2] > tile_x0 - 2.0 and b[0] < tile_x1 + 2.0 and b[3] > tile_y0 - 2.0 and b[1] < tile_y1 + 2.0
                )
                raw_key = ("raw_tile", pg.index, tx, ty)
                jobs_here.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, local_neg, raw_key))
                total_tile_plate_steps += len(coord_to_plates[(tx, ty)])

            if jobs_here:
                page_tile_jobs.append((pg.index, jobs_here, coord_to_plates))

        if total_tile_plate_steps == 0:
            ctx.report_progress(100, 0, 0, "done")
            return []

        px_per_mm = SIM_DPI / 25.4
        collar_px = int(round(2.5 * px_per_mm))
        pad_px = max(4, int(round(max(params.gain_v_mm, params.gain_h_mm, 0.08) * 1.8 * px_per_mm)))
        reach_rx = max(2, int(math.ceil((params.gain_h_mm + 0.06) * px_per_mm)))
        reach_ry = max(2, int(math.ceil((params.gain_v_mm + 0.06) * px_per_mm)))
        reach_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (reach_rx * 2 + 1, reach_ry * 2 + 1))

        findings: list[Finding] = []
        seen_centers: list[tuple[int, str, float, float]] = []
        done_steps = 0
        ctx.report_progress(10, 0, total_tile_plate_steps, "simulate")

        for page_idx, jobs_here, coord_to_plates in page_tile_jobs:
            ctx.check_cancelled()
            pg = doc.pages[page_idx]
            neg_boxes = _page_neg_boxes(page_idx, negative_regions)
            _, params_key = _normalize_neg_and_params(params, neg_boxes)

            page_base_covs = base_plate_covs.get(page_idx)
            raw_tiles_map: dict[tuple, Any] = {}
            sim_map: dict[tuple[tuple, str], PlateTileSlice | None] = {}
            target_set_for_page = set(plates_to_check)

            # デスクトップモード時は 8 プロセス永続ワーカープールで全タイル完全並列判定
            job_id_shared = ctx.shared.get("job_id")
            if (
                job_id_shared
                and os.environ.get("TC_DESKTOP_MODE") == "1"
                and is_mupdf_spot_available()
                and len(jobs_here) >= 2
            ):
                from ..sim.worker_pool import get_worker_pool, is_worker_pool_enabled

                if is_worker_pool_enabled():
                    pool = get_worker_pool()
                    if pool is not None:
                        try:
                            raw_items = pool.run_check(
                                job_id=str(job_id_shared),
                                pdf_path=pdf_path,
                                page_idx=page_idx,
                                page_w_mm=pg.width_mm,
                                page_h_mm=pg.height_mm,
                                coord_to_plates=coord_to_plates,
                                params=params,
                                neg_boxes=neg_boxes,
                                negative_regions=negative_regions,
                                target_plates=plates_to_check,
                                known_spots=known_spots,
                                base_plate_covs=page_base_covs,
                            )
                            # 重複排除して Finding 化
                            dummy_arr = np.empty((0, 0), dtype=np.uint8)
                            by_tile: dict[tuple[tuple, str], list[_GlyphSimBundle]] = {}
                            for it in raw_items:
                                pname_i = it["plate_name"]
                                bx0, by0, bx1, by1 = it["bbox"]
                                cx_i = (bx0 + bx1) * 0.5
                                cy_i = (by0 + by1) * 0.5
                                if any(
                                    sp == page_idx and sn == pname_i and abs(sx - cx_i) < 0.25 and abs(sy - cy_i) < 0.25
                                    for sp, sn, sx, sy in seen_centers
                                ):
                                    continue
                                seen_centers.append((page_idx, pname_i, cx_i, cy_i))
                                gc = GlyphCandidate(
                                    id=0,
                                    page=page_idx,
                                    object_ids=[],
                                    bbox=it["bbox"],
                                    ink_signature=((pname_i, 100),),
                                    ring_count=1,
                                    vertex_count=4,
                                    fill_area_ratio=0.5,
                                )
                                by_tile.setdefault((it["tile_bbox"], pname_i), []).append(
                                    _GlyphSimBundle(
                                        glyph=gc,
                                        negative=bool(it["negative"]),
                                        eff_dpi=SIM_DPI,
                                        origin_mm=(bx0, by0),
                                        letter_before=dummy_arr,
                                        letter_after=dummy_arr,
                                        plate_name=pname_i,
                                        reasons_a=it["reasons_a"],
                                        reasons_b=it["reasons_b"],
                                        focus_point=it["focus_point"],
                                        max_hole_shrink_pct=it["max_hole_shrink_pct"],
                                        total_hole_shrink_pct=it["total_hole_shrink_pct"],
                                        collapsed_holes=it["collapsed_holes"],
                                        lost_area_pct=it["lost_area_pct"],
                                        bridged_strokes=it["bridged_strokes"],
                                    )
                                )
                            for (tbbox, pname_i), blist in by_tile.items():
                                _emit_line_findings(
                                    page_idx=page_idx,
                                    plate_label=pname_i,
                                    line_bbox=tbbox,
                                    bundles=blist,
                                    ocr_ng_reason=None,
                                    ocr_extra={},
                                    severe_crushing_is_ng=True,
                                    check_id=self.id,
                                    findings=findings,
                                )
                            done_steps += sum(len(v) for v in coord_to_plates.values())
                            continue
                        except Exception:  # noqa: BLE001
                            pass

            if is_mupdf_spot_available() and len(jobs_here) > 1:
                sim_workers = min(8, max(1, (os.cpu_count() or 4) - 1))
                pending_futs: list[tuple[tuple[tuple, str], Any]] = []
                with cv2_single_thread_pool_guard(1):
                    with ThreadPoolExecutor(max_workers=sim_workers) as sim_pool:
                        def _submit_tile_sims(tx_s: int, ty_s: int, rt_s, lneg_s: tuple, rkey_s: tuple) -> None:
                            for pname_s in coord_to_plates[(tx_s, ty_s)]:
                                if rt_s.padded_plates.get(pname_s) is None:
                                    sim_map[(rkey_s, pname_s)] = None
                                    continue
                                skey_s = (rkey_s, pname_s, params_key, lneg_s)
                                hit_s, cached_s = tile_cache.get_sim(skey_s)
                                if hit_s:
                                    sim_map[(rkey_s, pname_s)] = cached_s
                                else:
                                    fut_s = sim_pool.submit(
                                        tile_cache.get_or_compute_sim,
                                        rkey_s, rt_s, pname_s, params, params_key, lneg_s,
                                        compute_haze=False,
                                    )
                                    pending_futs.append(((rkey_s, pname_s), fut_s))

                        # 対象版のみ 2x2 スーパータイル単位で抽出しつつシミュレーションとパイプライン並列化
                        missing_groups: dict[tuple[int, int], list[tuple]] = {}
                        for j in jobs_here:
                            tx_j, ty_j, _, _, _, _, lneg_j, rkey_j = j
                            rt_j = tile_cache.get_raw(rkey_j)
                            if rt_j is not None and (
                                rt_j.extracted_plates is None
                                or target_set_for_page.issubset(rt_j.extracted_plates)
                            ):
                                raw_tiles_map[rkey_j] = rt_j
                                _submit_tile_sims(tx_j, ty_j, rt_j, lneg_j, rkey_j)
                            else:
                                missing_groups.setdefault((tx_j // 2, ty_j // 2), []).append(j)

                        for grp in missing_groups.values():
                            ctx.check_cancelled()
                            grp_map = _ensure_exact_raw_tiles(
                                pdf_path=pdf_path,
                                page_idx=page_idx,
                                page_w_mm=pg.width_mm,
                                page_h_mm=pg.height_mm,
                                tile_jobs=grp,
                                known_spots=known_spots,
                                use_gs=use_gs,
                                tile_cache=tile_cache,
                                base_plate_covs=page_base_covs,
                                target_plates=target_set_for_page,
                            )
                            raw_tiles_map.update(grp_map)
                            for j in grp:
                                tx_j, ty_j, _, _, _, _, lneg_j, rkey_j = j
                                _submit_tile_sims(tx_j, ty_j, grp_map[rkey_j], lneg_j, rkey_j)

                        for k_s, fut_s in pending_futs:
                            sim_map[k_s] = fut_s.result()
                ctx.check_cancelled()
            else:
                raw_tiles_map = _ensure_exact_raw_tiles(
                    pdf_path=pdf_path,
                    page_idx=page_idx,
                    page_w_mm=pg.width_mm,
                    page_h_mm=pg.height_mm,
                    tile_jobs=jobs_here,
                    known_spots=known_spots,
                    use_gs=use_gs,
                    tile_cache=tile_cache,
                    base_plate_covs=page_base_covs,
                    target_plates=target_set_for_page,
                )
                ctx.check_cancelled()

                sim_tasks = []
                for tx, ty, _, _, _, _, local_neg, raw_key in jobs_here:
                    rt = raw_tiles_map.get(raw_key)
                    if rt is None:
                        continue
                    for pname in coord_to_plates[(tx, ty)]:
                        sim_tasks.append((raw_key, rt, pname, params, params_key, local_neg))

                sim_map = _warm_sim_slices_parallel(tile_cache, sim_tasks, compute_haze=False)
                ctx.check_cancelled()

            slices_by_plate: dict[str, dict[tuple[int, int], PlateTileSlice]] = {}
            for tx, ty, _, _, _, _, _, raw_key in jobs_here:
                for pname in coord_to_plates[(tx, ty)]:
                    sl = sim_map.get((raw_key, pname))
                    if sl is not None:
                        slices_by_plate.setdefault(pname, {})[(tx, ty)] = sl

            work_items: list[tuple[int, int, float, float, float, float, str, PlateTileSlice]] = []
            for tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, _, _ in jobs_here:
                for pname in coord_to_plates[(tx, ty)]:
                    ps = slices_by_plate.get(pname, {}).get((tx, ty))
                    if ps is None or cv2.minMaxLoc(ps.before)[1] < 50:
                        done_steps += 1
                        continue
                    work_items.append((tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, pname, ps))

            def _eval_one_tile_plate(
                item: tuple[int, int, float, float, float, float, str, PlateTileSlice],
            ) -> list[_GlyphSimBundle]:
                tx, ty, tile_x0, tile_y0, tile_x1, tile_y1, pname, ps = item
                ctx.check_cancelled()
                nb_map = slices_by_plate.get(pname, {})
                ch, cw = ps.before.shape
                has_l = any((tx - 1, ty + dy) in nb_map for dy in (-1, 0, 1)) and int(cv2.minMaxLoc(ps.before[:, : min(2, cw)])[1]) > 0
                has_r = any((tx + 1, ty + dy) in nb_map for dy in (-1, 0, 1)) and int(cv2.minMaxLoc(ps.before[:, max(0, cw - 2) :])[1]) > 0
                has_t = any((tx + dx, ty - 1) in nb_map for dx in (-1, 0, 1)) and int(cv2.minMaxLoc(ps.before[: min(2, ch), :])[1]) > 0
                has_b = any((tx + dx, ty + 1) in nb_map for dx in (-1, 0, 1)) and int(cv2.minMaxLoc(ps.before[max(0, ch - 2) :, :])[1]) > 0
                gb_key = (page_idx, tx, ty, pname, collar_px, has_l, has_r, has_t, has_b)
                cached_gb = tile_cache.get_glyph_boxes(gb_key)
                has_local_neg = any(
                    not (bx1 <= tile_x0 - 2.5 or bx0 >= tile_x1 + 2.5 or by1 <= tile_y0 - 2.5 or by0 >= tile_y1 + 2.5)
                    for bx0, by0, bx1, by1 in neg_boxes
                )
                if cached_gb is not None and not cached_gb and not has_local_neg:
                    return []

                stitched_b, stitched_a, off_x, off_y = _stitch_tile_with_collar(
                    ps, nb_map, tx, ty, collar_px
                )
                ex0 = tile_x0 - off_x / px_per_mm
                ey0 = tile_y0 - off_y / px_per_mm
                ex1 = ex0 + stitched_b.shape[1] / px_per_mm
                ey1 = ey0 + stitched_b.shape[0] / px_per_mm
                th, tw = stitched_b.shape

                lazy_crop_thresh = cached_gb is not None and not has_local_neg
                if lazy_crop_thresh:
                    before_bin = None
                    after_bin = None
                    glyph_px_boxes = cached_gb
                else:
                    _, before_bin = cv2.threshold(stitched_b, 127, 1, cv2.THRESH_BINARY)
                    _, after_bin = cv2.threshold(stitched_a, 127, 1, cv2.THRESH_BINARY)
                    if cached_gb is not None:
                        glyph_px_boxes = cached_gb
                    else:
                        glyph_px_boxes = _segment_glyph_boxes_from_raster(before_bin, ex0, ey0, px_per_mm)
                        tile_cache.put_glyph_boxes(gb_key, glyph_px_boxes)
                tile_bundles: list[_GlyphSimBundle] = []

                for gx0, gy0, gx1, gy1 in glyph_px_boxes:
                    ctx.check_cancelled()
                    mm_x0 = ex0 + gx0 / px_per_mm
                    mm_y0 = ey0 + gy0 / px_per_mm
                    mm_x1 = ex0 + gx1 / px_per_mm
                    mm_y1 = ey0 + gy1 / px_per_mm
                    cx = (mm_x0 + mm_x1) * 0.5
                    cy = (mm_y0 + mm_y1) * 0.5
                    in_x = tile_x0 <= cx < tile_x1 or (tile_x1 >= pg.width_mm - 1e-3 and cx <= tile_x1 + 1e-3)
                    in_y = tile_y0 <= cy < tile_y1 or (tile_y1 >= pg.height_mm - 1e-3 and cy <= tile_y1 + 1e-3)
                    if not (in_x and in_y):
                        continue
                    if _point_in_negative_regions(page_idx, cx, cy, negative_regions):
                        continue

                    cx0_p = max(0, gx0 - pad_px)
                    cy0_p = max(0, gy0 - pad_px)
                    cx1_p = min(tw, gx1 + pad_px)
                    cy1_p = min(th, gy1 + pad_px)
                    b_sub = np.zeros((cy1_p - cy0_p, cx1_p - cx0_p), dtype=np.uint8)
                    if lazy_crop_thresh:
                        _, b_tight = cv2.threshold(stitched_b[gy0:gy1, gx0:gx1], 127, 1, cv2.THRESH_BINARY)
                        _, a_crop_bin = cv2.threshold(stitched_a[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        _, b_full_crop = cv2.threshold(stitched_b[cy0_p:cy1_p, cx0_p:cx1_p], 127, 1, cv2.THRESH_BINARY)
                        has_neighbor = cv2.countNonZero(b_full_crop) != cv2.countNonZero(b_tight)
                        a_sub = cv2.bitwise_and(a_crop_bin, cv2.dilate(b_sub, reach_kernel)) if has_neighbor else a_crop_bin
                    else:
                        assert before_bin is not None and after_bin is not None
                        b_tight = before_bin[gy0:gy1, gx0:gx1]
                        b_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p] = b_tight
                        has_neighbor = cv2.countNonZero(before_bin[cy0_p:cy1_p, cx0_p:cx1_p]) != cv2.countNonZero(b_tight)
                        a_crop_bin = after_bin[cy0_p:cy1_p, cx0_p:cx1_p]
                        a_sub = cv2.bitwise_and(a_crop_bin, cv2.dilate(b_sub, reach_kernel)) if has_neighbor else a_crop_bin
                    has_loss = cv2.countNonZero(cv2.subtract(b_sub, a_sub)) > 0
                    has_gain = cv2.countNonZero(cv2.subtract(a_sub, b_sub)) > 0
                    if not has_loss and not has_gain:
                        continue

                    gmeta_key = (gb_key, gx0, gy0, gx1, gy1)
                    gmeta = tile_cache.get_glyph_meta(gmeta_key)
                    if gmeta is None:
                        gmeta = {}

                    orig_mm = (ex0 + cx0_p / px_per_mm, ey0 + cy0_p / px_per_mm)
                    if has_loss:
                        reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                            b_sub, a_sub, px_per_mm, orig_mm, negative=False
                        )
                    else:
                        reasons_a, lost_pct, focus_a = [], 0.0, None

                    if has_gain:
                        h_meta = gmeta.get("hole")
                        if h_meta is None:
                            h_meta = _build_before_hole_meta(b_sub, px_per_mm)
                            gmeta["hole"] = h_meta
                            tile_cache.put_glyph_meta(gmeta_key, gmeta)
                        reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = _check_hole_collapse(
                            b_sub, a_sub, px_per_mm, orig_mm, hole_meta=h_meta
                        )
                    else:
                        reasons_b, collapsed_holes, max_shrink_pct, total_shrink_pct, focus_b = [], 0, 0.0, 0.0, None

                    bridged_cnt = 0
                    focus_br = None
                    glyph_max_mm = max(mm_x1 - mm_x0, mm_y1 - mm_y0)
                    if has_gain and not reasons_b and glyph_max_mm >= 0.85:
                        a_tight = a_sub[gy0 - cy0_p : gy1 - cy0_p, gx0 - cx0_p : gx1 - cx0_p]
                        w_before = int(np.count_nonzero(b_tight == 0))
                        w_after = int(np.count_nonzero(a_tight == 0))
                        white_shrink_pct = (1.0 - (w_after / w_before)) * 100.0 if w_before > 0 else 0.0
                        if white_shrink_pct >= 28.0:
                            bridged_cnt, focus_br = _check_stroke_bridging(b_sub, a_sub, px_per_mm, orig_mm)
                            if bridged_cnt > 0:
                                reasons_b.append(
                                    f"画線同士の癒着・潰れ（{bridged_cnt}箇所・白抜き余白 -{white_shrink_pct:.0f}%）"
                                )
                            else:
                                focus_br = None

                    if not (reasons_a or reasons_b):
                        continue

                    gc = GlyphCandidate(
                        id=len(tile_bundles),
                        page=page_idx,
                        object_ids=[],
                        bbox=(round(mm_x0, 3), round(mm_y0, 3), round(mm_x1, 3), round(mm_y1, 3)),
                        ink_signature=((pname, 100),),
                        ring_count=1,
                        vertex_count=4,
                        fill_area_ratio=0.5,
                    )
                    tile_bundles.append(
                        _GlyphSimBundle(
                            glyph=gc,
                            negative=False,
                            eff_dpi=SIM_DPI,
                            origin_mm=orig_mm,
                            letter_before=b_sub,
                            letter_after=a_sub,
                            plate_name=pname,
                            reasons_a=reasons_a,
                            reasons_b=reasons_b,
                            focus_point=focus_a or focus_b or focus_br,
                            max_hole_shrink_pct=max_shrink_pct,
                            total_hole_shrink_pct=total_shrink_pct,
                            collapsed_holes=collapsed_holes,
                            lost_area_pct=lost_pct,
                            bridged_strokes=bridged_cnt,
                        )
                    )

                for bx0, by0, bx1, by1 in neg_boxes:
                    if bx1 <= ex0 or bx0 >= ex1 or by1 <= ey0 or by0 >= ey1:
                        continue
                    nx0 = max(0, int(round((bx0 - ex0) * px_per_mm)))
                    ny0 = max(0, int(round((by0 - ey0) * px_per_mm)))
                    nx1 = min(tw, int(round((bx1 - ex0) * px_per_mm)))
                    ny1 = min(th, int(round((by1 - ey0) * px_per_mm)))
                    if nx1 - nx0 < 8 or ny1 - ny0 < 8:
                        continue
                    assert before_bin is not None and after_bin is not None
                    neg_before = (1 - before_bin[ny0:ny1, nx0:nx1]).astype(np.uint8)
                    neg_after = (1 - after_bin[ny0:ny1, nx0:nx1]).astype(np.uint8)
                    neg_boxes_px = _segment_glyph_boxes_from_raster(
                        neg_before, ex0 + nx0 / px_per_mm, ey0 + ny0 / px_per_mm, px_per_mm
                    )
                    for ngx0, ngy0, ngx1, ngy1 in neg_boxes_px:
                        mm_x0 = ex0 + (nx0 + ngx0) / px_per_mm
                        mm_y0 = ey0 + (ny0 + ngy0) / px_per_mm
                        mm_x1 = ex0 + (nx0 + ngx1) / px_per_mm
                        mm_y1 = ey0 + (ny0 + ngy1) / px_per_mm
                        cx, cy = (mm_x0 + mm_x1) * 0.5, (mm_y0 + mm_y1) * 0.5
                        in_x = tile_x0 <= cx < tile_x1 or (tile_x1 >= pg.width_mm - 1e-3 and cx <= tile_x1 + 1e-3)
                        in_y = tile_y0 <= cy < tile_y1 or (tile_y1 >= pg.height_mm - 1e-3 and cy <= tile_y1 + 1e-3)
                        if not (in_x and in_y):
                            continue
                        b_sub = neg_before[ngy0:ngy1, ngx0:ngx1]
                        a_sub = neg_after[ngy0:ngy1, ngx0:ngx1]
                        if np.array_equal(b_sub, a_sub):
                            continue
                        orig_mm = (mm_x0, mm_y0)
                        reasons_a, lost_pct, focus_a = _check_breakup_or_disappearance(
                            b_sub, a_sub, px_per_mm, orig_mm, negative=True
                        )
                        if reasons_a:
                            gc = GlyphCandidate(
                                id=len(tile_bundles),
                                page=page_idx,
                                object_ids=[],
                                bbox=(round(mm_x0, 3), round(mm_y0, 3), round(mm_x1, 3), round(mm_y1, 3)),
                                ink_signature=((pname, 100),),
                                ring_count=1,
                                vertex_count=4,
                                fill_area_ratio=0.5,
                            )
                            tile_bundles.append(
                                _GlyphSimBundle(
                                    glyph=gc,
                                    negative=True,
                                    eff_dpi=SIM_DPI,
                                    origin_mm=orig_mm,
                                    letter_before=b_sub,
                                    letter_after=a_sub,
                                    plate_name=pname,
                                    reasons_a=reasons_a,
                                    reasons_b=[],
                                    focus_point=focus_a,
                                    lost_area_pct=lost_pct,
                                )
                            )
                return tile_bundles

            if len(work_items) > 1:
                workers = min(8, os.cpu_count() or 4, len(work_items))
                with cv2_single_thread_pool_guard(1):
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        eval_results = list(pool.map(_eval_one_tile_plate, work_items))
            else:
                eval_results = [_eval_one_tile_plate(it) for it in work_items]

            for item, tile_bundles in zip(work_items, eval_results):
                _, _, tile_x0, tile_y0, tile_x1, tile_y1, pname, _ = item
                deduped: list[_GlyphSimBundle] = []
                for b in tile_bundles:
                    if b.negative:
                        deduped.append(b)
                        continue
                    cx = (b.glyph.bbox[0] + b.glyph.bbox[2]) * 0.5
                    cy = (b.glyph.bbox[1] + b.glyph.bbox[3]) * 0.5
                    if any(
                        sp == page_idx and sn == pname and abs(sx - cx) < 0.25 and abs(sy - cy) < 0.25
                        for sp, sn, sx, sy in seen_centers
                    ):
                        continue
                    seen_centers.append((page_idx, pname, cx, cy))
                    deduped.append(b)

                if deduped:
                    _emit_line_findings(
                        page_idx=page_idx,
                        plate_label=pname,
                        line_bbox=(tile_x0, tile_y0, tile_x1, tile_y1),
                        bundles=deduped,
                        ocr_ng_reason=None,
                        ocr_extra={},
                        severe_crushing_is_ng=True,
                        check_id=self.id,
                        findings=findings,
                    )

                done_steps += 1
                pct_done = min(98, 25 + int(round((done_steps / total_tile_plate_steps) * 73)))
                ctx.report_progress(pct_done, done_steps, total_tile_plate_steps, "simulate")

        findings.sort(key=lambda f: (0 if f.severity == "NG" else 1, f.page, round(f.bbox[1], 1), round(f.bbox[0], 1)))
        ctx.report_progress(100, total_tile_plate_steps, total_tile_plate_steps, "done")
        return findings
