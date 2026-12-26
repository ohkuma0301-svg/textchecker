"""ジョブ状態管理・LRU/TTL 自動メモリ＆一時ファイル解放・事前分版ヘルパー。"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pymupdf
from fastapi import HTTPException

from ..model import PROCESS_INKS, DocumentModel, Finding, InkInfo
from ..render import (
    SeparationSet,
    clear_mupdf_sep_cache,
    encode_single_plate_png,
    encode_white_plate_png,
    find_ghostscript,
    infer_plate_display_rgb,
    infer_spot_rgbs_mupdf_batch,
    is_mupdf_spot_available,
    is_white_ink_name,
    render_rect_plates_mupdf,
    render_separations,
)
from ..sim import SimParams, SimTileCache
from ..sim.registration import RegistrationCache


@dataclass
class JobState:
    id: str
    pdf_path: Path
    work_dir: Path
    doc: DocumentModel
    created_at: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)
    # (page_index, dpi, overprint) -> SeparationSet
    separations: dict[tuple[int, int, bool], SeparationSet] = field(default_factory=dict)
    # page_index -> {plate_name: uint8 0..255 coverage}（アップロード時に1回だけ全版分版してメモリ保持）
    base_plate_covs: dict[int, dict[str, np.ndarray]] = field(default_factory=dict)
    base_plate_size: dict[int, tuple[int, int]] = field(default_factory=dict)
    base_plate_png_cache: dict[tuple[int, str, bool], bytes] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    last_sim_params: dict[str, Any] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    sep_lock: threading.Lock = field(default_factory=threading.Lock)
    progress_lock: threading.Lock = field(default_factory=threading.Lock)
    check_progress: dict[str, Any] = field(
        default_factory=lambda: {"running": False, "percent": 0, "done": 0, "total": 0, "stage": "idle"}
    )
    tile_progress: dict[str, Any] = field(
        default_factory=lambda: {"running": False, "percent": 100, "stage": "done"}
    )
    sim_tile_cache: SimTileCache = field(default_factory=SimTileCache)
    reg_cache: RegistrationCache = field(default_factory=RegistrationCache)
    base_sim_png_cache: OrderedDict[tuple, bytes] = field(default_factory=OrderedDict)
    base_sim_slice_cache: OrderedDict[tuple, Any] = field(default_factory=OrderedDict)
    base_sim_lock: threading.Lock = field(default_factory=threading.Lock)

    def release_resources(self) -> None:
        """メモリ上の配列キャッシュ・MuPDF キャッシュ・一時ディレクトリを安全に解放する。"""
        self.cancel_event.set()
        try:
            clear_mupdf_sep_cache(self.pdf_path)
        except Exception:  # noqa: BLE001
            pass
        try:
            from ..sim.worker_pool import get_worker_pool, is_worker_pool_enabled

            if os.environ.get("TC_DESKTOP_MODE") == "1" and is_worker_pool_enabled():
                pool = get_worker_pool()
                if pool is not None:
                    pool.evict_job(self.id)
        except Exception:  # noqa: BLE001
            pass
        self.sim_tile_cache.clear()
        self.reg_cache.clear()
        with self.sep_lock:
            self.base_plate_covs.clear()
            self.base_plate_png_cache.clear()
            self.separations.clear()
        with self.base_sim_lock:
            self.base_sim_png_cache.clear()
            self.base_sim_slice_cache.clear()
        try:
            if self.work_dir.exists():
                shutil.rmtree(self.work_dir, ignore_errors=True)
        except Exception:  # noqa: BLE001
            pass


class JobStore:
    """スレッドセーフな LRU + TTL 自動解放付きジョブストア。

    長時間稼働で多数の PDF を連続読み込みしても、上限件数（デスクトップ 6 件 / クラウド 3 件）または
    TTL（既定 60 分）を超えた古いジョブのメモリ・キャッシュ・一時ファイルを自動で解放する。
    """

    def __init__(
        self,
        *,
        max_jobs: int | None = None,
        ttl_seconds: float | None = None,
    ) -> None:
        is_desktop = os.environ.get("TC_DESKTOP_MODE") == "1"
        self.max_jobs = max(1, int(max_jobs if max_jobs is not None else os.environ.get("TC_MAX_JOBS", "6" if is_desktop else "3")))
        self.ttl_seconds = float(ttl_seconds if ttl_seconds is not None else os.environ.get("TC_JOB_TTL_SEC", "3600"))
        self._jobs: OrderedDict[str, JobState] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        with self._lock:
            return len(self._jobs)

    def get(self, job_id: str) -> JobState | None:
        now = time.monotonic()
        evicted: list[JobState] = []
        with self._lock:
            self._collect_expired_locked(now, evicted, skip_id=job_id)
            job = self._jobs.get(job_id)
            if job is not None:
                job.last_accessed = now
                self._jobs.move_to_end(job_id)
        for old in evicted:
            old.release_resources()
        return job

    def put(self, job: JobState) -> None:
        now = time.monotonic()
        job.last_accessed = now
        evicted: list[JobState] = []
        with self._lock:
            self._collect_expired_locked(now, evicted, skip_id=job.id)
            self._jobs[job.id] = job
            self._jobs.move_to_end(job.id)
            while len(self._jobs) > self.max_jobs:
                _, old = self._jobs.popitem(last=False)
                evicted.append(old)
        for old in evicted:
            old.release_resources()

    def delete(self, job_id: str) -> bool:
        with self._lock:
            old = self._jobs.pop(job_id, None)
        if old is not None:
            old.release_resources()
            return True
        return False

    def purge_expired(self) -> int:
        now = time.monotonic()
        evicted: list[JobState] = []
        with self._lock:
            self._collect_expired_locked(now, evicted, skip_id=None)
        for old in evicted:
            old.release_resources()
        return len(evicted)

    def clear_all(self) -> None:
        with self._lock:
            evicted = list(self._jobs.values())
            self._jobs.clear()
        for old in evicted:
            old.release_resources()

    def _collect_expired_locked(self, now: float, evicted: list[JobState], skip_id: str | None) -> None:
        if self.ttl_seconds <= 0:
            return
        expired_ids = [
            jid
            for jid, j in self._jobs.items()
            if jid != skip_id and (now - j.last_accessed) > self.ttl_seconds
        ]
        for jid in expired_ids:
            old = self._jobs.pop(jid, None)
            if old is not None:
                evicted.append(old)


def parse_plate_list(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    if raw == "":
        return []
    return [p for p in raw.split(",") if p]


def parse_neg_boxes(raw: str | None) -> list[tuple[float, float, float, float]]:
    if not raw:
        return []
    try:
        items = json.loads(raw)
        if not isinstance(items, list):
            return []
        return [
            (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            for b in items
            if isinstance(b, (list, tuple)) and len(b) == 4
        ]
    except Exception:  # noqa: BLE001
        return []


def build_sim_params(
    min_line_v_mm: float,
    min_line_h_mm: float,
    min_knockout_v_mm: float,
    min_knockout_h_mm: float,
    gain_v_mm: float,
    gain_h_mm: float,
    bleed_strength: float,
) -> SimParams:
    return SimParams(
        min_line_v_mm=min_line_v_mm,
        min_line_h_mm=min_line_h_mm,
        min_knockout_v_mm=min_knockout_v_mm,
        min_knockout_h_mm=min_knockout_h_mm,
        gain_v_mm=gain_v_mm,
        gain_h_mm=gain_h_mm,
        bleed_strength=bleed_strength,
    ).clamped()


def plate_display_rgb(inks: dict[str, InkInfo], pname: str) -> tuple[int, int, int]:
    info = inks.get(pname)
    if info is not None:
        return info.display_rgb
    if is_white_ink_name(pname):
        return (255, 255, 255)
    return (160, 160, 160)


def effective_dpi(page_w_mm: float, page_h_mm: float, requested_dpi: int, max_preview_px: int) -> int:
    long_mm = max(page_w_mm, page_h_mm, 1.0)
    cap_dpi = int((max_preview_px * 25.4) / long_mm)
    return max(36, min(requested_dpi, cap_dpi))


def ensure_sep(job: JobState, page_idx: int, dpi: int, overprint: bool, max_preview_px: int) -> SeparationSet:
    if page_idx < 0 or page_idx >= len(job.doc.pages):
        raise HTTPException(status_code=404, detail="ページが存在しません。")
    pg = job.doc.pages[page_idx]
    eff_dpi = effective_dpi(pg.width_mm, pg.height_mm, dpi, max_preview_px)
    key = (page_idx, eff_dpi, overprint)
    with job.sep_lock:
        if key not in job.separations:
            spots = [i.name for i in job.doc.inks.values() if i.kind == "spot"]
            try:
                job.separations[key] = render_separations(
                    job.pdf_path,
                    job.work_dir / "seps",
                    page_index=page_idx,
                    dpi=eff_dpi,
                    overprint=overprint,
                    known_spots=spots,
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=f"版別レンダリングに失敗しました: {e}") from e
        return job.separations[key]


def ensure_base_plates(
    job: JobState,
    page_idx: int,
    *,
    prefetched_covs: dict[str, np.ndarray] | None = None,
    prefetched_size: tuple[int, int] | None = None,
) -> dict[str, np.ndarray]:
    """ページの全版（CMYK＋特色）を1回だけ分版してメモリに常駐させ、未知特色版も doc.inks へ登録する。"""
    if page_idx < 0 or page_idx >= len(job.doc.pages):
        raise HTTPException(status_code=404, detail="ページが存在しません。")
    with job.sep_lock:
        if page_idx in job.base_plate_covs:
            return job.base_plate_covs[page_idx]

        pg = job.doc.pages[page_idx]
        base_cap_px = 1400
        long_mm = max(pg.width_mm, pg.height_mm, 1.0)
        eff_dpi = max(28, min(280, int((base_cap_px * 25.4) / long_mm)))

        covs: dict[str, np.ndarray] = {}
        if prefetched_covs is not None and prefetched_size is not None:
            covs = prefetched_covs
            bw, bh = prefetched_size
            need_infer: list[str] = []
            for pname in covs:
                if pname not in job.doc.inks:
                    kind = "process" if pname in PROCESS_INKS else "spot"
                    if kind == "spot":
                        if is_white_ink_name(pname):
                            job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                        else:
                            need_infer.append(pname)
                            job.doc.inks[pname] = InkInfo(pname, "spot", (160, 160, 160))
                    else:
                        job.doc.inks[pname] = InkInfo(pname, kind, (160, 160, 160))
                elif job.doc.inks[pname].kind == "spot":
                    if is_white_ink_name(pname):
                        job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                    elif job.doc.inks[pname].display_rgb == (128, 128, 128):
                        need_infer.append(pname)
            if need_infer and is_mupdf_spot_available():
                try:
                    inferred = infer_spot_rgbs_mupdf_batch(job.pdf_path, page_idx, need_infer, covs)
                    for pname, rgb in inferred.items():
                        job.doc.inks[pname] = InkInfo(pname, "spot", rgb)
                except Exception:  # noqa: BLE001
                    pass
            job.base_plate_size[page_idx] = (bw, bh)
        elif is_mupdf_spot_available():
            try:
                covs, (bw, bh) = render_rect_plates_mupdf(job.pdf_path, page_idx, float(eff_dpi))
                need_infer: list[str] = []
                for pname in covs:
                    if pname not in job.doc.inks:
                        kind = "process" if pname in PROCESS_INKS else "spot"
                        if kind == "spot":
                            if is_white_ink_name(pname):
                                job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                            else:
                                need_infer.append(pname)
                                job.doc.inks[pname] = InkInfo(pname, "spot", (160, 160, 160))
                        else:
                            job.doc.inks[pname] = InkInfo(pname, kind, (160, 160, 160))
                    elif job.doc.inks[pname].kind == "spot":
                        if is_white_ink_name(pname):
                            job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                        elif job.doc.inks[pname].display_rgb == (128, 128, 128):
                            need_infer.append(pname)
                if need_infer:
                    inferred = infer_spot_rgbs_mupdf_batch(job.pdf_path, page_idx, need_infer, covs)
                    for pname, rgb in inferred.items():
                        job.doc.inks[pname] = InkInfo(pname, "spot", rgb)
                job.base_plate_size[page_idx] = (bw, bh)
            except Exception:  # noqa: BLE001
                covs = {}

        if not covs:
            gs = find_ghostscript()
            if gs is not None:
                spots = [i.name for i in job.doc.inks.values() if i.kind == "spot"]
                try:
                    sep = render_separations(
                        job.pdf_path,
                        job.work_dir / "seps",
                        page_index=page_idx,
                        dpi=eff_dpi,
                        overprint=True,
                        known_spots=spots,
                    )
                    job.separations[(page_idx, eff_dpi, True)] = sep
                    for pname, tif_path in sep.plate_paths.items():
                        if pname not in job.doc.inks:
                            rgb = infer_plate_display_rgb(sep, pname, job.doc.inks)
                            kind = "process" if pname in PROCESS_INKS else "spot"
                            job.doc.inks[pname] = InkInfo(pname, kind, rgb)
                        elif job.doc.inks[pname].kind == "spot":
                            if is_white_ink_name(pname):
                                job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                            elif job.doc.inks[pname].display_rgb == (128, 128, 128):
                                rgb = infer_plate_display_rgb(sep, pname, {})
                                job.doc.inks[pname] = InkInfo(pname, "spot", rgb)
                        with Image.open(tif_path) as im:
                            arr = 255 - np.asarray(im.convert("L"), dtype=np.uint8)
                        covs[pname] = arr
                    job.base_plate_size[page_idx] = (sep.width_px, sep.height_px)
                except Exception:  # noqa: BLE001
                    covs = {}

        if not covs:
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(dpi=eff_dpi, colorspace=pymupdf.csCMYK, alpha=False)
                cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 4)
            for idx_c, pname in enumerate(PROCESS_INKS):
                covs[pname] = cmyk[:, :, idx_c].copy()
            job.base_plate_size[page_idx] = (pix.width, pix.height)

        job.base_plate_covs[page_idx] = covs

        # 初期 plate-layer 要求を 0.1ms で即応するため、空版は単一キャッシュ共有・非空版のみ並列事前エンコード
        bw_c, bh_c = job.base_plate_size.get(page_idx, (0, 0))
        white_png_cached: bytes | None = None
        encode_tasks: list[tuple[str, bool, np.ndarray, tuple[int, int, int]]] = []
        for pname, cov_u8 in covs.items():
            h_p, w_p = cov_u8.shape
            disp_rgb = plate_display_rgb(job.doc.inks, pname)
            is_white = is_white_ink_name(pname) or disp_rgb == (255, 255, 255)
            is_empty = int(cv2.minMaxLoc(cov_u8)[1]) == 0
            if is_white:
                if white_png_cached is None or (bh_c, bw_c) != (h_p, w_p):
                    white_png_cached = encode_white_plate_png(h_p, w_p)
                    bw_c, bh_c = w_p, h_p
                job.base_plate_png_cache[(page_idx, pname, False)] = white_png_cached
                if is_empty:
                    job.base_plate_png_cache[(page_idx, pname, True)] = encode_single_plate_png(
                        cov_u8, disp_rgb, mono=True
                    )
                else:
                    encode_tasks.append((pname, True, cov_u8, disp_rgb))
            elif is_empty:
                if white_png_cached is None or (bh_c, bw_c) != (h_p, w_p):
                    white_png_cached = encode_white_plate_png(h_p, w_p)
                    bw_c, bh_c = w_p, h_p
                job.base_plate_png_cache[(page_idx, pname, False)] = white_png_cached
            else:
                encode_tasks.append((pname, False, cov_u8, disp_rgb))

        if encode_tasks:
            def _enc_one(item: tuple[str, bool, np.ndarray, tuple[int, int, int]]) -> tuple[tuple[int, str, bool], bytes]:
                pn, is_mono, arr, rgb = item
                return (page_idx, pn, is_mono), encode_single_plate_png(arr, rgb, mono=is_mono)

            if len(encode_tasks) > 1:
                # 1391x946 Z_RLE は GIL 解放で 7.9-14.5ms のため IPC なしの ThreadPoolExecutor が最速
                with ThreadPoolExecutor(max_workers=min(4, len(encode_tasks))) as pool:
                    for key, png_bytes in pool.map(_enc_one, encode_tasks):
                        job.base_plate_png_cache[key] = png_bytes
            else:
                key, png_bytes = _enc_one(encode_tasks[0])
                job.base_plate_png_cache[key] = png_bytes

        return covs
