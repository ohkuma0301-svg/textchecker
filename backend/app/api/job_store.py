"""ジョブ状態管理・LRU/TTL 自動メモリ＆一時ファイル解放・事前分版ヘルパー。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Any

import numpy as np
from PIL import Image
import pymupdf
from fastapi import HTTPException

from ..model import PROCESS_INKS, DocumentModel, Finding, InkInfo
from ..render import (
    SeparationSet,
    clear_mupdf_sep_cache,
    find_ghostscript,
    infer_plate_display_rgb,
    infer_spot_rgb_mupdf,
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
        self.sim_tile_cache.clear()
        self.reg_cache.clear()
        with self.sep_lock:
            self.base_plate_covs.clear()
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


def ensure_base_plates(job: JobState, page_idx: int) -> dict[str, np.ndarray]:
    """ページの全版（CMYK＋特色）を1回だけ分版してメモリに常駐させ、未知特色版も doc.inks へ登録する。"""
    if page_idx < 0 or page_idx >= len(job.doc.pages):
        raise HTTPException(status_code=404, detail="ページが存在しません。")
    with job.sep_lock:
        if page_idx in job.base_plate_covs:
            return job.base_plate_covs[page_idx]

        pg = job.doc.pages[page_idx]
        base_cap_px = 4200 if os.environ.get("TC_DESKTOP_MODE") == "1" else 1800
        long_mm = max(pg.width_mm, pg.height_mm, 1.0)
        eff_dpi = max(72, min(280, int((base_cap_px * 25.4) / long_mm)))

        covs: dict[str, np.ndarray] = {}
        if is_mupdf_spot_available():
            try:
                covs, (bw, bh) = render_rect_plates_mupdf(job.pdf_path, page_idx, float(eff_dpi))
                for pname in covs:
                    if pname not in job.doc.inks:
                        kind = "process" if pname in PROCESS_INKS else "spot"
                        if kind == "spot":
                            rgb = (
                                (255, 255, 255)
                                if is_white_ink_name(pname)
                                else infer_spot_rgb_mupdf(job.pdf_path, page_idx, pname, covs)
                            )
                        else:
                            rgb = (160, 160, 160)
                        job.doc.inks[pname] = InkInfo(pname, kind, rgb)
                    elif job.doc.inks[pname].kind == "spot":
                        if is_white_ink_name(pname):
                            job.doc.inks[pname] = InkInfo(pname, "spot", (255, 255, 255))
                        elif job.doc.inks[pname].display_rgb == (128, 128, 128):
                            rgb = infer_spot_rgb_mupdf(job.pdf_path, page_idx, pname, covs)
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
        return covs
