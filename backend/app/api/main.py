"""FastAPI アプリケーション（Phase 0 基盤）。"""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import shutil
import tempfile
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
import pymupdf
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..checks import CheckCancelled, build_default_registry
from ..ingest import IngestError, load
from ..model import PROCESS_INKS, DocumentModel, Finding, InkInfo
from ..render import (
    SeparationSet,
    compose_plates,
    find_ghostscript,
    infer_plate_display_rgb,
    is_white_ink_name,
    render_separations,
    render_single_plate_layer,
    sample_ink_values,
)
from ..report import build_report_pdf
from ..sim import (
    PresetStore,
    SimParams,
    SimTileCache,
    get_preset_store,
    prepare_viewport_sim,
    prepare_world_tiles,
    render_base_sim_layer,
    render_viewport_sim,
    render_world_tile_layer,
)
from ..testdata import generate_package_sample
from PIL import Image


@dataclass
class JobState:
    id: str
    pdf_path: Path
    work_dir: Path
    doc: DocumentModel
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
    base_sim_png_cache: OrderedDict[tuple, bytes] = field(default_factory=OrderedDict)
    base_sim_lock: threading.Lock = field(default_factory=threading.Lock)


class RunChecksRequest(BaseModel):
    enabled_checks: list[str] = Field(default_factory=lambda: ["print_sim"])
    params: dict[str, dict[str, Any]] = Field(default_factory=dict)


class PresetSaveRequest(BaseModel):
    id: str | None = None
    name: str
    description: str = ""
    params: dict[str, Any] = Field(default_factory=dict)


def create_app(
    storage_root: Path | None = None,
    basic_auth_user: str | None = None,
    basic_auth_pass: str | None = None,
    frontend_dist: Path | None = None,
    preset_store: PresetStore | None = None,
) -> FastAPI:
    app = FastAPI(title="印刷結果シミュレーター（textchecker）API", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    auth_user = basic_auth_user if basic_auth_user is not None else os.environ.get("BASIC_AUTH_USER", "").strip()
    auth_pass = basic_auth_pass if basic_auth_pass is not None else os.environ.get("BASIC_AUTH_PASS", "").strip()

    if auth_user and auth_pass:
        @app.middleware("http")
        async def _basic_auth_middleware(request: Request, call_next):
            # クラウドのヘルスチェック用エンドポイントのみ認証除外
            if request.url.path == "/api/health":
                return await call_next(request)
            auth = request.headers.get("authorization", "")
            ok = False
            if auth.startswith("Basic "):
                try:
                    decoded = base64.b64decode(auth[6:]).decode("utf-8")
                    u, p = decoded.split(":", 1)
                    ok = secrets.compare_digest(u, auth_user) and secrets.compare_digest(p, auth_pass)
                except Exception:  # noqa: BLE001
                    ok = False
            if not ok:
                return Response(
                    content="認証が必要です。",
                    status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="TextChecker"'},
                )
            return await call_next(request)

    root = storage_root or Path(tempfile.gettempdir()) / "textchecker_jobs"
    root.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, JobState] = {}
    registry = build_default_registry()
    presets = preset_store or get_preset_store()

    # PC デスクトップ版はメモリが潤沢なため高精細上限（4096px）、クラウド無料枠は 2200px
    max_preview_px = int(os.environ.get("TC_MAX_PREVIEW_PX", "4096" if os.environ.get("TC_DESKTOP_MODE") == "1" else "2200"))

    def _effective_dpi(page_w_mm: float, page_h_mm: float, requested_dpi: int) -> int:
        long_mm = max(page_w_mm, page_h_mm, 1.0)
        cap_dpi = int((max_preview_px * 25.4) / long_mm)
        return max(36, min(requested_dpi, cap_dpi))

    def _ensure_sep(job: JobState, page_idx: int, dpi: int, overprint: bool) -> SeparationSet:
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        pg = job.doc.pages[page_idx]
        eff_dpi = _effective_dpi(pg.width_mm, pg.height_mm, dpi)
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

    def _ensure_base_plates(job: JobState, page_idx: int) -> dict[str, np.ndarray]:
        """ページの全版（CMYK＋特色）を1回だけ分版してメモリに常駐させ、未知特色版も doc.inks へ登録する。"""
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        with job.sep_lock:
            if page_idx in job.base_plate_covs:
                return job.base_plate_covs[page_idx]

            pg = job.doc.pages[page_idx]
            # デスクトップ版は最大 4200px（全体〜200%前後まで Ghostscript 再起動ゼロで鮮明描画）、クラウドは 1800px
            base_cap_px = 4200 if os.environ.get("TC_DESKTOP_MODE") == "1" else 1800
            long_mm = max(pg.width_mm, pg.height_mm, 1.0)
            eff_dpi = max(72, min(280, int((base_cap_px * 25.4) / long_mm)))

            covs: dict[str, np.ndarray] = {}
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
                        # Ghostscript が実際に分離した未知の特色版（白版・スミ 等）を自動で doc.inks に登録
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
                # Ghostscript 非搭載または失敗時は PyMuPDF csCMYK で全4版を抽出（RGBも自動CMYK分解）
                with pymupdf.open(job.pdf_path) as src:
                    pix = src[page_idx].get_pixmap(dpi=eff_dpi, colorspace=pymupdf.csCMYK, alpha=False)
                    cmyk = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 4)
                for idx_c, pname in enumerate(PROCESS_INKS):
                    covs[pname] = cmyk[:, :, idx_c].copy()
                job.base_plate_size[page_idx] = (pix.width, pix.height)

            job.base_plate_covs[page_idx] = covs
            return covs

    def _create_job_from_file(file_path: Path, original_name: str, work_dir: Path) -> JobState:
        try:
            doc = load(file_path, original_name)
        except IngestError as e:
            raise HTTPException(
                status_code=422,
                detail={"code": e.result.kind, "message": e.result.message},
            ) from e
        job_id = uuid.uuid4().hex[:12]
        job = JobState(id=job_id, pdf_path=file_path, work_dir=work_dir, doc=doc)
        jobs[job_id] = job
        # 初期読込時に1ページ目の全チャンネル（CMYK＋特色）を一括分版しておく
        if doc.pages:
            _ensure_base_plates(job, 0)
        return job

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ghostscript": find_ghostscript() is not None,
            "checks": [p.metadata() for p in registry.all()],
        }

    @app.get("/api/checks")
    def list_checks() -> list[dict[str, Any]]:
        return [p.metadata() for p in registry.all()]

    @app.get("/api/presets")
    def list_presets() -> list[dict[str, Any]]:
        return [p.to_dict() for p in presets.list_presets()]

    @app.post("/api/presets")
    def save_preset(req: PresetSaveRequest) -> dict[str, Any]:
        try:
            saved = presets.save_preset(
                preset_id=req.id,
                name=req.name,
                description=req.description,
                params=SimParams.from_dict(req.params),
            )
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        return saved.to_dict()

    @app.delete("/api/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict[str, Any]:
        deleted = presets.delete_preset(preset_id)
        return {"id": preset_id, "deleted": deleted, "presets": [p.to_dict() for p in presets.list_presets()]}

    @app.post("/api/jobs")
    async def upload_job(file: UploadFile = File(...)) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="ファイル名が指定されていません。")
        work_dir = root / uuid.uuid4().hex[:12]
        work_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(file.filename).name
        dest = work_dir / safe_name
        with open(dest, "wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
        try:
            job = _create_job_from_file(dest, safe_name, work_dir)
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"解析中にエラーが発生しました: {e}") from e
        return {
            "job_id": job.id,
            **job.doc.summary(),
            "base_plate_sizes": {str(k): list(v) for k, v in job.base_plate_size.items()},
        }

    @app.post("/api/jobs/sample")
    def create_sample_job() -> dict[str, Any]:
        """動作確認用: テストデータ生成器でパッケージサンプルを生成して読み込む。"""
        work_dir = root / f"sample_{uuid.uuid4().hex[:8]}"
        work_dir.mkdir(parents=True, exist_ok=True)
        pdf_path, _ = generate_package_sample(work_dir)
        job = _create_job_from_file(pdf_path, pdf_path.name, work_dir)
        return {
            "job_id": job.id,
            **job.doc.summary(),
            "base_plate_sizes": {str(k): list(v) for k, v in job.base_plate_size.items()},
        }

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        return {
            "job_id": job.id,
            **job.doc.summary(),
            "base_plate_sizes": {str(k): list(v) for k, v in job.base_plate_size.items()},
            "findings": [f.model_dump() for f in job.findings],
        }

    @app.get("/api/jobs/{job_id}/progress")
    async def get_job_progress(job_id: str) -> dict[str, Any]:
        """自動判定およびプレビュータイル生成のリアルタイム進捗％（0〜100）をノンブロッキングで返す。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        with job.progress_lock:
            return {
                "job_id": job.id,
                "check": dict(job.check_progress),
                "tile": dict(job.tile_progress),
            }

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_checks(job_id: str) -> dict[str, Any]:
        """実行中の検査を即座にキャンセルする。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        job.cancel_event.set()
        return {"job_id": job.id, "cancelling": True}

    @app.post("/api/jobs/{job_id}/run")
    def run_checks(job_id: str, req: RunChecksRequest) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        job.cancel_event.clear()
        job.last_sim_params = dict(req.params.get("print_sim", {}))

        def _on_check_progress(percent: int, done: int, total: int, stage: str) -> None:
            with job.progress_lock:
                job.check_progress = {
                    "running": True,
                    "percent": percent,
                    "done": done,
                    "total": total,
                    "stage": stage,
                }

        _on_check_progress(1, 0, 0, "extract")
        try:
            job.findings = registry.run_selected(
                job.doc,
                enabled_ids=req.enabled_checks or ["print_sim"],
                params_by_check=req.params,
                cancel_event=job.cancel_event,
                progress_cb=_on_check_progress,
                initial_shared={
                    "pdf_path": job.pdf_path,
                    "base_plate_covs": job.base_plate_covs,
                    "tile_cache": job.sim_tile_cache,
                },
            )
            with job.progress_lock:
                total_done = int(job.check_progress.get("total", 0))
                job.check_progress = {
                    "running": False,
                    "percent": 100,
                    "done": total_done,
                    "total": total_done,
                    "stage": "done",
                }
            return {
                "job_id": job.id,
                "cancelled": False,
                "findings": [f.model_dump() for f in job.findings],
            }
        except CheckCancelled:
            with job.progress_lock:
                job.check_progress = {
                    "running": False,
                    "percent": 0,
                    "done": 0,
                    "total": 0,
                    "stage": "cancelled",
                }
            return {
                "job_id": job.id,
                "cancelled": True,
                "findings": [],
            }
        except Exception:
            with job.progress_lock:
                job.check_progress = {
                    "running": False,
                    "percent": 0,
                    "done": 0,
                    "total": 0,
                    "stage": "error",
                }
            raise

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/render")
    def render_page(
        job_id: str,
        page_idx: int,
        overprint: bool = Query(True),
        plates: str | None = Query(None, description="カンマ区切りの版名。省略時は全版"),
        grayscale: bool = Query(False),
        dpi: int = Query(150, ge=72, le=600),
    ) -> Response:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")

        # 通常の全版カラー表示は PyMuPDF で高速・安全にレンダリング
        if plates is None and not grayscale and overprint:
            pg = job.doc.pages[page_idx]
            eff_dpi = _effective_dpi(pg.width_mm, pg.height_mm, dpi)
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(dpi=eff_dpi, alpha=False)
                return Response(content=pix.tobytes("png"), media_type="image/png")

        enabled = None if plates is None else ([p for p in plates.split(",") if p] if plates != "" else [])
        has_spots = any(i.kind == "spot" for i in job.doc.inks.values())

        # 特色版がない（CMYK / RGB データ）または Ghostscript 非搭載環境は PyMuPDF csCMYK で高速分版
        if (not has_spots or find_ghostscript() is None) and overprint:
            pg = job.doc.pages[page_idx]
            eff_dpi = _effective_dpi(pg.width_mm, pg.height_mm, dpi)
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
                    info = job.doc.inks.get(pname)
                    r, g, b = info.display_rgb if info else (128, 128, 128)
                    canvas[:, :, 0] *= 1.0 - cov * (1.0 - r / 255.0)
                    canvas[:, :, 1] *= 1.0 - cov * (1.0 - g / 255.0)
                    canvas[:, :, 2] *= 1.0 - cov * (1.0 - b / 255.0)
                rgb_out = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
            ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb_out, cv2.COLOR_RGB2BGR))
            if not ok:
                raise HTTPException(status_code=500, detail="分版プレビューのエンコードに失敗しました。")
            return Response(content=enc.tobytes(), media_type="image/png")

        sep = _ensure_sep(job, page_idx, dpi, overprint)
        img = compose_plates(sep, job.doc.inks, enabled_plates=enabled, single_grayscale=grayscale)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return Response(content=buf.getvalue(), media_type="image/png")

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/crop")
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
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        pg = job.doc.pages[page_idx]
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

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/sim-crop")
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
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")

        pg = job.doc.pages[page_idx]
        cx0 = max(0.0, min(pg.width_mm, x0))
        cy0 = max(0.0, min(pg.height_mm, y0))
        cx1 = max(cx0 + 0.2, min(pg.width_mm, x1))
        cy1 = max(cy0 + 0.2, min(pg.height_mm, y1))

        enabled_plates = None if plates is None else ([p for p in plates.split(",") if p] if plates != "" else [])
        target_sim_plates = (
            None if sim_plates is None else ([p for p in sim_plates.split(",") if p] if sim_plates != "" else [])
        )

        # 全版カラーの元データ表示のみ PyMuPDF 直接クロップの超高速パスを使用
        if mode == "before" and enabled_plates is None and not mono:
            mm_to_pt = 72.0 / 25.4
            long_mm = max(cx1 - cx0, cy1 - cy0, 0.2)
            dpi = max(150, min(2400, int((max_px * 25.4) / long_mm)))
            clip = pymupdf.Rect(cx0 * mm_to_pt, cy0 * mm_to_pt, cx1 * mm_to_pt, cy1 * mm_to_pt)
            with pymupdf.open(job.pdf_path) as src:
                pix = src[page_idx].get_pixmap(clip=clip, dpi=dpi, alpha=False)
                return Response(content=pix.tobytes("png"), media_type="image/png")

        sim_params = SimParams(
            min_line_v_mm=min_line_v_mm,
            min_line_h_mm=min_line_h_mm,
            min_knockout_v_mm=min_knockout_v_mm,
            min_knockout_h_mm=min_knockout_h_mm,
            gain_v_mm=gain_v_mm,
            gain_h_mm=gain_h_mm,
            bleed_strength=bleed_strength,
        ).clamped()

        parsed_neg: list[tuple[float, float, float, float]] = []
        if neg_boxes:
            try:
                raw_boxes = json.loads(neg_boxes)
                if isinstance(raw_boxes, list):
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            parsed_neg.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            except Exception:
                parsed_neg = []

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

        ok, enc = cv2.imencode(".png", cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(status_code=500, detail="シミュレーション画像のエンコードに失敗しました。")
        return Response(
            content=enc.tobytes(),
            media_type="image/png",
            headers={
                "X-Sim-Dpi": str(int(round(used_dpi))),
                "X-Sim-Overview": "1" if is_overview else "0",
            },
        )

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/plate-layer")
    def get_base_plate_layer(
        job_id: str,
        page_idx: int,
        plate: str = Query(...),
        mono: bool = Query(False),
    ) -> Response:
        """事前分版済み1版分の乗算合成用PNGをメモリから即座に返す（Photoshop風0ms切替用）。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        covs = _ensure_base_plates(job, page_idx)
        w, h = job.base_plate_size.get(page_idx, (16, 16))
        cov_u8 = covs.get(plate)
        if cov_u8 is None:
            rgb = np.full((h, w, 3), 255, dtype=np.uint8)
        else:
            info = job.doc.inks.get(plate)
            if info is not None:
                disp_rgb = info.display_rgb
            elif is_white_ink_name(plate):
                disp_rgb = (255, 255, 255)
            else:
                disp_rgb = (160, 160, 160)
            rgb = render_single_plate_layer(cov_u8, disp_rgb, mono=mono)

        ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(status_code=500, detail="版レイヤーのエンコードに失敗しました。")
        return Response(
            content=enc.tobytes(),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/base-sim-layer")
    def get_base_sim_layer(
        job_id: str,
        page_idx: int,
        mode: Literal["after", "diff"] = Query("after"),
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
        """広域プレビュー用の事前シミュレート版／差分PNGをフルページキャッシュから0 Ghostscriptで返す。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        covs = _ensure_base_plates(job, page_idx)
        pg = job.doc.pages[page_idx]

        sim_params = SimParams(
            min_line_v_mm=min_line_v_mm,
            min_line_h_mm=min_line_h_mm,
            min_knockout_v_mm=min_knockout_v_mm,
            min_knockout_h_mm=min_knockout_h_mm,
            gain_v_mm=gain_v_mm,
            gain_h_mm=gain_h_mm,
            bleed_strength=bleed_strength,
        ).clamped()

        parsed_neg: list[tuple[float, float, float, float]] = []
        if neg_boxes:
            try:
                raw_boxes = json.loads(neg_boxes)
                if isinstance(raw_boxes, list):
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            parsed_neg.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            except Exception:
                parsed_neg = []

        enabled_list = None if plates is None else ([p for p in plates.split(",") if p] if plates != "" else [])
        sim_list = None if sim_plates is None else ([p for p in sim_plates.split(",") if p] if sim_plates != "" else [])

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

        rgb = render_base_sim_layer(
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
        )
        ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(status_code=500, detail="広域シミュ版レイヤーのエンコードに失敗しました。")
        png_bytes = enc.tobytes()
        with job.base_sim_lock:
            job.base_sim_png_cache[cache_key] = png_bytes
            job.base_sim_png_cache.move_to_end(cache_key)
            while len(job.base_sim_png_cache) > 36:
                job.base_sim_png_cache.popitem(last=False)
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/world-tiles/prepare")
    def prepare_page_world_tiles(
        job_id: str,
        page_idx: int,
        tiles: str = Query(..., description="カンマ区切りの tx_ty 座標一覧（例: 3_5,4_5）"),
        mode: Literal["before", "after", "diff"] = Query("after"),
        min_line_v_mm: float = Query(0.05),
        min_line_h_mm: float = Query(0.05),
        min_knockout_v_mm: float = Query(0.08),
        min_knockout_h_mm: float = Query(0.08),
        gain_v_mm: float = Query(0.015),
        gain_h_mm: float = Query(0.015),
        bleed_strength: float = Query(0.35),
        neg_boxes: str | None = Query(None),
        sim_plates: str | None = Query(None),
    ) -> dict[str, Any]:
        """未キャッシュの 24mm 固定ワールドタイル群だけを一括 2400 dpi 分版＆並列シミュレートする。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        pg = job.doc.pages[page_idx]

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

        sim_params = SimParams(
            min_line_v_mm=min_line_v_mm,
            min_line_h_mm=min_line_h_mm,
            min_knockout_v_mm=min_knockout_v_mm,
            min_knockout_h_mm=min_knockout_h_mm,
            gain_v_mm=gain_v_mm,
            gain_h_mm=gain_h_mm,
            bleed_strength=bleed_strength,
        ).clamped()

        parsed_neg: list[tuple[float, float, float, float]] = []
        if neg_boxes:
            try:
                raw_boxes = json.loads(neg_boxes)
                if isinstance(raw_boxes, list):
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            parsed_neg.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            except Exception:
                parsed_neg = []

        target_sim_plates = (
            None if sim_plates is None else ([p for p in sim_plates.split(",") if p] if sim_plates != "" else [])
        )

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
            )
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 85, "stage": "render"}
            return res
        except Exception:
            with job.progress_lock:
                job.tile_progress = {"running": False, "percent": 0, "stage": "error"}
            raise

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/world-tiles/{tx}/{ty}/layer")
    def get_world_tile_layer(
        job_id: str,
        page_idx: int,
        tx: int,
        ty: int,
        mode: Literal["before", "after", "diff"] = Query("after"),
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
        """キャッシュ済み 24mm ワールドタイル (tx, ty) の 1 版または差分 PNG を高速返却する。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        pg = job.doc.pages[page_idx]

        sim_params = SimParams(
            min_line_v_mm=min_line_v_mm,
            min_line_h_mm=min_line_h_mm,
            min_knockout_v_mm=min_knockout_v_mm,
            min_knockout_h_mm=min_knockout_h_mm,
            gain_v_mm=gain_v_mm,
            gain_h_mm=gain_h_mm,
            bleed_strength=bleed_strength,
        ).clamped()

        parsed_neg: list[tuple[float, float, float, float]] = []
        if neg_boxes:
            try:
                raw_boxes = json.loads(neg_boxes)
                if isinstance(raw_boxes, list):
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            parsed_neg.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            except Exception:
                parsed_neg = []

        enabled_list = None if plates is None else ([p for p in plates.split(",") if p] if plates != "" else [])
        target_sim_plates = (
            None if sim_plates is None else ([p for p in sim_plates.split(",") if p] if sim_plates != "" else [])
        )

        rgb = render_world_tile_layer(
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
        )
        ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise HTTPException(status_code=500, detail="ワールドタイルのエンコードに失敗しました。")
        return Response(
            content=enc.tobytes(),
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/sim-prepare")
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
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        if page_idx < 0 or page_idx >= len(job.doc.pages):
            raise HTTPException(status_code=404, detail="ページが存在しません。")
        pg = job.doc.pages[page_idx]
        cx0 = max(0.0, min(pg.width_mm, x0))
        cy0 = max(0.0, min(pg.height_mm, y0))
        cx1 = max(cx0 + 0.2, min(pg.width_mm, x1))
        cy1 = max(cy0 + 0.2, min(pg.height_mm, y1))

        sim_params = SimParams(
            min_line_v_mm=min_line_v_mm,
            min_line_h_mm=min_line_h_mm,
            min_knockout_v_mm=min_knockout_v_mm,
            min_knockout_h_mm=min_knockout_h_mm,
            gain_v_mm=gain_v_mm,
            gain_h_mm=gain_h_mm,
            bleed_strength=bleed_strength,
        ).clamped()

        parsed_neg: list[tuple[float, float, float, float]] = []
        if neg_boxes:
            try:
                raw_boxes = json.loads(neg_boxes)
                if isinstance(raw_boxes, list):
                    for b in raw_boxes:
                        if isinstance(b, (list, tuple)) and len(b) == 4:
                            parsed_neg.append((float(b[0]), float(b[1]), float(b[2]), float(b[3])))
            except Exception:
                parsed_neg = []

        target_sim_plates = (
            None if sim_plates is None else ([p for p in sim_plates.split(",") if p] if sim_plates != "" else [])
        )

        def _on_tile_progress(percent: int, stage: str) -> None:
            with job.progress_lock:
                job.tile_progress = {
                    "running": True,
                    "percent": percent,
                    "stage": stage,
                }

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

    @app.get("/api/jobs/{job_id}/pages/{page_idx}/ink")
    def get_ink_at(
        job_id: str,
        page_idx: int,
        x_mm: float = Query(...),
        y_mm: float = Query(...),
        overprint: bool = Query(True),
        dpi: int = Query(150, ge=72, le=600),
    ) -> dict[str, Any]:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        sep = _ensure_sep(job, page_idx, dpi, overprint)
        with job.sep_lock:
            inks = sample_ink_values(sep, job.doc, x_mm, y_mm)
        return {"x_mm": round(x_mm, 2), "y_mm": round(y_mm, 2), "overprint": overprint, "inks": inks}

    @app.get("/api/jobs/{job_id}/report.pdf")
    def download_report_pdf(job_id: str) -> Response:
        """検査結果の指摘入り PDF レポートを生成して返す。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        # キャッシュ済みのノセ反映版別があればそのまま使う
        seps_by_page = {}
        for p in job.doc.pages:
            eff_dpi = _effective_dpi(p.width_mm, p.height_mm, 150)
            if (p.index, eff_dpi, True) in job.separations:
                seps_by_page[p.index] = job.separations[(p.index, eff_dpi, True)]
        pdf_bytes = build_report_pdf(
            job.pdf_path,
            job.doc,
            job.findings,
            separations=seps_by_page,
            sim_params=job.last_sim_params or None,
        )
        stem = Path(job.doc.source_name).stem
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{stem}_report.pdf"'},
        )

    # 本番（クラウド単一コンテナ）用: frontend/dist が存在すれば FastAPI から静的配信
    dist_dir = frontend_dist or (Path(__file__).resolve().parents[3] / "frontend" / "dist")
    if dist_dir.is_dir() and (dist_dir / "index.html").is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str):
            target = dist_dir / full_path
            if full_path and target.is_file() and dist_dir in target.resolve().parents:
                return FileResponse(target)
            return FileResponse(
                dist_dir / "index.html",
                headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
            )

    return app


app = create_app()
