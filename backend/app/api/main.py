"""FastAPI アプリケーション（印刷結果シミュレーター API エントリポイント）。

実体モジュール:
- `job_store.py`    : JobState・LRU/TTL 自動メモリ解放付き JobStore・事前分版ヘルパー
- `render_routes.py`: プレビュー・24mm ワールドタイル・透過差分マーク・白抜き自動検出ルーター
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import secrets
import shutil
import tempfile
import traceback
from typing import Any
import urllib.parse
import uuid

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..checks import CheckCancelled, build_default_registry
from ..ingest import IngestError, load
from ..render import find_ghostscript, is_mupdf_spot_available
from ..report import build_report_pdf
from ..sim import PresetStore, SimParams, get_preset_store
from ..sim.worker_pool import get_worker_pool, is_worker_pool_enabled
from ..testdata import generate_package_sample
from .job_store import (
    JobState,
    JobStore,
    effective_dpi,
    ensure_base_plates,
)
from .render_routes import build_render_router

logger = logging.getLogger("textchecker.api")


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
    max_jobs: int | None = None,
    job_ttl_seconds: float | None = None,
    warm_workers: bool = True,
) -> FastAPI:
    app = FastAPI(title="印刷結果シミュレーター（textchecker）API", version="0.3.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        tb = traceback.format_exc()
        logger.error("Unhandled error on %s %s: %s\n%s", request.method, request.url.path, exc, tb)
        return JSONResponse(
            status_code=500,
            content={
                "detail": {
                    "code": "internal_error",
                    "message": f"サーバー内部エラーが発生しました（{type(exc).__name__}: {exc}）",
                }
            },
        )

    auth_user = basic_auth_user if basic_auth_user is not None else os.environ.get("BASIC_AUTH_USER", "").strip()
    auth_pass = basic_auth_pass if basic_auth_pass is not None else os.environ.get("BASIC_AUTH_PASS", "").strip()

    if auth_user and auth_pass:
        @app.middleware("http")
        async def _basic_auth_middleware(request: Request, call_next):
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
    jobs = JobStore(max_jobs=max_jobs, ttl_seconds=job_ttl_seconds)
    registry = build_default_registry()
    presets = preset_store or get_preset_store()

    max_preview_px = int(
        os.environ.get("TC_MAX_PREVIEW_PX", "4096" if os.environ.get("TC_DESKTOP_MODE") == "1" else "2200")
    )

    # テストや管理用途から参照できるようにアプリ状態へ公開
    app.state.job_store = jobs
    # デスクトップモード時は MuPDF/OpenCV ワーカープールを事前ウォームアップ（import 時・子ワーカーでは起動禁止）
    if warm_workers and os.environ.get("TC_DESKTOP_MODE") == "1" and is_worker_pool_enabled():
        get_worker_pool()

    def _create_job_from_file(
        file_path: Path,
        original_name: str,
        work_dir: Path,
        *,
        pdf_bytes: bytes | None = None,
    ) -> JobState:
        pool = (
            get_worker_pool()
            if (
                os.environ.get("TC_DESKTOP_MODE") == "1"
                and is_worker_pool_enabled()
                and is_mupdf_spot_available()
            )
            else None
        )
        # 16MB 以下はメモリ上のバイト列をそのままワーカーと pikepdf へ渡して AV 初回読込待ちを回避
        in_mem = pdf_bytes if (pdf_bytes is not None and len(pdf_bytes) <= 16 * 1024 * 1024) else None
        prefetch_exec: ThreadPoolExecutor | None = None
        prefetch_fut = None
        prefetch_done = False
        prefetched_covs = None
        prefetched_size = None

        def _start_workers(dpi: float | None = None, base_cap_px: int | None = 1400) -> None:
            nonlocal prefetch_exec, prefetch_fut
            if prefetch_fut is not None or pool is None or pool.num_workers < 2:
                return
            # 高速 P コア (0..3) のみで 4 ストリップ抽出（IPC 33% 削減＆残りワーカーとの競合ゼロ）
            n_strips = min(4, pool.num_workers)
            prefetch_exec = ThreadPoolExecutor(max_workers=1)
            prefetch_fut = prefetch_exec.submit(
                pool.render_base_plates_parallel,
                file_path,
                0,
                dpi,
                num_strips=n_strips,
                base_cap_px=base_cap_px,
                pdf_bytes=in_mem,
            )

        def _on_page0_size(w_mm: float, h_mm: float) -> None:
            if prefetch_fut is not None:
                return
            base_cap_px = 1400
            long_mm = max(w_mm, h_mm, 1.0)
            eff_dpi = max(28, min(280, int((base_cap_px * 25.4) / long_mm)))
            _start_workers(dpi=float(eff_dpi), base_cap_px=None)

        warm_started = False

        def _kick_warm_remaining() -> None:
            nonlocal warm_started
            if warm_started or pool is None:
                return
            n_strips = min(4, pool.num_workers)
            if pool.num_workers > n_strips:
                warm_started = True
                pool.warm_pdf_async(
                    file_path,
                    0,
                    worker_indices=list(range(n_strips, pool.num_workers)),
                    pdf_bytes=in_mem,
                )

        def _collect_page0_meta():
            nonlocal prefetch_done, prefetched_covs, prefetched_size
            if prefetch_fut is None:
                return None
            if not prefetch_done:
                prefetch_done = True
                try:
                    prefetched_covs, prefetched_size, meta = prefetch_fut.result()
                    # 4 ストリップ完了直後（ensure_base_plates + 7× plate-layer の裏）に残ワーカーを並列ウォーム
                    _kick_warm_remaining()
                    if meta is not None:
                        return meta["spot_names"], meta["raw_spans"]
                except Exception:  # noqa: BLE001
                    prefetched_covs = None
                    prefetched_size = None
            return None

        # in_mem がある場合はヘッダ検査だけで即座に 6 ストリップ＋残りワーカーを先行起動
        if pool is not None and in_mem is not None and b"%PDF-" in in_mem[:1024]:
            _start_workers(dpi=None, base_cap_px=1400)

        try:
            try:
                doc = load(
                    file_path,
                    original_name,
                    parse_vectors=False,
                    pdf_bytes=in_mem,
                    on_page0_size=_on_page0_size if pool is not None else None,
                    page0_prefetch_getter=_collect_page0_meta if pool is not None else None,
                )
            except IngestError as e:
                shutil.rmtree(work_dir, ignore_errors=True)
                raise HTTPException(
                    status_code=422,
                    detail={"code": e.result.kind, "message": e.result.message},
                ) from e
            if prefetch_fut is not None and not prefetch_done:
                _collect_page0_meta()
        finally:
            if prefetch_exec is not None:
                prefetch_exec.shutdown(wait=False)

        job_id = uuid.uuid4().hex[:12]
        job = JobState(id=job_id, pdf_path=file_path, work_dir=work_dir, doc=doc)
        jobs.put(job)
        if doc.pages:
            ensure_base_plates(
                job,
                0,
                prefetched_covs=prefetched_covs,
                prefetched_size=prefetched_size,
            )
        _kick_warm_remaining()
        return job

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "ghostscript": find_ghostscript() is not None,
            "active_jobs": len(jobs),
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
        orig_name = Path(file.filename).name
        # OS 禁止文字（?, *, :, 等）や極長ファイル名でも安全に保存できるよう内部ファイル名を分離
        ext = Path(orig_name).suffix.lower()
        safe_disk_name = f"source{ext if ext in ('.pdf', '.ai') else '.pdf'}"
        dest = work_dir / safe_disk_name
        raw_bytes = await file.read()
        dest.write_bytes(raw_bytes)
        try:
            job = _create_job_from_file(dest, orig_name, work_dir, pdf_bytes=raw_bytes)
        except HTTPException:
            raise
        except Exception as e:
            shutil.rmtree(work_dir, ignore_errors=True)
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

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        return {"job_id": job_id, "deleted": jobs.delete(job_id)}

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
                    "job_id": job.id,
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

    @app.get("/api/jobs/{job_id}/report.pdf")
    def download_report_pdf(job_id: str) -> Response:
        """検査結果の指摘入り PDF レポートを生成して返す。"""
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="ジョブが見つかりません。")
        seps_by_page = {}
        for p in job.doc.pages:
            eff_dpi = effective_dpi(p.width_mm, p.height_mm, 150, max_preview_px)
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
        ascii_stem = "".join(ch if (ch.isascii() and ch not in '"\\/\r\n') else "_" for ch in stem).strip("_") or "report"
        utf8_name = urllib.parse.quote(f"{stem}_report.pdf", safe="")
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f"attachment; filename=\"{ascii_stem}_report.pdf\"; filename*=UTF-8''{utf8_name}"
            },
        )

    app.include_router(build_render_router(jobs, max_preview_px))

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


app = create_app(warm_workers=False)
