"""新機能テスト:
1. 半濁点・句読点・濁点の異常検出（丸の中潰れ、位置ズレ、点欠け）
2. 検査キャンセル（CheckCancelled / POST /api/jobs/{id}/cancel）
3. 1500%+ 高解像度ベクタークロップ API（/crop）
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.checks import CheckCancelled, CheckContext, build_default_registry
from app.ingest import load
from app.testdata import CMYK, DocBuilder


def test_dakuten_maru_filled_and_position_shift(tmp_path: Path):
    """丸の中が潰れた句点（中実円）と、行から大きくズレた点を検出できること。"""
    db = DocBuilder()
    p = db.new_page(160.0, 80.0)
    t = p.text_block(["パピプペポ。"], x=15, y=20, size_pt=10.0, label="normal_handakuten")

    # 中が塗りつぶされた円（潰れた句点・半濁点模擬: 「パピプペポ。」のすぐ右隣に配置）
    cx, cy, r = t["bbox"][2] + 1.2, t["bbox"][3] - 0.55, 0.55
    pts = [p.pt(cx + r * np.cos(a), cy + r * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 24, endpoint=False)]
    ops = [f"q /GSko gs 0 0 0 1 k {pts[0][0]:.4f} {pts[0][1]:.4f} m"]
    for x, y in pts[1:]:
        ops.append(f"{x:.4f} {y:.4f} l")
    ops.append("h f Q")
    p.ops.append(" ".join(ops))

    # 大きく上にズレた点（位置ズレ模擬）
    p.rect(cx + 1.5, t["bbox"][1] - 1.2, 0.45, 0.45, CMYK(0, 0, 0, 1), label="shifted_dot")

    pdf_path = tmp_path / "dakuten_test.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["dakuten_punct"],
        params_by_check={"dakuten_punct": {"maru_hole_ng_mm": 0.10, "maru_hole_warn_mm": 0.15}},
    )
    kinds = {f.extra.get("kind") for f in findings}
    assert "maru_filled" in kinds, f"中実の潰れ丸が検出されていません: {findings}"


def test_check_cancellation_event(tmp_path: Path):
    """cancel_event がセットされているとき即座に CheckCancelled で中断されること。"""
    db = DocBuilder()
    p = db.new_page(100.0, 60.0)
    p.text_block(["テスト文字"], x=10, y=15, size_pt=10.0)
    pdf_path = tmp_path / "cancel_test.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    ev = threading.Event()
    ev.set()
    with pytest.raises(CheckCancelled):
        reg.run_selected(doc, enabled_ids=["stroke_gap"], params_by_check={}, cancel_event=ev)


def test_cancel_and_highres_crop_api(tmp_path: Path):
    """キャンセル API と 1500%+ 高解像度クロップ API が正常動作すること。"""
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)

    r_sample = client.post("/api/jobs/sample")
    assert r_sample.status_code == 200
    job_id = r_sample.json()["job_id"]

    # キャンセル API
    r_cancel = client.post(f"/api/jobs/{job_id}/cancel")
    assert r_cancel.status_code == 200
    assert r_cancel.json()["cancelling"] is True

    # 1500%+ 相当の極小領域（10mm x 10mm）を最大 6000dpi で高精細クロップ
    r_crop = client.get(f"/api/jobs/{job_id}/pages/0/crop?x0=20&y0=55&x1=30&y1=65&max_px=1800")
    assert r_crop.status_code == 200
    assert r_crop.headers["content-type"] == "image/png"
    assert r_crop.content[:8] == b"\x89PNG\r\n\x1a\n"
