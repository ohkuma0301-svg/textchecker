"""Phase 3 合格基準テスト（③ 文字内の最小線幅・白場（隙間）判定）。

合格基準（design_spec.md）:
- 埋め込んだ細線・潰れ（狭白場）の検出率 100%
- 測定誤差 ±0.02mm 以内（2400dpi 相当: 1px ≒ 0.0106mm）
- 最細箇所の focus_point が正しく出力される
- 記号・横棒にも適用される
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.checks import build_default_registry
from app.checks.stroke_gap import measure_glyph_stroke_and_gap
from app.ingest import load
from app.model import Paint, PathObj
from app.testdata import CMYK, DocBuilder


def _rect_ring(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def _make_hollow_box(outer_w: float, outer_h: float, stroke_w: float, x: float = 10.0, y: float = 10.0) -> PathObj:
    """中空の口型（全周が正確に stroke_w mm、内部の穴が outer - 2*stroke_w）。"""
    outer = _rect_ring(x, y, x + outer_w, y + outer_h)
    inner = _rect_ring(x + stroke_w, y + stroke_w, x + outer_w - stroke_w, y + outer_h - stroke_w)
    return PathObj(
        id=0,
        page=0,
        kind="path",
        order=0,
        bbox=(x, y, x + outer_w, y + outer_h),
        rings=[outer, inner],
        closed=[True, True],
        fill=Paint("DeviceCMYK", (0, 0, 0, 1), {"Black": 1.0}),
    )


def _make_e_shape(bar_w: float, bar_h: float, gap_h: float, x: float = 10.0, y: float = 10.0) -> PathObj:
    """「三」字型（3本の横棒と2つの開いた白場ギャップ gap_h mm）。"""
    rings = []
    for k in range(3):
        yy = y + k * (bar_h + gap_h)
        rings.append(_rect_ring(x, yy, x + bar_w, yy + bar_h))
    total_h = 3 * bar_h + 2 * gap_h
    return PathObj(
        id=0,
        page=0,
        kind="path",
        order=0,
        bbox=(x, y, x + bar_w, y + total_h),
        rings=rings,
        closed=[True, True, True],
        fill=Paint("DeviceCMYK", (0, 0, 0, 1), {"Black": 1.0}),
    )


@pytest.mark.parametrize("expected_stroke_mm", [0.05, 0.08, 0.15, 0.30])
def test_exact_stroke_width_accuracy(expected_stroke_mm: float):
    """既知線幅の口型図形で測定誤差 ±0.02mm 以内を検証。"""
    obj = _make_hollow_box(outer_w=2.0, outer_h=2.0, stroke_w=expected_stroke_mm)
    m = measure_glyph_stroke_and_gap([obj], obj.bbox)
    assert m.min_stroke_mm is not None
    assert abs(m.min_stroke_mm - expected_stroke_mm) <= 0.02, (
        f"線幅誤差超過: expected={expected_stroke_mm}mm, got={m.min_stroke_mm}mm"
    )
    assert m.stroke_point_mm is not None


@pytest.mark.parametrize("expected_gap_mm", [0.06, 0.10, 0.20])
def test_exact_enclosed_hole_gap_accuracy(expected_gap_mm: float):
    """閉じた穴（「口」「目」内部）の狭白場で測定誤差 ±0.02mm 以内を検証。"""
    # 外幅 2.0mm、上下の線幅 0.40mm、左右の線幅を大きめにして、内部穴の高さを正確に expected_gap_mm にする
    stroke_v = 0.40
    outer_h = 2 * stroke_v + expected_gap_mm
    obj = _make_hollow_box(outer_w=2.0, outer_h=outer_h, stroke_w=stroke_v)
    m = measure_glyph_stroke_and_gap([obj], obj.bbox)
    assert m.min_gap_mm is not None
    assert abs(m.min_gap_mm - expected_gap_mm) <= 0.02, (
        f"閉じた穴の白場誤差超過: expected={expected_gap_mm}mm, got={m.min_gap_mm}mm"
    )
    assert m.gap_point_mm is not None


@pytest.mark.parametrize("expected_gap_mm", [0.07, 0.14, 0.22])
def test_exact_open_channel_gap_accuracy(expected_gap_mm: float):
    """開いた隙間（「三」「E」の画と画の間）で測定誤差 ±0.02mm 以内を検証。"""
    obj = _make_e_shape(bar_w=2.0, bar_h=0.35, gap_h=expected_gap_mm)
    m = measure_glyph_stroke_and_gap([obj], obj.bbox)
    assert m.min_gap_mm is not None
    assert abs(m.min_gap_mm - expected_gap_mm) <= 0.02, (
        f"開いた隙間の白場誤差超過: expected={expected_gap_mm}mm, got={m.min_gap_mm}mm"
    )
    assert m.gap_point_mm is not None


def test_dense_kanji_and_symbol_detection_in_pdf(tmp_path: Path):
    """画数の多い極小漢字（3.0pt: 鬱・薔・薇）が 100% 検出され、大きい見出し（16pt）では誤検出しないこと。"""
    db = DocBuilder()
    p = db.new_page(160.0, 100.0)
    p.rect(5, 5, 150, 90, CMYK(0, 0, 0.05, 0), label="bg")

    # 極小の画数多漢字（3.0pt -> 線幅・白場ともに NG になるはず）
    p.text_block(["鬱薔薇—"], x=15, y=15, size_pt=3.0, font="mincho", label="tiny_dense_mincho")
    # 大きいゴシック漢字（16.0pt -> 線幅・白場ともに十分太い）
    p.text_block(["抹茶"], x=15, y=45, size_pt=16.0, font="gothic", label="large_ok")

    pdf_path = tmp_path / "phase3_kanji.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["stroke_gap"],
        params_by_check={
            "stroke_gap": {
                "stroke_ng_mm": 0.08,
                "stroke_warn_mm": 0.12,
                "gap_ng_mm": 0.10,
                "gap_warn_mm": 0.15,
            }
        },
    )

    # 上段（y < 30）の極小文字・横棒から線幅 NG および白場 NG が両方検出されること
    top_ng_stroke = [f for f in findings if f.bbox[1] < 30 and f.severity == "NG" and f.extra["metric"] == "stroke_width"]
    top_ng_gap = [f for f in findings if f.bbox[1] < 30 and f.severity == "NG" and f.extra["metric"] == "white_gap"]
    assert len(top_ng_stroke) >= 3, f"極小明朝（鬱薔薇—）の線幅 NG が不足: {top_ng_stroke}"
    assert len(top_ng_gap) >= 2, f"極小漢字（鬱薔薇）の白場 NG が不足: {top_ng_gap}"

    # focus_point が全件に入っていること
    for f in top_ng_stroke + top_ng_gap:
        assert f.focus_point is not None

    # 下段（y > 40）の大きいゴシック「抹茶」(16pt) からは NG が出ないこと
    bottom_ng = [f for f in findings if f.bbox[1] > 40 and f.severity == "NG"]
    assert len(bottom_ng) == 0, f"16pt ゴシックで誤検出が発生: {bottom_ng}"


def test_acute_angles_do_not_trigger_false_white_gap(tmp_path: Path):
    """鋭角に画が交わる通常サイズ文字（A V W M N K 木 人 大 末 く）で白場不足の誤検出が 0 件であること。"""
    db = DocBuilder()
    p = db.new_page(180.0, 80.0)
    p.text_block(["AVWMNK 木人大末くへ"], x=15, y=20, size_pt=10.0, font="gothic", label="acute_normal")
    pdf_path = tmp_path / "phase3_acute.pdf"
    db.save(pdf_path)

    doc = load(pdf_path, pdf_path.name)
    reg = build_default_registry()
    findings = reg.run_selected(
        doc,
        enabled_ids=["stroke_gap"],
        params_by_check={
            "stroke_gap": {
                "stroke_ng_mm": 0.08,
                "stroke_warn_mm": 0.12,
                "gap_ng_mm": 0.10,
                "gap_warn_mm": 0.15,
            }
        },
    )
    gap_findings = [f for f in findings if f.extra.get("metric") == "white_gap"]
    assert len(gap_findings) == 0, f"鋭角文字で白場誤検出が発生しました: {gap_findings}"
