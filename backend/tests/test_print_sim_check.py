"""Sim-Phase 2: PrintSimCheck（Before vs After 3基準判定＋キャンセル）の精度テスト。"""

from __future__ import annotations

from pathlib import Path
import threading

import numpy as np
import pytest

from app.checks.base import CheckCancelled, CheckContext
from app.checks.print_sim import PrintSimCheck
from app.checks.registry import build_default_registry
from app.ingest import load as load_document
from app.model import DocumentModel, Page, Paint, PathObj
from app.ocr import OcrAdapter
from app.testdata.pdfwriter import DocBuilder


def _make_rect_ring(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array(
        [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]],
        dtype=np.float64,
    )


def _make_hollow_box_path(
    obj_id: int,
    x0: float,
    y0: float,
    size: float,
    wall: float,
) -> PathObj:
    """外周と内周の2リングで「口」型の閉じた白抜き穴を持つアウトラインパスを生成する。"""
    outer = _make_rect_ring(x0, y0, x0 + size, y0 + size)
    inner = _make_rect_ring(x0 + wall, y0 + wall, x0 + size - wall, y0 + size - wall)[::-1]
    return PathObj(
        id=obj_id,
        page=0,
        kind="path",
        order=obj_id,
        rings=[outer, inner],
        bbox=(x0, y0, x0 + size, y0 + size),
        fill=Paint(colorspace="DeviceCMYK", components=(0.0, 0.0, 0.0, 1.0), inks={"Black": 1.0}),
    )


def _make_v_shape_path(obj_id: int, x0: float, y0: float, size: float, stroke_w: float) -> PathObj:
    """鋭角 V 字型（閉じた穴を持たない開いた角）のアウトラインパスを生成する。"""
    # V の左右の辺を多角形1リングで表現
    mid_x = x0 + size * 0.5
    pts = np.array(
        [
            [x0, y0],
            [x0 + stroke_w, y0],
            [mid_x, y0 + size - stroke_w * 1.4],
            [x0 + size - stroke_w, y0],
            [x0 + size, y0],
            [mid_x + stroke_w * 0.5, y0 + size],
            [mid_x - stroke_w * 0.5, y0 + size],
            [x0, y0],
        ],
        dtype=np.float64,
    )
    return PathObj(
        id=obj_id,
        page=0,
        kind="path",
        order=obj_id,
        rings=[pts],
        bbox=(x0, y0, x0 + size, y0 + size),
        fill=Paint(colorspace="DeviceCMYK", components=(0.0, 0.0, 0.0, 1.0), inks={"Black": 1.0}),
    )


def _make_bridged_h_path(obj_id: int, x0: float, y0: float, size: float, pillar_w: float, bridge_h: float) -> PathObj:
    """左右の太い柱を極細の横棒で繋いだ「H」型パス（横棒が切れると2成分に分断される）。"""
    my = y0 + size * 0.5
    bh = bridge_h * 0.5
    pts = np.array(
        [
            [x0, y0],
            [x0 + pillar_w, y0],
            [x0 + pillar_w, my - bh],
            [x0 + size - pillar_w, my - bh],
            [x0 + size - pillar_w, y0],
            [x0 + size, y0],
            [x0 + size, y0 + size],
            [x0 + size - pillar_w, y0 + size],
            [x0 + size - pillar_w, my + bh],
            [x0 + pillar_w, my + bh],
            [x0 + pillar_w, y0 + size],
            [x0, y0 + size],
            [x0, y0],
        ],
        dtype=np.float64,
    )
    return PathObj(
        id=obj_id,
        page=0,
        kind="path",
        order=obj_id,
        rings=[pts],
        bbox=(x0, y0, x0 + size, y0 + size),
        fill=Paint(colorspace="DeviceCMYK", components=(0.0, 0.0, 0.0, 1.0), inks={"Black": 1.0}),
    )


class _DummyOcr(OcrAdapter):
    """テスト用の決定論的 OCR スタブ。"""

    def __init__(self, responses: list[tuple[str, float]]) -> None:
        self._responses = list(responses)
        self._idx = 0

    def recognize_line(self, image_bgr: np.ndarray) -> tuple[str, float]:
        if self._idx < len(self._responses):
            res = self._responses[self._idx]
            self._idx += 1
            return res
        return ("", 0.0)


def _make_doc(filename: str, objects: list[PathObj]) -> DocumentModel:
    box = (0.0, 0.0, 60.0, 40.0)
    return DocumentModel(
        source_name=filename,
        source_format="pdf",
        producer=None,
        pages=[
            Page(
                index=0,
                width_mm=60.0,
                height_mm=40.0,
                media_box=box,
                trim_box=box,
                bleed_box=box,
                rotate=0,
                objects=objects,
            )
        ],
    )


def test_registry_has_only_print_sim() -> None:
    """旧チェックは除去され、print_sim のみが登録されている。"""
    reg = build_default_registry()
    ids = [p.id for p in reg.all()]
    assert ids == ["print_sim"]


def test_acute_v_corner_produces_zero_false_positives() -> None:
    """鋭角の V 字（閉じた穴ではない開いた空間）は印刷太りでも誤検出しない。"""
    v_obj = _make_v_shape_path(1, 10.0, 10.0, size=4.0, stroke_w=0.45)
    doc = _make_doc("v_test.pdf", [v_obj])
    ctx = CheckContext(
        params={
            "min_line_v_mm": 0.08,
            "min_line_h_mm": 0.08,
            "gain_v_mm": 0.03,
            "gain_h_mm": 0.03,
            "bleed_strength": 0.5,
            "enable_ocr": False,
        }
    )
    findings = PrintSimCheck().run(doc, ctx)
    assert findings == [], f"鋭角V字で誤検出が発生: {findings}"


def test_breakup_triggers_warn() -> None:
    """極細の横棒が最小再現線幅未満で切れると、連結成分分断 WARN が発火する。"""
    # 柱は 0.5mm と太いが、中央の横棒は 0.07mm と極細
    h_obj = _make_bridged_h_path(1, 10.0, 10.0, size=3.5, pillar_w=0.5, bridge_h=0.07)
    doc = _make_doc("breakup.pdf", [h_obj])
    ctx = CheckContext(
        params={
            "min_line_v_mm": 0.12,
            "min_line_h_mm": 0.12,
            "gain_v_mm": 0.01,
            "gain_h_mm": 0.01,
            "bleed_strength": 0.3,
            "enable_ocr": False,
        }
    )
    findings = PrintSimCheck().run(doc, ctx)
    assert len(findings) == 1
    assert findings[0].severity == "WARN"
    assert findings[0].category == "print_sim_warn"
    assert "分断" in findings[0].reason


def test_hole_collapse_triggers_warn() -> None:
    """閉じた白抜き穴（口型）がインキ太りで閉塞すると WARN が発火する。"""
    # 外寸 1.0mm, 壁厚 0.38mm -> 内側の白抜き穴は 0.24mm 四方
    # 片側太り 0.13mm で内側の穴が完全に塞がる
    box = _make_hollow_box_path(1, 10.0, 10.0, size=1.0, wall=0.38)
    doc = _make_doc("hole.pdf", [box])
    ctx = CheckContext(
        params={
            "min_line_v_mm": 0.05,
            "min_line_h_mm": 0.05,
            "gain_v_mm": 0.13,
            "gain_h_mm": 0.13,
            "bleed_strength": 0.6,
            "enable_ocr": False,
        }
    )
    findings = PrintSimCheck().run(doc, ctx)
    assert len(findings) == 1
    assert findings[0].severity == "WARN"
    assert "閉塞" in findings[0].reason or "縮小" in findings[0].reason


def test_ocr_degradation_triggers_ng_and_merges_warn() -> None:
    """OCR誤読が発生した行は最優先 NG となり、同一文字の物理WARNと重複せず統合される。"""
    box = _make_hollow_box_path(1, 10.0, 10.0, size=1.0, wall=0.38)
    doc = _make_doc("ocr_ng.pdf", [box])
    dummy_ocr = _DummyOcr([("口", 0.95), ("■", 0.30)])
    ctx = CheckContext(
        params={
            "min_line_v_mm": 0.05,
            "min_line_h_mm": 0.05,
            "gain_v_mm": 0.13,
            "gain_h_mm": 0.13,
            "bleed_strength": 0.6,
            "enable_ocr": True,
        },
        shared={"ocr_adapter": dummy_ocr},
    )
    findings = PrintSimCheck().run(doc, ctx)
    assert len(findings) == 1, "NGとWARNが重複せず1件のNGに統合されるべき"
    assert findings[0].severity == "NG"
    assert findings[0].category == "print_sim_ng"
    assert "物理要因" in findings[0].reason


def test_negative_region_detects_knockout_fill_in() -> None:
    """白抜き領域指定内の文字が最小再現抜き幅未満で潰れると検出される。"""
    # 細い白抜き縦棒（幅 0.10mm）を白抜き指定領域内に配置
    ring = _make_rect_ring(10.0, 10.0, 10.10, 13.0)
    obj = PathObj(
        id=1,
        page=0,
        kind="path",
        order=1,
        rings=[ring],
        bbox=(10.0, 10.0, 10.10, 13.0),
        fill=Paint(colorspace="DeviceCMYK", components=(0.0, 0.0, 0.0, 0.0), inks={"Black": 0.0}),
    )
    doc = _make_doc("neg.pdf", [obj])
    ctx = CheckContext(
        params={
            "min_knockout_v_mm": 0.20,
            "min_knockout_h_mm": 0.20,
            "gain_v_mm": 0.02,
            "gain_h_mm": 0.02,
            "negative_regions": [{"page": 0, "bbox": [8.0, 8.0, 15.0, 15.0]}],
            "enable_ocr": False,
        }
    )
    findings = PrintSimCheck().run(doc, ctx)
    assert len(findings) == 1
    assert findings[0].severity == "WARN"
    assert findings[0].extra.get("negative") is True
    assert "白抜き" in findings[0].reason


def test_real_japanese_outlined_pdf_offset_vs_corrugated(tmp_path: Path) -> None:
    """実フォントアウトラインPDFで、オフセット良好条件はNGゼロ、段ボール過酷条件はNG検出。"""
    pdf_clean = tmp_path / "jp_clean.pdf"
    db_clean = DocBuilder()
    p_clean = db_clean.new_page(90.0, 30.0)
    # 約 5.0mm (14pt) の通常文字（オフセットなら鮮明に読める）
    p_clean.text_block(["賞味期限確認"], x=8.0, y=8.0, size_pt=14.0)
    db_clean.save(pdf_clean)

    doc_clean = load_document(pdf_clean, pdf_clean.name)
    ctx_offset = CheckContext(
        params={
            "min_line_v_mm": 0.05,
            "min_line_h_mm": 0.05,
            "gain_v_mm": 0.015,
            "gain_h_mm": 0.015,
            "bleed_strength": 0.35,
            "enable_ocr": True,
        }
    )
    findings_offset = PrintSimCheck().run(doc_clean, ctx_offset)
    ng_offset = [f for f in findings_offset if f.severity == "NG"]
    assert ng_offset == [], f"良好な5mm文字・オフセット条件でNGが出た: {ng_offset}"

    # 約 2.0mm (5.7pt) の極小漢字（段ボール直刷り条件 0.25mm/gain 0.10mm では潰れて読めなくなる）
    pdf_harsh = tmp_path / "jp_harsh.pdf"
    db_harsh = DocBuilder()
    p_harsh = db_harsh.new_page(90.0, 30.0)
    p_harsh.text_block(["賞味期限確認"], x=8.0, y=8.0, size_pt=5.7)
    db_harsh.save(pdf_harsh)

    doc_harsh = load_document(pdf_harsh, pdf_harsh.name)
    ctx_corrugated = CheckContext(
        params={
            "min_line_v_mm": 0.25,
            "min_line_h_mm": 0.25,
            "gain_v_mm": 0.09,
            "gain_h_mm": 0.11,
            "bleed_strength": 0.80,
            "enable_ocr": True,
        }
    )
    findings_corr = PrintSimCheck().run(doc_harsh, ctx_corrugated)
    ng_corr = [f for f in findings_corr if f.severity == "NG"]
    assert len(ng_corr) >= 1, f"段ボール直刷り過酷条件で極小文字がNGにならなかった: {findings_corr}"


def test_cancel_event_aborts_immediately() -> None:
    """キャンセルイベントが立っている場合、即座に CheckCancelled が送出される。"""
    box = _make_hollow_box_path(1, 10.0, 10.0, size=2.0, wall=0.3)
    doc = _make_doc("cancel.pdf", [box])
    ev = threading.Event()
    ev.set()
    ctx = CheckContext(params={"enable_ocr": False}, cancel_event=ev)
    with pytest.raises(CheckCancelled):
        PrintSimCheck().run(doc, ctx)


def test_healthy_large_text_ignores_ocr_jitter_no_false_ng(tmp_path: Path) -> None:
    """物理劣化のない正常な14pt見出しでOCRが1文字揺れてもNG誤検出にならない。"""
    pdf_path = tmp_path / "healthy_header.pdf"
    db = DocBuilder()
    p = db.new_page(120.0, 40.0)
    p.text_block(["図番:261106i-mb"], x=10.0, y=10.0, size_pt=14.0)
    db.save(pdf_path)

    doc = load_document(pdf_path, pdf_path.name)
    # 物理劣化がない状態で Before が1文字揺れて After で正しく読まれたケースを再現
    jitter_ocr = _DummyOcr([("図番:261106i-mら", 0.90), ("図番:261106i-mb", 0.94)])
    ctx = CheckContext(
        params={
            "min_line_v_mm": 0.08,
            "min_line_h_mm": 0.08,
            "gain_v_mm": 0.035,
            "gain_h_mm": 0.035,
            "bleed_strength": 0.50,
            "enable_ocr": True,
        },
        shared={"ocr_adapter": jitter_ocr},
    )
    findings = PrintSimCheck().run(doc, ctx)
    ng = [f for f in findings if f.severity == "NG"]
    assert ng == [], f"物理劣化のない大見出しでOCR揺れNGが誤発火した: {ng}"


def test_plate_raster_catches_rotated_small_kanji_and_clears_large_header(tmp_path: Path) -> None:
    """2400 dpi 分版直接判定API経路で、大見出しは検出ゼロ、90°回転の極小漢字潰れはNG/WARNで検出。"""
    from fastapi.testclient import TestClient
    from app.api.main import app
    from app.testdata.pdfwriter import CMYK, K, Spot, get_outliner

    pdf_path = tmp_path / "carton_rotated_gravure.pdf"
    spot_kuro = Spot("黒", 1.0, (0.0, 0.0, 0.0, 1.0))

    db = DocBuilder()
    p = db.new_page(140.0, 180.0)
    # 背景黄色 + 4版トンボ
    p.rect(15.0, 50.0, 110.0, 115.0, CMYK(y=0.9))
    reg = CMYK(c=1.0, m=1.0, y=1.0, k=1.0)
    p.rect(4.0, 4.0, 8.0, 0.12, reg)
    p.rect(4.0, 4.0, 0.12, 8.0, reg)

    # 上部: 正常な 14pt 見出し（特色「黒」）
    p.text_block(
        ["図番:261106i-mb", "品名:サイコロキャラメル 金 Cタイプ"],
        x=15.0,
        y=8.0,
        size_pt=14.0,
        color=spot_kuro,
        leading=1.35,
    )

    # 中央: 90°反時計回り回転の 5.7pt 成分表示テキスト（特色「黒」）
    ol = get_outliner("gothic")
    rot_lines = [
        "●歯科治療材がとれる場合がありますので、ご注意",
        "製造者 道南食品株式会社 賞味期限 枠外右部に記載",
    ]
    for li, text in enumerate(rot_lines):
        col_x_mm = 70.0 + li * (5.7 * K * 1.35)
        tx = col_x_mm / K
        ty = (p.h_mm - 155.0) / K
        body = []
        cur_x = 0.0
        for ch in text:
            g = ol.outline(ch, 5.7, cur_x, 0.0, vertical=False)
            cur_x += g.advance_pt
            if g.ops:
                body.append(g.ops)
        p.ops.append(f"q {p._gs(False)} {p._fill_ops(spot_kuro)} 0 1 -1 0 {tx:.4f} {ty:.4f} cm")
        for b in body:
            p.ops.append(b + " f")
        p.ops.append("Q")

    db.save(pdf_path)

    client = TestClient(app)
    with pdf_path.open("rb") as f:
        up = client.post("/api/jobs", files={"file": (pdf_path.name, f, "application/pdf")})
    assert up.status_code == 200, up.text
    job_id = up.json()["job_id"]

    run = client.post(
        f"/api/jobs/{job_id}/run",
        json={
            "params": {
                "print_sim": {
                    "min_line_v_mm": 0.08,
                    "min_line_h_mm": 0.08,
                    "min_knockout_v_mm": 0.15,
                    "min_knockout_h_mm": 0.15,
                    "gain_v_mm": 0.035,
                    "gain_h_mm": 0.035,
                    "bleed_strength": 0.50,
                    "enable_ocr": True,
                    "target_plates": ["Black", "黒"],
                }
            }
        },
    )
    assert run.status_code == 200, run.text
    findings = run.json()["findings"]

    header_findings = [f for f in findings if f["bbox"][1] < 40.0]
    rotated_findings = [f for f in findings if f["bbox"][1] >= 70.0]
    rotated_ng = [f for f in rotated_findings if f["severity"] == "NG"]

    assert header_findings == [], f"正常な14pt見出しで誤検出が発生: {header_findings}"
    assert len(rotated_ng) >= 1, f"90°回転の極小潰れ漢字でNGが検出されなかった: {rotated_findings}"
    assert len(rotated_findings) >= 3, f"90°回転の極小潰れ漢字の検出件数が少なすぎる: {rotated_findings}"
    # 行・列単位のざっくり OCR 枠を一切出さず、すべて個別文字のピンポイント枠であること
    for f in rotated_findings:
        assert f["extra"].get("sub_type") != "ocr_degraded", f"ざっくり行OCR枠が混入: {f}"
        fw = f["bbox"][2] - f["bbox"][0]
        fh = f["bbox"][3] - f["bbox"][1]
        assert fw <= 5.0 and fh <= 5.0, f"個別文字ではなく広範囲の行・列枠になっている: {fw:.2f}x{fh:.2f}mm {f}"


def test_world_tile_cache_shared_with_check_and_base_sim_layer(tmp_path: Path, monkeypatch) -> None:
    """判定実行が24mmワールドタイルキャッシュを事前ウォームアップし、その後の拡大表示はGhostscript再起動0回で応答すること。"""
    from fastapi.testclient import TestClient
    import app.sim.tile_renderer as tr
    from app.api.main import create_app
    from app.sim import PresetStore
    from app.testdata.pdfwriter import CMYK, Spot

    pdf_path = tmp_path / "shared_cache.pdf"
    spot_k = Spot("黒", 1.0, (0.0, 0.0, 0.0, 1.0))
    db = DocBuilder()
    p = db.new_page(60.0, 60.0)
    p.rect(5.0, 5.0, 50.0, 50.0, CMYK(y=0.6))
    p.text_block(["賞味期限確認"], x=10.0, y=10.0, size_pt=5.7, color=spot_k)
    db.save(pdf_path)

    app = create_app(storage_root=tmp_path / "jobs", preset_store=PresetStore(path=tmp_path / "presets.json"))
    client = TestClient(app)
    with pdf_path.open("rb") as f:
        up = client.post("/api/jobs", files={"file": (pdf_path.name, f, "application/pdf")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    sim_p = {
        "min_line_v_mm": 0.08,
        "min_line_h_mm": 0.08,
        "min_knockout_v_mm": 0.15,
        "min_knockout_h_mm": 0.15,
        "gain_v_mm": 0.035,
        "gain_h_mm": 0.035,
        "bleed_strength": 0.50,
    }
    run_res = client.post(
        f"/api/jobs/{job_id}/run",
        json={"params": {"print_sim": {**sim_p, "target_plates": ["黒"]}}},
    )
    assert run_res.status_code == 200

    # 判定完了後、Ghostscript 呼び出し回数を監視し、タイル取得・広域シミュ版で 0 回であることを検証
    gs_calls = 0
    orig_gs = tr._extract_rect_plates_ghostscript

    def _counting_gs(*args, **kwargs):
        nonlocal gs_calls
        gs_calls += 1
        return orig_gs(*args, **kwargs)

    monkeypatch.setattr(tr, "_extract_rect_plates_ghostscript", _counting_gs)

    # 1) テキストが存在する 24mm タイル (0, 0) は既にキャッシュ済みなので Ghostscript 0 回で応答
    prep = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/prepare",
        params={"tiles": "0_0", "mode": "after", "sim_plates": "黒", **sim_p},
    )
    assert prep.status_code == 200, prep.text
    assert "0_0" in prep.json()["tiles"]
    assert "黒" in prep.json()["tiles"]["0_0"]["active_plates"]

    for mode in ("before", "after", "diff"):
        layer = client.get(
            f"/api/jobs/{job_id}/pages/0/world-tiles/0/0/layer",
            params={"mode": mode, "plates": "黒", "sim_plates": "黒", **sim_p},
        )
        assert layer.status_code == 200, layer.text
        assert layer.content[:8] == b"\x89PNG\r\n\x1a\n"

    # 2) 広域ベースシミュ版（カラー・モノクロ・差分）も事前分版ベースから Ghostscript 0 回で生成
    for mode, plate, mono in [("after", "黒", "false"), ("after", "黒", "true"), ("diff", "", "false")]:
        base_sim = client.get(
            f"/api/jobs/{job_id}/pages/0/base-sim-layer",
            params={"mode": mode, "plate": plate, "sim_plates": "黒", "mono": mono, **sim_p},
        )
        assert base_sim.status_code == 200, base_sim.text
        assert base_sim.content[:8] == b"\x89PNG\r\n\x1a\n"

    assert gs_calls == 0, f"判定後のワールドタイル/広域表示で不要なGhostscript再起動が {gs_calls} 回発生した!"
