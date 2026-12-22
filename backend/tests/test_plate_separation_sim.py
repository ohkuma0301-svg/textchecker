"""CMYK・特色の版別シミュレーション（カラー/モノクロ切替＋RGB自動CMYK分解＋中間調保持）テスト。"""

from __future__ import annotations

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pymupdf

from app.api.main import create_app
from app.render.separations import find_ghostscript
from app.sim import PX_PER_MM, SIM_DPI, PresetStore, SimParams, simulate_plate_coverage
from app.testdata.pdfwriter import CMYK, DocBuilder, Spot


def _decode_png(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_tint_preserving_plate_simulation_does_not_crush_background() -> None:
    """15% の地色の上の 100% 文字が、地色を潰さずに指定 gain_mm (±0.015mm) だけ正確に太る。"""
    h, w = 280, 280
    bg_tint = 38  # 約 15%
    cov = np.full((h, w), bg_tint, dtype=np.uint8)
    side = int(round(1.0 * PX_PER_MM))
    y0, x0 = 90, 90
    cov[y0 : y0 + side, x0 : x0 + side] = 255

    gain = 0.05
    params = SimParams(min_line_v_mm=0.0, min_line_h_mm=0.0, gain_v_mm=gain, gain_h_mm=gain, bleed_strength=0.5)
    res = simulate_plate_coverage(cov, params, dpi=SIM_DPI)

    # 離れた背景は 15% のまま保持されること（100% に潰れない！）
    assert int(res.after[10, 10]) == bg_tint
    assert int(res.after[260, 260]) == bg_tint

    # 中央断面で 100% 文字領域の片側太り量を計測 -> 理論値 0.05mm ± 0.015mm
    mid_y = y0 + side // 2
    before_w = int((cov[mid_y, :] > 200).sum())
    after_w = int((res.after[mid_y, :] > 200).sum())
    measured_gain_mm = ((after_w - before_w) / 2.0) / PX_PER_MM
    assert abs(measured_gain_mm - gain) <= 0.015, f"measured={measured_gain_mm:.4f}mm != {gain}mm"


def test_yellow_bg_red_text_color_and_mono_plate_isolation(tmp_path: Path) -> None:
    """黄ベタ背景の上の赤文字（M100+Y100）がカラーシミュレーションで同化せず、
    Magenta単版のカラー／モノクロ両モードで鮮明に分離確認できること。
    """
    pdf_path = tmp_path / "caramel.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # 全面に黄色背景 (Y=100%)
    p.rect(5.0, 5.0, 50.0, 30.0, color=CMYK(y=1.0))
    # その上に赤ベタ矩形 (M=100%, Y=100%)
    p.rect(20.0, 12.0, 18.0, 14.0, color=CMYK(m=1.0, y=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("caramel.pdf", f, "application/pdf")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    base_q = {
        "x0": 5.0,
        "y0": 5.0,
        "x1": 55.0,
        "y1": 35.0,
        "mode": "after",
        "min_line_v_mm": 0.05,
        "min_line_h_mm": 0.05,
        "gain_v_mm": 0.02,
        "gain_h_mm": 0.02,
        "max_px": 800,
    }

    # 1) 全版カラー: 背景は黄色 (R高, G高, B低)、中央は赤 (R高, G低, B低) で同化しない！
    r_all_color = client.get(f"/api/jobs/{job_id}/pages/0/sim-crop", params={**base_q, "mono": "false"})
    assert r_all_color.status_code == 200
    img_all = _decode_png(r_all_color.content)
    h, w, _ = img_all.shape
    bg_px = img_all[int(h * 0.2), int(w * 0.1)]     # (10mm, 11mm) 黄色背景上
    red_px = img_all[int(h * 0.5), int(w * 0.48)]   # (29mm, 20mm) 赤矩形上
    assert int(bg_px[0]) > 200 and int(bg_px[1]) > 180 and int(bg_px[2]) < 80, f"黄色背景が変色: {bg_px}"
    assert int(red_px[0]) > 180 and int(red_px[1]) < 80 and int(red_px[2]) < 80, f"赤文字が同化: {red_px}"

    # 2) Magenta 単版（カラー）: 黄色背景は真っ白 (255,255,255)、赤矩形はマゼンタ (R高, G低, B高)
    r_m_color = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={**base_q, "plates": "Magenta", "mono": "false"},
    )
    assert r_m_color.status_code == 200
    img_mc = _decode_png(r_m_color.content)
    bg_mc = img_mc[int(h * 0.2), int(w * 0.1)]
    fg_mc = img_mc[int(h * 0.5), int(w * 0.48)]
    assert bg_mc.mean() > 245, f"Magenta単版で黄背景が白でない: {bg_mc}"
    assert int(fg_mc[0]) > 180 and int(fg_mc[1]) < 60 and int(fg_mc[2]) > 90, f"Magenta色でない: {fg_mc}"

    # 3) Magenta 単版（モノクロ）: 黄色背景は白、赤矩形は黒 (R==G==B < 60)
    r_m_mono = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={**base_q, "plates": "Magenta", "mono": "true"},
    )
    assert r_m_mono.status_code == 200
    img_mm = _decode_png(r_m_mono.content)
    bg_mm = img_mm[int(h * 0.2), int(w * 0.1)]
    fg_mm = img_mm[int(h * 0.5), int(w * 0.48)]
    assert bg_mm.mean() > 245
    assert int(fg_mm[0]) == int(fg_mm[1]) == int(fg_mm[2]) < 60, f"モノクロ黒でない: {fg_mm}"


def test_rgb_pdf_auto_decomposes_to_cmyk(tmp_path: Path) -> None:
    """純粋な RGB データ PDF をアップロードしても自動で CMYK 4版へ分解・シミュレーションできること。"""
    pdf_path = tmp_path / "rgb_only.pdf"
    mm_to_pt = 72.0 / 25.4
    doc = pymupdf.open()
    pg = doc.new_page(width=60 * mm_to_pt, height=40 * mm_to_pt)
    # 純 RGB 赤矩形 (1, 0, 0)
    pg.draw_rect(pymupdf.Rect(15 * mm_to_pt, 10 * mm_to_pt, 45 * mm_to_pt, 30 * mm_to_pt), fill=(1.0, 0.0, 0.0), color=None)
    doc.save(pdf_path)
    doc.close()

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("rgb_only.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    ink_names = [i["name"] for i in body["inks"]]
    assert {"Cyan", "Magenta", "Yellow", "Black"}.issubset(set(ink_names))
    assert any(a["code"] == "rgb_converted_cmyk" for a in body["alerts"])

    # RGB 赤 -> Magenta 版に分解されてモノクロで黒く抽出されること
    r_m = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 0.0,
            "y0": 0.0,
            "x1": 60.0,
            "y1": 40.0,
            "mode": "after",
            "plates": "Magenta",
            "mono": "true",
            "max_px": 600,
        },
    )
    assert r_m.status_code == 200
    img = _decode_png(r_m.content)
    h, w, _ = img.shape
    center_px = img[h // 2, w // 2]
    corner_px = img[10, 10]
    assert corner_px.mean() > 245
    assert center_px.mean() < 120, f"RGB赤がMagenta版へ分解されていない: {center_px}"


def test_spot_color_plate_separation_in_sim_crop(tmp_path: Path) -> None:
    """特色（Spot）版を含む PDF で、特色単版のみをカラー・モノクロ両方で分離確認できること。"""
    if find_ghostscript() is None:
        return

    pdf_path = tmp_path / "spot_sim.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # CMYK シアン背景 (左半分)
    p.rect(5.0, 5.0, 22.0, 30.0, color=CMYK(c=1.0))
    # 特色 PANTONE 871 C 矩形 (右半分)
    p.rect(32.0, 10.0, 20.0, 20.0, color=Spot("PANTONE 871 C", 1.0, (0.2, 0.35, 0.75, 0.25)))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("spot_sim.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    assert any(i["name"] == "PANTONE 871 C" and i["kind"] == "spot" for i in body["inks"])

    # 特色単版 (モノクロ): 左の Cyan は白紙、右の PANTONE 871 C は黒
    r_spot = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 5.0,
            "y0": 5.0,
            "x1": 55.0,
            "y1": 35.0,
            "mode": "after",
            "plates": "PANTONE 871 C",
            "mono": "true",
            "max_px": 600,
        },
    )
    assert r_spot.status_code == 200
    img = _decode_png(r_spot.content)
    h, w, _ = img.shape
    left_cyan_px = img[h // 2, int(w * 0.2)]
    right_spot_px = img[h // 2, int(w * 0.75)]
    assert left_cyan_px.mean() > 245, f"特色単版にCMYKシアンが混入: {left_cyan_px}"
    assert right_spot_px.mean() < 60, f"特色単版にPANTONE 871 Cが出ない: {right_spot_px}"


def test_hiding_cyan_keeps_black_and_japanese_spot_and_respects_hidden_ocg(tmp_path: Path) -> None:
    """Cyan を非表示にしても、非表示レイヤー(OCG=OFF)の白版が勝手に現れず、
    Black および日本語名の特色（スミ）が消えずに黒く表示されること。
    """
    if find_ghostscript() is None:
        return

    import pikepdf

    pdf_path = tmp_path / "ocg_and_jp_spot.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # 全面に黄色背景
    p.rect(2.0, 2.0, 56.0, 36.0, color=CMYK(y=1.0))
    # 左に CMYK Black (K=100%)
    p.rect(8.0, 12.0, 14.0, 14.0, color=CMYK(k=1.0))
    # 右に日本語名の特色「スミ」
    p.rect(34.0, 12.0, 14.0, 14.0, color=Spot("スミ", 1.0, (0.0, 0.0, 0.0, 1.0)))
    # 最前面に非表示レイヤーの白ベタ（OCG が壊れると黒文字を白く塗り潰してしまう）
    with p.layer("白版_非表示"):
        p.rect(5.0, 5.0, 50.0, 30.0, color=CMYK(c=0.0, m=0.0, y=0.0, k=0.0))
    db.save(pdf_path)

    with pikepdf.open(pdf_path, allow_overwriting_input=True) as pk:
        ocgs = list(pk.Root.OCProperties.OCGs)
        pk.Root.OCProperties.D.OFF = pikepdf.Array(ocgs)
        pk.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("ocg_and_jp_spot.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    assert any(i["name"] == "スミ" for i in body["inks"])

    # Cyan だけ非表示（Magenta, Yellow, Black, スミ は ON）
    r = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 2.0,
            "y0": 2.0,
            "x1": 58.0,
            "y1": 38.0,
            "mode": "before",
            "plates": "Magenta,Yellow,Black,スミ",
            "mono": "false",
            "max_px": 600,
        },
    )
    assert r.status_code == 200
    img = _decode_png(r.content)
    h, w, _ = img.shape
    # (15, 19) -> 左の CMYK Black は黒のまま残る
    black_px = img[h // 2, int(w * 0.23)]
    # (41, 19) -> 右の日本語特色「スミ」も黒のまま残る
    spot_px = img[h // 2, int(w * 0.70)]
    # (30, 8) -> 非表示白レイヤーが勝手にONにならず、黄色背景がそのまま残る
    yellow_bg_px = img[int(h * 0.2), int(w * 0.5)]

    assert black_px.mean() < 60, f"Cyan非表示でCMYK黒が消えた: {black_px}"
    assert spot_px.mean() < 60, f"Cyan非表示で日本語特色『スミ』が消えた: {spot_px}"
    assert int(yellow_bg_px[0]) > 200 and int(yellow_bg_px[1]) > 180 and int(yellow_bg_px[2]) < 80, (
        f"非表示レイヤー(OCG=OFF)の白が勝手に現れた: {yellow_bg_px}"
    )
