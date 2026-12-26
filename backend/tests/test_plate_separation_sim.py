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


def test_white_spot_ink_stays_white_in_color_and_black_in_mono_and_plate_layer_api(tmp_path: Path) -> None:
    """白版（特色『白』）はカラーモードで黒くならず白のまま、モノクロモードでは黒く版確認でき、
    /plate-layer と /sim-prepare が正常に動作すること。
    """
    if find_ghostscript() is None:
        return

    pdf_path = tmp_path / "white_spot.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # 黄色背景の上に特色「白」(alternate CMYK 0,0,0,0 -> RGB 255,255,255) の白丸（矩形）を配置
    p.rect(2.0, 2.0, 56.0, 36.0, color=CMYK(y=1.0))
    p.rect(20.0, 10.0, 20.0, 20.0, color=Spot("白", 1.0, (0.0, 0.0, 0.0, 0.0)))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("white_spot.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    white_ink = next((i for i in body["inks"] if i["name"] == "白"), None)
    assert white_ink is not None, f"特色『白』が登録されていない: {body['inks']}"
    assert white_ink["display_rgb"] == [255, 255, 255], f"白版の表示色が白でない: {white_ink}"

    # 1) /plate-layer: 白版のカラーレイヤーは乗算合成で黒くならない白 (255,255,255)
    r_wc = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": "白", "mono": "false"})
    assert r_wc.status_code == 200
    img_wc = _decode_png(r_wc.content)
    assert img_wc[img_wc.shape[0] // 2, img_wc.shape[1] // 2].mean() > 250, "白版のカラーレイヤーが黒くなっている!"

    # 2) /plate-layer: 白版のモノクロレイヤーは中央が黒くくっきり版確認できる
    r_wm = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": "白", "mono": "true"})
    assert r_wm.status_code == 200
    img_wm = _decode_png(r_wm.content)
    assert img_wm[img_wm.shape[0] // 2, img_wm.shape[1] // 2].mean() < 50, "白版のモノクロレイヤーが見えない!"

    # 3) /sim-prepare: 非空版リストに Yellow と 白 が含まれ、Cyan は含まれない
    r_prep = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-prepare",
        params={"x0": 5.0, "y0": 5.0, "x1": 55.0, "y1": 35.0, "max_px": 600},
    )
    assert r_prep.status_code == 200
    active = r_prep.json()["active_plates"]
    assert "Yellow" in active and "白" in active
    assert "Cyan" not in active

    # 4) Cyan を非表示にしても白丸が黒くならないこと
    r_noc = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 5.0,
            "y0": 5.0,
            "x1": 55.0,
            "y1": 35.0,
            "mode": "before",
            "plates": "Magenta,Yellow,Black,白",
            "mono": "false",
            "max_px": 600,
        },
    )
    assert r_noc.status_code == 200
    img_noc = _decode_png(r_noc.content)
    assert img_noc[img_noc.shape[0] // 2, img_noc.shape[1] // 2].mean() > 245, "Cyan非表示で白丸が黒くなった!"


def test_shift_jis_spot_names_white_and_sumi_end_to_end(tmp_path: Path) -> None:
    """Illustrator(Shift-JIS) 特色名『白』『スミ』が Ghostscript 10.x の二重UTF-8化
    (%C2%94%C2%92 等) を経ても文字化けせず正しく復号・色推定・分版されること。
    """
    import pikepdf
    from app.render.separations import decode_gs_plate_name

    assert decode_gs_plate_name("%C2%94%C2%92") == "白"
    assert decode_gs_plate_name("%C2%83X%C2%83~") == "スミ"
    assert decode_gs_plate_name("%E7%99%BD") == "白"
    assert decode_gs_plate_name("C=20 M=100 Y=100 K=0 3") == "C=20 M=100 Y=100 K=0 3"

    if find_ghostscript() is None:
        return

    pdf_path = tmp_path / "sjis_spots.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(170, 113))  # ~60 x 40 mm
    fn_w = pikepdf.Dictionary(FunctionType=2, Domain=[0, 1], C0=[0, 0, 0, 0], C1=[0, 0, 0, 0], N=1)
    fn_k = pikepdf.Dictionary(FunctionType=2, Domain=[0, 1], C0=[0, 0, 0, 0], C1=[0, 0, 0, 1], N=1)
    cs_white = pikepdf.Array(
        [pikepdf.Name.Separation, pikepdf.Name("/" + "白".encode("cp932").decode("latin-1")), pikepdf.Name.DeviceCMYK, fn_w]
    )
    cs_sumi = pikepdf.Array(
        [pikepdf.Name.Separation, pikepdf.Name("/" + "スミ".encode("cp932").decode("latin-1")), pikepdf.Name.DeviceCMYK, fn_k]
    )
    page["/Resources"] = pikepdf.Dictionary(ColorSpace=pikepdf.Dictionary(CSW=cs_white, CSS=cs_sumi))
    page["/Contents"] = pdf.make_stream(
        b"0 0 1 0 k 0 0 170 113 re f "
        b"/CSW cs 1 scn 15 25 55 60 re f "
        b"/CSS cs 1 scn 95 25 55 60 re f"
    )
    pdf.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("sjis_spots.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    inks_by_name = {i["name"]: i for i in body["inks"]}
    assert "白" in inks_by_name, f"Shift-JIS白版が復号できていない: {list(inks_by_name)}"
    assert "スミ" in inks_by_name, f"Shift-JISスミ版が復号できていない: {list(inks_by_name)}"
    assert inks_by_name["白"]["display_rgb"] == [255, 255, 255]
    assert sum(inks_by_name["スミ"]["display_rgb"]) < 120

    # plate-layer で スミ版が黒、白版がカラーで白・モノクロで黒になること
    r_sc = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": "スミ", "mono": "false"})
    assert r_sc.status_code == 200
    img_sc = _decode_png(r_sc.content)
    assert img_sc[img_sc.shape[0] // 2, int(img_sc.shape[1] * 0.72)].mean() < 60

    r_wc = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": "白", "mono": "false"})
    img_wc = _decode_png(r_wc.content)
    assert img_wc[img_wc.shape[0] // 2, int(img_wc.shape[1] * 0.25)].mean() > 250

    r_wm = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": "白", "mono": "true"})
    img_wm = _decode_png(r_wm.content)
    assert img_wm[img_wm.shape[0] // 2, int(img_wm.shape[1] * 0.25)].mean() < 50


def test_medium_zoom_overview_preserves_thin_gaps_with_aa4_no_crushing(tmp_path: Path, monkeypatch) -> None:
    """中倍率（251% 相当: 180mm 表示範囲）でも特色版が 4×4 アンチエイリアス＋高解像度で描画され、
    0.18mm の狭い白抜き隙間が潰れず、滑らかな階調で正確に表示されること。
    """
    if find_ghostscript() is None:
        return

    monkeypatch.setenv("TC_DESKTOP_MODE", "1")
    pdf_path = tmp_path / "medium_zoom_thin_lines.pdf"
    db = DocBuilder()
    # 大判パッケージ（300mm × 300mm）の中央に特色「黒」で 0.16mm 細線＋0.18mm 隙間の縞を配置
    p = db.new_page(300.0, 300.0)
    spot_k = Spot("黒", 1.0, (0.0, 0.0, 0.0, 1.0))
    for i in range(6):
        y = 140.0 + i * 0.34  # 線幅 0.16mm + 隙間 0.18mm = ピッチ 0.34mm
        p.rect(120.0, y, 60.0, 0.16, color=spot_k)
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("medium_zoom_thin_lines.pdf", f, "application/pdf")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    # 251% 相当の広域（180mm × 180mm）を取得（overview パスを通る）
    r = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 60.0,
            "y0": 60.0,
            "x1": 240.0,
            "y1": 240.0,
            "mode": "before",
            "plates": "黒",
            "mono": "false",
            "max_px": 1800,
        },
    )
    assert r.status_code == 200
    used_dpi = int(r.headers.get("X-Sim-Dpi", "0"))
    assert used_dpi >= 450, f"デスクトップ中倍率の解像度が低すぎる: {used_dpi} dpi"

    img = _decode_png(r.content)
    gray = img.mean(axis=2)
    # 縞領域 (x=130..170mm, y=139.5..142.5mm) を切り出して、アンチエイリアス階調と白隙間の分離を確認
    h, w = gray.shape
    y0 = int(round((139.5 - 60.0) / 180.0 * h))
    y1 = int(round((142.5 - 60.0) / 180.0 * h))
    x0 = int(round((130.0 - 60.0) / 180.0 * w))
    x1 = int(round((170.0 - 60.0) / 180.0 * w))
    profile = gray[y0:y1, x0:x1].mean(axis=1)
    # 6本の黒線と5本の白隙間が潰れずに山谷として分離していること
    assert float(profile.min()) < 90.0, f"黒線が描画されていない: min={profile.min()}"
    # 黒線間の内部プロファイルに明るい白隙間が存在する（全面黒潰れしない）
    dark_idx = np.where(profile < 140.0)[0]
    assert len(dark_idx) >= 6
    inner = profile[dark_idx[0] : dark_idx[-1] + 1]
    assert float(inner.max()) > 170.0, f"中倍率で0.18mmの白抜き隙間が潰れた: inner_max={inner.max()}"


def test_selective_sim_plates_two_layer_cache_and_auto_check_filter(tmp_path: Path, monkeypatch) -> None:
    """指定色版（sim_plates）のみ物理シミュレーションされ、非対象版は元画像のまま保持されること。
    また元データ表示時は物理計算をスキップし、条件変更時は生分版キャッシュを再利用して
    再分版ゼロで高速動作すること、および自動判定（target_plates）も指定版のみに連動すること。
    """
    from app.sim import tile_renderer

    pdf_path = tmp_path / "selective_sim.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # 左側: Cyan の 0.08mm 細線群（文字候補になるサイズ）
    p.rect(8.0, 12.0, 0.08, 6.0, color=CMYK(c=1.0))
    p.rect(10.0, 12.0, 6.0, 0.08, color=CMYK(c=1.0))
    # 右側: Black の 0.08mm 細線群
    p.rect(36.0, 12.0, 0.08, 6.0, color=CMYK(k=1.0))
    p.rect(38.0, 12.0, 6.0, 0.08, color=CMYK(k=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("selective_sim.pdf", f, "application/pdf")})
    assert up.status_code == 200
    body = up.json()
    job_id = body["job_id"]
    assert "base_plate_sizes" in body and "0" in body["base_plate_sizes"]

    # カウンタで「元データ時は sim 0回」「条件変更時は raw 再抽出 0回」を厳密検証
    sim_calls: list[str] = []
    raw_calls: list[int] = []
    orig_sim = tile_renderer._compute_single_plate_sim_slice
    orig_raw = tile_renderer._extract_raw_rect_tile

    def spy_sim(raw_tile, pname, sim_params, neg_boxes):
        sim_calls.append(pname)
        return orig_sim(raw_tile, pname, sim_params, neg_boxes)

    def spy_raw(*args, **kwargs):
        raw_calls.append(1)
        return orig_raw(*args, **kwargs)

    monkeypatch.setattr(tile_renderer, "_compute_single_plate_sim_slice", spy_sim)
    monkeypatch.setattr(tile_renderer, "_extract_raw_rect_tile", spy_raw)

    # 1) 元データ (mode="before") -> 生分版のみ行い、物理シミュレーションは 0 回！
    r_prep_b = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-prepare",
        params={"x0": 4.0, "y0": 8.0, "x1": 52.0, "y1": 24.0, "mode": "before", "sim_plates": "Black", "max_px": 800},
    )
    assert r_prep_b.status_code == 200
    assert len(sim_calls) == 0, f"元データ表示なのにシミュレーションが実行された: {sim_calls}"
    raw_count_after_before = len(raw_calls)
    assert raw_count_after_before >= 1

    # 2) 印刷シミュレーション (mode="after", sim_plates="Black") -> 生分版はキャッシュ再利用（再抽出0回）、
    #    かつ Black 版だけがシミュレートされ Cyan 版はシミュレートされない！
    r_prep_a = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-prepare",
        params={
            "x0": 4.0,
            "y0": 8.0,
            "x1": 52.0,
            "y1": 24.0,
            "mode": "after",
            "sim_plates": "Black",
            "min_line_v_mm": 0.25,
            "min_line_h_mm": 0.25,
            "max_px": 800,
        },
    )
    assert r_prep_a.status_code == 200
    assert len(raw_calls) == raw_count_after_before, "条件変更・モード切替で生分版が再実行された!"
    assert sim_calls and all(p == "Black" for p in sim_calls), f"Black以外の版も計算された: {sim_calls}"

    # 3) 実際に sim-crop (after, sim_plates=Black, min_line=0.25mm) を取得:
    #    - Black(右) は 0.08mm < 0.25mm で完全欠落（白紙になる）
    #    - Cyan(左) はシミュ対象外なので 0.08mm のままくっきり残る！
    r_crop = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 4.0,
            "y0": 8.0,
            "x1": 52.0,
            "y1": 24.0,
            "mode": "after",
            "plates": "Cyan,Black",
            "sim_plates": "Black",
            "min_line_v_mm": 0.25,
            "min_line_h_mm": 0.25,
            "max_px": 1000,
        },
    )
    assert r_crop.status_code == 200
    img = _decode_png(r_crop.content)
    h, w, _ = img.shape
    left_cyan_zone = img[:, : w // 2]
    right_black_zone = img[:, w // 2 :]
    assert float(left_cyan_zone[:, :, 0].min()) < 150.0, "非シミュ対象の Cyan 細線が消えてしまった!"
    assert float(right_black_zone.min()) > 235.0, "シミュ対象の Black 0.08mm 細線が欠落していない!"

    # 4) 太り条件だけ変更しても生分版キャッシュ（raw_calls）が再実行されないこと
    sim_calls.clear()
    r_crop2 = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-crop",
        params={
            "x0": 4.0,
            "y0": 8.0,
            "x1": 52.0,
            "y1": 24.0,
            "mode": "after",
            "plates": "Cyan,Black",
            "sim_plates": "Black",
            "min_line_v_mm": 0.02,
            "min_line_h_mm": 0.02,
            "gain_v_mm": 0.06,
            "gain_h_mm": 0.06,
            "max_px": 1000,
        },
    )
    assert r_crop2.status_code == 200
    assert len(raw_calls) == raw_count_after_before, "太り条件変更で生分版が再実行された!"
    assert sim_calls and all(p == "Black" for p in sim_calls)

    # 5) 自動判定 API (/run) の target_plates 連動検証:
    #    target_plates=["Black"] なら右半分 (x > 25mm) のみ指摘され、左半分 (Cyan) は無視されること
    r_run_blk = client.post(
        f"/api/jobs/{job_id}/run",
        json={
            "enabled_checks": ["print_sim"],
            "params": {
                "print_sim": {
                    "min_line_v_mm": 0.25,
                    "min_line_h_mm": 0.25,
                    "gain_v_mm": 0.0,
                    "gain_h_mm": 0.0,
                    "enable_ocr": False,
                    "target_plates": ["Black"],
                }
            },
        },
    )
    assert r_run_blk.status_code == 200
    f_blk = r_run_blk.json()["findings"]
    assert len(f_blk) >= 1, "Black 版の欠落が検出されていない"
    assert all(f["bbox"][0] > 25.0 for f in f_blk), f"対象外の Cyan 版まで検出された: {f_blk}"

    # target_plates=[] なら 0 件で即完了
    r_run_empty = client.post(
        f"/api/jobs/{job_id}/run",
        json={
            "enabled_checks": ["print_sim"],
            "params": {"print_sim": {"enable_ocr": False, "target_plates": []}},
        },
    )
    assert r_run_empty.status_code == 200
    assert r_run_empty.json()["findings"] == []


def test_world_tiles_bundle_adaptive_dpi_and_force_refresh(tmp_path: Path) -> None:
    """単一バイナリバンドル API (/world-tiles/bundle) が 600/1200dpi 適応描画・
    before/after/diff_marks 一括パック・force=true キャッシュ再計算を正しく処理すること。
    """
    import json
    import struct

    pdf_path = tmp_path / "bundle_test.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    p.rect(4.0, 4.0, 20.0, 20.0, color=CMYK(c=1.0))
    p.rect(12.0, 10.0, 30.0, 15.0, color=CMYK(k=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("bundle_test.pdf", f, "application/pdf")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    def _parse_bundle(raw: bytes) -> tuple[dict, bytes]:
        assert len(raw) >= 4
        hlen = struct.unpack(">I", raw[:4])[0]
        assert 4 + hlen <= len(raw)
        header = json.loads(raw[4 : 4 + hlen].decode("utf-8"))
        return header, raw[4 + hlen :]

    # 1) 中倍率向け 600dpi before バンドル (2タイル一括)
    r600 = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/bundle",
        params={"tiles": "0_0,1_0", "layers": "before", "before_dpi": 600},
    )
    assert r600.status_code == 200
    hdr600, body600 = _parse_bundle(r600.content)
    assert hdr600["dpi"] == 600
    assert "0_0" in hdr600["tiles"] and "1_0" in hdr600["tiles"]
    t00_600 = hdr600["tiles"]["0_0"]
    assert t00_600["dpi"] == 600
    assert "Cyan" in t00_600["before"] and "Black" in t00_600["before"]
    off, ln = t00_600["before"]["Black"]
    img600 = _decode_png(body600[off : off + ln])
    assert 500 <= img600.shape[1] <= 620, f"600dpi 24mm タイル幅が想定外: {img600.shape}"

    # 2) 深拡大で 1200dpi へ昇格（600dpi キャッシュと衝突せず 1134px が返ること）
    r1200 = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/bundle",
        params={"tiles": "0_0", "layers": "before", "before_dpi": 1200},
    )
    assert r1200.status_code == 200
    hdr1200, body1200 = _parse_bundle(r1200.content)
    assert hdr1200["dpi"] == 1200
    t00_1200 = hdr1200["tiles"]["0_0"]
    assert t00_1200["dpi"] == 1200
    off2, ln2 = t00_1200["before"]["Black"]
    img1200 = _decode_png(body1200[off2 : off2 + ln2])
    assert 1080 <= img1200.shape[1] <= 1200, f"1200dpi 24mm タイル幅が想定外: {img1200.shape}"

    # 3) before + after + diff_marks 一括バンドル（sim_plates=Black のみ after/diff_marks 生成）
    r_all = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/bundle",
        params={
            "tiles": "0_0",
            "layers": "before,after,diff_marks",
            "sim_plates": "Black",
            "gain_v_mm": 0.04,
            "gain_h_mm": 0.04,
        },
    )
    assert r_all.status_code == 200
    hdr_all, body_all = _parse_bundle(r_all.content)
    t00_all = hdr_all["tiles"]["0_0"]
    assert "Cyan" in t00_all["before"] and "Black" in t00_all["before"]
    assert "Black" in t00_all["after"] and "Cyan" not in t00_all["after"]
    assert "Black" in t00_all["diff_marks"] and "Cyan" not in t00_all["diff_marks"]
    for bucket in (t00_all["before"], t00_all["after"], t00_all["diff_marks"]):
        for o, l in bucket.values():
            png_bytes = body_all[o : o + l]
            assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
            dec = _decode_png(png_bytes)
            assert dec.shape[0] > 0 and dec.shape[1] > 0

    # 4) force=true でキャッシュ破棄して再計算できること
    r_force = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/bundle",
        params={"tiles": "0_0", "layers": "before", "before_dpi": 600, "force": "true"},
    )
    assert r_force.status_code == 200
    hdr_f, body_f = _parse_bundle(r_force.content)
    assert hdr_f["tiles"]["0_0"]["dpi"] == 600
    of_f, ln_f = hdr_f["tiles"]["0_0"]["before"]["Cyan"]
    assert body_f[of_f : of_f + ln_f][:8] == b"\x89PNG\r\n\x1a\n"
