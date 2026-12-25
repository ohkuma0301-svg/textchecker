"""MuPDF C-native セパレーションおよび日本語（CP932/Shift-JIS・UTF-8）特色名復号の回帰テスト。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.render.mupdf_sep import decode_mupdf_plate_name, extract_page_spot_names, render_rect_plates_mupdf


def _make_cp932_spot_pdf(path: Path) -> Path:
    """Illustrator 日本語版相当の Shift-JIS(CP932) 生バイト特色名 (/黒, /白, /金色) を含む PDF を生成する。"""
    raw_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200]\n"
        b"  /Resources << /ColorSpace <<\n"
        b"    /CS0 [/Separation /#8d#95 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>]\n"
        b"    /CS1 [/Separation /#94#92 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 0] /N 1 >>]\n"
        b"    /CS2 [/Separation /#8b#e0#90#46 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.2 0.8 0] /N 1 >>]\n"
        b"  >> >>\n"
        b"  /Contents 4 0 R >> endobj\n"
        b"4 0 obj << /Length 90 >> stream\n"
        b"/CS0 cs 1 scn 10 10 50 50 re f\n"
        b"/CS1 cs 1 scn 70 10 50 50 re f\n"
        b"/CS2 cs 1 scn 130 10 50 50 re f\n"
        b"endstream endobj\n"
        b"xref\n"
        b"0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000520 00000 n \n"
        b"trailer << /Size 5 /Root 1 0 R >>\n"
        b"startxref\n"
        b"661\n"
        b"%%EOF\n"
    )
    path.write_bytes(raw_pdf)
    return path


def test_decode_mupdf_plate_name_handles_cp932_surrogates() -> None:
    # PyMuPDF SWIG は Shift-JIS 生バイト列を UTF-8 surrogateescape 文字列として返す
    assert decode_mupdf_plate_name("\udc8d\udc95") == "黒"
    assert decode_mupdf_plate_name("\udc94\udc92") == "白"
    assert decode_mupdf_plate_name("\udc8b\udce0\udc90F") == "金色"
    assert decode_mupdf_plate_name("DIC \udc8d\udc95 100") == "DIC 黒 100"
    # UTF-8・ASCII・Latin-1・%XX・パーセント記号付き通常名も壊れない
    assert decode_mupdf_plate_name("黒") == "黒"
    assert decode_mupdf_plate_name("C=20 M=100 Y=100 K=0 3") == "C=20 M=100 Y=100 K=0 3"
    assert decode_mupdf_plate_name("50% Black") == "50% Black"
    assert decode_mupdf_plate_name("\x94\x92") == "白"


def test_cp932_spot_pdf_upload_and_rendering_end_to_end(tmp_path: Path) -> None:
    pdf_path = _make_cp932_spot_pdf(tmp_path / "illustrator_sjis_spots.pdf")

    # 1) MuPDF 直接抽出・分版
    spots = extract_page_spot_names(pdf_path, 0)
    assert set(spots) == {"黒", "白", "金色"}
    plates, (w, h) = render_rect_plates_mupdf(pdf_path, 0, 150.0, active_plates_hint={"黒"})
    assert "黒" in plates
    assert int(plates["黒"].max()) > 200
    assert w > 0 and h > 0

    # 2) FastAPI アップロード・版別レイヤー・シミュレーション・自動判定まで HTTP 200 で通ること
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        res = client.post("/api/jobs", files={"file": ("illustrator_sjis_spots.pdf", f, "application/pdf")})
    assert res.status_code == 200, res.text
    body = res.json()
    job_id = body["job_id"]
    ink_names = {ink["name"] for ink in body["inks"]}
    assert {"Cyan", "Magenta", "Yellow", "Black", "黒", "白", "金色"}.issubset(ink_names)

    # 特色名の版別 PNG 取得
    for pname in ("黒", "白", "金色"):
        r_layer = client.get(f"/api/jobs/{job_id}/pages/0/plate-layer", params={"plate": pname, "mono": "false"})
        assert r_layer.status_code == 200
        assert r_layer.content[:4] == b"\x89PNG"

    # ベースシミュレーション PNG
    r_base = client.get(
        f"/api/jobs/{job_id}/pages/0/base-sim-layer",
        params={"mode": "after", "plate": "黒", "sim_plates": "黒"},
    )
    assert r_base.status_code == 200
    assert r_base.content[:4] == b"\x89PNG"

    # 24mm ワールドタイル準備＆取得
    r_prep = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/prepare",
        params={"tiles": "0_0", "mode": "after", "sim_plates": "黒"},
    )
    assert r_prep.status_code == 200
    r_tile = client.get(
        f"/api/jobs/{job_id}/pages/0/world-tiles/0/0/layer",
        params={"mode": "after", "plates": "黒", "sim_plates": "黒"},
    )
    assert r_tile.status_code == 200
    assert r_tile.content[:4] == b"\x89PNG"

    # 自動判定（対象版=黒）
    r_run = client.post(
        f"/api/jobs/{job_id}/run",
        json={"enabled_checks": ["print_sim"], "params": {"print_sim": {"target_plates": ["黒"]}}},
    )
    assert r_run.status_code == 200
