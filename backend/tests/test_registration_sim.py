"""見当ズレ（版ズレ）シミュレーターおよび白フチ自動検出の単体・API テスト。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from app.api.main import create_app
from app.sim.presets import PresetStore
from app.testdata import CMYK, DocBuilder


def _make_app(tmp_path: Path):
    return TestClient(
        create_app(
            storage_root=tmp_path / "jobs",
            preset_store=PresetStore(path=tmp_path / "presets.json"),
        )
    )


def test_knockout_misregistration_detects_exact_white_gap_and_overlay(tmp_path: Path) -> None:
    """ノックアウト（トラッピング 0mm）で版ズレが起きたとき、白フチの幅・関係版・透過ハイライト PNG が正確に返ること。"""
    pdf_path = tmp_path / "knockout_gap.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    # 左半分 Yellow (5..20mm)、右半分 Magenta (20..35mm) が境界 x=20mm で隙間 0mm 密着（トラッピングなし）
    p.rect(5.0, 10.0, 15.0, 20.0, color=CMYK(y=1.0))
    p.rect(20.0, 10.0, 15.0, 20.0, color=CMYK(m=1.0))
    db.save(pdf_path)

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("knockout_gap.pdf", f, "application/pdf")}).json()["job_id"]

    # 1) ズレ 0mm -> 白フチ 0 件
    r0 = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Yellow": [0.0, 0.0], "Magenta": [0.0, 0.0]}},
    )
    assert r0.status_code == 200
    assert r0.json()["findings"] == []

    # 2) Magenta を右へ +0.25mm シフト -> x=20.0..20.25mm に 0.25mm の白フチが露出！
    r1 = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Yellow": [0.0, 0.0], "Magenta": [0.25, 0.0]}},
    )
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert len(body["findings"]) >= 1, "ノックアウト境界の白フチが検出されるべき"
    f0 = body["findings"][0]
    assert f0["category"] == "reg_white_gap"
    assert f0["severity"] == "NG"
    assert set(f0["extra"]["plates"]) == {"Yellow", "Magenta"}
    assert 0.18 <= f0["measured"] <= 0.34, f"実測白フチ幅が 0.25mm 付近であるべき: {f0['measured']}"
    assert len(body["gap_tiles"]) >= 1

    # 3) フルページ＆1200 dpi タイル透過ハイライト PNG が有効かつ背景透過・白フチ不透過であること
    ov_key = body["overlay_key"]
    r_ov = client.get(f"/api/jobs/{jid}/pages/0/registration/overlay", params={"key": ov_key})
    assert r_ov.status_code == 200 and r_ov.content[:4] == b"\x89PNG"
    assert b"tRNS" in r_ov.content
    lo, hi = Image.open(BytesIO(r_ov.content)).convert("RGBA").getchannel("A").getextrema()
    assert lo == 0 and hi >= 230

    tx, ty = map(int, body["gap_tiles"][0].split("_"))
    r_tov = client.get(f"/api/jobs/{jid}/pages/0/registration/tile-overlay/{tx}/{ty}", params={"key": ov_key})
    assert r_tov.status_code == 200 and b"tRNS" in r_tov.content
    lo_t, hi_t = Image.open(BytesIO(r_tov.content)).convert("RGBA").getchannel("A").getextrema()
    assert lo_t == 0 and hi_t >= 230


def test_trapped_boundary_survives_small_shift_and_triggers_beyond_trap(tmp_path: Path) -> None:
    """0.25mm トラッピング済みの境界は 0.15mm ズレでは白フチ 0 件、0.40mm ズレでは白フチ検出されること。"""
    pdf_path = tmp_path / "trapped.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    # Yellow (5..20.25mm) と Cyan (20.0..35mm) が 0.25mm オーバープリント重なり（トラッピング）
    p.rect(5.0, 10.0, 15.25, 20.0, color=CMYK(y=1.0))
    p.rect(20.0, 10.0, 15.0, 20.0, color=CMYK(c=1.0), overprint=True)
    db.save(pdf_path)

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("trapped.pdf", f, "application/pdf")}).json()["job_id"]

    # 相対ズレ 0.15mm (< 0.25mm トラップ) -> 白フチゼロ！
    r_ok = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Yellow": [0.0, 0.0], "Cyan": [0.15, 0.0]}},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["findings"] == [], f"トラップ範囲内なのに誤検出: {r_ok.json()['findings']}"

    # 相対ズレ 0.40mm (> 0.25mm トラップ -> 0.15mm 白フチ露出) -> 検出！
    r_ng = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Yellow": [0.0, 0.0], "Cyan": [0.40, 0.0]}},
    )
    assert r_ng.status_code == 200
    assert len(r_ng.json()["findings"]) >= 1
    assert 0.09 <= r_ng.json()["findings"][0]["measured"] <= 0.22


def test_overprint_and_single_ink_on_paper_produce_zero_false_positives(tmp_path: Path) -> None:
    """ノセ（オーバープリント）文字および白紙上の単色／同方向掛け合わせ文字はズレても白フチ誤検出 0 件であること。"""
    pdf_path = tmp_path / "no_fp.pdf"
    db = DocBuilder()
    p = db.new_page(60.0, 40.0)
    # 1) Yellow ベタ上に Black がノセ（オーバープリント）
    p.rect(5.0, 5.0, 22.0, 25.0, color=CMYK(y=1.0))
    p.text_block(["ノセ文字"], x=8.0, y=14.0, size_pt=12.0, color=CMYK(k=1.0), overprint=True)
    # 2) 白紙上の単色 Black 文字
    p.text_block(["白紙上"], x=34.0, y=12.0, size_pt=12.0, color=CMYK(k=1.0))
    # 3) 白紙上の C+M 掛け合わせ矩形（同方向ズレ想定）
    p.rect(34.0, 24.0, 14.0, 8.0, color=CMYK(c=1.0, m=1.0))
    db.save(pdf_path)

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("no_fp.pdf", f, "application/pdf")}).json()["job_id"]

    r = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={
            "shifts": {
                "Yellow": [0.0, 0.0],
                "Black": [0.30, -0.20],
                "Cyan": [0.25, 0.15],
                "Magenta": [0.25, 0.15],
            }
        },
    )
    assert r.status_code == 200
    assert r.json()["findings"] == [], f"ノセ・白紙単色・同方向移動で誤検出が発生: {r.json()['findings']}"


def test_white_underbase_plate_does_not_mask_spot_white_gap(tmp_path: Path) -> None:
    """軟包装の白押さえ（特色「白」）下地が全面にあっても、金色↔黒の版ズレ白フチを正しく検出できること。"""
    import pymupdf

    # 40x40mm (113.386pt) ページ:
    # 1) 特色「白」(/#94#92) を全面 (10..100pt) に敷く
    # 2) 特色「金色」(/#8b#e0#90#46) を左半分 (15..56pt) にオーバープリント（白は残る）
    # 3) 特色「黒」(/#8d#95) を右半分 (56..95pt) にオーバープリント（白は残る、金色とは x=56pt で隙間 0mm 密着）
    stream = (
        b"/CSW cs 1 scn 10 10 90 90 re f\n"
        b"/GSOP gs\n"
        b"/CSG cs 1 scn 15 25 41 60 re f\n"
        b"/CSK cs 1 scn 56 25 39 60 re f\n"
    )
    raw_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 113.386 113.386]\n"
        b"  /Resources <<\n"
        b"    /ExtGState << /GSOP << /Type /ExtGState /OP true /op true /OPM 1 >> >>\n"
        b"    /ColorSpace <<\n"
        b"      /CSW [/Separation /#94#92 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 0] /N 1 >>]\n"
        b"      /CSG [/Separation /#8b#e0#90#46 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0.2 0.8 0] /N 1 >>]\n"
        b"      /CSK [/Separation /#8d#95 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>]\n"
        b"    >>\n"
        b"  >>\n"
        b"  /Contents 4 0 R >> endobj\n"
        + f"4 0 obj << /Length {len(stream)} >> stream\n".encode("ascii")
        + stream
        + b"endstream endobj\n"
        b"trailer << /Root 1 0 R >>\n%%EOF\n"
    )
    pdf_path = tmp_path / "white_underbase_spot.pdf"
    with pymupdf.open(stream=raw_pdf, filetype="pdf") as doc:
        doc.save(str(pdf_path))

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post(
            "/api/jobs", files={"file": ("white_underbase_spot.pdf", f, "application/pdf")}
        ).json()["job_id"]

    # 黒版を右へ +0.25mm シフト -> 白版が全面に存在しても 金色↔黒 間の白フチを検出するべき！
    r = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"白": [0.0, 0.0], "金色": [0.0, 0.0], "黒": [0.25, 0.0]}},
    )
    assert r.status_code == 200, r.text
    findings = r.json()["findings"]
    assert len(findings) >= 1, "白押さえ下地があっても金色↔黒間の白フチを検出すべき"
    assert set(findings[0]["extra"]["plates"]) == {"金色", "黒"}
    assert 0.18 <= findings[0]["measured"] <= 0.34


def test_separated_plates_with_paper_gap_has_zero_false_gaps(tmp_path: Path) -> None:
    """元々 0.30mm 紙白で離れている 2 版同士は、大きくズレても白フチ（隙間）誤検出 0 件であること。"""
    pdf_path = tmp_path / "separated_gap.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    # Cyan (5..20mm) と Magenta (20.3..35mm) は元々 0.30mm の紙白隙間あり
    p.rect(5.0, 10.0, 15.0, 20.0, color=CMYK(c=1.0))
    p.rect(20.3, 10.0, 14.7, 20.0, color=CMYK(m=1.0))
    db.save(pdf_path)

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post(
            "/api/jobs", files={"file": ("separated_gap.pdf", f, "application/pdf")}
        ).json()["job_id"]

    r = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Cyan": [0.0, 0.0], "Magenta": [0.50, 0.0]}},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["findings"] == [], f"元々離れた紙白隙間を誤検出: {body['findings']}"
    assert body["gap_pixel_count"] == 0


def test_t_junction_line_on_paper_does_not_leak_gap_onto_paper(tmp_path: Path) -> None:
    """白紙へ伸びる T 字路細線がズレても、接触シーム (x=25mm) 以外の紙白領域へ白フチが漏れないこと。"""
    pdf_path = tmp_path / "t_junction.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    # 右側の Yellow ベタ (x=25..38mm, y=5..35mm)
    p.rect(25.0, 5.0, 13.0, 30.0, color=CMYK(y=1.0))
    # 白紙を 20mm 横断して x=25mm でのみ Yellow に接する Magenta 水平バー (x=5..25mm, y=18..20mm)
    p.rect(5.0, 18.0, 20.0, 2.0, color=CMYK(m=1.0))
    db.save(pdf_path)

    client = _make_app(tmp_path)
    with open(pdf_path, "rb") as f:
        jid = client.post(
            "/api/jobs", files={"file": ("t_junction.pdf", f, "application/pdf")}
        ).json()["job_id"]

    # Magenta を上へ -0.25mm シフト -> 白紙側 (x=5..20mm) のエッジは単なる紙白移動跡で白フチではない
    r = client.post(
        f"/api/jobs/{jid}/pages/0/registration/analyze",
        json={"shifts": {"Yellow": [0.0, 0.0], "Magenta": [0.0, -0.25]}},
    )
    assert r.status_code == 200, r.text
    findings = r.json()["findings"]
    for f in findings:
        assert f["bbox"][0] >= 22.0, f"T 字路の紙白側 (x<22mm) へ白フチがリークした: {f}"
