"""製版実戦データ堅牢性・白抜き自動検出・透過差分マーク・JobStore 自動メモリ解放・誤検出抑止テスト。"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import time

from fastapi.testclient import TestClient
from PIL import Image
import pikepdf
import pytest

from app.api.main import create_app
from app.sim.presets import PresetStore
from app.testdata import CMYK, DocBuilder


def test_job_store_lru_eviction_and_temp_dir_cleanup(tmp_path: Path) -> None:
    """上限件数を超えた古いジョブのメモリ・一時フォルダが自動解放されること。"""
    pdf_path = tmp_path / "mini.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    p.rect(5.0, 5.0, 10.0, 10.0, color=CMYK(k=1.0))
    db.save(pdf_path)

    jobs_root = tmp_path / "jobs"
    app = create_app(
        storage_root=jobs_root,
        preset_store=PresetStore(path=tmp_path / "presets.json"),
        max_jobs=2,
        job_ttl_seconds=3600.0,
    )
    client = TestClient(app)

    ids: list[str] = []
    work_dirs: list[Path] = []
    for i in range(4):
        with open(pdf_path, "rb") as f:
            res = client.post("/api/jobs", files={"file": (f"job_{i}.pdf", f, "application/pdf")})
        assert res.status_code == 200
        jid = res.json()["job_id"]
        ids.append(jid)
        job_obj = app.state.job_store.get(jid)
        assert job_obj is not None
        work_dirs.append(job_obj.work_dir)

    assert len(app.state.job_store) == 2
    # 古い 2 件は破棄され 404 + 一時ディレクトリ削除済み
    assert client.get(f"/api/jobs/{ids[0]}").status_code == 404
    assert client.get(f"/api/jobs/{ids[1]}").status_code == 404
    assert not work_dirs[0].exists()
    assert not work_dirs[1].exists()
    # 新しい 2 件は生存
    assert client.get(f"/api/jobs/{ids[2]}").status_code == 200
    assert client.get(f"/api/jobs/{ids[3]}").status_code == 200


def test_job_store_ttl_expiration(tmp_path: Path) -> None:
    """TTL を超過したジョブが自動で解放されること。"""
    pdf_path = tmp_path / "ttl.pdf"
    db = DocBuilder()
    p = db.new_page(40.0, 40.0)
    p.rect(5.0, 5.0, 10.0, 10.0, color=CMYK(c=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
        max_jobs=4,
        job_ttl_seconds=0.05,
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("ttl.pdf", f, "application/pdf")}).json()["job_id"]
    time.sleep(0.08)
    evicted = app.state.job_store.purge_expired()
    assert evicted == 1
    assert len(app.state.job_store) == 0
    assert client.get(f"/api/jobs/{jid}").status_code == 404


def test_auto_detect_negative_regions_finds_white_text_in_solid_box(tmp_path: Path) -> None:
    """高網%ベタ領域内に抜かれた白抜き文字群を自動検出できること。"""
    pdf_path = tmp_path / "knockout_auto.pdf"
    db = DocBuilder()
    p = db.new_page(80.0, 50.0)
    # K100% のベタ帯 (10..70mm, 15..35mm) の中に白抜き小文字を配置
    p.rect(10.0, 15.0, 60.0, 20.0, color=CMYK(k=1.0))
    p.text_block(["白抜きテスト文字"], x=16.0, y=22.0, size_pt=9.0, color=CMYK(0.0, 0.0, 0.0, 0.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("knockout_auto.pdf", f, "application/pdf")}).json()["job_id"]

    res = client.post(f"/api/jobs/{jid}/pages/0/detect-negative-regions", params={"plates": "Black"})
    assert res.status_code == 200, res.text
    regions = res.json()["regions"]
    assert len(regions) >= 1, "白抜き文字領域が 1 件以上自動検出されるべき"
    bx0, by0, bx1, by1 = regions[0]["bbox"]
    assert bx0 >= 9.0 and bx1 <= 71.0
    assert by0 >= 14.0 and by1 <= 36.0


def test_transparent_diff_marks_png_for_base_and_world_tiles(tmp_path: Path) -> None:
    """透過 4 色インデックス PNG (mode=diff_marks) が背景透過・差分箇所のみ不透過で返ること。"""
    pdf_path = tmp_path / "diff_marks.pdf"
    db = DocBuilder()
    p = db.new_page(48.0, 48.0)
    p.text_block(["賞味期限テスト"], x=6.0, y=10.0, size_pt=7.0, color=CMYK(k=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("diff_marks.pdf", f, "application/pdf")}).json()["job_id"]

    # 1) base-sim-layer mode=diff_marks
    r_base = client.get(
        f"/api/jobs/{jid}/pages/0/base-sim-layer",
        params={
            "mode": "diff_marks",
            "plate": "Black",
            "gain_v_mm": "0.04",
            "gain_h_mm": "0.04",
            "min_line_v_mm": "0.08",
            "min_line_h_mm": "0.08",
        },
    )
    assert r_base.status_code == 200
    assert r_base.content[:4] == b"\x89PNG"
    assert b"PLTE" in r_base.content and b"tRNS" in r_base.content
    im_base = Image.open(BytesIO(r_base.content)).convert("RGBA")
    alpha_base = im_base.getchannel("A")
    lo_a, hi_a = alpha_base.getextrema()
    assert lo_a == 0, "背景は完全透過であるべき"
    assert hi_a >= 200, "差分マークは不透過で描画されるべき"

    # 2) world-tiles/prepare + layer mode=diff_marks
    r_prep = client.get(
        f"/api/jobs/{jid}/pages/0/world-tiles/prepare",
        params={"tiles": "0_0", "mode": "diff_marks", "sim_plates": "Black", "gain_v_mm": "0.04", "gain_h_mm": "0.04"},
    )
    assert r_prep.status_code == 200
    r_tile = client.get(
        f"/api/jobs/{jid}/pages/0/world-tiles/0/0/layer",
        params={
            "mode": "diff_marks",
            "plates": "Black",
            "sim_plates": "Black",
            "gain_v_mm": "0.04",
            "gain_h_mm": "0.04",
        },
    )
    assert r_tile.status_code == 200
    assert b"PLTE" in r_tile.content and b"tRNS" in r_tile.content
    im_tile = Image.open(BytesIO(r_tile.content)).convert("RGBA")
    lo_t, hi_t = im_tile.getchannel("A").getextrema()
    assert lo_t == 0 and hi_t >= 200


def test_barcode_and_hairline_rules_produce_zero_false_positives(tmp_path: Path) -> None:
    """バーコード縞や極細表罫線を文字として誤検出しないこと。"""
    pdf_path = tmp_path / "barcode_rules.pdf"
    db = DocBuilder()
    p = db.new_page(70.0, 50.0)
    # 12 本の平行バーコード縞（細いバー 0.14mm〜0.4mm、高さ 12mm）
    x = 10.0
    for idx in range(12):
        w = 0.16 if idx % 2 == 0 else 0.35
        p.rect(x, 12.0, w, 12.0, color=CMYK(k=1.0))
        x += w + 0.35
    # 水平・垂直の極細表罫線（長さ 30mm、太さ 0.12mm）
    p.rect(10.0, 32.0, 30.0, 0.12, color=CMYK(k=1.0))
    p.rect(10.0, 36.0, 30.0, 0.12, color=CMYK(k=1.0))
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        jid = client.post("/api/jobs", files={"file": ("barcode_rules.pdf", f, "application/pdf")}).json()["job_id"]

    res = client.post(
        f"/api/jobs/{jid}/run",
        json={
            "enabled_checks": ["print_sim"],
            "params": {
                "print_sim": {
                    "min_line_v_mm": 0.10,
                    "min_line_h_mm": 0.10,
                    "gain_v_mm": 0.03,
                    "gain_h_mm": 0.03,
                    "target_plates": ["Black"],
                }
            },
        },
    )
    assert res.status_code == 200
    assert res.json()["findings"] == [], f"バーコード・罫線で誤検出が発生: {res.json()['findings']}"


def test_rotated_multipage_and_special_filename_and_report_pdf(tmp_path: Path) -> None:
    """回転ページ(/Rotate 90)・マルチページ・特殊文字日本語ファイル名・日本語PDFレポート出力が全て正常動作すること。"""
    base_pdf = tmp_path / "multi.pdf"
    db = DocBuilder()
    p1 = db.new_page(60.0, 40.0)
    p1.text_block(["テスト1頁"], x=8.0, y=12.0, size_pt=10.0, color=CMYK(k=1.0))
    p2 = db.new_page(60.0, 40.0)
    p2.text_block(["テスト2頁"], x=8.0, y=12.0, size_pt=10.0, color=CMYK(c=1.0))
    db.save(base_pdf)

    rot_pdf = tmp_path / "rot_multi.pdf"
    with pikepdf.open(base_pdf) as pk:
        pk.pages[0].obj["/Rotate"] = 90
        pk.pages[1].obj["/Rotate"] = 180
        pk.save(rot_pdf)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    weird_name = "01_サンプル (案#2) 100% 日本語.pdf"
    with open(rot_pdf, "rb") as f:
        up = client.post("/api/jobs", files={"file": (weird_name, f, "application/pdf")})
    assert up.status_code == 200, up.text
    body = up.json()
    jid = body["job_id"]
    assert len(body["pages"]) == 2
    # /Rotate 90 により 1 ページ目の幅と高さが入れ替わっていること
    assert abs(body["pages"][0]["width_mm"] - 40.0) < 0.5
    assert abs(body["pages"][0]["height_mm"] - 60.0) < 0.5

    # 2 ページ目の分版プレビューも正常取得できること
    r_p2 = client.get(f"/api/jobs/{jid}/pages/1/plate-layer", params={"plate": "Cyan", "mono": "false"})
    assert r_p2.status_code == 200
    assert r_p2.content[:4] == b"\x89PNG"

    # 日本語・特殊文字ファイル名での PDF レポート出力がヘッダーエンコード失敗せず 200 で返ること
    r_rep = client.get(f"/api/jobs/{jid}/report.pdf")
    assert r_rep.status_code == 200
    assert r_rep.content[:5] == b"%PDF-"
    assert "filename*=UTF-8''" in r_rep.headers.get("content-disposition", "")


def test_devicen_cp932_spot_pdf_loads_cleanly(tmp_path: Path) -> None:
    """DeviceN 色空間に Shift-JIS(CP932) 日本語特色名を含む PDF がエラーなく読み込めること。"""
    pdf_path = tmp_path / "devicen_cp932.pdf"
    raw_pdf = (
        b"%PDF-1.4\n"
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 180 180]\n"
        b"  /Resources << /ColorSpace <<\n"
        b"    /CSDN [/DeviceN [/#8d#95 /#94#92] /DeviceCMYK << /FunctionType 4 /Domain [0 1 0 1] /Range [0 1 0 1 0 1 0 1] >> << /Colorants << /#8d#95 [/Separation /#8d#95 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 1] /N 1 >>] /#94#92 [/Separation /#94#92 /DeviceCMYK << /FunctionType 2 /Domain [0 1] /C0 [0 0 0 0] /C1 [0 0 0 0] /N 1 >>] >> >>]\n"
        b"  >> >>\n"
        b"  /Contents 4 0 R >> endobj\n"
        b"4 0 obj << /Length 42 >> stream\n"
        b"/CSDN cs 1 0 scn 20 20 80 80 re f\n"
        b"endstream endobj\n"
        b"xref\n"
        b"0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000630 00000 n \n"
        b"trailer << /Size 5 /Root 1 0 R >>\n"
        b"startxref\n"
        b"723\n"
        b"%%EOF\n"
    )
    pdf_path.write_bytes(raw_pdf)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)
    with open(pdf_path, "rb") as f:
        res = client.post("/api/jobs", files={"file": ("devicen_cp932.pdf", f, "application/pdf")})
    assert res.status_code == 200, res.text
    ink_names = {ink["name"] for ink in res.json()["inks"]}
    assert "黒" in ink_names and "白" in ink_names


def test_worker_pool_fork_bomb_guards(monkeypatch) -> None:
    """子ワーカー環境や --multiprocessing-fork 引数下で再帰的にワーカープールが起動されないこと。"""
    import subprocess
    import sys

    from app.sim.worker_pool import PrepressWorkerPool, is_worker_pool_enabled

    monkeypatch.setenv("TC_IS_WORKER_PROCESS", "1")
    assert is_worker_pool_enabled() is False
    with pytest.raises(RuntimeError):
        PrepressWorkerPool(num_workers=1)

    monkeypatch.delenv("TC_IS_WORKER_PROCESS", raising=False)
    monkeypatch.setattr(sys, "argv", ["TextChecker.exe", "--multiprocessing-fork", "parent_pid=1", "pipe_handle=1"])
    assert is_worker_pool_enabled() is False

    # desktop.py 先頭で uvicorn / app.api.main より前に freeze_support() が配置されていること
    desktop_src = (Path(__file__).resolve().parents[1] / "app" / "desktop.py").read_text(encoding="utf-8")
    assert desktop_src.index("multiprocessing.freeze_support()") < desktop_src.index("from app.api.main import create_app")

    # TC_DESKTOP_MODE=1 で app.api.main を import してもワーカープールが起動されないこと
    env = {**__import__("os").environ, "TC_DESKTOP_MODE": "1"}
    env.pop("TC_DISABLE_WORKER_POOL", None)
    env.pop("TC_IS_WORKER_PROCESS", None)
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import app.api.main, app.sim.worker_pool as wp; print('POOL_IS_NONE:', wp._POOL is None)",
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        text=True,
    )
    assert "POOL_IS_NONE: True" in out
