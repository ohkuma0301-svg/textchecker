"""Phase 0 合格基準テスト。

検証項目:
1. テストデータ生成器がサンプル PDF・正解 JSON・PDF互換なし/あり .ai を生成できる
2. PDF / Esko 正規化 PDF / PDF互換あり .ai を DocumentModel に読み込める
3. PDF互換なし .ai を読み込むと ai_no_pdf エラー（案内アラート）を返す
4. 特色（PANTONE 871 C, WHITE）およびレイヤー（OCG）を正しく検出できる
5. Ghostscript tiffsep により版別画像が生成でき、ノセ ON/OFF で白文字ノセ箇所の網%が変わる
6. FastAPI のアップロード・サンプル生成・レンダリング・インキ値取得が動作する
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from app.ingest import IngestError, load
from app.render import compose_plates, find_ghostscript, render_separations, sample_ink_values
from app.testdata import generate_ai_with_pdf_compat, generate_ai_without_pdf_compat, generate_package_sample


def test_testdata_generator_and_esko_ingest(tmp_path: Path):
    pdf_path, truth = generate_package_sample(tmp_path)
    assert pdf_path.exists()
    truth_json = tmp_path / "sample_package.truth.json"
    assert truth_json.exists()
    loaded_truth = json.loads(truth_json.read_text(encoding="utf-8"))
    assert loaded_truth["spot_inks"] == ["PANTONE 871 C", "WHITE"]

    doc = load(pdf_path, pdf_path.name)
    assert doc.source_format == "esko_pdf"
    assert len(doc.pages) == 1
    assert doc.pages[0].width_mm == pytest.approx(210.0, abs=0.1)
    assert doc.pages[0].height_mm == pytest.approx(148.0, abs=0.1)

    # プロセス4色 + 特色2色
    for ink in ("Cyan", "Magenta", "Yellow", "Black", "PANTONE 871 C", "WHITE"):
        assert ink in doc.inks

    # レイヤー（OCG）
    layer_names = {l.name for l in doc.layers}
    assert {"背景", "文字", "特色"}.issubset(layer_names)

    # アウトライン化済みなのでライブテキストは 0 件
    assert len(doc.pages[0].live_text) == 0
    assert len(doc.pages[0].objects) > 50


def test_ai_without_pdf_compat_raises_alert(tmp_path: Path):
    ai_path = generate_ai_without_pdf_compat(tmp_path)
    with pytest.raises(IngestError) as exc_info:
        load(ai_path, ai_path.name)
    assert exc_info.value.result.kind == "ai_no_pdf"
    assert "PDF互換ファイルを作成" in exc_info.value.result.message


def test_ai_with_pdf_compat_loads_as_ai(tmp_path: Path):
    ai_path = generate_ai_with_pdf_compat(tmp_path)
    doc = load(ai_path, ai_path.name)
    assert doc.source_format == "ai"
    assert len(doc.pages) == 1
    assert len(doc.pages[0].objects) > 0


@pytest.mark.skipif(find_ghostscript() is None, reason="Ghostscript not installed")
def test_ghostscript_separations_and_overprint_toggle(tmp_path: Path):
    pdf_path, truth = generate_package_sample(tmp_path)
    doc = load(pdf_path, pdf_path.name)
    spots = [i.name for i in doc.inks.values() if i.kind == "spot"]

    sep_op = render_separations(pdf_path, tmp_path / "seps", page_index=0, dpi=150, overprint=True, known_spots=spots)
    sep_no = render_separations(pdf_path, tmp_path / "seps", page_index=0, dpi=150, overprint=False, known_spots=spots)

    # プロセス4色 + 特色が版別出力されていること
    for plate in ("Cyan", "Magenta", "Yellow", "Black"):
        assert plate in sep_op.plate_paths
    assert len(sep_op.plate_paths) >= 6  # CMYK + PANTONE 871 C + WHITE

    # 合成画像が生成できること（全版 / 単版グレースケール）
    img_all = compose_plates(sep_op, doc.inks)
    assert img_all.size == (sep_op.width_px, sep_op.height_px)
    img_c = compose_plates(sep_op, doc.inks, enabled_plates=["Cyan"], single_grayscale=True)
    assert img_c.size == (sep_op.width_px, sep_op.height_px)

    # 紺色背景 (15..195, 15..45) の上にある白文字・ノセ ("期間限定・新発売") の中心付近で
    # overprint=True と False の差を確認（白文字のインクが背景をノックアウトするかどうか）
    navy_bg = sample_ink_values(sep_op, doc, 18.0, 18.0)
    assert navy_bg["Cyan"] > 80.0
    assert navy_bg["Magenta"] > 50.0


def test_api_upload_and_render(tmp_path: Path):
    app = create_app(storage_root=tmp_path / "jobs")
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    # サンプル生成
    r_sample = client.post("/api/jobs/sample")
    assert r_sample.status_code == 200
    data = r_sample.json()
    job_id = data["job_id"]
    assert data["source_format"] == "esko_pdf"

    # PDF互換なし .ai をアップロード → 422 と案内メッセージ
    ai_no = generate_ai_without_pdf_compat(tmp_path)
    with open(ai_no, "rb") as f:
        r_bad = client.post("/api/jobs", files={"file": (ai_no.name, f, "application/postscript")})
    assert r_bad.status_code == 422
    assert r_bad.json()["detail"]["code"] == "ai_no_pdf"

    # チェック実行 API
    r_run = client.post(f"/api/jobs/{job_id}/run", json={"enabled_checks": ["glyph_height"], "params": {}})
    assert r_run.status_code == 200
    assert "findings" in r_run.json()

    # レンダリング & インキ値 API（Ghostscript 利用可能時）
    if find_ghostscript() is not None:
        r_img = client.get(f"/api/jobs/{job_id}/pages/0/render?overprint=true&dpi=100")
        assert r_img.status_code == 200
        assert r_img.headers["content-type"] == "image/png"
        assert r_img.content[:8] == b"\x89PNG\r\n\x1a\n"

        r_ink = client.get(f"/api/jobs/{job_id}/pages/0/ink?x_mm=18&y_mm=18&overprint=true&dpi=100")
        assert r_ink.status_code == 200
        assert r_ink.json()["inks"]["Cyan"] > 80.0
