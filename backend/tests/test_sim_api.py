"""Sim-Phase 3: プリセット API・印刷シミュレーション実行・/sim-crop 比較 API の統合テスト。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.sim import PresetStore


def _make_client(tmp_path: Path) -> TestClient:
    store = PresetStore(path=tmp_path / "presets.json")
    app = create_app(storage_root=tmp_path / "jobs", preset_store=store)
    return TestClient(app)


def test_presets_api_crud(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r = client.get("/api/presets")
    assert r.status_code == 200
    presets = r.json()
    assert len(presets) == 4
    assert [p["id"] for p in presets] == ["offset", "gravure", "flexo", "corrugated"]

    # 新規保存
    r2 = client.post(
        "/api/presets",
        json={
            "name": "テスト印刷機",
            "description": "カスタム設定",
            "params": {"min_line_v_mm": 0.14, "gain_v_mm": 0.04},
        },
    )
    assert r2.status_code == 200
    saved = r2.json()
    assert saved["name"] == "テスト印刷機"
    assert saved["params"]["min_line_v_mm"] == 0.14

    # 削除
    r3 = client.delete(f"/api/presets/{saved['id']}")
    assert r3.status_code == 200
    assert r3.json()["deleted"] is True
    assert len(r3.json()["presets"]) == 4


def test_sim_run_and_sim_crop_modes(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    r = client.post("/api/jobs/sample")
    assert r.status_code == 200
    job = r.json()
    job_id = job["job_id"]
    w = job["pages"][0]["width_mm"]
    h = job["pages"][0]["height_mm"]

    # シミュレーション実行（高速確認のため enable_ocr=False でもOK、ここでは True で本番同等確認）
    run_res = client.post(
        f"/api/jobs/{job_id}/run",
        json={
            "enabled_checks": ["print_sim"],
            "params": {
                "print_sim": {
                    "min_line_v_mm": 0.12,
                    "min_line_h_mm": 0.12,
                    "min_knockout_v_mm": 0.18,
                    "min_knockout_h_mm": 0.18,
                    "gain_v_mm": 0.045,
                    "gain_h_mm": 0.055,
                    "bleed_strength": 0.65,
                    "negative_regions": [],
                }
            },
        },
    )
    assert run_res.status_code == 200
    body = run_res.json()
    assert body["cancelled"] is False
    assert isinstance(body["findings"], list)

    # /progress: 自動判定完了後は running=False, percent=100, stage="done" であること
    prog_res = client.get(f"/api/jobs/{job_id}/progress")
    assert prog_res.status_code == 200
    prog = prog_res.json()
    assert prog["check"]["running"] is False
    assert prog["check"]["percent"] == 100
    assert prog["check"]["stage"] == "done"

    # /sim-prepare 後のタイル進捗確認
    prep_res = client.get(
        f"/api/jobs/{job_id}/pages/0/sim-prepare",
        params={"x0": 5.0, "y0": 5.0, "x1": min(w, 45.0), "y1": min(h, 45.0), "mode": "after", "max_px": 600},
    )
    assert prep_res.status_code == 200
    prog2 = client.get(f"/api/jobs/{job_id}/progress").json()
    assert prog2["tile"]["running"] is False
    assert prog2["tile"]["percent"] >= 80

    # /sim-crop: before / after / diff すべて PNG で正常に返ること
    for mode in ("before", "after", "diff"):
        crop_res = client.get(
            f"/api/jobs/{job_id}/pages/0/sim-crop",
            params={
                "x0": 5.0,
                "y0": 5.0,
                "x1": min(w, 45.0),
                "y1": min(h, 45.0),
                "mode": mode,
                "min_line_v_mm": 0.12,
                "min_line_h_mm": 0.12,
                "gain_v_mm": 0.045,
                "gain_h_mm": 0.055,
                "bleed_strength": 0.65,
                "neg_boxes": "[[10,10,20,20]]",
            },
        )
        assert crop_res.status_code == 200, f"mode={mode} failed: {crop_res.text}"
        assert crop_res.headers["content-type"] == "image/png"
        assert crop_res.content[:8] == b"\x89PNG\r\n\x1a\n"
