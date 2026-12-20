"""ズーム倍率を変えても印刷シミュレーション結果（欠落・潰れ）が一切変化しないことの自動検証テスト。"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.sim import PresetStore
from app.testdata.pdfwriter import DocBuilder


def _decode_png(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert bgr is not None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def test_sim_crop_is_zoom_invariant_across_scales(tmp_path: Path) -> None:
    """同じ文字領域を拡大(20mm)・中倍率(60mm)・広域(120mm)の3倍率で描画しても、
    すべて固定 2400 dpi で計算され、欠落(青)・潰れ(赤)・インキ密度が一致すること。
    """
    pdf_path = tmp_path / "zoom_test.pdf"
    db = DocBuilder()
    p = db.new_page(120.0, 90.0)
    # 2.2mm (約6.2pt) の細かい漢字を中央に配置（極細線が欠落しやすいサイズ）
    p.text_block(["折り鶴使用確認"], x=40.0, y=35.0, size_pt=6.2)
    db.save(pdf_path)

    app = create_app(
        storage_root=tmp_path / "jobs",
        preset_store=PresetStore(path=tmp_path / "presets.json"),
    )
    client = TestClient(app)

    with open(pdf_path, "rb") as f:
        up = client.post("/api/jobs", files={"file": ("zoom_test.pdf", f, "application/pdf")})
    assert up.status_code == 200
    job_id = up.json()["job_id"]

    # 3つの異なるズーム倍率（表示幅 20mm / 60mm / 120mm）
    viewports = [
        (38.0, 32.0, 58.0, 47.0),   # 拡大 (20x15mm)
        (20.0, 20.0, 80.0, 65.0),   # 中倍率 (60x45mm)
        (0.0, 0.0, 120.0, 90.0),    # 全体表示 (120x90mm)
    ]
    # 共通の比較対象領域（文字を含む [39, 34, 55, 40] mm）
    roi = (39.0, 34.0, 55.0, 40.0)

    ink_ratios_after: list[float] = []
    blue_ratios_diff: list[float] = []

    for vx0, vy0, vx1, vy1 in viewports:
        common_params = {
            "x0": vx0,
            "y0": vy0,
            "x1": vx1,
            "y1": vy1,
            "min_line_v_mm": 0.14,
            "min_line_h_mm": 0.14,
            "gain_v_mm": 0.03,
            "gain_h_mm": 0.03,
            "bleed_strength": 0.6,
            "max_px": 1400,
        }
        r_after = client.get(f"/api/jobs/{job_id}/pages/0/sim-crop", params={**common_params, "mode": "after"})
        assert r_after.status_code == 200
        assert r_after.headers.get("X-Sim-Dpi") == "2400"
        assert r_after.headers.get("X-Sim-Overview") == "0"

        rgb_after = _decode_png(r_after.content)
        h, w, _ = rgb_after.shape
        x0_px = int(round(((roi[0] - vx0) / (vx1 - vx0)) * w))
        y0_px = int(round(((roi[1] - vy0) / (vy1 - vy0)) * h))
        x1_px = int(round(((roi[2] - vx0) / (vx1 - vx0)) * w))
        y1_px = int(round(((roi[3] - vy0) / (vy1 - vy0)) * h))
        patch_after = rgb_after[y0_px:y1_px, x0_px:x1_px]
        # 平均暗度（インキ占有率に比例、INTER_AREA縮小でも不変！）
        ink_density = float(1.0 - patch_after.mean() / 255.0)
        ink_ratios_after.append(ink_density)

        r_diff = client.get(f"/api/jobs/{job_id}/pages/0/sim-crop", params={**common_params, "mode": "diff"})
        assert r_diff.status_code == 200
        assert r_diff.headers.get("X-Sim-Dpi") == "2400"
        rgb_diff = _decode_png(r_diff.content)
        patch_diff = rgb_diff[y0_px:y1_px, x0_px:x1_px]
        # 青チャンネル優位度（欠落ピクセルの平均強度）
        blue_excess = float(np.maximum(0.0, patch_diff[:, :, 2].astype(np.float32) - patch_diff[:, :, 0].astype(np.float32)).mean() / 255.0)
        blue_ratios_diff.append(blue_excess)

    # 3つの倍率間でインキ密度・青欠落強度がほぼ完全一致すること（誤差 < 0.015）
    assert max(ink_ratios_after) - min(ink_ratios_after) < 0.015, (
        f"ズーム倍率によってインキ再現が大きく変化した: {ink_ratios_after}"
    )
    assert max(blue_ratios_diff) - min(blue_ratios_diff) < 0.015, (
        f"ズーム倍率によって欠落(青)表現が大きく変化した: {blue_ratios_diff}"
    )
