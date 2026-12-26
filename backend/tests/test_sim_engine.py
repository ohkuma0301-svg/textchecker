"""Sim-Phase 1: 物理シミュレーションエンジン＆プリセット管理の単体精度テスト。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from app.sim import (
    BUILTIN_PRESETS,
    PX_PER_MM,
    SIM_DPI,
    PresetStore,
    SimParams,
    render_diff_rgb,
    render_sim_rgb,
    simulate_mask,
)


def _mm_to_px(mm: float) -> int:
    return int(round(mm * PX_PER_MM))


def test_anisotropic_opening_dropout_x_vs_y() -> None:
    """縦・横それぞれの最小再現線幅未満が異方性通りに欠落し、基準以上が残る。"""
    h, w = 240, 240
    # 縦棒 (幅 0.10mm x 高 1.5mm) と 横棒 (幅 1.5mm x 高 0.10mm) を別々に配置
    bar_w = _mm_to_px(0.10)  # ≈ 9 px
    bar_len = _mm_to_px(1.50)

    v_bar = np.zeros((h, w), dtype=np.uint8)
    v_bar[40 : 40 + bar_len, 100 : 100 + bar_w] = 1

    h_bar = np.zeros((h, w), dtype=np.uint8)
    h_bar[100 : 100 + bar_w, 40 : 40 + bar_len] = 1

    # 縦最小線幅 = 0.15mm（0.10mm縦棒は消える）, 横最小線幅 = 0.05mm（0.10mm横棒は残る）
    params_v_strict = SimParams(
        min_line_v_mm=0.15,
        min_line_h_mm=0.05,
        gain_v_mm=0.0,
        gain_h_mm=0.0,
    )
    res_v = simulate_mask(v_bar, params_v_strict, dpi=SIM_DPI)
    res_h = simulate_mask(h_bar, params_v_strict, dpi=SIM_DPI)

    assert int(res_v.after.sum()) == 0, "最小再現線幅(縦)未満の縦棒が欠落していない"
    assert int(res_h.after.sum()) > int(h_bar.sum()) * 0.85, "基準以上の横棒が消えてしまった"

    # 逆方向: 縦最小線幅 = 0.05mm（残る）, 横最小線幅 = 0.15mm（消える）
    params_h_strict = SimParams(
        min_line_v_mm=0.05,
        min_line_h_mm=0.15,
        gain_v_mm=0.0,
        gain_h_mm=0.0,
    )
    res_v2 = simulate_mask(v_bar, params_h_strict, dpi=SIM_DPI)
    res_h2 = simulate_mask(h_bar, params_h_strict, dpi=SIM_DPI)

    assert int(res_v2.after.sum()) > int(v_bar.sum()) * 0.85, "基準以上の縦棒が消えてしまった"
    assert int(res_h2.after.sum()) == 0, "最小再現線幅(横)未満の横棒が欠落していない"


def test_boundary_haze_detected_near_threshold() -> None:
    """最小再現線幅の直下（0.65x〜1.0x 未達帯）でカスレマスク（haze）が検出され、
    基準以上の太い画線および 0.65x 未満の完全欠落線には haze が付かないこと。
    """
    h, w = 200, 200
    params = SimParams(min_line_v_mm=0.10, min_line_h_mm=0.10, gain_v_mm=0.0, gain_h_mm=0.0)

    # 0.082mm（0.82x = 最小基準 0.10mm 未達）の縦棒 -> 抜け落ち＋カスレ対象
    borderline = np.zeros((h, w), dtype=np.uint8)
    bw = _mm_to_px(0.082)
    borderline[30:170, 90 : 90 + bw] = 1
    res_border = simulate_mask(borderline, params, dpi=SIM_DPI)
    assert int(res_border.after.sum()) == 0, "最小基準未達の画線が通常画線として残ってしまった"
    assert int(res_border.haze.sum()) > 0, "基準直下帯（0.65x〜1.0x）で haze が検出されない"

    # 0.04mm（0.40x）の極細縦棒 -> 完全欠落（haze も 0）
    too_thin = np.zeros((h, w), dtype=np.uint8)
    ttw = _mm_to_px(0.04)
    too_thin[30:170, 90 : 90 + ttw] = 1
    res_thin = simulate_mask(too_thin, params, dpi=SIM_DPI)
    assert int(res_thin.after.sum()) == 0
    assert int(res_thin.haze.sum()) == 0

    # 0.30mm（3.0x）の太い縦棒 -> 版に安定形成（haze なし）
    thick = np.zeros((h, w), dtype=np.uint8)
    tw = _mm_to_px(0.30)
    thick[30:170, 80 : 80 + tw] = 1
    res_thick = simulate_mask(thick, params, dpi=SIM_DPI)
    assert int(res_thick.haze[50:150, :].sum()) == 0


def test_marginal_haze_stroke_does_not_gain_or_thicken() -> None:
    """版基準を満たさない細線（0.65x〜1.0x）は太ることなく元の幅の内側でカスレ／抜け落ちし、
    基準を満たす画線だけが設定値通りに太り、太った画線にカスレが乗らないこと。
    """
    from app.sim import simulate_plate_coverage
    from app.sim.tile_cache import _apply_haze_to_coverage_u8

    h, w = 240, 320
    # 左: 0.082mm の基準未達細線（min_line=0.10mm の 0.82x）
    # 右: 0.50mm の安定太線（min_line=0.10mm の 5.0x）
    img = np.zeros((h, w), dtype=np.uint8)
    thin_w = _mm_to_px(0.082)
    thick_w = _mm_to_px(0.50)
    img[40:200, 50 : 50 + thin_w] = 255
    img[40:200, 180 : 180 + thick_w] = 255

    params = SimParams(min_line_v_mm=0.10, min_line_h_mm=0.10, gain_v_mm=0.05, gain_h_mm=0.05)

    # 1) 2値 simulate_mask
    res_m = simulate_mask(img > 0, params, dpi=SIM_DPI)
    assert int(res_m.after[120, 30:110].sum()) == 0, "基準未達の細線が太ってしまった"
    assert int(res_m.fill_in[120, 30:110].sum()) == 0, "基準未達の細線に太り(fill_in)が発生した"
    assert int(res_m.haze[120, 50 : 50 + thin_w].sum()) == thin_w
    assert int(res_m.haze[120, 30:50].sum()) == 0 and int(res_m.haze[120, 50 + thin_w : 110].sum()) == 0
    thick_after_w = int(res_m.after[120, 150:280].sum())
    assert thick_after_w > thick_w + 4, f"基準以上の太線が太っていない: before={thick_w}px, after={thick_after_w}px"
    assert int(res_m.haze[:, 150:280].sum()) == 0, "太った安定画線にカスレが乗っている"

    # 2) 中間調保持 simulate_plate_coverage + 描画結果確認（元の細線外側へ一切はみ出さずカスレる）
    res_p = simulate_plate_coverage(img, params, dpi=SIM_DPI)
    assert int((res_p.after[120, 30:110] > 0).sum()) == 0
    assert int(res_p.fill_in[120, 30:110].sum()) == 0
    assert int((res_p.haze[120, 50 : 50 + thin_w] > 0).sum()) == thin_w
    vis = _apply_haze_to_coverage_u8(res_p.after, res_p.haze, np.zeros_like(res_p.after), (0, 0))
    # 細線の外側（左 30..50, 右 50+thin_w..110）は完全に紙白 (0) = 一切太らない
    assert int(vis[40:200, 30:50].max()) == 0 and int(vis[40:200, 50 + thin_w : 110].max()) == 0
    # 細線内部は一部かすれて残り、大半は抜け落ちている（0 と >0 が混在）
    inner_slice = vis[40:200, 50 : 50 + thin_w]
    assert int((inner_slice == 0).sum()) > 0 and int((inner_slice > 0).sum()) > 0
    assert int((res_p.haze[:, 150:280] > 0).sum()) == 0


@pytest.mark.parametrize("bleed_strength", [0.0, 0.5, 1.0])
def test_calibrated_anisotropic_gain_accuracy_mm(bleed_strength: float) -> None:
    """異方性ガウシアン＋校正しきい値による片側太り量が、縦横とも理論値 ±0.015 mm 以内。"""
    h, w = 320, 320
    rect = np.zeros((h, w), dtype=np.uint8)
    # 1.0mm x 1.0mm の正方形を中央に配置
    side = _mm_to_px(1.0)
    y0, x0 = 110, 110
    rect[y0 : y0 + side, x0 : x0 + side] = 1

    gain_v = 0.06  # X方向（片側）
    gain_h = 0.025  # Y方向（片側）
    params = SimParams(
        min_line_v_mm=0.0,
        min_line_h_mm=0.0,
        gain_v_mm=gain_v,
        gain_h_mm=gain_h,
        bleed_strength=bleed_strength,
    )
    res = simulate_mask(rect, params, dpi=SIM_DPI)

    # 中央断面で実際の片側太り量（mm）を計測
    mid_y = y0 + side // 2
    mid_x = x0 + side // 2
    before_w_px = int(rect[mid_y, :].sum())
    after_w_px = int(res.after[mid_y, :].sum())
    before_h_px = int(rect[:, mid_x].sum())
    after_h_px = int(res.after[:, mid_x].sum())

    measured_gain_v_mm = ((after_w_px - before_w_px) / 2.0) / PX_PER_MM
    measured_gain_h_mm = ((after_h_px - before_h_px) / 2.0) / PX_PER_MM

    assert abs(measured_gain_v_mm - gain_v) <= 0.015, (
        f"bleed={bleed_strength}: X太り実測 {measured_gain_v_mm:.4f}mm != 理論 {gain_v:.4f}mm"
    )
    assert abs(measured_gain_h_mm - gain_h) <= 0.015, (
        f"bleed={bleed_strength}: Y太り実測 {measured_gain_h_mm:.4f}mm != 理論 {gain_h:.4f}mm"
    )


def test_single_axis_gain_zero_other_axis() -> None:
    """片軸のみ gain > 0、他軸 gain == 0 のとき、他軸は膨張しない。"""
    rect = np.zeros((240, 240), dtype=np.uint8)
    rect[70:170, 70:170] = 1

    params = SimParams(min_line_v_mm=0.0, min_line_h_mm=0.0, gain_v_mm=0.05, gain_h_mm=0.0)
    res = simulate_mask(rect, params, dpi=SIM_DPI)

    assert int(res.after[:, 120].sum()) == int(rect[:, 120].sum()), "gain_h=0 なのにY方向へ太った"
    measured_x = ((int(res.after[120, :].sum()) - int(rect[120, :].sum())) / 2.0) / PX_PER_MM
    assert abs(measured_x - 0.05) <= 0.015


def test_negative_knockout_fill_in_and_narrowing() -> None:
    """白抜き（ネガ）モードで最小再現抜き幅未満が埋まり、広い白抜きも太り分だけ狭まる。"""
    # 1 = インキ背景, 0 = 白抜きスリット
    narrow_slot = np.ones((240, 240), dtype=np.uint8)
    sw = _mm_to_px(0.10)
    narrow_slot[40:200, 110 : 110 + sw] = 0

    params = SimParams(
        min_knockout_v_mm=0.15,
        min_knockout_h_mm=0.15,
        gain_v_mm=0.0,
        gain_h_mm=0.0,
    )
    res_narrow = simulate_mask(narrow_slot, params, dpi=SIM_DPI, negative=True)
    # 0.10mm の白抜きスリットは 0.15mm 未満なので完全にインキで埋まる（0ピクセルが消滅）
    assert int((res_narrow.after == 0).sum()) == 0
    assert int(res_narrow.fill_in.sum()) == int((narrow_slot == 0).sum())

    # 0.40mm の白抜きスリットに片側 0.05mm 太り -> 0.30mm (±0.015mm) に狭まる
    wide_slot = np.ones((240, 240), dtype=np.uint8)
    ww = _mm_to_px(0.40)
    wide_slot[40:200, 100 : 100 + ww] = 0
    params_gain = SimParams(
        min_knockout_v_mm=0.10,
        min_knockout_h_mm=0.10,
        gain_v_mm=0.05,
        gain_h_mm=0.0,
        bleed_strength=0.5,
    )
    res_wide = simulate_mask(wide_slot, params_gain, dpi=SIM_DPI, negative=True)
    remaining_white_mm = int((res_wide.after[120, :] == 0).sum()) / PX_PER_MM
    assert abs(remaining_white_mm - 0.30) <= 0.015


def test_diff_and_sim_rgb_coloring() -> None:
    """差分画像で欠落=青、潰れ=赤が正しく着色される。"""
    img = np.zeros((200, 200), dtype=np.uint8)
    # 細い線（消えて青になる）と太い四角（周囲が太って赤になる）
    thin_w = _mm_to_px(0.05)
    img[30:170, 30 : 30 + thin_w] = 1
    img[60:140, 100:160] = 1

    params = SimParams(min_line_v_mm=0.12, min_line_h_mm=0.12, gain_v_mm=0.05, gain_h_mm=0.05)
    res = simulate_mask(img, params, dpi=SIM_DPI)
    diff_rgb = render_diff_rgb(res)
    sim_rgb = render_sim_rgb(res)

    assert diff_rgb.shape == (200, 200, 3)
    assert sim_rgb.shape == (200, 200, 3)

    # 細い線があった位置 -> 青 (37, 99, 235)
    assert tuple(diff_rgb[100, 32]) == (37, 99, 235)
    # 太い四角の外側 2px -> 赤 (239, 68, 68)
    assert tuple(diff_rgb[100, 98]) == (239, 68, 68)
    # 太い四角の中心 -> 正常保持 (35, 38, 46)
    assert tuple(diff_rgb[100, 130]) == (35, 38, 46)


def test_preset_store_crud_and_persistence(tmp_path: Path) -> None:
    """4標準プリセットの初期搭載、カスタム保存・再読込・削除・標準リセットが動作する。"""
    store_path = tmp_path / "presets.json"
    store = PresetStore(path=store_path)

    presets = store.list_presets()
    assert len(presets) == 4
    assert [p.id for p in presets] == [bp.id for bp in BUILTIN_PRESETS]

    # カスタム追加
    custom = store.save_preset(
        name="自社UVフレキソ",
        description="テスト機",
        params=SimParams(min_line_v_mm=0.10, gain_v_mm=0.03),
    )
    assert not custom.builtin
    assert store_path.exists()

    # 再読込して永続化を確認
    reloaded = PresetStore(path=store_path)
    assert reloaded.get_preset(custom.id) is not None
    assert reloaded.get_preset(custom.id).params.gain_v_mm == pytest.approx(0.03)

    # 削除
    assert reloaded.delete_preset(custom.id) is True
    assert reloaded.get_preset(custom.id) is None

    # 標準プリセットを上書き→削除で初期値リセット
    reloaded.save_preset(
        preset_id="offset",
        name="オフセット",
        params=SimParams(gain_v_mm=0.09),
    )
    assert reloaded.get_preset("offset").params.gain_v_mm == pytest.approx(0.09)
    assert reloaded.delete_preset("offset") is True
    assert reloaded.get_preset("offset").params.gain_v_mm == pytest.approx(0.015)
