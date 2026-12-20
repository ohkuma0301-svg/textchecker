"""印刷結果物理シミュレーションエンジン（2400 dpi）。

処理パイプライン:
  Step A: 異方性 Opening（最小再現線幅 / 白抜きは最小再現抜き幅）＋境界カスレ検出
  Step B: 異方性ガウシアンぼかし（σ_x, σ_y）＋ erf 校正しきい値によるインキ太り・滲み
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np

from .presets import SimParams

SIM_DPI: float = 2400.0
PX_PER_MM: float = SIM_DPI / 25.4  # ≈ 94.488189 px/mm


@dataclass
class SimResult:
    """物理シミュレーション結果（すべて uint8 0/1 の 2D マスク）。"""

    before: np.ndarray    # 元のインキマスク (1=インキ, 0=紙白)
    after_a: np.ndarray   # Step A 後のインキマスク
    after: np.ndarray     # Step B 後（最終印刷結果）のインキマスク
    haze: np.ndarray      # Step A 境界帯（1.0x〜1.25x）のかすれ・不安定領域マスク
    dropout: np.ndarray   # 欠落マスク (before==1 & after==0) -> 青
    fill_in: np.ndarray   # 潰れ・太りマスク (before==0 & after==1) -> 赤
    dpi: float = SIM_DPI
    negative: bool = False


def make_anisotropic_ellipse_kernel(kx: int, ky: int) -> np.ndarray:
    """X方向幅 kx px、Y方向高さ ky px を厳密に満たす楕円カーネルを生成する。"""
    w = max(1, int(kx))
    h = max(1, int(ky))
    if w == 1 and h == 1:
        return np.ones((1, 1), dtype=np.uint8)
    if w == 1 or h == 1:
        return np.ones((h, w), dtype=np.uint8)

    xs = np.arange(w, dtype=np.float64) - (w - 1) / 2.0
    ys = np.arange(h, dtype=np.float64) - (h - 1) / 2.0
    xx, yy = np.meshgrid(xs, ys)
    rx = w / 2.0
    ry = h / 2.0
    # 境界ピクセルを確実に含めてスパン w x h を保証
    ell = ((xx / rx) ** 2 + (yy / ry) ** 2) <= 1.0 + 1e-9
    kernel = ell.astype(np.uint8)
    # 中心軸上の両端が確実に 1 になるよう保証（w, h が小さい偶数の場合の安全策）
    kernel[h // 2, 0] = 1
    kernel[h // 2, w - 1] = 1
    kernel[0, w // 2] = 1
    kernel[h - 1, w // 2] = 1
    return kernel


def _anisotropic_open(mask: np.ndarray, kx: int, ky: int) -> np.ndarray:
    if kx <= 1 and ky <= 1:
        return mask.copy()
    kernel = make_anisotropic_ellipse_kernel(kx, ky)
    h, w = kernel.shape
    # 偶数サイズカーネルでもエッジが 1px シフトしないよう erode/dilate のアンカーを対称配置する
    anchor_erode = (w // 2, h // 2)
    anchor_dilate = ((w - 1) // 2, (h - 1) // 2)
    eroded = cv2.erode(
        mask,
        kernel,
        anchor=anchor_erode,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return cv2.dilate(
        eroded,
        kernel,
        anchor=anchor_dilate,
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _step_a_dropout(
    ink_mask: np.ndarray,
    params: SimParams,
    px_per_mm: float,
    negative: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Step A: 異方性 Opening で最小基準未満を欠落させ、1.0x〜1.25x の境界カスレ領域を抽出する。"""
    if not negative:
        kx = max(1, int(round(params.min_line_v_mm * px_per_mm)))
        ky = max(1, int(round(params.min_line_h_mm * px_per_mm)))
        if kx <= 1 and ky <= 1:
            return ink_mask.copy(), np.zeros_like(ink_mask)
        after_a = _anisotropic_open(ink_mask, kx, ky)

        kx_hi = max(kx + 1, int(round(params.min_line_v_mm * 1.45 * px_per_mm))) if kx > 1 else 1
        ky_hi = max(ky + 1, int(round(params.min_line_h_mm * 1.45 * px_per_mm))) if ky > 1 else 1
        strict = _anisotropic_open(ink_mask, kx_hi, ky_hi)
        haze = ((after_a > 0) & (strict == 0)).astype(np.uint8)
        return after_a, haze

    # 白抜き（ネガ）モード: 白抜き部分 (1 - ink_mask) に対して異方性 Opening を適用（= インキ側の Closing）
    white_mask = (1 - ink_mask).astype(np.uint8)
    kx = max(1, int(round(params.min_knockout_v_mm * px_per_mm)))
    ky = max(1, int(round(params.min_knockout_h_mm * px_per_mm)))
    if kx <= 1 and ky <= 1:
        return ink_mask.copy(), np.zeros_like(ink_mask)

    white_after = _anisotropic_open(white_mask, kx, ky)
    kx_hi = max(kx + 1, int(round(params.min_knockout_v_mm * 1.45 * px_per_mm))) if kx > 1 else 1
    ky_hi = max(ky + 1, int(round(params.min_knockout_h_mm * 1.45 * px_per_mm))) if ky > 1 else 1
    white_strict = _anisotropic_open(white_mask, kx_hi, ky_hi)

    after_a = (1 - white_after).astype(np.uint8)
    haze = ((white_after > 0) & (white_strict == 0)).astype(np.uint8)
    return after_a, haze


def _step_b_gain(
    ink_mask: np.ndarray,
    params: SimParams,
    px_per_mm: float,
) -> np.ndarray:
    """Step B: 異方性ガウシアンぼかし + erf 校正しきい値で指定 mm 通りに太らせる。

    1D ステップエッジを標準偏差 σ でぼかしたとき、外側へ距離 g 進んだ位置の値は
        T = 0.5 * (1 - erf(g / (sqrt(2) * σ)))
    となる。σ_x = k * g_x, σ_y = k * g_y と共通比率 k を保つことで、
    単一のしきい値 T によって X 方向と Y 方向の膨張量 (g_x, g_y) を同時に厳密一致させられる。
    """
    gx = max(0.0, params.gain_v_mm * px_per_mm)
    gy = max(0.0, params.gain_h_mm * px_per_mm)
    if gx < 1e-4 and gy < 1e-4:
        return ink_mask.copy()

    s = max(0.0, min(1.0, params.bleed_strength))
    k = 0.8 + 1.2 * s  # 0.8 (シャープ寄り) 〜 2.0 (角丸まり・滲み強)

    # 離散ガウシアン誤差を防ぐため、正の最小シグマが 0.65 px 以上になるよう k を補正
    pos_gains = [g for g in (gx, gy) if g >= 1e-4]
    min_g = min(pos_gains)
    if min_g * k < 0.65:
        k = 0.65 / min_g

    sigma_x = gx * k if gx >= 1e-4 else 0.0
    sigma_y = gy * k if gy >= 1e-4 else 0.0

    kx_odd = max(3, int(math.ceil(sigma_x * 4.0)) * 2 + 1) if sigma_x > 0 else 1
    ky_odd = max(3, int(math.ceil(sigma_y * 4.0)) * 2 + 1) if sigma_y > 0 else 1

    # 校正しきい値 T
    t_thresh = 0.5 * (1.0 - math.erf(1.0 / (math.sqrt(2.0) * k)))

    blurred = cv2.GaussianBlur(
        ink_mask.astype(np.float32),
        (kx_odd, ky_odd),
        sigmaX=sigma_x,
        sigmaY=sigma_y,
        borderType=cv2.BORDER_REPLICATE,
    )
    return (blurred >= t_thresh).astype(np.uint8)


def simulate_mask(
    mask: np.ndarray,
    params: SimParams,
    *,
    dpi: float = SIM_DPI,
    negative: bool = False,
) -> SimResult:
    """2値インキマスクに対して印刷結果物理シミュレーションを実行する。

    Args:
        mask: 2D 配列（> 0 がインキ / 前景、0 が紙白 / 背景）。
              白抜き（negative=True）の場合も「インキ側=1、白抜き文字側=0」で渡す。
        params: 印刷条件パラメータ（mm）。
        dpi: 入力マスクの解像度（デフォルト 2400 dpi）。
        negative: 白抜き（ネガ）領域として処理するか。
    """
    p = params.clamped()
    px_per_mm = float(dpi) / 25.4
    before = (mask > 0).astype(np.uint8)

    if before.size == 0:
        empty = before.copy()
        return SimResult(
            before=before,
            after_a=empty,
            after=empty,
            haze=empty,
            dropout=empty,
            fill_in=empty,
            dpi=dpi,
            negative=negative,
        )

    after_a, haze = _step_a_dropout(before, p, px_per_mm, negative=negative)
    after = _step_b_gain(after_a, p, px_per_mm)

    dropout = ((before == 1) & (after == 0)).astype(np.uint8)
    fill_in = ((before == 0) & (after == 1)).astype(np.uint8)

    return SimResult(
        before=before,
        after_a=after_a,
        after=after,
        haze=haze,
        dropout=dropout,
        fill_in=fill_in,
        dpi=dpi,
        negative=negative,
    )


def render_sim_rgb(
    result: SimResult,
    *,
    ink_rgb: tuple[int, int, int] = (20, 22, 28),
    paper_rgb: tuple[int, int, int] = (255, 255, 255),
    world_origin_px: tuple[int, int] = (0, 0),
) -> np.ndarray:
    """印刷シミュレーション結果の RGB 画像を生成する（境界カスレ帯は一目で分かる極端な途切れ・かすれ表現）。"""
    h, w = result.after.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :] = paper_rgb
    out[result.after > 0] = ink_rgb

    # 境界カスレ帯（1.0x〜1.45x）をベタ潰れと明確に区別できるよう、強い白抜け途切れ＋薄い掠れインキで表現
    if np.any(result.haze):
        ox, oy = world_origin_px
        yy = np.arange(oy, oy + h, dtype=np.int64)[:, None]
        xx = np.arange(ox, ox + w, dtype=np.int64)[None, :]
        # ワールド座標固定のマルチスケール途切れハッシュ（ズーム・パン・タイル境界でも完全連続）
        bx = xx // 3
        by = yy // 3
        coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
        fine_hash = ((xx * 83492791) ^ (yy * 49979687)) & 0xFF

        if not result.negative:
            target = (result.haze > 0) & (result.after > 0)
            # 約 68% を紙白へ完全に飛ばし、約 22% を薄グレー掠れ、約 10% のみインキ粒を残す
            pale_ink = tuple(int(ink_rgb[c] * 0.32 + paper_rgb[c] * 0.68) for c in range(3))
            mid_ink = tuple(int(ink_rgb[c] * 0.62 + paper_rgb[c] * 0.38) for c in range(3))
            out[target] = paper_rgb
            out[target & (coarse_hash < 92) & (fine_hash < 165)] = pale_ink
            out[target & (coarse_hash < 42) & (fine_hash < 110)] = mid_ink
        else:
            target = (result.haze > 0) & (result.after == 0)
            # 白抜きカスレ: 白抜き内部へインキがまだらに侵入して詰まりかける表現
            clog_ink = tuple(int(ink_rgb[c] * 0.72 + paper_rgb[c] * 0.28) for c in range(3))
            out[target & (coarse_hash < 155)] = clog_ink

    return out


def render_diff_rgb(
    result: SimResult,
    *,
    paper_rgb: tuple[int, int, int] = (252, 252, 254),
    kept_rgb: tuple[int, int, int] = (35, 38, 46),
    dropout_rgb: tuple[int, int, int] = (37, 99, 235),   # 青 (#2563EB): 欠落
    haze_rgb: tuple[int, int, int] = (96, 165, 250),     # 水色 (#60A5FA): カスレ危険域
    fill_in_rgb: tuple[int, int, int] = (239, 68, 68),   # 赤 (#EF4444): 潰れ・太り
) -> np.ndarray:
    """差分オーバーレイ RGB 画像を生成する（欠落=青、カスレ危険域=水色、潰れ・太り=赤、正常保持=濃灰）。"""
    h, w = result.before.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :] = paper_rgb

    kept = (result.before > 0) & (result.after > 0)
    out[kept] = kept_rgb
    if np.any(result.haze):
        out[kept & (result.haze > 0)] = haze_rgb
    out[result.dropout > 0] = dropout_rgb
    out[result.fill_in > 0] = fill_in_rgb
    return out
