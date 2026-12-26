"""印刷結果物理シミュレーションエンジン（2400 dpi）。

処理パイプライン:
  Step A: 異方性 Opening（最小再現線幅 / 白抜きは最小再現抜き幅）＋境界カスレ検出
  Step B: 異方性ガウシアンぼかし（σ_x, σ_y）＋ erf 校正しきい値によるインキ太り・滲み
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
import math
import threading

import cv2
import numpy as np

from .presets import SimParams

_CV_THREAD_LOCK = threading.Lock()
_CV_THREAD_REFCOUNT = 0
_CV_SAVED_THREADS: int | None = None


@contextmanager
def cv2_single_thread_pool_guard(threads_per_worker: int = 1):
    """ThreadPoolExecutor 内で OpenCV スレッドの過剰競合（例: 6×12=72 threads）を防ぐ参照カウント付きガード。"""
    global _CV_THREAD_REFCOUNT, _CV_SAVED_THREADS
    with _CV_THREAD_LOCK:
        if _CV_THREAD_REFCOUNT == 0:
            _CV_SAVED_THREADS = cv2.getNumThreads()
            cv2.setNumThreads(max(1, int(threads_per_worker)))
        _CV_THREAD_REFCOUNT += 1
    try:
        yield
    finally:
        with _CV_THREAD_LOCK:
            _CV_THREAD_REFCOUNT -= 1
            if _CV_THREAD_REFCOUNT == 0 and _CV_SAVED_THREADS is not None:
                cv2.setNumThreads(_CV_SAVED_THREADS)
                _CV_SAVED_THREADS = None

SIM_DPI: float = 2400.0
PX_PER_MM: float = SIM_DPI / 25.4  # ≈ 94.488189 px/mm


@dataclass
class SimResult:
    """物理シミュレーション結果（すべて uint8 0/1 の 2D マスク）。"""

    before: np.ndarray    # 元のインキマスク (1=インキ, 0=紙白)
    after_a: np.ndarray   # Step A 後のインキマスク
    after: np.ndarray     # Step B 後（最終印刷結果）のインキマスク
    haze: np.ndarray      # Step A 境界帯（1.0x〜1.45x）のかすれ・不安定領域マスク
    dropout: np.ndarray   # 欠落マスク (before==1 & after==0) -> 青
    fill_in: np.ndarray   # 潰れ・太りマスク (before==0 & after==1) -> 赤
    dpi: float = SIM_DPI
    negative: bool = False


@dataclass
class PlateSimResult:
    """1版（CMYK または 特色）の中間調保持・物理シミュレーション結果（0..255 uint8 網%マップ）。"""

    before: np.ndarray    # 元の網% (0=紙白, 255=ベタ100%)
    after: np.ndarray     # シミュレート後の網% (0..255)
    haze: np.ndarray      # カスレ境界強度 (0..255)
    dropout: np.ndarray   # 欠落マスク (uint8 0/1: 網%が大幅低下した領域)
    fill_in: np.ndarray   # 潰れ・太りマスク (uint8 0/1: 網%が大幅増加した領域)
    negative: bool = False


@lru_cache(maxsize=256)
def make_anisotropic_ellipse_kernel(kx: int, ky: int) -> np.ndarray:
    """X方向幅 kx px、Y方向高さ ky px を厳密に満たす楕円カーネルを生成する（キャッシュ＆不変配列）。"""
    w = max(1, int(kx))
    h = max(1, int(ky))
    if w == 1 and h == 1:
        kernel = np.ones((1, 1), dtype=np.uint8)
        kernel.setflags(write=False)
        return kernel
    if w == 1 or h == 1:
        kernel = np.ones((h, w), dtype=np.uint8)
        kernel.setflags(write=False)
        return kernel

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
    kernel.setflags(write=False)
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
    """Step A: 異方性 Opening で最小基準未満を欠落させ、基準直下 (0.65x〜1.0x) の未形成カスレ帯を抽出する。

    - >= 1.0x min_line: 版に正常形成（Step B の太り対象、カスレなし）
    - 0.65x〜1.0x min_line: 版基準未達のため太らず、かすれ・途切れ表現（haze）
    - < 0.65x min_line: 完全欠落（抜け落ち）
    """
    if not negative:
        kx = max(1, int(round(params.min_line_v_mm * px_per_mm)))
        ky = max(1, int(round(params.min_line_h_mm * px_per_mm)))
        if kx <= 1 and ky <= 1:
            return ink_mask.copy(), np.zeros_like(ink_mask)
        after_a = _anisotropic_open(ink_mask, kx, ky)

        kx_lo = max(1, int(round(params.min_line_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
        ky_lo = max(1, int(round(params.min_line_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
        if kx_lo >= kx and kx > 1:
            kx_lo = kx - 1
        if ky_lo >= ky and ky > 1:
            ky_lo = ky - 1
        partial = _anisotropic_open(ink_mask, kx_lo, ky_lo)
        haze = ((partial > 0) & (after_a == 0)).astype(np.uint8)
        return after_a, haze

    # 白抜き（ネガ）モード: 白抜き部分 (1 - ink_mask) に対して異方性 Opening を適用（= インキ側の Closing）
    white_mask = (1 - ink_mask).astype(np.uint8)
    kx = max(1, int(round(params.min_knockout_v_mm * px_per_mm)))
    ky = max(1, int(round(params.min_knockout_h_mm * px_per_mm)))
    if kx <= 1 and ky <= 1:
        return ink_mask.copy(), np.zeros_like(ink_mask)

    white_after = _anisotropic_open(white_mask, kx, ky)
    kx_lo = max(1, int(round(params.min_knockout_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
    ky_lo = max(1, int(round(params.min_knockout_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
    if kx_lo >= kx and kx > 1:
        kx_lo = kx - 1
    if ky_lo >= ky and ky > 1:
        ky_lo = ky - 1
    white_partial = _anisotropic_open(white_mask, kx_lo, ky_lo)

    after_a = (1 - white_after).astype(np.uint8)
    haze = ((white_partial > 0) & (white_after == 0)).astype(np.uint8)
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

    after_a, haze_raw = _step_a_dropout(before, p, px_per_mm, negative=negative)
    after = _step_b_gain(after_a, p, px_per_mm)
    if not negative:
        # 基準未達 (0.65x〜1.0x) のカスレ帯は太らせず、隣接する太線の太りで覆われた部分だけ除外
        haze = ((haze_raw > 0) & (after == 0)).astype(np.uint8)
    else:
        haze = ((haze_raw > 0) & (after > 0)).astype(np.uint8)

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


def _compute_haze_core(
    work: np.ndarray,
    negative: bool,
    kx: int,
    ky: int,
    kx_lo: int,
    ky_lo: int,
) -> np.ndarray:
    """最小基準直下 (0.65x〜1.0x) の未形成カスレ帯のみを計算するヘルパー（遅延 haze 生成用）。"""
    if kx <= 1 and ky <= 1:
        return np.zeros_like(work, dtype=np.uint8)
    if not negative:
        after_a = _anisotropic_open(work, kx, ky)
        partial = _anisotropic_open(work, kx_lo, ky_lo)
        return cv2.subtract(partial, after_a)
    white_u8 = cv2.bitwise_not(work)
    white_after = _anisotropic_open(white_u8, kx, ky)
    white_partial = _anisotropic_open(white_u8, kx_lo, ky_lo)
    return cv2.subtract(white_partial, white_after)


def _simulate_plate_core(
    work: np.ndarray,
    p: SimParams,
    px_per_mm: float,
    negative: bool,
    kx: int,
    ky: int,
    kx_lo: int,
    ky_lo: int,
    gx: float,
    gy: float,
    k: float,
    sigma_x: float,
    sigma_y: float,
    kx_odd: int,
    ky_odd: int,
    rx: int,
    ry: int,
    t_thresh: float,
    compute_haze: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Step A (異方性 Opening + 基準未達カスレ帯 0.65x〜1.0x) と Step B (版形成分のみ太り) の中核演算。"""
    has_gain = not (gx < 1e-4 and gy < 1e-4)

    # --- Step A ---
    if not negative:
        if kx <= 1 and ky <= 1:
            after_a = work if has_gain else work.copy()
            haze_raw = np.zeros_like(work, dtype=np.uint8) if compute_haze else np.empty((0, 0), dtype=np.uint8)
        else:
            after_a = _anisotropic_open(work, kx, ky)
            if compute_haze:
                # 1.0x Opening で落ちた領域（dropped）にしか haze は存在しない（100% ビット完全一致高速化）
                dropped = cv2.subtract(work, after_a)
                dbx, dby, dbw, dbh = cv2.boundingRect(dropped)
                if dbw == 0 or dbh == 0:
                    haze_raw = np.zeros_like(work, dtype=np.uint8)
                else:
                    h_w0, w_w0 = work.shape
                    hp = max(kx_lo, ky_lo) + 2
                    hy0 = max(0, dby - hp)
                    hy1 = min(h_w0, dby + dbh + hp)
                    hx0 = max(0, dbx - hp)
                    hx1 = min(w_w0, dbx + dbw + hp)
                    sub_partial = _anisotropic_open(work[hy0:hy1, hx0:hx1], kx_lo, ky_lo)
                    haze_raw = np.zeros_like(work, dtype=np.uint8)
                    haze_raw[dby : dby + dbh, dbx : dbx + dbw] = cv2.subtract(
                        sub_partial[dby - hy0 : dby - hy0 + dbh, dbx - hx0 : dbx - hx0 + dbw],
                        after_a[dby : dby + dbh, dbx : dbx + dbw],
                    )
            else:
                haze_raw = np.empty((0, 0), dtype=np.uint8)
    else:
        white_u8 = cv2.bitwise_not(work)
        if kx <= 1 and ky <= 1:
            after_a = work if has_gain else work.copy()
            haze_raw = np.zeros_like(work, dtype=np.uint8) if compute_haze else np.empty((0, 0), dtype=np.uint8)
        else:
            white_after = _anisotropic_open(white_u8, kx, ky)
            if compute_haze:
                dropped_w = cv2.subtract(white_u8, white_after)
                dbx, dby, dbw, dbh = cv2.boundingRect(dropped_w)
                if dbw == 0 or dbh == 0:
                    haze_raw = np.zeros_like(work, dtype=np.uint8)
                else:
                    h_w0, w_w0 = white_u8.shape
                    hp = max(kx_lo, ky_lo) + 2
                    hy0 = max(0, dby - hp)
                    hy1 = min(h_w0, dby + dbh + hp)
                    hx0 = max(0, dbx - hp)
                    hx1 = min(w_w0, dbx + dbw + hp)
                    sub_partial = _anisotropic_open(white_u8[hy0:hy1, hx0:hx1], kx_lo, ky_lo)
                    haze_raw = np.zeros_like(work, dtype=np.uint8)
                    haze_raw[dby : dby + dbh, dbx : dbx + dbw] = cv2.subtract(
                        sub_partial[dby - hy0 : dby - hy0 + dbh, dbx - hx0 : dbx - hx0 + dbw],
                        white_after[dby : dby + dbh, dbx : dbx + dbw],
                    )
            else:
                haze_raw = np.empty((0, 0), dtype=np.uint8)
            after_a = cv2.bitwise_not(white_after)

    # --- Step B ---
    # 基準を満たして版に形成された画線 (after_a) のみ太らせる。基準未達のカスレ帯は一切太らない。
    if not has_gain:
        return after_a, haze_raw

    # 正確な中心合わせ Gaussian ピラミッド (2-lvl: vc=10.0 for sigma>=6.0, 1-lvl: vc=2.0 for sigma>=3.0)
    h_w, w_w = after_a.shape
    if sigma_x >= 6.0 and sigma_y >= 6.0 and h_w >= 128 and w_w >= 128:
        pad_r = (-w_w) & 3
        pad_b = (-h_w) & 3
        src_ev = cv2.copyMakeBorder(after_a, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE) if (pad_r or pad_b) else after_a
        eh, ew = src_ev.shape
        sm1 = cv2.pyrDown(src_ev)
        sm2 = cv2.pyrDown(sm1)
        sx4 = math.sqrt(max(0.25, sigma_x * sigma_x - 10.0)) * 0.25
        sy4 = math.sqrt(max(0.25, sigma_y * sigma_y - 10.0)) * 0.25
        kx4 = max(3, int(math.ceil(sx4 * 3.2)) * 2 + 1)
        ky4 = max(3, int(math.ceil(sy4 * 3.2)) * 2 + 1)
        blur_s2 = cv2.GaussianBlur(sm2, (kx4, ky4), sigmaX=sx4, sigmaY=sy4, borderType=cv2.BORDER_REPLICATE)
        up1 = cv2.pyrUp(blur_s2, dstsize=(sm1.shape[1], sm1.shape[0]))
        blur_ev = cv2.pyrUp(up1, dstsize=(ew, eh))
        blurred_u8 = blur_ev[:h_w, :w_w] if (pad_r or pad_b) else blur_ev
    elif sigma_x >= 3.0 and sigma_y >= 3.0 and h_w >= 64 and w_w >= 64:
        pad_r = w_w & 1
        pad_b = h_w & 1
        src_ev = cv2.copyMakeBorder(after_a, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE) if (pad_r or pad_b) else after_a
        eh, ew = src_ev.shape
        small = cv2.pyrDown(src_ev)
        sx2 = math.sqrt(max(0.25, sigma_x * sigma_x - 2.0)) * 0.5
        sy2 = math.sqrt(max(0.25, sigma_y * sigma_y - 2.0)) * 0.5
        kx2 = max(3, int(math.ceil(sx2 * 3.2)) * 2 + 1)
        ky2 = max(3, int(math.ceil(sy2 * 3.2)) * 2 + 1)
        blur_s = cv2.GaussianBlur(small, (kx2, ky2), sigmaX=sx2, sigmaY=sy2, borderType=cv2.BORDER_REPLICATE)
        blur_ev = cv2.pyrUp(blur_s, dstsize=(ew, eh))
        blurred_u8 = blur_ev[:h_w, :w_w] if (pad_r or pad_b) else blur_ev
    else:
        blurred_u8 = cv2.GaussianBlur(
            after_a,
            (kx_odd, ky_odd),
            sigmaX=sigma_x,
            sigmaY=sigma_y,
            borderType=cv2.BORDER_REPLICATE,
        )

    # 純2値（0 / 255 のみ）の版は dilate/erode/float32 を完全スキップし SIMD 1 パスでしきい値判定
    if cv2.countNonZero(cv2.inRange(after_a, 1, 254)) == 0:
        t_255 = t_thresh * 255.0
        thresh_int = int(math.ceil(t_255 - 1e-6))
        if thresh_int <= 0:
            after_u8 = np.full_like(after_a, 255)
        elif thresh_int > 255:
            after_u8 = np.zeros_like(after_a)
        else:
            _, after_u8 = cv2.threshold(blurred_u8, thresh_int - 1, 255, cv2.THRESH_BINARY)
    else:
        nb_kernel = make_anisotropic_ellipse_kernel(rx * 2 + 1, ry * 2 + 1)
        local_hi = cv2.dilate(after_a, nb_kernel, borderType=cv2.BORDER_REPLICATE)
        local_lo = cv2.erode(after_a, nb_kernel, borderType=cv2.BORDER_REPLICATE)
        delta_u8 = cv2.subtract(local_hi, local_lo)

        after_u8 = after_a.copy()
        edge_mask = delta_u8 > 10
        if np.any(edge_mask):
            b_e = blurred_u8[edge_mask].astype(np.float32)
            lo_e = local_lo[edge_mask].astype(np.float32)
            d_e = delta_u8[edge_mask].astype(np.float32)
            after_u8[edge_mask] = np.where((b_e - lo_e) >= t_thresh * d_e, local_hi[edge_mask], local_lo[edge_mask])

    if compute_haze and not negative and (kx > 1 or ky > 1):
        # 隣接する太線の太り (gain_delta) が被さった部分はカスレから除外
        gain_delta = cv2.subtract(after_u8, after_a)
        haze_u8 = cv2.subtract(haze_raw, gain_delta)
        return after_u8, haze_u8

    return after_u8, haze_raw


def _find_sparse_active_rects(
    before: np.ndarray,
    pad: int,
    bg_val: int,
    block: int = 16,
    out_r: int | None = None,
) -> list[tuple[int, int, int, int]] | None:
    """16×16 高速 AVX2 `cv2.resize(INTER_AREA)` グリッドで非均一・境界セルのみを抽出する。

    - 全画素が同一値の内部セル（pad px 近傍まで完全均一）は Opening / GaussianBlur の不動点のため
      演算を安全にスキップできる。
    - 面積削減率が十分（< 85%）な場合のみ矩形リスト `[(y0, y1, x0, x1), ...]` を返し、そうでなければ None。
    """
    h, w = before.shape
    if h < block * 4 or w < block * 4:
        return None

    nh = h // block
    nw = w // block
    # ハーフセルを欠落させないため、割り切れる主領域を INTER_AREA 平均し、余り帯があれば常時活性扱い
    bh_px = nh * block
    bw_px = nw * block
    avg = cv2.resize(before[:bh_px, :bw_px], (nw, nh), interpolation=cv2.INTER_AREA)

    # 非均一セル（0 < avg < 255）または隣接セルと値が異なるセルを活性マーク
    active = (avg > 0) & (avg < 255)
    if nh > 1:
        diff_v = avg[:-1, :] != avg[1:, :]
        active[:-1, :] |= diff_v
        active[1:, :] |= diff_v
    if nw > 1:
        diff_h = avg[:, :-1] != avg[:, 1:]
        active[:, :-1] |= diff_h
        active[:, 1:] |= diff_h

    # 外周境界は BORDER_CONSTANT=0 の影響を受けるため bg_val 以外の外周セルを活性扱い
    active[0, :] |= avg[0, :] != bg_val
    active[nh - 1, :] |= avg[nh - 1, :] != bg_val
    active[:, 0] |= avg[:, 0] != bg_val
    active[:, nw - 1] |= avg[:, nw - 1] != bg_val

    # 端数ストリップを行/列ブロック単位で厳密判定（全行・全列の過剰活性化を回避しつつ 1px も欠落させない）
    if bw_px < w:
        active[:, nw - 1] |= np.any(before[:bh_px, bw_px:].reshape(nh, block, w - bw_px) != bg_val, axis=(1, 2))
    if bh_px < h:
        active[nh - 1, :] |= np.any(before[bh_px:, :bw_px].reshape(h - bh_px, nw, block) != bg_val, axis=(0, 2))
        if bw_px < w and np.any(before[bh_px:, bw_px:] != bg_val):
            active[nh - 1, nw - 1] = True

    if not np.any(active):
        return []

    eff_out_r = pad if out_r is None else max(1, int(out_r))
    dil_r = max(1, (eff_out_r + block - 1) // block)
    k = dil_r * 2 + 1
    active_u8 = cv2.dilate(active.astype(np.uint8), np.ones((k, k), dtype=np.uint8))

    n_cc, _, stats, _ = cv2.connectedComponentsWithStats(active_u8, connectivity=8, ltype=cv2.CV_16U)
    if n_cc <= 1:
        return []

    rects: list[tuple[int, int, int, int]] = []
    for i in range(1, n_cc):
        gx0 = int(stats[i, cv2.CC_STAT_LEFT])
        gy0 = int(stats[i, cv2.CC_STAT_TOP])
        gw = int(stats[i, cv2.CC_STAT_WIDTH])
        gh = int(stats[i, cv2.CC_STAT_HEIGHT])
        y0 = gy0 * block
        y1 = h if (gy0 + gh >= nh) else min(h, (gy0 + gh) * block)
        x0 = gx0 * block
        x1 = w if (gx0 + gw >= nw) else min(w, (gx0 + gw) * block)
        rects.append((y0, y1, x0, x1))

    # パディング込み面積が減少するペアのみ貪欲マージ（過剰結合による空白領域演算を回避）
    def _parea(r: tuple[int, int, int, int]) -> int:
        return (min(h, r[1] + pad) - max(0, r[0] - pad)) * (min(w, r[3] + pad) - max(0, r[2] - pad))

    merged = True
    while merged and len(rects) > 1:
        merged = False
        i = 0
        while i < len(rects):
            j = i + 1
            while j < len(rects):
                ra, rb = rects[i], rects[j]
                u = (min(ra[0], rb[0]), max(ra[1], rb[1]), min(ra[2], rb[2]), max(ra[3], rb[3]))
                if _parea(u) <= _parea(ra) + _parea(rb):
                    rects[i] = u
                    rects.pop(j)
                    merged = True
                else:
                    j += 1
            i += 1

    total_area = sum(_parea(r) for r in rects)
    if total_area >= int(0.85 * h * w):
        return None
    return rects


def simulate_plate_coverage(
    cov_u8: np.ndarray,
    params: SimParams,
    *,
    dpi: float = SIM_DPI,
    negative: bool = False,
    compute_diff: bool = True,
    compute_haze: bool = True,
) -> PlateSimResult:
    """1版（0=紙白 〜 255=インキ100%）に対して中間調を保持したまま 2400 dpi 物理シミュレーションを実行する。

    - OpenCV SIMD uint8 演算 + 厳密タイト bbox ROI クロップにより、出力を 100% ビット完全一致のまま大幅高速化。
    - 薄い地色（例: M15%）の上の濃い文字（例: M100%）でも、地色を潰さず文字エッジだけを正確に太らせ・カスレさせる。
    - `compute_diff=False` のとき未使用の dropout / fill_in 配列確保をスキップする。
    - `compute_haze=False` のとき第 2 Opening (`strict`) をスキップし、haze を空配列で返す（プレビュー時に遅延計算可）。
    """
    p = params.clamped()
    px_per_mm = float(dpi) / 25.4
    before = np.asarray(cov_u8, dtype=np.uint8)

    if before.size == 0:
        empty = np.zeros_like(before, dtype=np.uint8)
        return PlateSimResult(before=before.copy(), after=empty, haze=empty, dropout=empty, fill_in=empty, negative=negative)

    min_v, max_v, _, _ = cv2.minMaxLoc(before)
    if min_v == max_v:
        zeros = np.zeros_like(before, dtype=np.uint8) if compute_diff else np.empty((0, 0), dtype=np.uint8)
        haze_out = np.zeros_like(before, dtype=np.uint8) if compute_haze else np.empty((0, 0), dtype=np.uint8)
        return PlateSimResult(
            before=before.copy(),
            after=before.copy(),
            haze=haze_out,
            dropout=zeros,
            fill_in=zeros,
            negative=negative,
        )

    # パラメータ事前計算（Step A / Step B）
    if not negative:
        kx = max(1, int(round(p.min_line_v_mm * px_per_mm)))
        ky = max(1, int(round(p.min_line_h_mm * px_per_mm)))
        kx_lo = max(1, int(round(p.min_line_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
        ky_lo = max(1, int(round(p.min_line_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
    else:
        kx = max(1, int(round(p.min_knockout_v_mm * px_per_mm)))
        ky = max(1, int(round(p.min_knockout_h_mm * px_per_mm)))
        kx_lo = max(1, int(round(p.min_knockout_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
        ky_lo = max(1, int(round(p.min_knockout_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
    if kx_lo >= kx and kx > 1:
        kx_lo = kx - 1
    if ky_lo >= ky and ky > 1:
        ky_lo = ky - 1

    gx = max(0.0, p.gain_v_mm * px_per_mm)
    gy = max(0.0, p.gain_h_mm * px_per_mm)
    if gx < 1e-4 and gy < 1e-4:
        k = 1.0
        sigma_x = sigma_y = 0.0
        kx_odd = ky_odd = 1
        rx = ry = 0
        t_thresh = 0.5
    else:
        s = max(0.0, min(1.0, p.bleed_strength))
        k = 0.8 + 1.2 * s
        min_g = min(g for g in (gx, gy) if g >= 1e-4)
        if min_g * k < 0.65:
            k = 0.65 / min_g
        sigma_x = gx * k if gx >= 1e-4 else 0.0
        sigma_y = gy * k if gy >= 1e-4 else 0.0
        # 3.2σ はガウシアン質量の 99.86% を包含し、外側テールは uint8 で 0 LSB (<0.35/255)
        kx_odd = max(3, int(math.ceil(sigma_x * 3.2)) * 2 + 1) if sigma_x > 0 else 1
        ky_odd = max(3, int(math.ceil(sigma_y * 3.2)) * 2 + 1) if sigma_y > 0 else 1
        rx = max(1, int(math.ceil(gx * 1.6)) + 1) if gx >= 1e-4 else 0
        ry = max(1, int(math.ceil(gy * 1.6)) + 1) if gy >= 1e-4 else 0
        t_thresh = 0.5 * (1.0 - math.erf(1.0 / (math.sqrt(2.0) * k)))

    # 1) 厳密タイト bbox ROI クロップ（背景が均一 0 / 255 のとき最速）
    # 2) さらに 128×128 粗グリッドで非均一領域＋境界のみ抽出し、ベタ255内部や空帯を 100% ビット一致スキップ
    h, w = before.shape
    roi_applied = False
    bg_val = 0 if not negative else 255
    pad_a = max(kx, ky)
    pad = pad_a + max(kx_odd // 2, ky_odd // 2, rx, ry) + 4
    out_r = max(kx, ky, rx, ry) + 2

    sparse_rects = _find_sparse_active_rects(before, pad, bg_val, block=16, out_r=out_r)
    if sparse_rects is not None:
        after_u8 = before.copy()
        haze_u8 = np.zeros((h, w), dtype=np.uint8) if compute_haze else np.empty((0, 0), dtype=np.uint8)
        for y0, y1, x0, x1 in sparse_rects:
            py0 = max(0, y0 - pad)
            py1 = min(h, y1 + pad)
            px0 = max(0, x0 - pad)
            px1 = min(w, x1 + pad)
            sub_work = np.ascontiguousarray(before[py0:py1, px0:px1])
            sub_after, sub_haze = _simulate_plate_core(
                sub_work, p, px_per_mm, negative,
                kx, ky, kx_lo, ky_lo, gx, gy, k,
                sigma_x, sigma_y, kx_odd, ky_odd, rx, ry, t_thresh,
                compute_haze=compute_haze,
            )
            oy = y0 - py0
            ox = x0 - px0
            after_u8[y0:y1, x0:x1] = sub_after[oy : oy + (y1 - y0), ox : ox + (x1 - x0)]
            if compute_haze:
                haze_u8[y0:y1, x0:x1] = sub_haze[oy : oy + (y1 - y0), ox : ox + (x1 - x0)]
        roi_applied = True
    elif (not negative and min_v == 0) or (negative and max_v == 255):
        nz_rows = np.any(before != bg_val, axis=1)
        row_idx = np.flatnonzero(nz_rows)
        if row_idx.size > 0:
            nz_cols = np.any(before[row_idx[0] : row_idx[-1] + 1, :] != bg_val, axis=0)
            col_idx = np.flatnonzero(nz_cols)
            if col_idx.size > 0:
                ry0 = max(0, int(row_idx[0]) - pad)
                ry1 = min(h, int(row_idx[-1]) + 1 + pad)
                rx0 = max(0, int(col_idx[0]) - pad)
                rx1 = min(w, int(col_idx[-1]) + 1 + pad)
                if (ry1 - ry0) * (rx1 - rx0) < int(0.72 * h * w):
                    sub_work = np.ascontiguousarray(before[ry0:ry1, rx0:rx1])
                    sub_after, sub_haze = _simulate_plate_core(
                        sub_work, p, px_per_mm, negative,
                        kx, ky, kx_lo, ky_lo, gx, gy, k,
                        sigma_x, sigma_y, kx_odd, ky_odd, rx, ry, t_thresh,
                        compute_haze=compute_haze,
                    )
                    after_u8 = np.full((h, w), bg_val, dtype=np.uint8)
                    after_u8[ry0:ry1, rx0:rx1] = sub_after
                    if compute_haze:
                        haze_u8 = np.zeros((h, w), dtype=np.uint8)
                        haze_u8[ry0:ry1, rx0:rx1] = sub_haze
                    else:
                        haze_u8 = np.empty((0, 0), dtype=np.uint8)
                    roi_applied = True

    if not roi_applied:
        after_u8, haze_u8 = _simulate_plate_core(
            before, p, px_per_mm, negative,
            kx, ky, kx_lo, ky_lo, gx, gy, k,
            sigma_x, sigma_y, kx_odd, ky_odd, rx, ry, t_thresh,
            compute_haze=compute_haze,
        )

    if compute_diff:
        # 差分マスク: 12% (約 30/255) 以上の網%低下を欠落、12% 以上の網%増加を潰れ・太りとする
        dropout = (cv2.subtract(before, after_u8) >= 30).astype(np.uint8)
        fill_in = (cv2.subtract(after_u8, before) >= 30).astype(np.uint8)
    else:
        empty = np.empty((0, 0), dtype=np.uint8)
        dropout = empty
        fill_in = empty

    return PlateSimResult(
        before=before,
        after=after_u8,
        haze=haze_u8,
        dropout=dropout,
        fill_in=fill_in,
        negative=negative,
    )


def compute_plate_haze(
    cov_u8: np.ndarray,
    params: SimParams,
    *,
    dpi: float = SIM_DPI,
    negative: bool = False,
) -> np.ndarray:
    """境界カスレ帯 (1.0x〜1.45x) のみを厳密タイト bbox ROI 上で高速計算する（遅延 haze 用）。"""
    p = params.clamped()
    px_per_mm = float(dpi) / 25.4
    before = np.asarray(cov_u8, dtype=np.uint8)
    if before.size == 0:
        return np.zeros_like(before, dtype=np.uint8)
    min_v, max_v, _, _ = cv2.minMaxLoc(before)
    if min_v == max_v:
        return np.zeros_like(before, dtype=np.uint8)

    if not negative:
        kx = max(1, int(round(p.min_line_v_mm * px_per_mm)))
        ky = max(1, int(round(p.min_line_h_mm * px_per_mm)))
        kx_lo = max(1, int(round(p.min_line_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
        ky_lo = max(1, int(round(p.min_line_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
    else:
        kx = max(1, int(round(p.min_knockout_v_mm * px_per_mm)))
        ky = max(1, int(round(p.min_knockout_h_mm * px_per_mm)))
        kx_lo = max(1, int(round(p.min_knockout_v_mm * 0.65 * px_per_mm))) if kx > 1 else 1
        ky_lo = max(1, int(round(p.min_knockout_h_mm * 0.65 * px_per_mm))) if ky > 1 else 1
    if kx_lo >= kx and kx > 1:
        kx_lo = kx - 1
    if ky_lo >= ky and ky > 1:
        ky_lo = ky - 1

    if kx <= 1 and ky <= 1:
        return np.zeros_like(before, dtype=np.uint8)

    h, w = before.shape
    bg_val = 0 if not negative else 255
    pad = max(kx, ky) + 4
    sparse_rects = _find_sparse_active_rects(before, pad, bg_val, block=16)
    if sparse_rects is not None:
        haze_u8 = np.zeros((h, w), dtype=np.uint8)
        for y0, y1, x0, x1 in sparse_rects:
            py0 = max(0, y0 - pad)
            py1 = min(h, y1 + pad)
            px0 = max(0, x0 - pad)
            px1 = min(w, x1 + pad)
            sub_haze = _compute_haze_core(
                np.ascontiguousarray(before[py0:py1, px0:px1]), negative, kx, ky, kx_lo, ky_lo
            )
            oy = y0 - py0
            ox = x0 - px0
            haze_u8[y0:y1, x0:x1] = sub_haze[oy : oy + (y1 - y0), ox : ox + (x1 - x0)]
        return haze_u8

    if (not negative and min_v == 0) or (negative and max_v == 255):
        row_idx = np.flatnonzero(np.any(before != bg_val, axis=1))
        if row_idx.size > 0:
            col_idx = np.flatnonzero(np.any(before[row_idx[0] : row_idx[-1] + 1, :] != bg_val, axis=0))
            if col_idx.size > 0:
                ry0 = max(0, int(row_idx[0]) - pad)
                ry1 = min(h, int(row_idx[-1]) + 1 + pad)
                rx0 = max(0, int(col_idx[0]) - pad)
                rx1 = min(w, int(col_idx[-1]) + 1 + pad)
                if (ry1 - ry0) * (rx1 - rx0) < int(0.72 * h * w):
                    sub_haze = _compute_haze_core(
                        np.ascontiguousarray(before[ry0:ry1, rx0:rx1]), negative, kx, ky, kx_lo, ky_lo
                    )
                    haze_u8 = np.zeros((h, w), dtype=np.uint8)
                    haze_u8[ry0:ry1, rx0:rx1] = sub_haze
                    return haze_u8

    return _compute_haze_core(before, negative, kx, ky, kx_lo, ky_lo)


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

    # 境界カスレ帯（太りなしの不安定版領域）を、版飛び・インキ途切れに近いマクロ塊＋細粒カスレでリアル表現
    if np.any(result.haze):
        ox, oy = world_origin_px
        yy = np.arange(oy, oy + h, dtype=np.int64)[:, None]
        xx = np.arange(ox, ox + w, dtype=np.int64)[None, :]
        # ワールド座標固定の 3 スケール途切れハッシュ（マクロ版飛び ~0.12mm + 中粒 ~0.04mm + 微粒）
        mx = xx // 11
        my = yy // 11
        bx = xx // 4
        by = yy // 4
        macro_hash = ((mx * 2654435761) ^ (my * 2246822519)) & 0xFF
        coarse_hash = ((bx * 73856093) ^ (by * 19349663)) & 0xFF
        fine_hash = ((xx * 83492791) ^ (yy * 49979687)) & 0xFF

        if not result.negative:
            # 基準未達 (0.65x〜1.0x) の未太り領域: 大半は紙白へ抜け落ち、元の細線幅の内側にわずかな途切れインキだけ残す
            target = (result.haze > 0) & (result.after == 0)
            pale_ink = tuple(int(ink_rgb[c] * 0.28 + paper_rgb[c] * 0.72) for c in range(3))
            mid_ink = tuple(int(ink_rgb[c] * 0.64 + paper_rgb[c] * 0.36) for c in range(3))
            keep_patch = target & (macro_hash < 112)
            out[keep_patch & (coarse_hash < 125) & (fine_hash < 180)] = pale_ink
            out[keep_patch & (coarse_hash < 62) & (fine_hash < 130)] = mid_ink
        else:
            # 白抜き基準未達 (0.65x〜1.0x): 大半がインキで埋まり、わずかにピンホール状の白抜けが残る
            target = (result.haze > 0) & (result.after > 0)
            pinhole_ink = tuple(int(ink_rgb[c] * 0.28 + paper_rgb[c] * 0.72) for c in range(3))
            out[target & (macro_hash < 92) & (coarse_hash < 110)] = pinhole_ink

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
    """差分オーバーレイ RGB 画像を生成する（欠落=青、カスレ=水色、潰れ・太り=赤、正常保持=濃灰）。"""
    h, w = result.before.shape
    out = np.empty((h, w, 3), dtype=np.uint8)
    out[:, :] = paper_rgb

    kept = (result.before > 0) & (result.after > 0)
    out[kept] = kept_rgb
    out[result.dropout > 0] = dropout_rgb
    if np.any(result.haze):
        out[result.haze > 0] = haze_rgb
    out[result.fill_in > 0] = fill_in_rgb
    return out
