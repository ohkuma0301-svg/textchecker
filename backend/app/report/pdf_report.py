"""検査結果の指摘入り PDF レポート生成器（PyMuPDF 使用）。

構成:
- 各ページ: 製版プレビュー画像の上に色分けハイライト枠・番号バッジ・最細点マーカーを描画
- 末尾（またはサマリー）ページ: ファイル情報・重要度別集計・番号付き指摘一覧（日本語フォント埋め込み）
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf

from ..model import DocumentModel, Finding
from ..render import SeparationSet, compose_plates
from ..testdata.fonts import find_font

MM_TO_PT = 72.0 / 25.4

CATEGORY_RGB: dict[str, tuple[float, float, float]] = {
    "print_sim_ng": (0.94, 0.27, 0.27),
    "print_sim_warn": (0.96, 0.62, 0.04),
}

SEV_JA = {"NG": "NG", "WARN": "品質注意", "REVIEW": "要確認", "INFO": "情報"}


def _rgb_for_finding(f: Finding) -> tuple[float, float, float]:
    return CATEGORY_RGB.get(f.category, (0.94, 0.27, 0.27))


def _page_preview_png(
    pdf_path: Path,
    doc: DocumentModel,
    page_idx: int,
    sep: SeparationSet | None = None,
) -> bytes:
    if sep is not None:
        img = compose_plates(sep, doc.inks, enabled_plates=None, single_grayscale=False)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    # Ghostscript 結果が未キャッシュの場合は PyMuPDF でフォールバック
    with pymupdf.open(pdf_path) as src:
        pix = src[page_idx].get_pixmap(dpi=150)
        return pix.tobytes("png")


def build_report_pdf(
    pdf_path: Path,
    doc: DocumentModel,
    findings: list[Finding],
    separations: dict[int, SeparationSet] | None = None,
    sim_params: dict | None = None,
) -> bytes:
    """指摘オーバーレイ付きプレビュー＋指摘一覧の PDF バイト列を生成する。"""
    out = pymupdf.open()
    font_path: str | None = None
    try:
        font_path = str(find_font("gothic"))
    except FileNotFoundError:
        font_path = None

    font_name = "jpfont" if font_path else "helv"

    def ensure_font(pg: pymupdf.Page) -> None:
        if font_path:
            pg.insert_font(fontname=font_name, fontfile=font_path)

    # --- 1. サマリー＆指摘一覧ページ（A4縦） ---
    a4_w, a4_h = 595.28, 841.89
    summary_pg = out.new_page(width=a4_w, height=a4_h)
    ensure_font(summary_pg)

    y = 42.0
    summary_pg.insert_text((36, y), "製版データ 検査レポート", fontname=font_name, fontsize=16, color=(0.1, 0.1, 0.15))
    y += 24
    summary_pg.insert_text(
        (36, y),
        f"ファイル: {doc.source_name}   形式: {doc.source_format.upper()}   ページ数: {len(doc.pages)}",
        fontname=font_name,
        fontsize=9.5,
        color=(0.25, 0.25, 0.3),
    )
    y += 16
    inks_str = ", ".join(doc.inks.keys())
    summary_pg.insert_text((36, y), f"検出版: {inks_str}", fontname=font_name, fontsize=9, color=(0.25, 0.25, 0.3))
    y += 16
    if sim_params:
        cond_str = (
            f"印刷条件: 最小線幅 縦{sim_params.get('min_line_v_mm', '-')} / 横{sim_params.get('min_line_h_mm', '-')}mm"
            f"  |  最小抜き幅 縦{sim_params.get('min_knockout_v_mm', '-')} / 横{sim_params.get('min_knockout_h_mm', '-')}mm"
            f"  |  太り 縦{sim_params.get('gain_v_mm', '-')} / 横{sim_params.get('gain_h_mm', '-')}mm"
            f"  |  滲み {sim_params.get('bleed_strength', '-')}"
        )
        summary_pg.insert_text((36, y), cond_str, fontname=font_name, fontsize=8.5, color=(0.2, 0.25, 0.35))
        y += 15

    counts = {k: sum(1 for f in findings if f.severity == k) for k in ("NG", "WARN", "REVIEW", "INFO")}
    summary_pg.insert_text(
        (36, y),
        f"検出件数: 合計 {len(findings)} 件（NG: {counts['NG']} / 品質注意: {counts['WARN']}）",
        fontname=font_name,
        fontsize=10,
        color=(0.75, 0.12, 0.12) if counts["NG"] > 0 else (0.1, 0.4, 0.2),
    )
    y += 14
    summary_pg.draw_line((36, y), (a4_w - 36, y), color=(0.75, 0.78, 0.82), width=0.8)
    y += 18

    if not findings:
        summary_pg.insert_text((36, y), "指摘事項はありません。", fontname=font_name, fontsize=10, color=(0.2, 0.2, 0.2))
    else:
        cur_pg = summary_pg
        for idx, f in enumerate(findings, start=1):
            if y > a4_h - 60:
                cur_pg = out.new_page(width=a4_w, height=a4_h)
                ensure_font(cur_pg)
                y = 42.0
            col = _rgb_for_finding(f)
            # 番号バッジ
            cur_pg.draw_circle((44, y - 3), 7, color=col, fill=col)
            cur_pg.insert_text((40.5 if idx < 10 else 38.5, y), str(idx), fontname="helv", fontsize=7.5, color=(1, 1, 1))
            sev_lbl = SEV_JA.get(f.severity, f.severity)
            header = f"[{sev_lbl}] P{f.page + 1}  {f.title}"
            cur_pg.insert_text((58, y), header[:72], fontname=font_name, fontsize=9.5, color=(0.1, 0.1, 0.1))
            y += 13
            detail = f.reason
            if f.measured is not None and f.threshold is not None:
                detail += f"（実測 {f.measured:.2f}{f.unit or ''} / 基準 {f.threshold:.2f}{f.unit or ''}）"
            cur_pg.insert_text((58, y), detail[:88], fontname=font_name, fontsize=8, color=(0.35, 0.35, 0.4))
            y += 16

    # --- 2. 各ページの指摘オーバーレイ付きプレビュー ---
    for p in doc.pages:
        pw_pt = p.width_mm * MM_TO_PT
        ph_pt = p.height_mm * MM_TO_PT
        pg = out.new_page(width=pw_pt, height=ph_pt)
        ensure_font(pg)

        sep = (separations or {}).get(p.index)
        png_bytes = _page_preview_png(pdf_path, doc, p.index, sep=sep)
        pg.insert_image(pymupdf.Rect(0, 0, pw_pt, ph_pt), stream=png_bytes)

        for idx, f in enumerate(findings, start=1):
            if f.page != p.index:
                continue
            col = _rgb_for_finding(f)
            x0, y0, x1, y1 = [v * MM_TO_PT for v in f.bbox]
            rect = pymupdf.Rect(x0, y0, max(x0 + 2, x1), max(y0 + 2, y1))
            is_ko = f.check_id == "overprint_map" and f.extra.get("state") == "knockout"
            pg.draw_rect(
                rect,
                color=col,
                fill=col,
                fill_opacity=0.14,
                width=1.2,
                dashes="[3 2]" if is_ko else None,
            )
            pg.draw_circle((x0, y0), 5.5, color=col, fill=col)
            pg.insert_text((x0 - (2.2 if idx < 10 else 4.2), y0 + 2.5), str(idx), fontname="helv", fontsize=6.5, color=(1, 1, 1))
            if f.focus_point is not None:
                fx, fy = f.focus_point[0] * MM_TO_PT, f.focus_point[1] * MM_TO_PT
                pg.draw_circle((fx, fy), 3.0, color=(1.0, 0.09, 0.27), width=0.9)

    pdf_bytes = out.tobytes(deflate=True)
    out.close()
    return pdf_bytes
