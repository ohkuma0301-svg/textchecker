"""Phase 0〜各フェーズで使うテスト用 PDF / AI / Esko PDF の生成ケース。"""

from __future__ import annotations

import json
from pathlib import Path

import pikepdf

from .pdfwriter import CMYK, DeviceN, DocBuilder, Spot


def generate_package_sample(out_dir: Path) -> tuple[Path, dict]:
    """総合パッケージ展開図サンプル（A5横 210x148mm）。

    - レイヤー: 背景 / 文字 / 特色（金）
    - 特色: PANTONE 871 C（金）, WHITE（白版）
    - 通常の和文・欧文、極小文字（字高NG）、小文字のみ欧文、記号・横棒、
      ノセあり／ノックアウトありの文字を混在させる。
    """
    doc = DocBuilder()
    p = doc.new_page(210.0, 148.0, bleed_mm=3.0)

    gold = Spot("PANTONE 871 C", 1.0, alt=(0.15, 0.30, 0.70, 0.20))
    white_spot = Spot("WHITE", 1.0, alt=(0.20, 0.0, 0.0, 0.0))
    combo = DeviceN(("Cyan", "PANTONE 871 C"), (0.5, 0.6), ((1, 0, 0, 0), (0.15, 0.30, 0.70, 0.20)))

    with p.layer("背景"):
        # ベース背景（薄いクリーム）
        p.rect(10, 10, 190, 128, CMYK(0.0, 0.05, 0.15, 0.0), label="bg_cream")
        # 濃い紺色の帯（白抜き文字・ノセ検証用）
        p.rect(15, 15, 180, 30, CMYK(0.9, 0.6, 0.0, 0.3), label="bg_navy")
        # 特色帯（金）
        p.rect(15, 100, 85, 28, gold, label="bg_gold")
        # DeviceN 帯
        p.rect(110, 100, 85, 28, combo, label="bg_devicen")
        # 白版エリア
        p.rect(15, 50, 85, 42, white_spot, label="bg_white_plate")

    with p.layer("文字"):
        # タイトル（白文字・ノックアウト = 正常）
        p.text_block(
            ["特選抹茶クッキー"],
            x=22,
            y=22,
            size_pt=18,
            color=CMYK(0, 0, 0, 0),
            overprint=False,
            label="title_white_ko",
        )
        # 白文字・ノセ（重大NGになり得るノセ確認用）
        p.text_block(
            ["期間限定・新発売"],
            x=120,
            y=25,
            size_pt=10,
            color=CMYK(0, 0, 0, 0),
            overprint=True,
            label="subtitle_white_op",
        )
        # 原材料表示（正常サイズ 6.5pt ≒ 2.29mm、K100 ノセ）
        p.text_block(
            [
                "名称：焼菓子",
                "原材料名：小麦粉（国内製造）、砂糖、バター、抹茶",
                "内容量：12個　賞味期限：枠外下部に記載",
            ],
            x=20,
            y=56,
            size_pt=6.5,
            color=CMYK(0, 0, 0, 1.0),
            overprint=True,
            label="ingredients_ok",
        )
        # 極小文字（3.5pt ≒ 1.23mm → 字高NG 1.5mm未満）
        p.text_block(
            [
                "※本品製造工場では卵・落花生を含む製品を生産しています。",
                "直射日光・高温多湿を避けて保存してください。",
            ],
            x=20,
            y=76,
            size_pt=3.5,
            color=CMYK(0, 0, 0, 1.0),
            overprint=False,
            label="small_note_ng",
        )
        # 欧文（大文字あり・正常 7pt）
        p.text_block(
            ["MATCHA COOKIES 120g", "NET WT. 4.2 OZ"],
            x=115,
            y=56,
            size_pt=7.0,
            color=CMYK(0, 0, 0, 1.0),
            overprint=True,
            label="latin_ok",
        )
        # 欧文（小文字のみ → 要目視 REVIEW）
        p.text_block(
            ["www.example.co.jp"],
            x=115,
            y=74,
            size_pt=5.5,
            color=CMYK(0, 0, 0, 1.0),
            overprint=True,
            label="latin_lower_only",
        )
        # 縦組み（和文・正常 8pt）
        p.text_block(
            ["京都宇治の香り"],
            x=185,
            y=54,
            size_pt=8.0,
            color=CMYK(0, 0, 0, 1.0),
            overprint=True,
            direction="v",
            label="vertical_ok",
        )
        # 金背景の上のK100ノセ文字
        p.text_block(
            ["宇治抹茶一〇〇％使用—極上仕立て"],
            x=20,
            y=108,
            size_pt=7.5,
            color=CMYK(0, 0, 0, 1.0),
            overprint=True,
            label="over_gold_op",
        )

    with p.layer("特色"):
        # 金の特色文字（ノセ）
        p.text_block(
            ["PREMIUM"],
            x=118,
            y=108,
            size_pt=12.0,
            color=gold,
            overprint=True,
            label="spot_gold_text",
        )

    pdf_path = out_dir / "sample_package.pdf"
    truth = doc.save(pdf_path, producer="Esko Normalizer 23.0", creator="PackEdge 23.0")
    truth_path = out_dir / "sample_package.truth.json"
    truth_path.write_text(json.dumps(truth, ensure_ascii=False, indent=2), encoding="utf-8")
    return pdf_path, truth


def generate_ai_without_pdf_compat(out_dir: Path) -> Path:
    """「PDF互換ファイルを作成」OFF の .ai を模したファイル。"""
    doc = DocBuilder()
    p = doc.new_page(210.0, 297.0)
    p.live_text(
        20,
        40,
        "This is an Adobe Illustrator File that was saved without PDF Content.",
        size_pt=12,
    )

    def page_hook(pdf: pikepdf.Pdf, page_dict: pikepdf.Dictionary):
        priv = pikepdf.Dictionary(AIPrivateData1=pdf.make_stream(b"%!PS-Adobe-3.0\n%%EOF\n"))
        page_dict.PieceInfo = pikepdf.Dictionary(
            Illustrator=pikepdf.Dictionary(LastModified=pikepdf.String("D:20260101000000Z"), Private=priv)
        )

    path = out_dir / "no_pdf_compat.ai"
    doc.save(path, producer="Adobe PDF library 17.00", creator="Adobe Illustrator 28.0", page_hook=page_hook)
    return path


def generate_ai_with_pdf_compat(out_dir: Path) -> Path:
    """PDF互換ありの .ai を模したファイル。"""
    doc = DocBuilder()
    p = doc.new_page(100.0, 80.0)
    p.rect(10, 10, 80, 60, CMYK(0.1, 0.0, 0.2, 0.0), label="bg")
    p.text_block(["テスト表示"], x=20, y=30, size_pt=10, color=CMYK(0, 0, 0, 1), overprint=True, label="ok")

    def page_hook(pdf: pikepdf.Pdf, page_dict: pikepdf.Dictionary):
        priv = pikepdf.Dictionary(AIPrivateData1=pdf.make_stream(b"%!PS-Adobe-3.0\n%%EOF\n"))
        page_dict.PieceInfo = pikepdf.Dictionary(
            Illustrator=pikepdf.Dictionary(LastModified=pikepdf.String("D:20260101000000Z"), Private=priv)
        )

    path = out_dir / "with_pdf_compat.ai"
    doc.save(path, producer="Adobe PDF library 17.00", creator="Adobe Illustrator 28.0", page_hook=page_hook)
    return path


def generate_all(out_dir: Path) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg, _ = generate_package_sample(out_dir)
    ai_no = generate_ai_without_pdf_compat(out_dir)
    ai_ok = generate_ai_with_pdf_compat(out_dir)
    return {
        "package_pdf": pkg,
        "ai_no_pdf": ai_no,
        "ai_with_pdf": ai_ok,
    }
