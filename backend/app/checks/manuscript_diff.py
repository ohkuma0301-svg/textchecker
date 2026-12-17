"""チェック⑥: 元原稿とのテキスト照合（差分検版）。

確定仕様:
- 改行・空白・スペースは無視する
- 全角／半角の違いは無視（同一文字扱い）だが、「表記の違い」として低優先度（INFO）で別表示
- 旧字体・異体字（例: 髙/高, 﨑/崎, 邊/辺, 澤/沢 等）は厳密比較し、
  OCR 誤認識の可能性を考慮して「要確認（REVIEW）」として指摘
- 製版データ内の配置順が原稿と異なっていても、ブロック単位で原稿の対応区間を自動マッチング
- 抜け・追加・文字変化を検出（NG）
"""

from __future__ import annotations

import difflib
import unicodedata
from dataclasses import dataclass

from ..model import BBox, DocumentModel, Finding
from ..ocr import OcrAdapter, get_default_ocr
from ..text_layout import TextLine, extract_text_lines
from .base import CheckContext, CheckPlugin

# よく使われる旧字体・異体字グループ（同一グループ内の置換は「異体字・要確認 REVIEW」とする）
_VARIANT_GROUPS: tuple[str, ...] = (
    "高髙",
    "崎﨑",
    "辺邊邉",
    "斎齋斉齊",
    "沢澤",
    "桜櫻",
    "国國",
    "学學",
    "広廣",
    "浜濱濵",
    "島嶋嶌",
    "辻辶",
    "吉𠮷",
    "塚塚",
    "渡邊",
    "栄榮",
    "関關",
    "塩鹽",
    "麦麥",
    "麺麵",
    "菓菓",
    "焼燒",
    "黒黑",
    "黄黃",
    "緑綠",
    "青靑",
    "蔵藏",
    "満滿",
    "発發",
    "売賣",
    "製製",
    "総總",
    "絵繪",
    "円圓",
    "万萬",
    "壱壹",
    "弐貳",
    "参參",
    "龍竜",
    "鉄鐵",
    "鉱鑛",
    "宝寶",
    "豊豐",
    "薬藥",
    "蔵藏",
    "気氣",
    "亜亞",
    "悪惡",
    "圧壓",
    "囲圍",
    "医醫",
    "為爲",
    "壱壹",
    "栄榮",
    "衛衞",
    "駅驛",
    "閲閱",
    "応應",
    "価價",
    "会會",
    "絵繪",
    "楽樂",
    "勧勸",
    "観觀",
    "帰歸",
    "旧舊",
    "拠據",
    "挙擧",
    "峡峽",
    "狭狹",
    "経經",
    "継繼",
    "欠缺",
    "研硏",
    "県縣",
    "検檢",
    "権權",
    "献獻",
    "険險",
    "顕顯",
    "験驗",
    "厳嚴",
    "効效",
    "号號",
    "済濟",
    "砕碎",
    "剤劑",
    "桜櫻",
    "殺殺",
    "雑雜",
    "参參",
    "惨慘",
    "桟棧",
    "蚕蠶",
    "賛贊",
    "残殘",
    "糸絲",
    "歯齒",
    "児兒",
    "辞辭",
    "湿濕",
    "実實",
    "写寫",
    "社社",
    "者者",
    "釈釋",
    "寿壽",
    "収收",
    "従從",
    "渋澁",
    "獣獸",
    "縦縱",
    "祝祝",
    "粛肅",
    "処處",
    "暑暑",
    "緒緖",
    "諸諸",
    "叙敍",
    "奨奬",
    "将將",
    "焼燒",
    "称稱",
    "証證",
    "乗乘",
    "剰剩",
    "壌壤",
    "嬢孃",
    "条條",
    "浄淨",
    "状狀",
    "畳疊",
    "譲讓",
    "醸釀",
    "嘱囑",
    "触觸",
    "寝寢",
    "慎愼",
    "晋晉",
    "真眞",
    "尽盡",
    "図圖",
    "粋粹",
    "酔醉",
    "穂穗",
    "随隨",
    "髄髓",
    "数數",
    "枢樞",
    "瀬瀨",
    "声聲",
    "静靜",
    "斉齊",
    "摂攝",
    "窃竊",
    "専專",
    "戦戰",
    "浅淺",
    "潜潛",
    "繊纖",
    "践踐",
    "銭錢",
    "禅禪",
    "曽曾",
    "祖祖",
    "双雙",
    "壮壯",
    "争爭",
    "荘莊",
    "捜搜",
    "挿插",
    "巣巢",
    "総總",
    "聡聰",
    "荘莊",
    "装裝",
    "騒騷",
    "増增",
    "憎憎",
    "蔵藏",
    "贈贈",
    "臓臟",
    "即卽",
    "属屬",
    "続續",
    "堕墮",
    "体體",
    "対對",
    "帯帶",
    "滞滯",
    "台臺",
    "滝瀧",
    "択擇",
    "沢澤",
    "単單",
    "担擔",
    "胆膽",
    "団團",
    "弾彈",
    "断斷",
    "痴癡",
    "遅遲",
    "昼晝",
    "虫蟲",
    "鋳鑄",
    "著著",
    "庁廳",
    "徴徵",
    "聴聽",
    "懲懲",
    "勅敕",
    "鎮鎭",
    "塚塚",
    "逓遞",
    "鉄鐵",
    "転轉",
    "点點",
    "伝傳",
    "都都",
    "党黨",
    "盗盜",
    "灯燈",
    "当當",
    "闘鬪",
    "徳德",
    "独獨",
    "読讀",
    "突突",
    "届屆",
    "難難",
    "弐貳",
    "悩惱",
    "脳腦",
    "覇霸",
    "拝拜",
    "廃廢",
    "売賣",
    "梅梅",
    "麦麥",
    "発發",
    "髪髮",
    "抜拔",
    "繁繁",
    "晩晚",
    "蛮蠻",
    "卑卑",
    "秘祕",
    "碑碑",
    "浜濱",
    "賓賓",
    "頻頻",
    "敏敏",
    "瓶甁",
    "侮侮",
    "福福",
    "払拂",
    "仏佛",
    "併倂",
    "並竝",
    "塀塀",
    "辺邊",
    "変變",
    "勉勉",
    "歩步",
    "宝寶",
    "豊豐",
    "褒襃",
    "墨墨",
    "翻飜",
    "毎每",
    "万萬",
    "満滿",
    "免免",
    "麺麵",
    "黙默",
    "餅餠",
    "戻戾",
    "弥彌",
    "薬藥",
    "訳譯",
    "薮藪",
    "予豫",
    "余餘",
    "与與",
    "誉譽",
    "揺搖",
    "様樣",
    "謡謠",
    "来來",
    "頼賴",
    "乱亂",
    "欄欄",
    "覧覽",
    "略畧",
    "隆隆",
    "竜龍",
    "虜虜",
    "両兩",
    "猟獵",
    "緑綠",
    "涙淚",
    "塁壘",
    "類類",
    "励勵",
    "礼禮",
    "隷隸",
    "霊靈",
    "齢齡",
    "暦曆",
    "歴歷",
    "恋戀",
    "練練",
    "錬鍊",
    "炉爐",
    "労勞",
    "廊廊",
    "朗朗",
    "楼樓",
    "郎郞",
    "録錄",
    "湾灣",
)


def _build_variant_map() -> dict[str, set[str]]:
    mp: dict[str, set[str]] = {}
    for grp in _VARIANT_GROUPS:
        chars = set(grp)
        for ch in chars:
            mp.setdefault(ch, set()).update(chars)
    return mp


_VARIANT_MAP = _build_variant_map()


def is_variant_pair(a: str, b: str) -> bool:
    """同じ長さの文字列 a, b が旧字体・異体字の違いだけかどうかを判定する。"""
    if len(a) != len(b) or not a:
        return False
    has_variant = False
    for ca, cb in zip(a, b):
        if ca == cb:
            continue
        if cb in _VARIANT_MAP.get(ca, ()):
            has_variant = True
        else:
            return False
    return has_variant


def strip_whitespace(s: str) -> str:
    return "".join(ch for ch in s if not ch.isspace())


def fold_width(s: str) -> str:
    """全角／半角を揃える（旧字体・異体字は変えない）。"""
    out: list[str] = []
    for ch in s:
        if ch.isspace():
            continue
        # ASCII 相当の全角英数記号のみ半角へ寄せる（漢字の互換分解で旧字体が消えないようにする！）
        cp = ord(ch)
        if 0xFF01 <= cp <= 0xFF5E:
            out.append(chr(cp - 0xFEE0))
        elif ch == "　":
            continue
        else:
            out.append(ch)
    return "".join(out)


@dataclass
class TextBlock:
    page: int
    lines: list[TextLine]
    bbox: BBox
    raw_text: str


def _bbox_union(a: BBox, b: BBox) -> BBox:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _group_lines_into_blocks(lines: list[TextLine]) -> list[TextBlock]:
    """近接する同方向・同サイズ帯の行をテキストブロック（段落）にまとめる。"""
    valid = [ln for ln in lines if ln.ocr_text and strip_whitespace(ln.ocr_text)]
    if not valid:
        return []

    used = [False] * len(valid)
    blocks: list[TextBlock] = []

    for i, base in enumerate(valid):
        if used[i]:
            continue
        used[i] = True
        grp = [base]
        if base.direction == "h":
            # 横組み: すぐ下の近接行（左端が近く、行間が文字高さの 2.2 倍以内）を連結
            changed = True
            while changed:
                changed = False
                last = grp[-1]
                lh = max(last.bbox[3] - last.bbox[1], 1.0)
                for j, cand in enumerate(valid):
                    if used[j] or cand.page != last.page or cand.direction != "h":
                        continue
                    ch = max(cand.bbox[3] - cand.bbox[1], 1.0)
                    # サイズ差が大きすぎる行（見出しと本文など）は別ブロック
                    if max(lh, ch) / min(lh, ch) > 1.6:
                        continue
                    gap_y = cand.bbox[1] - last.bbox[3]
                    # 水平方向に重なりがある、または左端が近い
                    ov_x = min(last.bbox[2], cand.bbox[2]) - max(last.bbox[0], cand.bbox[0])
                    if -lh * 0.2 <= gap_y <= lh * 2.2 and (ov_x > 0 or abs(cand.bbox[0] - last.bbox[0]) <= lh * 2.0):
                        used[j] = True
                        grp.append(cand)
                        changed = True
                        break

        bb = grp[0].bbox
        for ln in grp[1:]:
            bb = _bbox_union(bb, ln.bbox)
        raw = "\n".join(ln.ocr_text or "" for ln in grp)
        blocks.append(TextBlock(page=base.page, lines=grp, bbox=bb, raw_text=raw))

    return blocks


def _find_best_manuscript_span(
    block_folded: str,
    ms_folded: str,
    used_mask: list[bool],
) -> tuple[int, int, float]:
    """原稿テキスト（空白除去・全角半角統一済み）の中から block_folded に最も一致する区間 (start, end, ratio) を探す。"""
    blen = len(block_folded)
    mlen = len(ms_folded)
    if blen == 0 or mlen == 0:
        return 0, 0, 0.0

    # 1) 完全一致があれば即採用（未使用領域を優先）
    pos = 0
    while True:
        idx = ms_folded.find(block_folded, pos)
        if idx == -1:
            break
        if not any(used_mask[idx : idx + blen]):
            return idx, idx + blen, 1.0
        pos = idx + 1

    # 2) 最長共通部分列のアンカーから候補ウィンドウを絞って SequenceMatcher で最適化
    best_score = 0.0
    best_span = (0, 0)

    # 3-gram インデックスで候補開始位置を高速列挙
    k = min(3, blen)
    anchor_positions: set[int] = set()
    for bi in range(0, blen - k + 1):
        gram = block_folded[bi : bi + k]
        start = 0
        while True:
            hit = ms_folded.find(gram, start)
            if hit == -1:
                break
            est_start = max(0, hit - bi)
            anchor_positions.add(est_start)
            start = hit + 1

    if not anchor_positions:
        # 短い語や差分が大きい場合は全位置を粗くスキャン
        step = max(1, blen // 4)
        anchor_positions = set(range(0, max(1, mlen - blen + 1), step))

    for st in sorted(anchor_positions):
        # 原稿側の抜粋ウィンドウ（少し余裕を持って切り出し、SequenceMatcher で正確な開始・終了を求める）
        margin = max(4, blen // 3)
        w_start = max(0, st - margin)
        w_end = min(mlen, st + blen + margin)
        sub = ms_folded[w_start:w_end]
        sm = difflib.SequenceMatcher(None, sub, block_folded, autojunk=False)
        blocks_m = [b for b in sm.get_matching_blocks() if b.size > 0]
        if not blocks_m:
            continue
        first_m = blocks_m[0]
        last_m = blocks_m[-1]
        # ブロックの前後にある未マッチ分だけ原稿側も拡張
        span_start = max(w_start, w_start + first_m.a - first_m.b)
        span_end = min(w_end, w_start + last_m.a + last_m.size + (blen - (last_m.b + last_m.size)))
        if span_end <= span_start:
            continue
        cand = ms_folded[span_start:span_end]
        ratio = difflib.SequenceMatcher(None, cand, block_folded, autojunk=False).ratio()
        # 未使用領域ボーナス
        overlap_used = sum(1 for u in used_mask[span_start:span_end] if u) / max(1, span_end - span_start)
        adj_score = ratio - overlap_used * 0.25
        if adj_score > best_score:
            best_score = adj_score
            best_span = (span_start, span_end)

    return best_span[0], best_span[1], best_score


class ManuscriptDiffCheck(CheckPlugin):
    id = "manuscript_diff"
    name = "元原稿とのテキスト照合"
    category = "manuscript_diff"
    color = "#43a047"
    description = "改行・空白を無視し、ブロック自動対応付けで原稿差分（抜け・追加・変化・異体字・全角半角）を検出"
    implemented = True
    phase = 6

    def __init__(self, ocr_adapter: OcrAdapter | None = None) -> None:
        self._ocr = ocr_adapter

    def _get_ocr(self, ctx: CheckContext) -> OcrAdapter:
        if "ocr_adapter" in ctx.shared:
            return ctx.shared["ocr_adapter"]
        if self._ocr is not None:
            return self._ocr
        return get_default_ocr()

    def run(self, doc: DocumentModel, ctx: CheckContext) -> list[Finding]:
        manuscript_raw = (ctx.manuscript_text or "").strip()
        if not manuscript_raw:
            return []

        ctx.check_cancelled()
        lines: list[TextLine] = ctx.shared.get("text_lines")
        if lines is None:
            lines = extract_text_lines(doc)
            ctx.shared["text_lines"] = lines

        # まだ OCR されていない行があればローカル OCR を実行
        if any(ln.ocr_text is None for ln in lines):
            ctx.check_cancelled()
            ocr = self._get_ocr(ctx)
            ocr.recognize_document(doc, lines)
            ctx.check_cancelled()

        blocks = _group_lines_into_blocks(lines)
        ms_stripped = strip_whitespace(manuscript_raw)
        ms_folded = fold_width(ms_stripped)
        if not ms_folded:
            return []

        used_mask = [False] * len(ms_folded)
        findings: list[Finding] = []

        # 長いブロックから順にマッチングすると位置合わせ精度が安定する
        block_order = sorted(range(len(blocks)), key=lambda i: len(fold_width(blocks[i].raw_text)), reverse=True)

        for bi in block_order:
            blk = blocks[bi]
            blk_stripped = strip_whitespace(blk.raw_text)
            blk_folded = fold_width(blk_stripped)
            if not blk_folded:
                continue

            st, ed, score = _find_best_manuscript_span(blk_folded, ms_folded, used_mask)
            obj_ids = [oid for ln in blk.lines for g in ln.glyphs for oid in g.object_ids]

            if score < 0.45 or ed <= st:
                # 原稿に存在しない追加テキスト
                findings.append(
                    Finding(
                        check_id=self.id,
                        category=self.category,
                        severity="NG",
                        page=blk.page,
                        bbox=blk.bbox,
                        title="原稿にないテキストの追加",
                        reason=f"製版データ側の「{blk_stripped}」に対応する記述が元原稿に見つかりません。",
                        measured=None,
                        threshold=None,
                        unit=None,
                        related_object_ids=obj_ids,
                        extra={
                            "diff_kind": "extra",
                            "expected_text": "",
                            "actual_text": blk_stripped,
                            "similarity": round(score, 3),
                        },
                    )
                )
                continue

            for k in range(st, ed):
                used_mask[k] = True

            ms_seg_folded = ms_folded[st:ed]
            ms_seg_orig = ms_stripped[st:ed]

            # 1) 全角/半角を揃えた上で厳密比較（抜け・追加・変化・異体字）
            sm = difflib.SequenceMatcher(None, ms_seg_folded, blk_folded, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    # 全角/半角の表記違いチェック（低優先度 INFO）
                    orig_ms = ms_seg_orig[i1:i2]
                    orig_blk = blk_stripped[j1:j2]
                    if orig_ms != orig_blk:
                        findings.append(
                            Finding(
                                check_id=self.id,
                                category=self.category,
                                severity="INFO",
                                page=blk.page,
                                bbox=blk.bbox,
                                title=f"全角・半角の表記違い（原稿: {orig_ms} → 製版: {orig_blk}）",
                                reason="文字内容は一致していますが、全角・半角の表記が元原稿と異なります。",
                                measured=None,
                                threshold=None,
                                unit=None,
                                related_object_ids=obj_ids,
                                extra={
                                    "diff_kind": "width_style",
                                    "expected_text": orig_ms,
                                    "actual_text": orig_blk,
                                },
                            )
                        )
                    continue

                exp = ms_seg_orig[i1:i2]
                act = blk_stripped[j1:j2]
                if tag == "replace" and is_variant_pair(exp, act):
                    # 仕様: 旧字体・異体字は OCR 誤認識も考慮して「要確認（REVIEW）」
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="REVIEW",
                            page=blk.page,
                            bbox=blk.bbox,
                            title=f"旧字体・異体字の差分（要確認: 原稿「{exp}」≠ 製版「{act}」）",
                            reason="旧字体・異体字の差異を検出しました。OCR 誤認識の可能性もあるため、拡大表示と原稿文字を見比べて確認してください。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=obj_ids,
                            extra={
                                "diff_kind": "variant",
                                "expected_text": exp,
                                "actual_text": act,
                            },
                        )
                    )
                elif tag == "delete":
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="NG",
                            page=blk.page,
                            bbox=blk.bbox,
                            title=f"原稿文字の抜け（欠落: 「{exp}」）",
                            reason=f"元原稿にある「{exp}」が製版データ側で抜けています。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=obj_ids,
                            extra={
                                "diff_kind": "missing",
                                "expected_text": exp,
                                "actual_text": "",
                            },
                        )
                    )
                elif tag == "insert":
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="NG",
                            page=blk.page,
                            bbox=blk.bbox,
                            title=f"不要文字の追加（余剰: 「{act}」）",
                            reason=f"元原稿にない「{act}」が製版データ側に追加されています。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=obj_ids,
                            extra={
                                "diff_kind": "extra",
                                "expected_text": "",
                                "actual_text": act,
                            },
                        )
                    )
                elif tag == "replace":
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="NG",
                            page=blk.page,
                            bbox=blk.bbox,
                            title=f"文字の相違（原稿「{exp}」→ 製版「{act}」）",
                            reason=f"元原稿の「{exp}」が製版データ側では「{act}」になっています。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=obj_ids,
                            extra={
                                "diff_kind": "replace",
                                "expected_text": exp,
                                "actual_text": act,
                            },
                        )
                    )

        # 2) 原稿側でどのブロックにも全く対応付かなかった未照合箇所（本文のごっそり抜け）を検出
        i = 0
        page0_w = doc.pages[0].width_mm if doc.pages else 100.0
        while i < len(used_mask):
            if not used_mask[i]:
                j = i
                while j < len(used_mask) and not used_mask[j]:
                    j += 1
                missing_seg = ms_stripped[i:j]
                if len(missing_seg) >= 2:
                    findings.append(
                        Finding(
                            check_id=self.id,
                            category=self.category,
                            severity="NG",
                            page=0,
                            bbox=(2.0, 2.0, min(page0_w - 2.0, 40.0), 10.0),
                            title=f"元原稿の未配置（抜け: 「{missing_seg[:20]}{'…' if len(missing_seg) > 20 else ''}」）",
                            reason=f"元原稿の「{missing_seg}」が製版データ上のどこにも見つかりませんでした。",
                            measured=None,
                            threshold=None,
                            unit=None,
                            related_object_ids=[],
                            extra={
                                "diff_kind": "missing_block",
                                "expected_text": missing_seg,
                                "actual_text": "",
                            },
                        )
                    )
                i = j
            else:
                i += 1

        return findings
