"""文脈校正（誤字脱字判定）用 LLM プロバイダの抽象インターフェース。

セキュリティ方針:
- 渡すデータは社内ローカル OCR で抽出した「テキスト文字列のみ」。
- 製版データの画像や PDF バイナリは一切外部へ送信しない。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class TypoIssue:
    block_index: int
    wrong_text: str
    suggestion: str
    reason: str
    severity: Literal["NG", "WARN"] = "NG"


class ProofreadProvider(ABC):
    name: str = "base"

    @abstractmethod
    def is_configured(self) -> bool:
        ...

    @abstractmethod
    def proofread_blocks(self, blocks: list[str]) -> list[TypoIssue]:
        """テキストブロックのリストを分析し、誤字・脱字・変換ミス・不自然な表記の指摘を返す。"""
        ...
