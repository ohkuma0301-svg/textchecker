"""Gemini API を使った日本語文脈校正プロバイダ（テキストのみ送信）。"""

from __future__ import annotations

import json
import os
import re
from typing import Any

import httpx

from .base import ProofreadProvider, TypoIssue

_SYSTEM_PROMPT = """あなたは印刷・パッケージ製版の専門校正者です。
入力として、製版データから OCR で抽出したテキストブロック一覧（JSON配列: [{index, text}]）を渡します。
各ブロックの日本語・英語の文脈や意味を分析し、以下の問題がある箇所だけを指摘してください：
- 明確な誤字・脱字（例：「賞味期眼」「直射日公」「原材料名：小麦紛」）
- 変換ミス（例：「高音多湿」「枠外下部に記裁」）
- 意味が通らない不自然な表記・助詞の抜け

注意事項：
- パッケージ表示特有の体言止め・略記（例：「内容量：12個」「NET WT. 4.2 OZ」）は正常なので指摘しないでください。
- 問題がないブロックは出力しないでください。
- 出力は必ず以下の JSON 配列のみとしてください（マークダウン記号は不要）：
[
  {
    "block_index": 0,
    "wrong_text": "該当箇所の原文抜粋",
    "suggestion": "修正候補",
    "reason": "簡潔な指摘理由（日本語）",
    "severity": "NG または WARN"
  }
]
問題が 0 件の場合は空配列 [] を返してください。
"""


def parse_gemini_issues(raw_text: str) -> list[TypoIssue]:
    """Gemini のレスポンス文字列（JSON またはコードフェンス付き JSON）を TypoIssue リストへ変換する。"""
    s = raw_text.strip()
    m = re.search(r"```(?:json)?\s*(\[[\s\S]*?\])\s*```", s)
    if m:
        s = m.group(1)
    try:
        data = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(data, list):
        return []

    issues: list[TypoIssue] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        try:
            bidx = int(item["block_index"])
            wrong = str(item.get("wrong_text", "")).strip()
            sugg = str(item.get("suggestion", "")).strip()
            reason = str(item.get("reason", "")).strip()
            sev_raw = str(item.get("severity", "NG")).upper()
            sev = "WARN" if sev_raw == "WARN" else "NG"
            if wrong and reason:
                issues.append(TypoIssue(bidx, wrong, sugg, reason, sev))  # type: ignore[arg-type]
        except (KeyError, ValueError, TypeError):
            continue
    return issues


class GeminiProofreadProvider(ProofreadProvider):
    name = "gemini"

    def __init__(self, api_key: str | None = None, model: str | None = None, timeout_sec: float = 30.0) -> None:
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
        self._model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        self._timeout = timeout_sec

    def is_configured(self) -> bool:
        return bool(self._api_key)

    def proofread_blocks(self, blocks: list[str]) -> list[TypoIssue]:
        if not self._api_key or not blocks:
            return []

        payload_blocks = [{"index": i, "text": txt} for i, txt in enumerate(blocks)]
        # AQ. で始まるキーは Vertex AI Express Mode、AIza で始まるキーは Google AI Studio へ自動切替
        if self._api_key.startswith("AQ."):
            url = (
                f"https://aiplatform.googleapis.com/v1/publishers/google/models/"
                f"{self._model}:generateContent"
            )
        else:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{self._model}:generateContent"
            )
        headers = {"x-goog-api-key": self._api_key}
        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": json.dumps(payload_blocks, ensure_ascii=False)}],
                }
            ],
            "generationConfig": {
                "temperature": 0.1,
                "responseMimeType": "application/json",
            },
        }
        with httpx.Client(timeout=self._timeout) as client:
            resp = client.post(url, headers=headers, json=body)
            resp.raise_for_status()
            res_json = resp.json()

        candidates = res_json.get("candidates") or []
        if not candidates:
            return []
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(str(p.get("text", "")) for p in parts)
        return parse_gemini_issues(text)
