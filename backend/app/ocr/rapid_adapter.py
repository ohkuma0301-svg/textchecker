"""RapidOCR (ONNX Runtime / CPU) を使った日本語ローカル OCR アダプタ。

PP-OCR 日本語認識モデル（LangRec.JAPAN）をローカル ONNX Runtime で実行する。
1行単位で切り出した画像を認識するため、検出段（det）を省き認識段（rec）のみで高速・高精度に動作させる。
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .base import OcrAdapter


@lru_cache(maxsize=1)
def _build_engine():
    from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR

    # 日本語認識モデル（PP-OCRv4 JAPAN, ONNX Runtime CPU）
    return RapidOCR(
        params={
            "Global.use_det": False,
            "Global.use_cls": False,
            "Global.use_rec": True,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.JAPAN,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
        }
    )


class RapidOcrAdapter(OcrAdapter):
    name = "rapidocr_japan_ppocrv4"

    def __init__(self) -> None:
        self._engine = _build_engine()

    def recognize_line(self, image_bgr: np.ndarray) -> tuple[str, float]:
        res = self._engine(image_bgr, use_det=False, use_cls=False, use_rec=True)
        if res is None or not getattr(res, "txts", None):
            return "", 0.0
        txts = list(res.txts)
        scores = list(res.scores) if getattr(res, "scores", None) is not None else [1.0] * len(txts)
        text = "".join(str(t) for t in txts).strip()
        conf = float(sum(float(s) for s in scores) / max(len(scores), 1))
        return text, round(conf, 4)


def get_default_ocr() -> OcrAdapter:
    return RapidOcrAdapter()
