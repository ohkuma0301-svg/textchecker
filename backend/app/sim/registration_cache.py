"""見当ズレ（版ズレ）シミュレーター専用キャッシュ（事前二値化タイル・接触シーム・ペア隣接グラフ・遅延タイルオーバーレイ LRU）。"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

import numpy as np


@dataclass
class RegistrationTileData:
    """1 タイル分の事前二値化済み見当ズレ検査データ（シフトごとに再二値化・シーム再計算しない）。"""

    crop_box: tuple[int, int, int, int]            # (cx0, cy0, cx1, cy1) inside padded tile
    height: int                                    # cy1 - cy0
    width: int                                     # cx1 - cx0
    u_before: np.ndarray                           # (height, width) uint8 0/255 union of pad_ink crops
    active_bbox: tuple[int, int, int, int] | None  # (ay0, ay1, ax0, ax1) tight non-zero bbox of u_before
    pad_ink: dict[str, np.ndarray]                 # plate -> uint8 0/255 (cov_pad >= REG_INK_THRESH)
    pad_any: dict[str, np.ndarray]                 # plate -> uint8 0/255 (cov_pad > REG_PAPER_THRESH; aliased when identical)
    # sorted (pa, pb) -> (seam_mask_crop_255, (sx0, sy0, sx1, sy1)) in tile-crop coordinates
    pair_seams: dict[tuple[str, str], tuple[np.ndarray, tuple[int, int, int, int]]]
    extracted_hint: frozenset[str]


@dataclass
class PairwiseTileGraph:
    """(page_idx, base_shape, pad_q) ごとに 1 回だけ計算する版ペア別隣接タイルグラフ。"""

    pair_tiles: dict[tuple[str, str], list[tuple[int, int]]]
    tile_present: dict[tuple[int, int], frozenset[str]]


@dataclass
class RegistrationAnalysisCacheEntry:
    page_idx: int
    overview_png: bytes
    tile_dims: dict[tuple[int, int], tuple[int, int]]  # (tx, ty) -> (th, tw)
    # (tx, ty) -> list of (ox0, oy0, mask_255_crop, severity_1_or_2) for lazy tile overlay synthesis
    tile_crops: dict[tuple[int, int], list[tuple[int, int, np.ndarray, int]]]
    tile_pngs: dict[tuple[int, int], bytes]


class RegistrationCache:
    """事前二値化タイル・ペア隣接グラフ・白フチオーバーレイのスレッドセーフ LRU キャッシュ。"""

    def __init__(
        self,
        max_raw_tiles: int = 320,
        max_overlays: int = 8,
        max_graphs: int = 16,
    ) -> None:
        self._max_raw = max(16, max_raw_tiles)
        self._max_overlays = max(2, max_overlays)
        self._max_graphs = max(2, max_graphs)
        # (page_idx, tx, ty, pad_mm_q, dpi_i) -> RegistrationTileData
        self._raw_tiles: OrderedDict[tuple, RegistrationTileData] = OrderedDict()
        # (page_idx, base_shape, pad_mm_q) -> PairwiseTileGraph
        self._pair_graphs: OrderedDict[tuple, PairwiseTileGraph] = OrderedDict()
        self._overlays: OrderedDict[str, RegistrationAnalysisCacheEntry] = OrderedDict()
        self._lock = threading.Lock()

    def clear(self) -> None:
        with self._lock:
            self._raw_tiles.clear()
            self._pair_graphs.clear()
            self._overlays.clear()

    def get_raw_tile(self, key: tuple) -> RegistrationTileData | None:
        with self._lock:
            v = self._raw_tiles.get(key)
            if v is not None:
                self._raw_tiles.move_to_end(key)
            return v

    def put_raw_tile(self, key: tuple, val: RegistrationTileData) -> None:
        with self._lock:
            self._raw_tiles[key] = val
            self._raw_tiles.move_to_end(key)
            while len(self._raw_tiles) > self._max_raw:
                self._raw_tiles.popitem(last=False)

    def get_pair_graph(self, key: tuple) -> PairwiseTileGraph | None:
        with self._lock:
            v = self._pair_graphs.get(key)
            if v is not None:
                self._pair_graphs.move_to_end(key)
            return v

    def put_pair_graph(self, key: tuple, val: PairwiseTileGraph) -> None:
        with self._lock:
            self._pair_graphs[key] = val
            self._pair_graphs.move_to_end(key)
            while len(self._pair_graphs) > self._max_graphs:
                self._pair_graphs.popitem(last=False)

    def put_overlay(self, key: str, entry: RegistrationAnalysisCacheEntry) -> None:
        with self._lock:
            self._overlays[key] = entry
            self._overlays.move_to_end(key)
            while len(self._overlays) > self._max_overlays:
                self._overlays.popitem(last=False)

    def get_overlay(self, key: str) -> RegistrationAnalysisCacheEntry | None:
        with self._lock:
            v = self._overlays.get(key)
            if v is not None:
                self._overlays.move_to_end(key)
            return v
