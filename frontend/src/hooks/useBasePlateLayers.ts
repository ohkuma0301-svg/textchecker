import { useEffect, useState } from "react";
import { buildPlateLayerUrl } from "../api";
import type { PlateLayerPair } from "../components/PreviewCanvas";
import type { JobSummary } from "../types";
import { createPlatePairFromPngBytes, isWhiteLikeInk } from "../utils/platePng";

/**
 * 各版の元画像 PNG を 1 回だけ取得し、PLTE 差し替え（0.01ms）で
 * カラー / モノクロ双方の Blob URL ペアを生成・自動解放するフック。
 * - HTTP 通信を半分（例: 14回 -> 7回）に削減
 * - M キーによるカラー⇔モノクロ切替を完全 0ms 化
 * - ページ切替 / ジョブ切替 / アンマウント時に全 ObjectURL を確実に revoke
 */
export function useBasePlateLayers(job: JobSummary | null, pageIdx: number): PlateLayerPair[] {
  const [layers, setLayers] = useState<PlateLayerPair[]>([]);

  useEffect(() => {
    if (!job || job.inks.length === 0) {
      setLayers([]);
      return;
    }

    const ac = new AbortController();
    let cancelled = false;
    const createdUrls: string[] = [];

    const revokeAll = () => {
      for (const u of createdUrls) {
        try {
          URL.revokeObjectURL(u);
        } catch {
          // ignore
        }
      }
      createdUrls.length = 0;
    };

    const loadAll = async () => {
      try {
        const pairs = await Promise.all(
          job.inks.map(async (ink): Promise<PlateLayerPair> => {
            const isWhite = isWhiteLikeInk(ink);
            const url = buildPlateLayerUrl(job.job_id, pageIdx, ink.name, isWhite);
            const res = await fetch(url, { signal: ac.signal });
            if (!res.ok) {
              throw new Error(`plate-layer failed: ${ink.name} (${res.status})`);
            }
            const buf = await res.arrayBuffer();
            const pair = createPlatePairFromPngBytes(buf, isWhite);
            createdUrls.push(...pair.createdUrls);
            return {
              name: ink.name,
              colorUrl: pair.colorUrl,
              monoUrl: pair.monoUrl,
            };
          })
        );
        if (cancelled) {
          revokeAll();
          return;
        }
        setLayers(pairs);
      } catch (e) {
        revokeAll();
        if (!cancelled && !(e instanceof DOMException && e.name === "AbortError")) {
          // フォールバック: 取得エラー時は空配列のまま（次回リロードで再試行）
          setLayers([]);
        }
      }
    };

    void loadAll();

    return () => {
      cancelled = true;
      ac.abort();
      revokeAll();
    };
  }, [job, pageIdx]);

  return layers;
}
