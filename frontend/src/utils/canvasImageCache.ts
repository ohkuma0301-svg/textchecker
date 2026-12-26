/**
 * HTML5 Canvas 2D コンポジタ用の軽量 Image キャッシュ。
 * - Blob URL / API URL を非同期デコード (`decoding="async"`) し、ロード完了時に描画コールバックを呼ぶ。
 * - 未使用 URL の自動プルーニングにより、Blob 破棄後のメモリリークを防ぐ。
 */

interface CacheEntry {
  img: HTMLImageElement;
  ready: boolean;
  failed: boolean;
  lastUsed: number;
}

export class CanvasImageCache {
  private map = new Map<string, CacheEntry>();
  private onImageReady: () => void;
  private maxEntries: number;

  constructor(onImageReady: () => void, maxEntries = 900) {
    this.onImageReady = onImageReady;
    this.maxEntries = maxEntries;
  }

  /**
   * 画像がデコード済みなら HTMLImageElement を返し、未ロードなら読み込みを開始して null を返す。
   */
  get(url: string | undefined | null): HTMLImageElement | null {
    if (!url) return null;
    const now = performance.now();
    const existing = this.map.get(url);
    if (existing) {
      existing.lastUsed = now;
      if (existing.ready && existing.img.complete && existing.img.naturalWidth > 0) {
        return existing.img;
      }
      return null;
    }

    const img = new Image();
    img.decoding = "async";
    const entry: CacheEntry = { img, ready: false, failed: false, lastUsed: now };
    this.map.set(url, entry);

    img.onload = () => {
      if (this.map.get(url) !== entry) return;
      entry.ready = true;
      this.onImageReady();
    };
    img.onerror = () => {
      if (this.map.get(url) !== entry) return;
      entry.failed = true;
    };
    img.src = url;

    if (this.map.size > this.maxEntries) {
      this.evictOldest();
    }
    return null;
  }

  /** 現在アクティブでない古い URL を除去してメモリを抑える。 */
  pruneExcept(activeUrls: Set<string>): void {
    if (this.map.size <= 160) return;
    for (const key of this.map.keys()) {
      if (!activeUrls.has(key)) {
        this.map.delete(key);
      }
    }
  }

  clear(): void {
    this.map.clear();
  }

  private evictOldest(): void {
    const entries = Array.from(this.map.entries()).sort((a, b) => a[1].lastUsed - b[1].lastUsed);
    const dropCount = Math.max(1, this.map.size - Math.floor(this.maxEntries * 0.75));
    for (let i = 0; i < dropCount && i < entries.length; i++) {
      this.map.delete(entries[i][0]);
    }
  }
}
