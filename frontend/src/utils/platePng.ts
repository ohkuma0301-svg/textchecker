/**
 * 8-bit インデックスカラー PNG (color_type=3, 768byte PLTE) から
 * 0.01ms でビット完全一致のモノクロ版 Blob URL を生成するユーティリティ。
 *
 * サーバーは `mono=false` 時に生網% (0..255) を IDAT に格納し、色変換テーブルだけを
 * 768byte の PLTE チャンクに載せて返す。ブラウザ側で PLTE チャンクのみをモノクロ LUT
 * (255..20) に差し替えて CRC32 を再計算することで、PNG デコード・Canvas 描画・サーバー通信
 * すべてゼロでカラー⇔モノクロ 0ms 切替を実現する。
 */

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n += 1) {
    let c = n;
    for (let k = 0; k < 8; k += 1) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array, start: number, length: number): number {
  let c = 0xffffffff;
  const end = start + length;
  for (let i = start; i < end; i += 1) {
    c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

// サーバー側 `make_plate_lut((0,0,0), mono=True)` と 100% 同一の 768byte パレット + CRC32
const MONO_PLTE_DATA = (() => {
  const plte = new Uint8Array(768);
  for (let i = 0; i < 256; i += 1) {
    const g = Math.max(0, Math.min(255, Math.trunc(255.0 - (i / 255.0) * 235.0)));
    plte[i * 3] = g;
    plte[i * 3 + 1] = g;
    plte[i * 3 + 2] = g;
  }
  return plte;
})();

const MONO_PLTE_CRC = (() => {
  const chunk = new Uint8Array(4 + 768);
  chunk[0] = 0x50; // 'P'
  chunk[1] = 0x4c; // 'L'
  chunk[2] = 0x54; // 'T'
  chunk[3] = 0x45; // 'E'
  chunk.set(MONO_PLTE_DATA, 4);
  return crc32(chunk, 0, chunk.length);
})();

// 1-bit 2値版向けモノクロ 6byte パレット ([255,255,255, 20,20,20]) + CRC32
const MONO_1BIT_PLTE_DATA = new Uint8Array([255, 255, 255, 20, 20, 20]);
const MONO_1BIT_PLTE_CRC = (() => {
  const chunk = new Uint8Array(4 + 6);
  chunk[0] = 0x50;
  chunk[1] = 0x4c;
  chunk[2] = 0x54;
  chunk[3] = 0x45;
  chunk.set(MONO_1BIT_PLTE_DATA, 4);
  return crc32(chunk, 0, chunk.length);
})();

function readUint32BE(buf: Uint8Array, off: number): number {
  return (
    ((buf[off] << 24) | (buf[off + 1] << 16) | (buf[off + 2] << 8) | buf[off + 3]) >>> 0
  );
}

function writeUint32BE(buf: Uint8Array, off: number, val: number): void {
  buf[off] = (val >>> 24) & 0xff;
  buf[off + 1] = (val >>> 16) & 0xff;
  buf[off + 2] = (val >>> 8) & 0xff;
  buf[off + 3] = val & 0xff;
}

/**
 * サーバーから取得した単版 PNG バイト列から `(colorUrl, monoUrl)` ペアを即座に生成する。
 * - `color_type=3, bit_depth=8` (768byte PLTE) または `bit_depth=1` (6byte PLTE) なら PLTE 差し替えでモノクロ版を 0.01ms 生成。
 * - `color_type=0` (白紙/無地) なら同一 Blob URL を共有（メモリ節約）。
 */
export function createPlatePairFromPngBytes(
  rawBytes: ArrayBuffer,
  isWhiteInk: boolean
): { colorUrl: string; monoUrl: string; createdUrls: string[] } {
  const src = new Uint8Array(rawBytes);
  const baseUrl = URL.createObjectURL(new Blob([src], { type: "image/png" }));

  // 白版はサーバーから mono=true (color_type=0) を取得しているためそのまま monoUrl とし、カラー時は描画不要
  if (isWhiteInk) {
    return { colorUrl: "", monoUrl: baseUrl, createdUrls: [baseUrl] };
  }

  // PNG シグネチャ(8) + IHDR(25) = 33 バイト目から PLTE チャンクを確認
  if (src.length >= 33 + 12 + 6 && src[25] === 3) {
    const bitDepth = src[24];
    let off = 8;
    while (off + 12 <= src.length) {
      const len = readUint32BE(src, off);
      const isPlte =
        src[off + 4] === 0x50 &&
        src[off + 5] === 0x4c &&
        src[off + 6] === 0x54 &&
        src[off + 7] === 0x45;
      if (isPlte && bitDepth === 1 && len === 6 && off + 12 + 6 <= src.length) {
        const monoCopy = new Uint8Array(src);
        monoCopy.set(MONO_1BIT_PLTE_DATA, off + 8);
        writeUint32BE(monoCopy, off + 8 + 6, MONO_1BIT_PLTE_CRC);
        const monoUrl = URL.createObjectURL(new Blob([monoCopy], { type: "image/png" }));
        return { colorUrl: baseUrl, monoUrl, createdUrls: [baseUrl, monoUrl] };
      }
      if (isPlte && len === 768 && off + 12 + 768 <= src.length) {
        const monoCopy = new Uint8Array(src);
        monoCopy.set(MONO_PLTE_DATA, off + 8);
        writeUint32BE(monoCopy, off + 8 + 768, MONO_PLTE_CRC);
        const monoUrl = URL.createObjectURL(new Blob([monoCopy], { type: "image/png" }));
        return { colorUrl: baseUrl, monoUrl, createdUrls: [baseUrl, monoUrl] };
      }
      off += 12 + len;
    }
  }

  // 無地白紙 (color_type=0) 等はカラー・モノクロ同一なので共有
  return { colorUrl: baseUrl, monoUrl: baseUrl, createdUrls: [baseUrl] };
}

export function isWhiteLikeInk(ink: { name: string; display_rgb: [number, number, number] }): boolean {
  const low = ink.name.trim().toLowerCase();
  if (["w", "w1", "w2", "opw", "op-w"].includes(low)) return true;
  if (["white", "白", "シロ", "しろ", "ホワイト", "opaq"].some((tok) => low.includes(tok))) return true;
  const [r, g, b] = ink.display_rgb;
  return r >= 250 && g >= 250 && b >= 250;
}
