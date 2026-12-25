"""PDF 色空間を「版（インキ）ごとの網%」に解決する。"""

from __future__ import annotations

from dataclasses import dataclass, field

import pikepdf

from . import functions

PROCESS_DISPLAY = {
    "Cyan": (0, 160, 233),
    "Magenta": (229, 0, 127),
    "Yellow": (255, 241, 0),
    "Black": (35, 24, 21),
}
CMYK_NAMES = ("Cyan", "Magenta", "Yellow", "Black")
ALL_INKS = "__ALL__"  # Separation /All（レジストレーション）


def _decode_bytes_safe(raw: bytes) -> str:
    for enc in ("utf-8", "cp932", "euc_jp", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", "replace")


def name_str(n) -> str:
    if isinstance(n, pikepdf.Name):
        raw = bytes(n)
        if raw.startswith(b"/"):
            raw = raw[1:]
        s = _decode_bytes_safe(raw)
    else:
        try:
            s = str(n)
        except UnicodeDecodeError:
            raw = bytes(n)
            if raw.startswith(b"/"):
                raw = raw[1:]
            s = _decode_bytes_safe(raw)
        if s.startswith("/"):
            s = s[1:]
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in s):
        s = _decode_bytes_safe(s.encode("utf-8", "surrogateescape"))
    # UTF-8 / Shift-JIS(CP932) の特色名が latin-1 で解釈された場合を補正
    if any(0x80 <= ord(ch) <= 0xFF for ch in s) and all(ord(ch) <= 0xFF for ch in s):
        try:
            b = s.encode("latin-1")
            for enc in ("utf-8", "cp932"):
                try:
                    s2 = b.decode(enc)
                    if s2 != s:
                        s = s2
                        break
                except UnicodeDecodeError:
                    continue
        except UnicodeEncodeError:
            pass
    try:
        s.encode("utf-8")
        return s
    except UnicodeEncodeError:
        return s.encode("utf-8", "replace").decode("utf-8")


def cmyk_to_rgb(c, m, y, k) -> tuple[int, int, int]:
    # 表示用の簡易近似（実際のプルーフ精度は求めない）
    r = 255 * (1 - c) * (1 - k)
    g = 255 * (1 - m) * (1 - k)
    b = 255 * (1 - y) * (1 - k)
    # プロセスインキの色味に寄せる補正
    return int(r), int(g), int(b)


def lab_to_rgb(L, a, b) -> tuple[int, int, int]:
    # D50 Lab -> XYZ -> sRGB（Bradford 省略の簡易版）
    fy = (L + 16) / 116
    fx = fy + a / 500
    fz = fy - b / 200

    def finv(t):
        return t**3 if t**3 > 0.008856 else (t - 16 / 116) / 7.787

    X, Y, Z = 0.9642 * finv(fx), 1.0 * finv(fy), 0.8251 * finv(fz)
    r = 3.1338561 * X - 1.6168667 * Y - 0.4906146 * Z
    g = -0.9787684 * X + 1.9161415 * Y + 0.0334540 * Z
    bb = 0.0719453 * X - 0.2289914 * Y + 1.4052427 * Z

    def gamma(u):
        u = min(max(u, 0.0), 1.0)
        return 12.92 * u if u <= 0.0031308 else 1.055 * u ** (1 / 2.4) - 0.055

    return int(gamma(r) * 255), int(gamma(g) * 255), int(gamma(bb) * 255)


@dataclass
class ColorSpace:
    family: str
    ncomps: int
    colorants: list[str] = field(default_factory=list)
    # 特色の表示色
    spot_display: dict[str, tuple[int, int, int]] = field(default_factory=dict)
    base: "ColorSpace | None" = None
    lookup: bytes | None = None  # Indexed
    hival: int = 0

    def initial(self) -> tuple[float, ...]:
        if self.family == "DeviceCMYK":
            return (0.0, 0.0, 0.0, 1.0)
        if self.family in ("Separation", "DeviceN"):
            return tuple(1.0 for _ in range(self.ncomps))
        if self.family == "Lab":
            return (0.0, 0.0, 0.0)
        return tuple(0.0 for _ in range(self.ncomps))

    def to_inks(self, comps: tuple[float, ...]) -> tuple[dict[str, float], bool]:
        """(版名->網%, 未解決フラグ)。"""
        f = self.family
        if f == "DeviceCMYK":
            vals = list(comps) + [0.0] * (4 - len(comps))
            return {n: _c(v) for n, v in zip(CMYK_NAMES, vals)}, False
        if f == "DeviceGray":
            g = comps[0] if comps else 0.0
            return {"Black": _c(1.0 - g)}, False
        if f in ("Separation", "DeviceN"):
            out: dict[str, float] = {}
            for n, v in zip(self.colorants, comps):
                if n == "None":
                    continue
                out[n] = _c(v)
            return out, False
        if f == "Indexed" and self.base is not None and self.lookup is not None:
            i = int(round(comps[0])) if comps else 0
            i = min(max(i, 0), self.hival)
            n = self.base.ncomps
            raw = self.lookup[i * n : (i + 1) * n]
            base_comps = tuple(b / 255 for b in raw)
            return self.base.to_inks(base_comps)
        # DeviceRGB / Lab / Pattern 等は版に解決できない
        return {}, True


def _c(v: float) -> float:
    return min(max(float(v), 0.0), 1.0)


DEVICE = {
    "/DeviceCMYK": ColorSpace("DeviceCMYK", 4, list(CMYK_NAMES)),
    "/DeviceRGB": ColorSpace("DeviceRGB", 3),
    "/DeviceGray": ColorSpace("DeviceGray", 1, ["Black"]),
    "/Pattern": ColorSpace("Pattern", 0),
}
ABBREV = {"/CMYK": "/DeviceCMYK", "/RGB": "/DeviceRGB", "/G": "/DeviceGray", "/I": "/Indexed"}


class ColorSpaceResolver:
    def __init__(self) -> None:
        self._cache: dict[tuple, ColorSpace] = {}

    def resolve(self, obj, resources=None) -> ColorSpace:
        """色空間名または配列を ColorSpace に変換する。"""
        if isinstance(obj, pikepdf.Name):
            key = str(obj)
            key = ABBREV.get(key, key)
            if key in DEVICE:
                return DEVICE[key]
            if resources is not None:
                cs_dict = resources.get("/ColorSpace")
                if cs_dict is not None and key in cs_dict:
                    return self.resolve(cs_dict[key], resources)
            return ColorSpace("Unknown", 1)
        try:
            cache_key = ("obj", obj.objgen) if obj.is_indirect else None
        except Exception:  # noqa: BLE001
            cache_key = None
        if cache_key and cache_key in self._cache:
            return self._cache[cache_key]
        cs = self._resolve_array(obj, resources)
        if cache_key:
            self._cache[cache_key] = cs
        return cs

    def _resolve_array(self, arr, resources) -> ColorSpace:
        if not isinstance(arr, pikepdf.Array) or len(arr) == 0:
            return ColorSpace("Unknown", 1)
        fam = str(arr[0])
        if fam in DEVICE or fam in ABBREV:
            return self.resolve(arr[0])
        if fam == "/ICCBased":
            n = int(arr[1].get("/N", 3))
            return {1: DEVICE["/DeviceGray"], 3: DEVICE["/DeviceRGB"], 4: DEVICE["/DeviceCMYK"]}.get(
                n, ColorSpace("Unknown", n)
            )
        if fam in ("/CalRGB",):
            return ColorSpace("DeviceRGB", 3)
        if fam in ("/CalGray",):
            return ColorSpace("DeviceGray", 1, ["Black"])
        if fam == "/Lab":
            return ColorSpace("Lab", 3)
        if fam == "/Pattern":
            return ColorSpace("Pattern", 0)
        if fam in ("/Indexed", "/I"):
            base = self.resolve(arr[1], resources)
            hival = int(arr[2])
            lk = arr[3]
            data = lk.read_bytes() if isinstance(lk, pikepdf.Stream) else bytes(lk)
            return ColorSpace("Indexed", 1, base=base, lookup=data, hival=hival)
        if fam == "/Separation":
            name = name_str(arr[1])
            alt = self.resolve(arr[2], resources)
            cs = ColorSpace("Separation", 1, [name])
            if name not in ("All", "None") and name not in CMYK_NAMES:
                cs.spot_display[name] = self._display(alt, functions.evaluate(arr[3], [1.0]))
            return cs
        if fam == "/DeviceN":
            names = [name_str(n) for n in arr[1]]
            alt = self.resolve(arr[2], resources)
            cs = ColorSpace("DeviceN", len(names), names)
            attrs = arr[4] if len(arr) > 4 else None
            colorants = attrs.get("/Colorants") if attrs is not None else None
            for i, n in enumerate(names):
                if n in CMYK_NAMES or n in ("None", "All"):
                    continue
                rgb = None
                if colorants is not None:
                    sub_obj = None
                    try:
                        if ("/" + n) in colorants:
                            sub_obj = colorants["/" + n]
                    except Exception:  # noqa: BLE001
                        sub_obj = None
                    if sub_obj is None:
                        try:
                            for ck, cv in colorants.items():
                                if name_str(ck) == n:
                                    sub_obj = cv
                                    break
                        except Exception:  # noqa: BLE001
                            sub_obj = None
                    if sub_obj is not None:
                        sub = self.resolve(sub_obj, resources)
                        rgb = sub.spot_display.get(n)
                if rgb is None:
                    unit = [1.0 if j == i else 0.0 for j in range(len(names))]
                    rgb = self._display(alt, functions.evaluate(arr[3], unit))
                cs.spot_display[n] = rgb
            return cs
        return ColorSpace("Unknown", 1)

    @staticmethod
    def _display(alt: ColorSpace, vals) -> tuple[int, int, int]:
        if vals is None:
            return (128, 128, 128)
        if alt.family == "DeviceCMYK" and len(vals) >= 4:
            return cmyk_to_rgb(*vals[:4])
        if alt.family == "DeviceRGB" and len(vals) >= 3:
            return tuple(int(min(max(v, 0), 1) * 255) for v in vals[:3])  # type: ignore[return-value]
        if alt.family == "DeviceGray" and vals:
            g = int(min(max(vals[0], 0), 1) * 255)
            return (g, g, g)
        if alt.family == "Lab" and len(vals) >= 3:
            return lab_to_rgb(*vals[:3])
        return (128, 128, 128)
