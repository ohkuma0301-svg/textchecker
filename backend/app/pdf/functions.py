"""PDF 関数（Type 0/2/3/4）の評価。

特色の代替色（tint transform）から表示色を求めるために使う。
精度より堅牢性を優先し、評価できない場合は None を返す。
"""

from __future__ import annotations

import math
import struct
from typing import Sequence

import pikepdf


def _floats(arr) -> list[float]:
    return [float(x) for x in arr]


def evaluate(func, inputs: Sequence[float]) -> list[float] | None:
    try:
        if isinstance(func, pikepdf.Array):
            # 出力ごとに関数が分かれている形式
            out: list[float] = []
            for f in func:
                r = evaluate(f, inputs)
                if r is None:
                    return None
                out.extend(r)
            return out
        ftype = int(func.get("/FunctionType"))
        if ftype == 2:
            return _type2(func, inputs)
        if ftype == 4:
            return _type4(func, inputs)
        if ftype == 0:
            return _type0(func, inputs)
        if ftype == 3:
            return _type3(func, inputs)
    except Exception:  # noqa: BLE001 - 壊れた関数でも解析は継続する
        return None
    return None


def _clip_range(values: list[float], rng) -> list[float]:
    if rng is None:
        return values
    r = _floats(rng)
    return [min(max(v, r[2 * i]), r[2 * i + 1]) for i, v in enumerate(values[: len(r) // 2])]


def _type2(func, inputs):
    x = inputs[0]
    c0 = _floats(func.get("/C0", [0.0]))
    c1 = _floats(func.get("/C1", [1.0]))
    n = float(func.get("/N", 1.0))
    xn = x**n if x >= 0 else 0.0
    out = [a + xn * (b - a) for a, b in zip(c0, c1)]
    return _clip_range(out, func.get("/Range"))


def _type3(func, inputs):
    x = inputs[0]
    domain = _floats(func.get("/Domain", [0, 1]))
    funcs = list(func.get("/Functions"))
    bounds = _floats(func.get("/Bounds", []))
    encode = _floats(func.get("/Encode"))
    k = 0
    while k < len(bounds) and x >= bounds[k]:
        k += 1
    lo = domain[0] if k == 0 else bounds[k - 1]
    hi = domain[1] if k == len(bounds) else bounds[k]
    e0, e1 = encode[2 * k], encode[2 * k + 1]
    t = e0 if hi == lo else e0 + (x - lo) * (e1 - e0) / (hi - lo)
    return evaluate(funcs[k], [t])


def _type0(func, inputs):
    size = [int(s) for s in func.get("/Size")]
    bps = int(func.get("/BitsPerSample"))
    domain = _floats(func.get("/Domain"))
    rng = _floats(func.get("/Range"))
    nout = len(rng) // 2
    encode = _floats(func.get("/Encode", sum(([0, s - 1] for s in size), [])))
    decode = _floats(func.get("/Decode", rng))
    data = func.read_bytes()
    # 最近傍サンプル（表示色用途なので補間は省略）
    idx = 0
    stride = 1
    for i, x in enumerate(inputs[: len(size)]):
        d0, d1 = domain[2 * i], domain[2 * i + 1]
        x = min(max(x, d0), d1)
        e = encode[2 * i] + (x - d0) * (encode[2 * i + 1] - encode[2 * i]) / ((d1 - d0) or 1)
        e = int(round(min(max(e, 0), size[i] - 1)))
        idx += e * stride
        stride *= size[i]
    maxv = (1 << bps) - 1
    out = []
    for j in range(nout):
        bit = (idx * nout + j) * bps
        if bps == 8:
            v = data[bit // 8]
        elif bps == 16:
            v = struct.unpack(">H", data[bit // 8 : bit // 8 + 2])[0]
        else:
            byte = data[bit // 8]
            shift = 8 - bps - (bit % 8)
            v = (byte >> shift) & maxv
        out.append(decode[2 * j] + v * (decode[2 * j + 1] - decode[2 * j]) / maxv)
    return out


# ---- Type 4: PostScript calculator ---------------------------------------


def _tokenize(src: str):
    src = src.replace("{", " { ").replace("}", " } ")
    return src.split()


def _parse(tokens, pos=0):
    """'{ ... }' を入れ子リストに変換する。"""
    assert tokens[pos] == "{"
    pos += 1
    out = []
    while tokens[pos] != "}":
        if tokens[pos] == "{":
            sub, pos = _parse(tokens, pos)
            out.append(sub)
        else:
            out.append(tokens[pos])
            pos += 1
    return out, pos + 1


def _run(prog, stack):
    for tok in prog:
        if isinstance(tok, list):
            stack.append(tok)
            continue
        try:
            stack.append(float(tok))
            continue
        except ValueError:
            pass
        if tok == "true":
            stack.append(True)
        elif tok == "false":
            stack.append(False)
        elif tok == "if":
            p = stack.pop()
            c = stack.pop()
            if c:
                _run(p, stack)
        elif tok == "ifelse":
            p2 = stack.pop()
            p1 = stack.pop()
            c = stack.pop()
            _run(p1 if c else p2, stack)
        else:
            _OPS[tok](stack)


def _bin(fn):
    def op(s):
        b = s.pop()
        a = s.pop()
        s.append(fn(a, b))

    return op


def _un(fn):
    def op(s):
        s.append(fn(s.pop()))

    return op


def _roll(s):
    j = int(s.pop())
    n = int(s.pop())
    if n == 0:
        return
    seg = s[-n:]
    j %= n
    s[-n:] = seg[-j:] + seg[:-j]


def _index(s):
    n = int(s.pop())
    s.append(s[-1 - n])


def _copy(s):
    n = int(s.pop())
    if n:
        s.extend(s[-n:])


_OPS = {
    "add": _bin(lambda a, b: a + b),
    "sub": _bin(lambda a, b: a - b),
    "mul": _bin(lambda a, b: a * b),
    "div": _bin(lambda a, b: a / b if b else 0.0),
    "idiv": _bin(lambda a, b: float(int(a) // int(b)) if b else 0.0),
    "mod": _bin(lambda a, b: float(int(a) % int(b)) if b else 0.0),
    "exp": _bin(lambda a, b: a**b),
    "atan": _bin(lambda a, b: math.degrees(math.atan2(a, b)) % 360),
    "max": _bin(max),
    "min": _bin(min),
    "eq": _bin(lambda a, b: a == b),
    "ne": _bin(lambda a, b: a != b),
    "gt": _bin(lambda a, b: a > b),
    "ge": _bin(lambda a, b: a >= b),
    "lt": _bin(lambda a, b: a < b),
    "le": _bin(lambda a, b: a <= b),
    "and": _bin(lambda a, b: a and b if isinstance(a, bool) else float(int(a) & int(b))),
    "or": _bin(lambda a, b: a or b if isinstance(a, bool) else float(int(a) | int(b))),
    "xor": _bin(lambda a, b: a != b if isinstance(a, bool) else float(int(a) ^ int(b))),
    "bitshift": _bin(lambda a, b: float(int(a) << int(b)) if b >= 0 else float(int(a) >> -int(b))),
    "neg": _un(lambda a: -a),
    "abs": _un(abs),
    "sqrt": _un(lambda a: math.sqrt(max(a, 0))),
    "sin": _un(lambda a: math.sin(math.radians(a))),
    "cos": _un(lambda a: math.cos(math.radians(a))),
    "ln": _un(lambda a: math.log(a) if a > 0 else 0.0),
    "log": _un(lambda a: math.log10(a) if a > 0 else 0.0),
    "ceiling": _un(math.ceil),
    "floor": _un(math.floor),
    "round": _un(lambda a: float(math.floor(a + 0.5))),
    "truncate": _un(lambda a: float(int(a))),
    "cvi": _un(lambda a: float(int(a))),
    "cvr": _un(float),
    "not": _un(lambda a: (not a) if isinstance(a, bool) else float(~int(a))),
    "dup": lambda s: s.append(s[-1]),
    "pop": lambda s: s.pop(),
    "exch": lambda s: s.extend([s.pop(), s.pop()]),
    "roll": _roll,
    "index": _index,
    "copy": _copy,
}


def _type4(func, inputs):
    src = func.read_bytes().decode("latin-1")
    prog, _ = _parse(_tokenize(src))
    stack: list = [float(x) for x in inputs]
    _run(prog, stack)
    rng = func.get("/Range")
    nout = len(rng) // 2
    out = [float(v) for v in stack[-nout:]]
    return _clip_range(out, rng)
