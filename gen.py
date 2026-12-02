#!/usr/bin/env python3
"""Generate the "CUDA thread indexing in Minecraft terms" SVGs.

Run:  python3 gen.py   (standard library only)
Writes the five NN-*.svg figures next to this script.

Legend used everywhere:
  blue   = CUDA block  = Minecraft subchunk (16x16x16)
  orange = CUDA thread = Minecraft block
  green  = CUDA warp   = 32 consecutive threads of a block
"""
import base64
import math
import re
import struct
import zlib
from pathlib import Path

OUT = Path(__file__).resolve().parent
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
BLUE, ORANGE, GREEN = "#60a5fa", "#ea580c", "#16a34a"
INK, MUTED, BG = "#1f2937", "#6b7280", "#fafafa"


DARK = {
    "#fafafa": "#0b1220", "#1f2937": "#e5e7eb", "#6b7280": "#9ca3af", "#9ca3af": "#64748b",
    "#d1d5db": "#334155", "#e5e7eb": "#475569", "#bfc3c9": "#293548", "#f3f4f6": "#111a2e",
    "#dbeafe": "#1e40af", "#1e3a8a": "#93c5fd", "#fed7aa": "#7c2d12", "#9a3412": "#fdba74",
    "#dcfce7": "#052e16", "#bbf7d0": "#14532d", "#a7f3d0": "#065f46", "#d1fae5": "#064e3b",
    "#99f6e4": "#134e4a", "#0f766e": "#5eead4", "#dc2626": "#f87171",
}
_DARK_RE = re.compile("|".join(re.escape(k) for k in DARK), re.I)


def darken(markup):
    """Remap every light-theme colour literal to its dark-theme twin in a single pass."""
    return _DARK_RE.sub(lambda m: DARK[m.group(0).lower()], markup)


TEXDIR = OUT / "textures"
_TEX = {}      # name -> (w, h, base64 png), filled as figures use textures
_CLIPS = {}    # (name, region) -> clipPath id
_MEAN = {}     # texture id -> mean colour, for the seam underlay


def _read_png(path):
    """(w, h, [(r, g, b, a), ...]) of an 8-bit, non-interlaced RGBA or palette PNG, standard library only."""
    data = Path(path).read_bytes()
    pos, idat, plte, trns = 8, b"", None, b""
    while pos < len(data):
        n, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and ctype in (3, 6) and interlace == 0, f"{path}: unsupported PNG"
        elif kind == b"PLTE":
            plte = body
        elif kind == b"tRNS":
            trns = body
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    bpp = 4 if ctype == 6 else 1
    raw, stride = zlib.decompress(idat), w * bpp
    rows, prev = [], bytearray(stride)
    for y in range(h):
        f, line_ = raw[y * (stride + 1)], bytearray(raw[y * (stride + 1) + 1:(y + 1) * (stride + 1)])
        for i in range(stride):
            a_ = line_[i - bpp] if i >= bpp else 0
            b_ = prev[i]
            c_ = prev[i - bpp] if i >= bpp else 0
            if f == 1:
                line_[i] = (line_[i] + a_) & 255
            elif f == 2:
                line_[i] = (line_[i] + b_) & 255
            elif f == 3:
                line_[i] = (line_[i] + (a_ + b_) // 2) & 255
            elif f == 4:
                pa, pb, pc = abs(b_ - c_), abs(a_ - c_), abs(a_ + b_ - 2 * c_)
                line_[i] = (line_[i] + (a_ if pa <= pb and pa <= pc else b_ if pb <= pc else c_)) & 255
        rows.append(line_)
        prev = line_
    if ctype == 6:
        px = [tuple(r[i:i + 4]) for r in rows for i in range(0, stride, 4)]
    else:
        px = [(plte[3 * i], plte[3 * i + 1], plte[3 * i + 2], trns[i] if i < len(trns) else 255)
              for r in rows for i in r]
    return w, h, px


def _png_bytes(w, h, px):
    """An RGBA PNG from (r, g, b, a) tuples."""
    raw = b"".join(b"\x00" + bytes(v for q in px[y * w:(y + 1) * w] for v in q) for y in range(h))
    chunk = lambda k, d: struct.pack(">I", len(d)) + k + d + struct.pack(">I", zlib.crc32(k + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _set_mean(vid, px):
    solid = [q for q in px if q[3] > 0]
    _MEAN[vid] = "#%02x%02x%02x" % tuple(round(sum(q[i] for q in solid) / len(solid)) for i in range(3))


def _tex(name):
    if name not in _TEX:
        data = (TEXDIR / f"{name}.png").read_bytes()
        w, h = struct.unpack(">II", data[16:24])
        _TEX[name] = (w, h, base64.b64encode(data).decode())
        _set_mean(name, _read_png(TEXDIR / f"{name}.png")[2])
    return _TEX[name]


def _variant(name, shade, tint, tint_op):
    """Texture `name` with a black shade and an optional tint baked into its pixels.

    Baking the shading into the image (instead of a translucent polygon per face) means a face is one
    opaque image, so neighbouring faces leave no lighter antialiasing seams between them.
    """
    vid = f"{name}-s{round(shade * 100)}" + (f"-{tint.lstrip('#')}{round(tint_op * 100)}" if tint else "")
    if vid not in _TEX:
        w, h, px = _read_png(TEXDIR / f"{name}.png")
        tr = tuple(int(tint.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)) if tint else None
        out = []
        for r, g, b, a in px:
            c = [r * (1 - shade), g * (1 - shade), b * (1 - shade)]
            if tr:
                c = [c[i] * (1 - tint_op) + tr[i] * tint_op for i in range(3)]
            out.append((round(c[0]), round(c[1]), round(c[2]), a))
        _TEX[vid] = (w, h, base64.b64encode(_png_bytes(w, h, out)).decode())
        _set_mean(vid, out)
    return vid


def _defs():
    out = ["<defs>"]
    for name, (w, h, b64) in _TEX.items():
        out.append(f'<image id="tx-{name}" width="{w}" height="{h}" '
                   f'style="image-rendering:optimizeSpeed;image-rendering:pixelated" '
                   f'href="data:image/png;base64,{b64}"/>')
    for (_, (sx, sy, sw, sh)), cid in _CLIPS.items():
        out.append(f'<clipPath id="{cid}"><rect x="{sx}" y="{sy}" width="{sw}" height="{sh}"/></clipPath>')
    out.append("</defs>")
    _TEX_DEFS = "\n".join(out)
    _TEX.clear()
    _CLIPS.clear()
    return _TEX_DEFS


def tile(name, x, y, c, op=1):
    """A 16x16 texture drawn as a flat square of side c (for the 2D strips)."""
    _tex(name)
    return (f'<use href="#tx-{name}" transform="translate({x:.1f} {y:.1f}) scale({c / 16})" '
            f'opacity="{op}"/>')


def tile_row(name, x, y, w, h, tint=None, op=0.45):
    """A w x h bar filled with square tiles of a 16x16 texture (clipped at the right edge)."""
    _tex(name)
    parts = [f'<svg x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" viewBox="0 0 {w:.1f} {h:.1f}">']
    for i in range(math.ceil(w / h)):
        parts.append(f'<use href="#tx-{name}" transform="translate({i * h:.1f} 0) scale({h / 16})"/>')
    if tint:
        parts.append(f'<rect width="{w:.1f}" height="{h:.1f}" fill="{tint}" fill-opacity="{op}"/>')
    parts.append("</svg>")
    return "".join(parts)


def sprite(tex, region, x, y, k):
    """A sub-rectangle of a texture drawn flat with its top-left at (x, y), k px per texel."""
    _tex(tex)
    sx, sy, _, _ = region
    cid = _CLIPS.setdefault((tex, region), f"cl{len(_CLIPS)}")
    return (f'<use href="#tx-{tex}" transform="translate({x - sx * k:.2f} {y - sy * k:.2f}) scale({k})" '
            f'clip-path="url(#{cid})"/>')


def creeper_front(cx, feet_y, k):
    """Front view of a creeper (2D), k px per texel; feet at feet_y, centred on cx."""
    x0 = cx - 4 * k
    out = [sprite("creeper", (4, 20, 4, 6), x0, feet_y - 6 * k, k),
           sprite("creeper", (4, 20, 4, 6), x0 + 4 * k, feet_y - 6 * k, k),
           sprite("creeper", (20, 20, 8, 12), x0, feet_y - 18 * k, k),
           sprite("creeper", (8, 8, 8, 8), x0, feet_y - 26 * k, k)]
    return out


def svg(w, h, body, title):
    markup = "\n".join(body)
    return darken(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n" + _defs() + "\n"
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n' + markup + "\n</svg>\n"
    )


def text(x, y, s, size=16, fill=INK, anchor="start", weight="normal", family=SANS,
         halo=False, rot=None):
    h = (' paint-order="stroke" stroke="#fafafa" stroke-width="5" '
         'stroke-linejoin="round"') if halo else ""
    r = f' transform="rotate({rot} {x:.1f} {y:.1f})"' if rot is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}"{h}{r}>{s}</text>')


def line(x1, y1, x2, y2, stroke, sw=1.5, dash=None, cap="round"):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}" stroke-linecap="{cap}"{d}/>')


def rect(x, y, w, h, fill, stroke="none", sw=1):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def dot(x, y, fill, r=4.5):
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}"/>'


def tsp(s, fill, weight="bold"):
    return f'<tspan fill="{fill}" font-weight="{weight}">{s}</tspan>'


class Iso:
    """Isometric projection. x runs right-down, z runs left-down, y is up."""

    def __init__(self, s, ox, oy):
        self.s, self.a, self.b, self.ox, self.oy = s, s * math.sqrt(3) / 2, s / 2, ox, oy

    def p(self, x, y, z):
        return (self.ox + (x - z) * self.a, self.oy + (x + z) * self.b - y * self.s)

    def poly(self, pts, fill, stroke, sw: float, op: float = 1, dash=None):
        s = " ".join(f"{self.p(*q)[0]:.1f},{self.p(*q)[1]:.1f}" for q in pts)
        d = f' stroke-dasharray="{dash}"' if dash else ""
        return (f'<polygon points="{s}" fill="{fill}" fill-opacity="{op}" stroke="{stroke}" '
                f'stroke-width="{sw}" stroke-linejoin="round"{d}/>')

    def cuboid(self, x0, y0, z0, dx, dy, dz, fills, stroke, sw: float = 1, op: float = 1):
        x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
        top = [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
        right = [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)]
        left = [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        return [self.poly(left, fills[1], stroke, sw, op),
                self.poly(right, fills[2], stroke, sw, op),
                self.poly(top, fills[0], stroke, sw, op)]

    def line(self, a, b, stroke, sw: float = 1, dash=None):
        (x1, y1), (x2, y2) = self.p(*a), self.p(*b)
        return line(x1, y1, x2, y2, stroke, sw, dash, cap="butt")

    # ---- textured faces ------------------------------------------------
    def quad(self, o, u, v, tex, region=None, shade=0.0, tint=None, tint_op=0.45, edge=False):
        """One textured parallelogram. o = origin, u/v = full edge vectors in world units.

        region = (sx, sy, sw, sh) picks a sub-rectangle of the texture file (default: all of it).
        """
        w, h, _ = _tex(tex)
        if shade or tint:
            tex = _variant(tex, shade, tint, tint_op)
            shade, tint = 0.0, None
        sx, sy, sw, sh = region or (0, 0, w, h)
        O = self.p(*o)
        U = self.p(*(o[i] + u[i] for i in range(3)))
        V = self.p(*(o[i] + v[i] for i in range(3)))
        a, b = (U[0] - O[0]) / sw, (U[1] - O[1]) / sw
        c, d = (V[0] - O[0]) / sh, (V[1] - O[1]) / sh
        e, f = O[0] - sx * a - sy * c, O[1] - sx * b - sy * d
        clip = ""
        if region and region != (0, 0, w, h):
            cid = _CLIPS.setdefault((tex, region), f"cl{len(_CLIPS)}")
            clip = f' clip-path="url(#{cid})"'
        # a flat underlay in the face's mean colour, stroked 1 px, fills any antialiasing seam between
        # neighbouring faces without changing the face's own shape
        mc = _MEAN[tex]
        corners0 = [o, tuple(o[i] + u[i] for i in range(3)),
                    tuple(o[i] + u[i] + v[i] for i in range(3)), tuple(o[i] + v[i] for i in range(3))]
        pts = " ".join("%.2f,%.2f" % self.p(*q) for q in corners0)
        out = [f'<polygon points="{pts}" fill="{mc}" stroke="{mc}" stroke-width="1" stroke-linejoin="round" data-u="1"/>',
               f'<use href="#tx-{tex}" transform="matrix({a:.4f} {b:.4f} {c:.4f} {d:.4f} {e:.2f} {f:.2f})"{clip}/>']
        corners = [o, tuple(o[i] + u[i] for i in range(3)),
                   tuple(o[i] + u[i] + v[i] for i in range(3)), tuple(o[i] + v[i] for i in range(3))]
        # crispEdges: neighbouring translucent overlays then meet exactly. With antialiasing each covers ~half
        # of a seam pixel, so the seam comes out lighter than the faces (faint lines between blocks).
        crisp = lambda m: m.replace("/>", ' shape-rendering="crispEdges"/>')
        out.append(crisp(self.poly(corners, "#000000", "none", 0, shade)) if shade else "")
        if tint:
            out.append(crisp(self.poly(corners, tint, "none", 0, tint_op)))
        if edge:
            out.append(self.poly(corners, "none", "#000000", 0.6, 0.35).replace('fill-opacity="1"', ""))
        return [x for x in out if x]

    def tex_box(self, x, y, z, dx, dy, dz, faces, tint=None, tint_op=0.45, show=("left", "right", "top"),
                edge=False):
        """Textured box. faces = {"top"|"left"|"right": (texture, region)}; left = +z, right = +x."""
        out = []
        for name in show:
            tex, region = faces[name]
            if name == "left":
                out += self.quad((x, y + dy, z + dz), (dx, 0, 0), (0, -dy, 0), tex, region, 0.2, tint, tint_op, edge)
            elif name == "right":
                out += self.quad((x + dx, y + dy, z + dz), (0, 0, -dz), (0, -dy, 0), tex, region, 0.4, tint, tint_op, edge)
            else:
                out += self.quad((x, y + dy, z), (dx, 0, 0), (0, 0, dz), tex, region, 0.0, tint, tint_op, edge)
        return out

    def block(self, x, y, z, top, side=None, size=1.0, tint=None, tint_op=0.45,
              show=("left", "right", "top"), edge=False):
        side = side or top
        return self.tex_box(x, y, z, size, size, size,
                            {"top": (top, None), "left": (side, None), "right": (side, None)},
                            tint, tint_op, show, edge)

    def slab(self, x, y, z, nx, h, nz, tex):
        """nx * nz blocks of a one-texture slab of height h (top and the two visible sides)."""
        out = [e for i in range(nx) for e in self.quad((x + i, y + h, z + nz), (1, 0, 0), (0, -h, 0), tex, None, 0.2)]
        out += [e for k in range(nz) for e in self.quad((x + nx, y + h, z + nz - k), (0, 0, -1), (0, -h, 0), tex, None, 0.4)]
        out += [e for i in range(nx) for k in range(nz)
                for e in self.quad((x + i, y + h, z + k), (1, 0, 0), (0, 0, 1), tex, None, 0.0)]
        return out

    def terrain_cube(self, x, y, z, kind="surface", n=4, size=1.0, dim=0.0, tint=None, tint_op=0.3,
                     edge=None, esw=1.0):
        """A cube drawn as n*n*n tiny blocks: grass over dirt ("surface") or stone ("underground")."""
        top, rowtop, rest = ("grass_top", "grass_side", "dirt") if kind == "surface" else ("stone", "stone", "stone")
        s_, k = size, size / n
        out = []
        faces = {"left": [(x, y, z + s_), (x + s_, y, z + s_), (x + s_, y + s_, z + s_), (x, y + s_, z + s_)],
                 "right": [(x + s_, y, z), (x + s_, y, z + s_), (x + s_, y + s_, z + s_), (x + s_, y + s_, z)],
                 "top": [(x, y + s_, z), (x + s_, y + s_, z), (x + s_, y + s_, z + s_), (x, y + s_, z + s_)]}
        shade = {"left": 0.2, "right": 0.4, "top": 0.0}
        for name in ("left", "right", "top"):
            for j in range(n):
                for i in range(n):
                    if name == "left":
                        out += self.quad((x + i * k, y + s_ - j * k, z + s_), (k, 0, 0), (0, -k, 0),
                                         rowtop if j == 0 else rest, None, 0, None, 0, False)
                    elif name == "right":
                        out += self.quad((x + s_, y + s_ - j * k, z + s_ - i * k), (0, 0, -k), (0, -k, 0),
                                         rowtop if j == 0 else rest, None, 0, None, 0, False)
                    else:
                        out += self.quad((x + i * k, y + s_, z + j * k), (k, 0, 0), (0, 0, k), top, None, 0, None, 0, False)
            if shade[name] + dim > 0:
                out.append(self.poly(faces[name], "#000000", "none", 0, min(shade[name] + dim, 0.9)))
            if tint:
                out.append(self.poly(faces[name], tint, "none", 0, tint_op))
            if edge:
                out.append(self.poly(faces[name], "none", edge, esw))
        return out

    def outline(self, x, y, z, size, stroke, sw=2.0):
        """Silhouette hexagon of a cube, for highlighting one block."""
        s_ = size
        pts = [(x, y, z + s_), (x + s_, y, z + s_), (x + s_, y, z), (x + s_, y + s_, z),
               (x, y + s_, z), (x, y + s_, z + s_)]
        out = [self.poly(pts, "none", stroke, sw).replace('fill-opacity="1"', "")]
        near = (x + s_, y + s_, z + s_)                 # the corner facing the camera: its three edges show it is a cube
        for far in ((x, y + s_, z + s_), (x + s_, y, z + s_), (x + s_, y + s_, z)):
            out.append(self.line(near, far, stroke, sw))
        return "".join(out)

    def creeper(self, cx, y, cz, s=1.0):
        """A creeper (standard 64x32 skin UV) standing at feet-centre (cx, y, cz); s = block size."""
        k = s / 16
        T = "creeper"

        def box(ox, oy, oz, dx, dy, dz, top, front, side):
            return self.tex_box(cx + ox * k, y + oy * k, cz + oz * k, dx * k, dy * k, dz * k,
                                {"top": (T, top), "left": (T, front), "right": (T, side)},
                                edge=False)
        out = []
        for lx, lz in sorted([(-4, -6), (0, -6), (-4, 2), (0, 2)], key=sum):      # far legs first; pairs 4 texels apart, as in the model
            out += box(lx, 0, lz, 4, 6, 4, (4, 16, 4, 4), (4, 20, 4, 6), (8, 20, 4, 6))
        out += box(-4, 6, -2, 8, 12, 4, (20, 16, 8, 4), (20, 20, 8, 12), (28, 20, 4, 12))
        out += box(-4, 18, -4, 8, 8, 8, (8, 0, 8, 8), (8, 8, 8, 8), (16, 8, 8, 8))
        return out



# --------------------------------------------------------------------------
# 02: the 1D index calculation on a strip of blocks
# --------------------------------------------------------------------------
def fig_1d():
    W, H = 1000, 470
    cw, x0, y0, ch = 14, 52, 196, 42
    DIPS = set(range(8, 14)) | set(range(21, 24)) | set(range(41, 45)) | set(range(55, 60))   # columns one lower
    nchunks, per = 4, 16
    BI, TI = 3, 5
    tid = BI * per + TI
    body = [text(40, 48, "The 1D index: tid = blockIdx.x * blockDim.x + threadIdx.x", 26, INK, weight="bold"),
            text(40, 76, "One row of the world along X: 4 subchunks of 16 blocks each.", 17, MUTED)]

    # gridDim bracket
    gy = 112
    body.append(line(x0, gy, x0 + nchunks * per * cw, gy, MUTED, 1.5))
    body.append(line(x0, gy - 5, x0, gy + 5, MUTED))
    body.append(line(x0 + nchunks * per * cw, gy - 5, x0 + nchunks * per * cw, gy + 5, MUTED))
    body.append(text(x0 + nchunks * per * cw / 2, gy - 10, f"gridDim.x = {nchunks} blocks  (MC: world width / 16)",
                     15, MUTED, "middle", family=MONO))

    # blockIdx labels
    for c in range(nchunks):
        cx = x0 + (c * per + per / 2) * cw
        hot = c == BI
        body.append(text(cx, y0 - 52, f"blockIdx.x = {c}", 16, BLUE if hot else MUTED, "middle",
                         "bold" if hot else "normal", MONO))
        if hot:
            body.append(text(cx, y0 - 34, "(MC subchunk)", 13, BLUE, "middle"))

    # cells: three rows of ground, with a few stretches where the grass sits one block lower
    def column(i):
        rows = (("grass_side", "dirt", "dirt") if i not in DIPS else (None, "grass_side", "dirt"))
        for r, tex in enumerate(rows):
            if tex:
                yield r, tex

    for i in range(nchunks * per):
        c = i // per
        for r, tex in column(i):
            body.append(tile(tex, x0 + i * cw, y0 + r * cw, cw))
            body.append(rect(x0 + i * cw, y0 + r * cw, cw, cw, "#000000", "none", 0).replace("/>", ' fill-opacity="0.3"/>')
                        if c != BI else rect(x0 + i * cw, y0 + r * cw, cw, cw, BLUE, "none", 0).replace("/>", ' fill-opacity="0.22"/>'))
    for c in range(nchunks + 1):
        body.append(line(x0 + c * per * cw, y0 - 6, x0 + c * per * cw, y0 + ch + 6, BLUE, 2.5, cap="butt"))
    assert tid not in DIPS
    for r, tex in column(tid):
        body.append(tile(tex, x0 + tid * cw, y0 + r * cw, cw))
    body.append(rect(x0 + tid * cw, y0, cw, cw, "none", ORANGE, 3))
    body += creeper_front(x0 + (tid + 0.5) * cw, y0, cw / 16)

    # global index ruler (every 8)
    for i in range(0, nchunks * per + 1, 8):
        body.append(text(x0 + i * cw, y0 + ch + 20, str(i), 12, MUTED, "middle", family=MONO))

    # tid callout
    body.append(text(x0 + (tid + 1) * cw + 10, y0 - 8, f"tid = {tid}", 16, ORANGE, "start", "bold", MONO))

    # bracket 1: blockIdx.x * blockDim.x
    b1 = y0 + ch + 48
    xa, xb = x0, x0 + BI * per * cw
    body += [line(xa, b1, xb, b1, BLUE, 2.5), line(xa, b1 - 6, xa, b1 + 6, BLUE, 2.5),
             line(xb, b1 - 6, xb, b1 + 6, BLUE, 2.5)]
    body.append(text((xa + xb) / 2, b1 + 26,
                     f"{tsp('blockIdx.x', BLUE)} * {tsp('blockDim.x', BLUE)} = {BI} * {per} = {BI * per}",
                     17, INK, "middle", family=MONO))
    body.append(text((xa + xb) / 2, b1 + 46, "MC: the subchunk's first block, in world coordinates", 14, MUTED, "middle"))

    # bracket 2: threadIdx.x
    b2 = b1
    xc, xd = xb, xb + TI * cw
    body += [line(xc, b2 + 40, xd, b2 + 40, ORANGE, 2.5), line(xc, b2 + 34, xc, b2 + 46, ORANGE, 2.5),
             line(xd, b2 + 34, xd, b2 + 46, ORANGE, 2.5)]
    body.append(text(xd + 14, b2 + 46, f"{tsp('threadIdx.x', ORANGE)} = {TI}", 17, INK, "start", family=MONO))
    body.append(text(xd + 14, b2 + 66, "MC: block offset", 14, MUTED, "start"))

    # formulas
    body.append(line(40, 372, W - 40, 372, "#d1d5db", 1))
    body.append(text(40, 408,
                     f"{tsp('CUDA', MUTED)}  tid = {tsp('blockIdx.x', BLUE)} * {tsp('blockDim.x', BLUE)} + "
                     f"{tsp('threadIdx.x', ORANGE)}  =  {tsp(BI, BLUE)} * {tsp(per, BLUE)} + {tsp(TI, ORANGE)}  =  {tid}",
                     19, INK, family=MONO))
    body.append(text(40, 442,
                     f"{tsp('MC', MUTED)}    block_x = {tsp('subchunk.x', BLUE)} * 16 + "
                     f"{tsp('block_x_offset_in_subchunk', ORANGE)}",
                     19, INK, family=MONO))
    return svg(W, H, body, "The 1D CUDA thread index tid = blockIdx.x * blockDim.x + threadIdx.x on a row of Minecraft blocks")




MEM_FILL, WAIT = "#475569", "#6b7280"      # flat fills: memory strips in figure 4, a stalled warp


def rr(x, y, w, h, fill, stroke="none", sw=1.5, rx=10, op=1):
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{op}"/>')


def arrow(x1, y1, x2, y2, stroke, sw=2):
    ang = math.atan2(y2 - y1, x2 - x1)
    L, a = 11, 0.45
    p1 = (x2 - L * math.cos(ang - a), y2 - L * math.sin(ang - a))
    p2 = (x2 - L * math.cos(ang + a), y2 - L * math.sin(ang + a))
    return [line(x1, y1, x2 - 4 * math.cos(ang), y2 - 4 * math.sin(ang), stroke, sw),
            f'<polygon points="{x2:.1f},{y2:.1f} {p1[0]:.1f},{p1[1]:.1f} {p2[0]:.1f},{p2[1]:.1f}" fill="{stroke}"/>']


# --------------------------------------------------------------------------
# 04: the GPU as a thread pool: grid queue, block scheduler, SMs
# --------------------------------------------------------------------------
def fig_sm():
    W, H = 1320, 815
    body = [text(40, 48, "Streaming multiprocessors: the worker pool", 28, INK, weight="bold"),
            text(40, 76, "A GPU is many SMs. The grid is a queue of blocks, and a scheduler hands them out.", 17, MUTED)]

    # queue (the grid)
    qx, qy, cs = 40, 150, 56
    body.append(text(qx, qy - 30, "CUDA grid", 19, BLUE, weight="bold"))
    body.append(text(qx, qy - 10, "MC: the queue of chunk tasks", 15, MUTED))
    GX, GY, GZ = 4, 2, 3                   # the same gridDim as figure 1, with the same terrain
    ids = lambda x, y, z: x + y * GX + z * GX * GY      # linear block id: x fastest, then y, then z
    DONE = 8                               # blocks 0..7 (the z = 0 slab) are already on SMs
    q = Iso(14, 186, 250)
    dim = lambda x, y, z: ("#000000", 0.55) if ids(x // 4, y // 4, z // 4) < DONE else None
    body += terrain_voxels(q, 4 * GX, 4 * GZ, tile_height, 1, tint_of=dim,
                           overlay=grid_overlay(q, GX, GY, GZ, hot=lambda c: ids(*c) >= DONE, cold_solid="#4a515b",
                                               solid=lambda x, y, z: 0 <= x < 4 * GX and 0 <= z < 4 * GZ and 0 <= y < tile_height(x, z)))
    for z_ in range(GZ):                   # ids on the faces that can be seen from the front
        for y_ in range(GY):
            for x_ in range(GX):
                if y_ == GY - 1:
                    px, py = q.p(4 * (x_ + 0.5), 4 * GY, 4 * (z_ + 0.5))
                elif z_ == GZ - 1:
                    px, py = q.p(4 * (x_ + 0.5), 4 * (y_ + 0.5), 4 * GZ)
                elif x_ == GX - 1:
                    px, py = q.p(4 * GX, 4 * (y_ + 0.5), 4 * (z_ + 0.5))
                else:
                    continue                # inside the grid, hidden behind other blocks
                body.append(text(px, py + 4, f"b{ids(x_, y_, z_)}", 13, "#ffffff", "middle", "bold", MONO, halo=True))
    body.append(text(qx, qy + 330, "gridDim = (4, 2, 3), the same grid as figure 1", 14, MUTED))
    body.append(text(qx, qy + 350, "dark = already handed to an SM (b0..b7)", 14, MUTED))
    body.append(text(qx, qy + 370, "blue edges = still waiting (b8..b23)", 14, MUTED))
    body.append(text(qx, qy + 390, "which SM gets which block is not specified", 14, MUTED))

    # scheduler
    sx, sy, sw_, sh = 430, 225, 170, 150
    body.append(rr(sx, sy, sw_, sh, "#f3f4f6", INK, 2, 12))
    body.append(text(sx + sw_ / 2, sy + 40, "Block scheduler", 18, INK, "middle", "bold"))
    body.append(text(sx + sw_ / 2, sy + 64, "MC: the pool's", 15, MUTED, "middle"))
    body.append(text(sx + sw_ / 2, sy + 83, "dispatcher", 15, MUTED, "middle"))
    body.append(text(sx + sw_ / 2, sy + 112, "next block goes to", 14, INK, "middle"))
    body.append(text(sx + sw_ / 2, sy + 130, "any SM with room", 14, INK, "middle"))
    body += arrow(390, 300, sx - 4, 300, INK)
    # bus from the scheduler through the gap between the SM rows
    bus_y, bus_x = 450, 625
    body.append(line(sx + sw_, sy + sh / 2, bus_x, sy + sh / 2, "#9ca3af", 1.5))
    body.append(line(bus_x, sy + sh / 2, bus_x, bus_y, "#9ca3af", 1.5))
    body.append(line(bus_x, bus_y, 1140, bus_y, "#9ca3af", 1.5))
    for cx_ in (805, 1140):
        body += arrow(cx_, bus_y, cx_, 425 + 2, "#9ca3af", 1.5)
        body += arrow(cx_, bus_y, cx_, 475 - 2, "#9ca3af", 1.5)

    # SMs
    boxes = [(650, 110), (985, 110), (650, 475), (985, 475)]
    RUNNING = [{1}, {2}, {0, 3}, {1, 2}]               # running warps per SM (index = block * 2 + layer pair): never a whole block
    res = [(2, 5), (0, 7), (3, 4), (1, 6)]              # the two resident blocks per SM: any assignment is valid
    for n, ((bx, by), (r1, r2)) in enumerate(zip(boxes, res)):
        bw, bh = 310, 315
        body.append(rr(bx, by, bw, bh, "#111a2e", INK, 2, 14))
        body.append(text(bx + 16, by + 30, f"SM {n}", 19, INK, weight="bold"))
        body.append(text(bx + bw - 16, by + 30, "MC: one worker", 14, MUTED, "end"))
        body.append(text(bx + 16, by + 62, "resident blocks (occupancy)", 14, MUTED))
        for k, b in enumerate((r1, r2)):
            mc = Iso(13, bx + 16 + k * 139 + 69, by + 128)
            body += ghost_back(mc, 0, 0, 0, 4, 4, 4, "#dbeafe", 0, BLUE)
            body += chunk_voxels(mc, b % GX, b // GX % GY, b // (GX * GY))
            # a mini-block stands for 4 blocks, so a 4 x 1 x 4 layer is a 16-block strip and two layers are one warp:
            # every visible mini-block face is outlined in its warp's colour (2 warps per block)
            wcol = lambda y_: GREEN if (k * 2 + y_ // 2) in RUNNING[n] else WAIT
            for y_ in range(4):
                for i in range(4):
                    body.append(mc.poly([(i, y_, 4), (i + 1, y_, 4), (i + 1, y_ + 1, 4), (i, y_ + 1, 4)], wcol(y_), wcol(y_), 1.3, 0.4))
                    body.append(mc.poly([(4, y_, i), (4, y_, i + 1), (4, y_ + 1, i + 1), (4, y_ + 1, i)], wcol(y_), wcol(y_), 1.3, 0.4))
            for i in range(4):
                for j in range(4):
                    body.append(mc.poly([(i, 4, j), (i + 1, 4, j), (i + 1, 4, j + 1), (i, 4, j + 1)], wcol(3), wcol(3), 1.3, 0.4))
            body += ghost_front(mc, 0, 0, 0, 4, 4, 4, "#bfdbfe", 0, BLUE, 2)
            body.append(text(bx + 16 + k * 139 + 69 + 48, by + 133, f"b{b}", 17, BLUE, "start", "bold", MONO))
        for k, b in enumerate((r1, r2)):               # the SM's shared memory, one slice per resident block
            mx = bx + 16 + k * 139 + 5                  # centred under the block's cube; the pair is centred in the SM box
            body.append(rr(mx, by + 198, 129, 26, BLUE, "none", 0, 4, 0.2))
            body.append(rr(mx, by + 198, 129, 26, "none", BLUE, 1.5, 4))
            body.append(text(mx + 64.5, by + 216, f"shared mem, b{b}", 13, INK, "middle"))
        for k, b in enumerate((r1, r2)):               # the SM's register file: one pool, a private part per resident block
            mx = bx + 16 + k * 139 + 5
            body.append(rr(mx, by + 232, 129, 26, ORANGE, "none", 0, 4, 0.2))
            for i in range(1, 16):                                                    # one slice per thread
                body.append(line(mx + i * 129 / 16, by + 232, mx + i * 129 / 16, by + 258, ORANGE, 1, cap="butt"))
            body.append(rr(mx, by + 232, 129, 26, "none", ORANGE, 1.5, 4))
            body.append(text(mx + 64.5, by + 250, f"registers, b{b}", 13, INK, "middle", halo=True))
        body.append(text(bx + 16, by + 284, "green = running, gray = waiting on memory;", 13, MUTED))
        body.append(text(bx + 16, by + 300, "the SM runs a ready warp", 13, MUTED))

    # legend
    body.append(line(40, 580, 560, 580, "#d1d5db", 1))
    rows = [("SM (NVIDIA) = CU (AMD CDNA) or WGP (AMD RDNA)", "a worker thread in the pool"),
            ("a block stays on one SM", "until it finishes (no migration)"),
            ("occupancy", "how many blocks fit on an SM at once"),
            ("RTX 4090", "128 SMs = 128 workers")]
    for i, (a, b) in enumerate(rows):
        body.append(text(40, 612 + i * 44, a, 16, INK, weight="bold", family=MONO))
        body.append(text(40, 632 + i * 44, b, 15, MUTED))
    body.append(text(40, 790, "Unlike a CPU worker, an SM keeps many warps in flight at once.", 15, MUTED))
    return svg(W, H, body, "The grid as a queue, the block scheduler as a dispatcher, and SMs as workers")



# --------------------------------------------------------------------------
# 06: order, sync and shared memory
# --------------------------------------------------------------------------
def fig_order():
    W, H = 1300, 900
    body = [text(40, 48, "Inside a block you can sync. Between blocks you normally cannot.", 28, INK, weight="bold"),
            text(40, 76, "Same rule as Minecraft: a chunk must not depend on which neighbour happened to load first.", 17, MUTED)]

    # A: inside one block (translucent subchunk)
    body.append(text(40, 130, "Inside one block (MC subchunk)", 20, BLUE, weight="bold"))
    c = Iso(26, 195, 252)
    nx, ny, nz = 4, 4, 4
    body += ghost_back(c, 0, 0, 0, nx, ny, nz, "#dbeafe", 0, BLUE)
    for pts, col in (([(0, 0.7, 0), (nx, 0.7, 0), (nx, 0.7, nz), (0, 0.7, nz)], "#2a5a9a"),
                     ([(0, 0, nz), (nx, 0, nz), (nx, 0.7, nz), (0, 0.7, nz)], "#234b80"),
                     ([(nx, 0, 0), (nx, 0, nz), (nx, 0.7, nz), (nx, 0.7, 0)], "#1b3a64")):
        body.append(c.poly(pts, col, "none", 0, 1))
    for i in range(3):
        tx0 = 0.1 + i * 0.9                      # size 0.9 and spacing 0.9: the blocks touch
        body += c.block(tx0, 1.4, 1.7, "grass_top", "grass_side", size=0.9)
        body.append(c.outline(tx0, 1.4, 1.7, 0.9, ORANGE, 1.6))
    # the sync plane cuts the whole block, planks included: its nearest vertical edge runs down the planks'
    # front face; the rest of the plane below the floor is hidden inside the opaque slab
    body.append(c.poly([(3, 0.7, 0), (3, ny, 0), (3, ny, nz), (3, 0.7, nz)], "#9ca3af", "none", 0, 0.35))
    for a_, b_ in (((3, 0.7, 0), (3, ny, 0)), ((3, ny, 0), (3, ny, nz)), ((3, ny, nz), (3, 0, nz))):
        body.append(c.line(a_, b_, INK, 2, "7 5"))
    body += ghost_front(c, 0, 0, 0, nx, ny, nz, "#bfdbfe", 0, BLUE)
    for (px_, py_), (lx, ly), lab, sub, col in (
            (c.p(1.45, 2.3, 2.15), (360, 170), "CUDA threads t0, t1, ...", "MC: the blocks inside the subchunk", ORANGE),
            (c.p(3, 3.2, 2), (360, 232), "__syncthreads()", "a barrier: everyone waits at this plane", INK),
            (c.p(3.2, 0.7, 3.3), (360, 294), "__shared__ memory", "fast scratchpad of this block", BLUE)):
        body.append(line(px_, py_, lx - 8, ly - 5, col, 1.3))
        body.append(dot(px_, py_, col, 3.5))
        body.append(text(lx, ly, lab, 16, col, weight="bold", family=MONO))
        body.append(text(lx, ly + 20, sub, 14, MUTED))
    body.append(text(40, 380, "MC: the blocks in one subchunk can pause together and share a scratchpad.", 15, INK))

    # B: between blocks
    body.append(text(640, 130, "Between blocks: no order, no waiting", 20, BLUE, weight="bold"))
    runs = (("run 1", [3, 0, 2, 1]), ("run 2", [1, 3, 0, 2]))
    for k, (name, order) in enumerate(runs):
        yy = 160 + k * 66
        body.append(text(640, yy + 34, name, 16, MUTED, family=MONO))
        for i, blk in enumerate(order):
            mc = Iso(20, 740 + i * 84, yy + 22)
            body += mc.terrain_cube(0, 0, 0, "surface", 2, edge=BLUE, esw=1.8)
            body.append(text(740 + i * 84 + 24, yy + 30, f"b{blk}", 16, BLUE, "start", "bold", MONO))
        body += arrow(740 + 4 * 84 - 20, yy + 22, 740 + 4 * 84 + 20, yy + 22, "#9ca3af", 1.5)
    body.append(text(1076, 172, "time", 14, MUTED, "middle"))
    body.append(text(640, 312, "GPU: block 0 reads what block 1 wrote, no sync = data race", 15, "#dc2626", weight="bold"))
    body.append(text(640, 332, "same location, concurrent, a write, no synchronization", 14, MUTED))
    url = "https://blog.regehr.org/archives/490"       # John Regehr: race condition vs data race
    link = lambda t: f'<a href="{url}" target="_blank"><tspan fill="{BLUE}" text-decoration="underline">{t}</tspan></a>'
    for yy, line_ in ((362, "MC: if load order can change the result, that is a race condition,"),
                      (382, "and only a data race if chunk access is unsynchronized: " + link("blog.regehr.org/archives/490"))):
        body.append(text(640, yy, line_, 15, INK))

    # C: launches as generation stages (gantt)
    body.append(line(40, 402, W - 40, 402, "#d1d5db", 1))
    body.append(text(40, 440, "Kernel launches are the usual global sync (MC: generation stages)", 20, BLUE, weight="bold"))
    gx, gy, rowh, sc, bh = 130, 510, 66, 2.6, 24
    sms = ["SM 0", "SM 1", "SM 2"]
    # each SM keeps two blocks resident at once (two slots, as in figure 3); the same 8 blocks run in both
    # launches, placed differently
    k1 = [[[("b0", 100), ("b6", 60)], [("b3", 80)]], [[("b1", 60), ("b4", 120)], [("b7", 70)]], [[("b2", 90)], [("b5", 70)]]]
    k2 = [[[("b5", 70), ("b1", 90)], [("b6", 50)]], [[("b2", 110)], [("b0", 60), ("b7", 50)]], [[("b4", 100)], [("b3", 60)]]]
    ends = [sum(w for _, w in slot) for r in k1 for slot in r]
    barrier = gx + max(ends) * sc + 14
    for r, name in enumerate(sms):
        yy = gy + r * rowh
        body.append(text(gx - 14, yy + 33, name, 15, MUTED, "end", family=MONO))
        for si in range(2):
            ys = yy + si * (bh + 4)
            xx = gx
            for lab, wd in k1[r][si]:
                body.append(rr(xx, ys, wd * sc - 4, bh, "#1e3a5f", BLUE, 2, 4))
                body.append(text(xx + wd * sc / 2 - 2, ys + 17, lab, 13, "#ffffff", "middle", "bold", MONO, halo=True))
                xx += wd * sc
            if xx < barrier - 14:
                body.append(rr(xx, ys, barrier - 14 - xx, bh, "#f3f4f6", "#d1d5db", 1, 6))
                if barrier - 14 - xx > 50:
                    body.append(text((xx + barrier - 14) / 2, ys + 17, "idle", 12, MUTED, "middle"))
            xx = barrier + 14
            for lab, wd in k2[r][si]:
                body.append(rr(xx, ys, wd * sc - 4, bh, "#134e4a", "#2dd4bf", 2, 4))
                body.append(text(xx + wd * sc / 2 - 2, ys + 17, lab, 13, "#ffffff", "middle", "bold", MONO, halo=True))
                xx += wd * sc
    body.append(line(barrier, gy - 22, barrier, gy + 3 * rowh - 8, INK, 3, cap="butt"))
    body.append(text(barrier, gy - 30, "end of launch 1", 14, INK, "middle", "bold", MONO))
    body.append(text(gx, gy - 30, "launch 1 (e.g. structures)", 15, BLUE, weight="bold"))
    body.append(text(barrier + 14, gy + 3 * rowh + 16, "launch 2 (e.g. features): starts after all of launch 1 is done", 15, "#0f766e", weight="bold"))
    body.append(text(40, 756, "MC: worldgen's ChunkStatus stages (structures, then features, ...). Running a stage on a chunk needs the", 15, INK))
    body.append(text(40, 776, "chunks around it (up to 8 away) to have reached an earlier stage; a launch boundary is the strict, global version.", 15, INK))
    body.append(text(40, 806, "Inside a launch, the order of the blocks is free (each SM keeps two blocks resident, placed differently each launch). Between launches, the order is guaranteed.", 15, INK))
    body.append(text(40, 846, "Best of all, make each block depend only on its own inputs, like per-chunk seeded worldgen:", 15, INK))
    body.append(text(40, 870, "then the order stops mattering and no sync is needed.", 15, INK))
    return svg(W, H, body, "Shared memory and syncthreads inside a block, no ordering between blocks, kernel launches as stages")


# --------------------------------------------------------------------------
# One terrain for the whole figure: a block-level heightmap of the 64 x 48 block world
# (4 x 3 subchunks wide). The world view samples it in 4-block tiles, the zoomed
# subchunk draws it block by block, so both show the same grass, dirt and stone.
# --------------------------------------------------------------------------
def _surface(X, Z):
    """Natural rolling terrain, shaped under the highlighted subchunk (3, 1, 2) around warp 3.

    Warp 3 is threadIdx.y = 6..7 at z = 0. Along that back row the ground is 6 or 7 blocks into
    the subchunk, so the lower strip is inside the ground and the upper strip is half grass, half
    air. In front the ground is always below the warp's top strip and rises at most one block per row.
    """
    natural = (15 + 4.5 * math.sin(0.11 * X + 0.6) + 3.5 * math.sin(0.15 * Z + 1.3)
               + 2.5 * math.sin(0.09 * (X + Z) + 2) + 1.2 * math.sin(0.35 * X + 0.2 * Z)
               + 4 * math.exp(-((X - 54) ** 2 + (Z - 40) ** 2) / (2 * 11 ** 2)) + 0.698)
    d = math.hypot(max(48 - X, 0, X - 63), max(32 - Z, 0, Z - 47))
    if d == 0:                                     # inside the highlighted subchunk
        k = Z - 32                                 # rows in front of the warp
        if k == 0:
            return 16 + (6 if (X - 48) in AIR_LANES else 7)
        # strictly below the warp's top strip (at most 7); one smooth, low-frequency dip down to 5 (broad terraces, not noise)
        dip = int(2.9 * (0.5 + 0.5 * math.sin(0.2 * X + 0.17 * Z + 1.2)) ** 1.6)
        return 16 + min(5 + k, 6 - dip)
    w = min(1.0, d / 10)                           # blend back to the natural hills over 10 blocks
    return 23 * (1 - w) + natural * w


AIR_LANES = {0, 1, 2, 3, 8, 9, 10, 12, 13}        # columns where the warp's upper strip is air


def surface_height(X, Z):
    """Number of solid blocks in world column (X, Z): y = 0 .. height - 1."""
    return max(4, round(_surface(X, Z)))


def tile_height(tx, tz):
    """The same terrain at 4-block resolution (one tile = 4 x 4 x 4 blocks)."""
    return round(sum(surface_height(4 * tx + i, 4 * tz + j) for i in range(4) for j in range(4)) / 64)


def _material(y, top, dirt_depth):
    if y == top - 1:
        return ("grass_top", "grass_side")
    if y >= top - 1 - dirt_depth:
        return ("dirt", "dirt")
    return ("stone", "stone")


def terrain_voxels(iso, nx, nz, height, dirt_depth, y_base=0, edge=False, overlay=(), mat_height=None,
                   tint_of=None):
    """Draw solid columns far to near, emitting only the faces a viewer can see.

    height(x, z) = solid blocks counted from y_base's world origin; y_base shifts the drawing
    window up (used for the zoomed subchunk, which only shows world y >= y_base).
    overlay = [(depth, [svg, ...])]: extra drawings (e.g. grid lines) merged into the same
    far-to-near order, so blocks in front of them hide them. depth = x + y + z of the
    drawing's midpoint; a block's depth is its centre's x + y + z.
    mat_height(x, z) = the true column height when height() is clipped (picks grass/dirt/stone);
    tint_of(x, y, z) = None or (colour, opacity) laid over that block (e.g. to dim it).
    """
    items = []
    for x in range(nx):
        for z in range(nz):
            h = height(x, z)
            for y in range(max(0, y_base), h):
                show = []
                if z + 1 >= nz or height(x, z + 1) <= y:
                    show.append("left")
                if x + 1 >= nx or height(x + 1, z) <= y:
                    show.append("right")
                if y == h - 1:
                    show.append("top")
                if not show:
                    continue
                top, side = _material(y, mat_height(x, z) if mat_height else h, dirt_depth)
                tint, op = tint_of(x, y, z) if tint_of and tint_of(x, y, z) else (None, 0.45)
                items.append((x + (y - y_base) + z + 1.5, 0,
                              iso.block(x, y - y_base, z, top, side, tint=tint, tint_op=op,
                                        show=tuple(show), edge=edge)))
    items += [(depth, 1, els) for depth, els in overlay]
    items.sort(key=lambda t: (t[0], t[1]))          # equal depth: the block first, then the line
    flat = [e for _, _, els in items for e in els]
    # seam underlays go first, under every block and line, so they fill seams but never poke over a line
    return [e for e in flat if 'data-u="1"' in e] + [e for e in flat if 'data-u="1"' not in e]


def grid_overlay(t, GX, GY, GZ, hot=lambda c: False, cold_solid=None, solid=None):
    """The subchunk grid as tile-length segments for terrain_voxels(overlay=...).

    Each edge shared by several subchunks is drawn once. Edges of a subchunk for which hot(chunk)
    is true are blue, the rest a faint white.
    """
    edges = {}
    for y in range(GY):
        for x in range(GX):
            for zz in range(GZ):
                for f in ([(x, y, zz + 1), (x + 1, y, zz + 1), (x + 1, y + 1, zz + 1), (x, y + 1, zz + 1)],
                          [(x + 1, y, zz), (x + 1, y, zz + 1), (x + 1, y + 1, zz + 1), (x + 1, y + 1, zz)],
                          [(x, y + 1, zz), (x + 1, y + 1, zz), (x + 1, y + 1, zz + 1), (x, y + 1, zz + 1)]):
                    for e1, e2 in zip(f, f[1:] + f[:1]):
                        k = tuple(sorted((e1, e2)))
                        edges[k] = edges.get(k, False) or hot((x, y, zz))
    out = []
    for (e1, e2), is_hot in sorted(edges.items()):
        A = [4 * c for c in e1]
        axis = next(i for i in range(3) if e1[i] != e2[i])
        for i in range(4):
            P = list(A)
            P[axis] += i
            Q = list(P)
            Q[axis] += 1
            (x1, y1), (x2, y2) = t.p(*P), t.p(*Q)
            # run 0.3 px past the far end so consecutive segments overlap: butt ends meeting exactly leave an
            # antialiased notch at every joint
            ln = math.hypot(x2 - x1, y2 - y1) or 1
            x2, y2 = x2 + (x2 - x1) / ln * 0.5, y2 + (y2 - y1) / ln * 0.5
            col, sw, op = (BLUE, 1.3, 1) if is_hot else ("#ffffff", 0.8, 0.2)
            if cold_solid and not is_hot:       # opaque, so the overlapping joints cannot show as dots
                col, op = cold_solid, 1
            depth = sum(P) + 0.5
            if solid:
                # visible iff no solid tile lies in front of the segment along the view ray (1, 1, 1); visible
                # segments are drawn on top of all blocks, so a block touching the edge cannot half-cover it
                mid = [P[k] + (0.5 if k == axis else 0) for k in range(3)]
                if any(solid(*(math.floor(mid[k] + 0.25 + 0.5 * j) for k in range(3))) for j in range(0, 40)):
                    continue
                depth = 1e9
            out.append((depth, [line(x1, y1, x2, y2, col, sw, cap="butt")
                                       .replace("/>", f' stroke-opacity="{op}"/>')]))
    return out


def chunk_voxels(iso, bx, by, bz, tint_of=None):
    """One subchunk (blockIdx bx, by, bz) cut out of the shared world, at 4-block tile resolution."""
    th = lambda x, z: tile_height(4 * bx + x, 4 * bz + z)
    return terrain_voxels(iso, 4, 4, lambda x, z: min(th(x, z), 4 * by + 4), 1, y_base=4 * by,
                          mat_height=th, tint_of=tint_of)


def xray_strips(iso, N, y0):
    """A warp (z = 0, y = y0..y0+1) as a see-through selection box, like WorldEdit's."""
    out = []
    for yy in (y0, y0 + 1):
        for xx in range(N):
            out.append(iso.poly([(xx, yy, 1), (xx + 1, yy, 1), (xx + 1, yy + 1, 1), (xx, yy + 1, 1)],
                                GREEN, "#4ade80", 0.8, 0.42))
            if yy == y0 + 1:
                out.append(iso.poly([(xx, y0 + 2, 0), (xx + 1, y0 + 2, 0), (xx + 1, y0 + 2, 1), (xx, y0 + 2, 1)],
                                    GREEN, "#4ade80", 0.8, 0.42))
        out.append(iso.poly([(N, yy, 0), (N, yy, 1), (N, yy + 1, 1), (N, yy + 1, 0)],
                            GREEN, "#4ade80", 0.8, 0.42))
    out.append(iso.poly([(0, y0, 1), (N, y0, 1), (N, y0 + 2, 1), (0, y0 + 2, 1)], "none", "#4ade80", 0.8))
    return out


def ghost_back(iso, x0, y0, z0, nx, ny, nz, fill, op, edge):
    """Back faces and hidden edges of a translucent box (draw before the contents)."""
    x1, y1, z1 = x0 + nx, y0 + ny, z0 + nz
    out = [iso.poly(f, fill, "none", 0, op) for f in (
        [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
        [(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)],
        [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)])]
    for e in ((x1, y0, z0), (x0, y1, z0), (x0, y0, z1)):
        out.append(iso.line((x0, y0, z0), e, edge, 1.3, "5 4"))
    return out


def ghost_front(iso, x0, y0, z0, nx, ny, nz, fill, op, edge, sw=2.5):
    """Front faces and visible edges of a translucent box (draw after the contents)."""
    x1, y1, z1 = x0 + nx, y0 + ny, z0 + nz
    return [iso.poly(f, fill, edge, sw, op) for f in (
        [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
        [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)])]


STRIP0 = ("#4ade80", "#16a34a", "#15803d")     # lanes 0..15 of the highlighted warp (its lower strip)
STRIP1 = ("#86efac", "#22c55e", "#16a34a")     # lanes 16..31 (its upper strip)
WARP = 3                                       # the highlighted warp: threadIdx.y = 2 * WARP and 2 * WARP + 1 at z = 0


def warp_cube(iso, N=16, lane_lines=True):
    """Translucent subchunk with the highlighted warp (two strips at z = 0) standing on the warps below it."""
    out = ghost_back(iso, 0, 0, 0, N, N, N, "#dbeafe", 0, BLUE)
    for k in range(WARP + 1):                      # warps below the highlighted one are ground; above is air
        for yy in (2 * k, 2 * k + 1):
            for xx in range(N):
                if k == WARP:
                    show = ("left",) + (("top",) if yy == 2 * k + 1 else ()) + (("right",) if xx == N - 1 else ())
                    out += iso.block(xx, yy, 0, "stone", tint=GREEN, tint_op=0.5, show=show)
                else:
                    show = ("left",) + (("right",) if xx == N - 1 else ())
                    out += iso.block(xx, yy, 0, "stone", show=show)
    if lane_lines:
        for yy in (2 * WARP, 2 * WARP + 1):
            for i in range(1, N):
                out.append(iso.line((i, yy, 1), (i, yy + 1, 1), "#ffffff", 0.8))
    return out



# --------------------------------------------------------------------------
# 05: warp behaviour: lockstep and shuffle in 3D, divergence and coalescing as strips
# --------------------------------------------------------------------------
TEXFILL = {"stone": ("stone", None), "dirt": ("dirt", None)}


def fig_warp_behaviour():
    SH = 385                                  # room for the bigger zoomed subchunk
    W, H = 1220, 1150 + SH
    c, x0, N = 24, 60, 32
    body = [text(40, 48, "What a warp does: five things to know", 28, INK, weight="bold"),
            text(40, 76, f"Warp {WARP} is two strips of 16 blocks in a subchunk; flattened it is lanes 0 to 31.", 17, MUTED),
            text(40, 100, "AMD calls a warp a wavefront (or wave), with 32 or 64 lanes depending on the GPU.", 15, MUTED)]

    # ---- 1 + 2: lockstep and shuffle in the translucent subchunk
    z = Iso(20, 610, 450)
    N16, HX, HY, HZ = 16, 3, 1, 2                      # the same subchunk (blockIdx) and terrain as figure 1
    Y0 = 2 * WARP
    BASE = HY * N16
    col = lambda x, zq: surface_height(HX * N16 + x, HZ * N16 + zq)
    body += ghost_back(z, 0, 0, 0, N16, N16, N16, "#dbeafe", 0, BLUE)
    body += terrain_voxels(z, N16, N16, lambda x, zq: min(col(x, zq), BASE + N16), 3, y_base=BASE)
    body += xray_strips(z, N16, Y0)
    lanes = {4: (4, Y0), 11: (11, Y0), 2: (2, Y0)}  # lane -> (threadIdx.x, threadIdx.y) at z = 0
    for lx_, ly_ in lanes.values():
        body.append(z.outline(lx_, ly_, 0, 1, ORANGE, 1.6))
    CX, CZ = 9, 13
    body += z.creeper(CX + 0.5, col(CX, CZ) - BASE, CZ + 0.5, 1)
    for yy in (Y0, Y0 + 1):
        for i in range(N16):
            lx, ly = z.p(i + 0.5, yy + 0.5, 1)
            body.append(text(lx, ly + 4, str(i + 16 * (yy - Y0)), 10, "#ffffff", "middle", "bold", MONO))
    src = z.p(4.5, Y0 + 0.5, 1)                        # lane 4 supplies its v; lanes 2 and 11 receive it
    for dst_lane, below in ((11, False), (2, True)):
        dx_, dy_ = lanes[dst_lane]
        p1 = z.p(dx_ + 0.5, dy_ + 0.5, 1)
        mx_, my_ = (src[0] + p1[0]) / 2, (src[1] + p1[1]) / 2
        ex_, ey_ = p1[0] - src[0], p1[1] - src[1]
        nx_, ny_ = -ey_, ex_                                   # perpendicular; bow it upward on screen
        if (ny_ > 0) != below:                                 # below = bow the arrow under the strip
            nx_, ny_ = -nx_, -ny_
        k_ = 0.9 if below else 0.45                           # the arrow under the strip bows further
        cx_, cy_ = mx_ + nx_ * k_, my_ + ny_ * k_
        t = 0.9
        qx_ = (1 - t) ** 2 * src[0] + 2 * (1 - t) * t * cx_ + t * t * p1[0]
        qy_ = (1 - t) ** 2 * src[1] + 2 * (1 - t) * t * cy_ + t * t * p1[1]
        body.append(f'<path d="M {src[0]:.1f} {src[1]:.1f} Q {cx_:.1f} {cy_:.1f} {p1[0]:.1f} {p1[1]:.1f}" '
                    f'fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
        body += arrow(qx_, qy_, p1[0], p1[1], ORANGE, 2.5)
    body += ghost_front(z, 0, 0, 0, N16, N16, N16, "#bfdbfe", 0, BLUE, 2)

    ty = 825                                           # the three notes sit in columns under the render
    cols = (60, 440, 820)
    body.append(text(cols[0], ty, "Lockstep", 18, GREEN, weight="bold"))
    body.append(text(cols[0], ty + 24, "All 32 green lanes run the same", 15, INK))
    body.append(text(cols[0], ty + 44, "instruction at the same moment.", 15, INK))
    body.append(text(cols[0], ty + 64, "MC: one /fill on two strips of blocks,", 15, INK))
    body.append(text(cols[0], ty + 84, "not 32 separate scripts.", 15, INK))
    body.append(text(cols[1], ty, "Lane ID", 18, GREEN, weight="bold"))
    body.append(text(cols[1], ty + 24, "lane = linear % 32.", 15, INK))
    body.append(text(cols[1], ty + 44, f"The lower strip (y = {Y0}) is lanes 0 to 15,", 15, INK))
    body.append(text(cols[1], ty + 64, f"the strip above it (y = {Y0 + 1}) is lanes", 15, INK))
    body.append(text(cols[1], ty + 84, "16 to 31.", 15, INK))
    body.append(text(cols[2], ty, "Shuffle", 18, ORANGE, weight="bold"))
    body.append(text(cols[2], ty + 24, "__shfl_sync(mask_2_11, v, 4):", 15, INK, family=MONO))
    body.append(text(cols[2], ty + 44, "lanes 2 and 11 read lane 4's v", 15, INK, family=MONO))
    body.append(text(cols[2], ty + 64, "straight from its register, no memory", 15, INK))
    body.append(text(cols[2], ty + 84, "involved. Every lane in the mask gets it;", 15, INK))
    body.append(text(cols[2], ty + 104, "two are drawn. MC: blocks copying a neighbour.", 15, INK))

    def strip(y, fills, numbers=True, stroke="#ffffff", op=None):
        out = []
        for i in range(N):
            o = op[i] if op else 1
            textured = fills[i] in TEXFILL
            if textured:
                tex_, tint_ = TEXFILL[fills[i]]
                out.append(tile(tex_, x0 + i * c, y, c, o))
                if tint_:
                    out.append(rect(x0 + i * c, y, c, c, tint_).replace("/>", f' fill-opacity="{0.5 * o}"/>').replace(f'fill="{tint_}" stroke', f'fill="{tint_}" stroke', 1))
                out.append(rect(x0 + i * c, y, c, c, "none", stroke, 1).replace("/>", f' opacity="{o}"/>'))
            else:
                out.append(rect(x0 + i * c, y, c, c, fills[i], stroke, 1).replace("/>", f' opacity="{o}"/>'))
            if numbers:
                out.append(text(x0 + i * c + c / 2, y + c / 2 + 4, str(i), 10,
                                "#ffffff" if textured or fills[i] == GREEN else INK,
                                "middle", "bold" if textured else "normal", MONO, halo=textured))
        return out

    side = x0 + N * c + 16

    # ---- 3 divergence
    y = 640 + SH
    stone, dirt = "stone", "dirt"
    kinds = [stone if (i < 10 or i >= 20) else dirt for i in range(N)]
    body.append(text(40, y - 30, "Divergence:  if (block == STONE) A(); else B();", 20, GREEN, weight="bold"))
    body += strip(y, kinds)
    body.append(text(side, y + 12, "example: each lane's block,", 14, MUTED))
    body.append(text(side, y + 30, "chosen to split the warp", 14, MUTED))
    body += strip(y + 46, kinds, numbers=False, op=[1 if k == stone else 0.15 for k in kinds])
    body.append(text(side, y + 46 + 17, "pass 1: run A, dirt lanes masked off", 14, INK))
    body += strip(y + 80, kinds, numbers=False, op=[1 if k == dirt else 0.15 for k in kinds])
    body.append(text(side, y + 80 + 17, "pass 2: run B, stone lanes masked off", 14, INK))
    body.append(text(x0, y + 80 + c + 26, "The warp pays for both passes. A strip of all stone (or all dirt) pays for one.", 15, INK))

    # ---- 4 coalescing
    y = 880 + SH
    body.append(text(40, y - 36, "Coalescing: a warp should touch as few memory lines as possible", 20, GREEN, weight="bold"))
    for k, (label, good) in enumerate((("good: lane i reads address 5 * i % 32", True), ("bad: lane i reads address 32 * i", False))):
        yy = y + k * 150
        body += strip(yy, [GREEN] * N, numbers=False)
        body += strip(yy + 72, [MEM_FILL] * N, numbers=False, stroke="#9ca3af")
        for i in range(N):
            j = (i * 5) % N if good else i              # good: a shuffle of one line; bad: lane i in its own line
            body.append(line(x0 + i * c + c / 2, yy + c, x0 + j * c + c / 2, yy + 72,
                             "#16a34a" if good else "#dc2626", 1.4))
        body.append(text(side, yy + 17, "lanes", 14, MUTED))
        body.append(text(side, yy + 72 + 17, "one 128-byte line, 32 words" if good else "32 cells = 32 different 128-byte lines", 14, MUTED))
        body.append(text(x0, yy - 8, label, 15, GREEN if good else "#dc2626", weight="bold", family=MONO))
        body.append(text(side, yy + 46, "1 transaction: the order does not matter" if good else "32 transactions: one per line", 14,
                         GREEN if good else "#dc2626", weight="bold"))
        if not good:
            body.append(text(side, yy + 64, "measured: about 6x slower than the good case", 14, MUTED))
    return svg(W, H, body, "Warp lockstep and shuffle in a translucent subchunk, plus divergence and coalescing")


# --------------------------------------------------------------------------
# 01: the world, and one translucent subchunk with a warp and a thread inside it
# --------------------------------------------------------------------------
def fig_world():
    W, H = 1500, 935
    N = 16
    body = [text(40, 52, "A CUDA launch as a Minecraft world", 30, INK, weight="bold"),
            text(40, 82, "Same shape, different names. Blue = block / subchunk, orange = thread / block, "
                         "green = warp.", 17, MUTED)]

    # ---- the world: gridDim = (4, 2, 3) subchunks -----------------------
    GX, GY, GZ = 4, 2, 3
    HX, HY, HZ = 3, 1, 2                 # highlighted blockIdx
    w = Iso(52, 215, 270)
    grey = ("#e5e7eb", "#d1d5db", "#bfc3c9")
    hot = ("#93c5fd", "#60a5fa", "#3b82f6")
    t4 = Iso(13, w.ox, w.oy)                       # one tile = 4 blocks = a quarter subchunk
    grid = grid_overlay(t4, GX, GY, GZ,
                        solid=lambda x, y, z: 0 <= x < 4 * GX and 0 <= z < 4 * GZ and 0 <= y < tile_height(x, z))
    body += ghost_back(w, HX, HY, HZ, 1, 1, 1, "#dbeafe", 0.22, BLUE)
    body += terrain_voxels(t4, 4 * GX, 4 * GZ, tile_height, 1, overlay=grid)
    body += ghost_front(w, HX, HY, HZ, 1, 1, 1, "#bfdbfe", 0.16, BLUE, 2.5)
    for i in range(GX):
        px, py = w.p(i + 0.5, 0, GZ)
        body.append(text(px - 10, py + 18, str(i), 14, MUTED, "middle"))
    px, py = w.p(GX / 2, 0, GZ)
    body.append(text(px - 26, py + 44, "blockIdx.x", 15, BLUE, "middle", "bold", MONO, rot=30))
    for k in range(GZ):
        px, py = w.p(GX, 0, k + 0.5)
        body.append(text(px + 10, py + 18, str(k), 14, MUTED, "middle"))
    px, py = w.p(GX, 0, GZ / 2)
    body.append(text(px + 26, py + 44, "blockIdx.z", 15, BLUE, "middle", "bold", MONO, rot=-30))
    for j in range(GY):
        px, py = w.p(0, j + 0.5, GZ)
        body.append(text(px - 14, py + 5, str(j), 14, MUTED, "end"))
    px, py = w.p(0, GY / 2, GZ)
    body.append(text(px - 40, py, "blockIdx.y", 15, BLUE, "middle", "bold", MONO, rot=-90))

    body.append(text(40, 124, "CUDA grid (MC world)", 18, INK, weight="bold"))
    body.append(text(40, 148, f"gridDim = ({GX}, {GY}, {GZ}) blocks", 15, MUTED, family=MONO))
    gx, gy = w.p(0, GY, 1.2)
    body.append(line(110, 158, gx + 4, gy - 3, MUTED, 1.5, "4 4"))
    body.append(text(40, 560, "A real MC chunk (16x16x256) is a column of 16 subchunks:", 14, MUTED))
    body.append(text(40, 580, "a group of CUDA blocks, not one block.", 14, MUTED))

    # ---- the zoomed subchunk: translucent, warp 0 and one thread inside ---
    z = Iso(19, 930, 480)
    WY = 2 * WARP                        # warp 3 = threadIdx.y 6..7 at z = 0
    TX, TY, TZ = 5, WY + 1, 0            # threadIdx: lane 21 of that warp
    for a, b in (((HX, HY + 1, HZ), (0, N, 0)), ((HX + 1, HY, HZ + 1), (0, 0, N))):
        (x1, y1), (x2, y2) = w.p(*a), z.p(*b)
        body.append(line(x1, y1, x2, y2, BLUE, 1.5, "6 5"))
    BASE = HY * N                                   # world y of the subchunk's bottom layer
    col = lambda x, zq: surface_height(HX * N + x, HZ * N + zq)
    body += ghost_back(z, 0, 0, 0, N, N, N, "#dbeafe", 0, BLUE)
    body += terrain_voxels(z, N, N, lambda x, zq: min(col(x, zq), BASE + N), 3, y_base=BASE)
    body += xray_strips(z, N, WY)
    body.append(z.outline(TX, TY, TZ, 1, ORANGE, 1.6))
    CX, CZ = 9, 13                       # the creeper stands on the ground at threadIdx.x = 9, z = 13
    body += z.creeper(CX + 0.5, col(CX, CZ) - BASE, CZ + 0.5, 1)
    for yy in (WY, WY + 1):
        for i in range(N):
            lx, ly = z.p(i + 0.5, yy + 0.5, 1)
            body.append(text(lx, ly + 3.5, str(i + 16 * (yy - WY)), 8.5, "#ffffff", "middle", "bold", MONO))
    body += ghost_front(z, 0, 0, 0, N, N, N, "#bfdbfe", 0, BLUE)

    for i in (0, N - 1):
        px, py = z.p(i + 0.5, 0, N)
        body.append(text(px - 8, py + 16, str(i), 13, MUTED, "middle"))
        px, py = z.p(N, 0, i + 0.5)
        body.append(text(px + 8, py + 16, str(i), 13, MUTED, "middle"))
        px, py = z.p(0, i + 0.5, N)
        body.append(text(px - 10, py + 5, str(i), 13, MUTED, "end"))
    px, py = z.p(N / 2, 0, N)
    body.append(text(px - 26, py + 42, "threadIdx.x", 15, ORANGE, "middle", "bold", MONO, rot=30))
    px, py = z.p(N, 0, N / 2)
    body.append(text(px + 26, py + 42, "threadIdx.z", 15, ORANGE, "middle", "bold", MONO, rot=-30))
    px, py = z.p(0, N / 2, N)
    body.append(text(px - 40, py, "threadIdx.y", 15, ORANGE, "middle", "bold", MONO, rot=-90))

    # ---- callouts -------------------------------------------------------
    cx, cy = w.p(HX + 1, HY + 0.5, HZ + 0.5)
    body.append(line(cx, cy, 420, cy, BLUE, 2))
    body.append(dot(cx, cy, BLUE))
    body.append(text(430, cy - 6, "CUDA block (MC subchunk)", 17, BLUE, weight="bold", halo=True))
    body.append(text(430, cy + 17, f"blockIdx = ({HX}, {HY}, {HZ})", 14, MUTED, family=MONO, halo=True))
    body.append(text(430, cy + 37, "blockDim = (16, 16, 16)", 14, MUTED, family=MONO, halo=True))

    tx, ty = z.p(TX + 1, TY + 1, TZ + 0.5)
    LX = 1110                                   # the label sits up and to the right, so the leader is slanted
    body.append(line(tx, ty, LX - 8, 122, ORANGE, 2))
    body.append(dot(tx, ty, ORANGE))
    body.append(text(LX, 126, "CUDA thread (MC block)", 19, ORANGE, weight="bold", halo=True))
    body.append(text(LX, 148, f"threadIdx = ({TX}, {TY}, {TZ})  =  lane {(TX + 16 * TY) % 32} of warp {(TX + 16 * TY) // 32}",
                     14, MUTED, family=MONO, halo=True))

    wx, wy = z.p(N, WY + 1, 0.5)
    body.append(line(wx, wy, 1236, wy + 8, GREEN, 2))
    body.append(dot(wx, wy, GREEN))
    body.append(text(1246, wy + 8, "CUDA warp", 19, GREEN, weight="bold", halo=True))
    body.append(text(1246, wy + 30, "32 threads in lockstep", 14, MUTED, halo=True))
    body.append(text(1246, wy + 50, "= two strips of 16 blocks", 14, MUTED, halo=True))
    body.append(text(1246, wy + 70, "numbers on the strips = lane IDs", 14, MUTED, halo=True))

    # ---- formulas -------------------------------------------------------
    body.append(line(40, 818, W - 40, 818, "#d1d5db", 1))
    FX = 182                                  # the two columns (636 + 124 gap + 376 wide) centred on the canvas
    for n, (axis, ax, tx_) in enumerate((("x", HX, TX), ("y", HY, TY), ("z", HZ, TZ))):
        yy = 852 + n * 28
        body.append(text(FX, yy,
                         f"{axis} = {tsp('blockIdx.' + axis, BLUE)} * {tsp('blockDim.' + axis, BLUE)} + "
                         f"{tsp('threadIdx.' + axis, ORANGE)}  =  "
                         f"{tsp(ax, BLUE)} * {tsp(16, BLUE)} + {tsp(tx_, ORANGE)}  =  "
                         f"{tsp(ax * 16 + tx_, INK)}",
                         18, INK, family=MONO, weight="normal"))
    lin = TX + TY * 16 + TZ * 256
    body.append(text(FX + 760, 852, f"{tsp('linear', ORANGE)} = {TX} + {TY} * 16 + {TZ} * 256 = {lin}", 18, INK,
                     family=MONO, weight="normal"))
    body.append(text(FX + 760, 880, f"{tsp('warp', GREEN)} = {lin} / 32 = {lin // 32}", 18, INK, family=MONO,
                     weight="normal"))
    body.append(text(FX + 760, 908, f"{tsp('lane', GREEN)} = {lin} % 32 = {lin % 32}", 18, INK, family=MONO,
                     weight="normal"))
    return svg(W, H, body, "A CUDA grid, block, warp and thread drawn as a Minecraft world with a translucent subchunk")


if __name__ == "__main__":
    for name, fn in (("01-world-and-subchunk.svg", fig_world), ("02-index-1d.svg", fig_1d),
                     ("03-sm-scheduler.svg", fig_sm), ("04-warp-behaviour.svg", fig_warp_behaviour),
                     ("05-order-and-sync.svg", fig_order)):
        (OUT / name).write_text(fn(), encoding="utf-8")
        print("wrote", OUT / name)
