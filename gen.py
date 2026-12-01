#!/usr/bin/env python3
"""Generate the "CUDA thread indexing in Minecraft terms" SVGs.

Run:  python3 gen.py
Writes 01-world.svg, 02-index-1d.svg and 03-warp.svg next to this script.

Legend used everywhere:
  blue   = CUDA block  = Minecraft subchunk (16x16x16)
  orange = CUDA thread = Minecraft block
  green  = CUDA warp   = 32 consecutive threads of a block
"""
import math
from pathlib import Path

OUT = Path(__file__).resolve().parent
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
SANS = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
BLUE, ORANGE, GREEN = "#2563eb", "#ea580c", "#16a34a"
INK, MUTED, BG = "#1f2937", "#6b7280", "#fafafa"


def svg(w, h, body, title):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" '
        f'width="{w}" height="{h}" role="img" aria-label="{title}">\n'
        f"<title>{title}</title>\n"
        f'<rect width="{w}" height="{h}" fill="{BG}"/>\n' + "\n".join(body) + "\n</svg>\n"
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

    def poly(self, pts, fill, stroke, sw: float):
        s = " ".join(f"{self.p(*q)[0]:.1f},{self.p(*q)[1]:.1f}" for q in pts)
        return (f'<polygon points="{s}" fill="{fill}" stroke="{stroke}" '
                f'stroke-width="{sw}" stroke-linejoin="round"/>')

    def cuboid(self, x0, y0, z0, dx, dy, dz, fills, stroke, sw: float = 1):
        x1, y1, z1 = x0 + dx, y0 + dy, z0 + dz
        top = [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]
        right = [(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)]
        left = [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
        return [self.poly(left, fills[1], stroke, sw),
                self.poly(right, fills[2], stroke, sw),
                self.poly(top, fills[0], stroke, sw)]

    def line(self, a, b, stroke, sw: float = 1, dash=None):
        (x1, y1), (x2, y2) = self.p(*a), self.p(*b)
        return line(x1, y1, x2, y2, stroke, sw, dash, cap="butt")


# --------------------------------------------------------------------------
# 01: the world, one subchunk zoomed in
# --------------------------------------------------------------------------
def fig_world():
    W, H = 1400, 890
    body = [text(40, 52, "A CUDA launch as a Minecraft world", 30, INK, weight="bold"),
            text(40, 82, "Same shape, different names. Blue = block / subchunk, "
                         "orange = thread / block.", 17, MUTED)]

    # ---- the world: gridDim = (4, 2, 3) subchunks -----------------------
    GX, GY, GZ = 4, 2, 3
    HX, HY, HZ = 3, 1, 2            # highlighted blockIdx
    w = Iso(68, 250, 310)
    grey = ("#e5e7eb", "#d1d5db", "#bfc3c9")
    hot = ("#93c5fd", "#60a5fa", "#3b82f6")
    for y in range(GY):
        for x in range(GX):
            for z in range(GZ):
                if (x, y, z) == (HX, HY, HZ):
                    body += w.cuboid(x, y, z, 1, 1, 1, hot, "#1e3a8a", 2.5)
                else:
                    body += w.cuboid(x, y, z, 1, 1, 1, grey, "#6b7280", 1)

    # tick labels along the world's front edges
    for i in range(GX):
        px, py = w.p(i + 0.5, 0, GZ)
        body.append(text(px - 10, py + 18, str(i), 15, MUTED, "middle"))
    px, py = w.p(GX / 2, 0, GZ)
    body.append(text(px - 28, py + 46, "blockIdx.x", 16, BLUE, "middle", "bold", MONO, rot=30))
    for k in range(GZ):
        px, py = w.p(GX, 0, k + 0.5)
        body.append(text(px + 10, py + 18, str(k), 15, MUTED, "middle"))
    px, py = w.p(GX, 0, GZ / 2)
    body.append(text(px + 28, py + 46, "blockIdx.z", 16, BLUE, "middle", "bold", MONO, rot=-30))
    for j in range(GY):
        px, py = w.p(0, j + 0.5, GZ)
        body.append(text(px - 16, py + 5, str(j), 15, MUTED, "end"))
    px, py = w.p(0, GY / 2, GZ)
    body.append(text(px - 44, py, "blockIdx.y", 16, BLUE, "middle", "bold", MONO, rot=-90))

    # grid label
    body.append(text(40, 124, "CUDA grid (MC world)", 18, INK, weight="bold"))
    body.append(text(40, 148, f"gridDim = ({GX}, {GY}, {GZ}) blocks", 15, MUTED, family=MONO))
    gx, gy = w.p(0, GY, 1.2)
    body.append(line(110, 158, gx + 6, gy - 4, MUTED, 1.5, "4 4"))

    # ---- the zoomed subchunk: blockDim = (16, 16, 16) -------------------
    z = Iso(17, 1120, 410)
    N = 16
    # funnel from the highlighted subchunk to the zoom (drawn first, sits behind)
    for a, b in (((HX, HY + 1, HZ), (0, N, 0)), ((HX + 1, HY, HZ + 1), (0, 0, N))):
        (x1, y1), (x2, y2) = w.p(*a), z.p(*b)
        body.append(line(x1, y1, x2, y2, BLUE, 1.5, "6 5"))

    body += z.cuboid(0, 0, 0, N, N, N, ("#dbeafe", "#bfdbfe", "#93c5fd"), BLUE, 2.5)
    gl, gs = "#60a5fa", 0.7
    for i in range(1, N):
        body.append(z.line((i, N, 0), (i, N, N), gl, gs))      # top, along z
        body.append(z.line((0, N, i), (N, N, i), gl, gs))      # top, along x
        body.append(z.line((N, i, 0), (N, i, N), gl, gs))      # +x face, horizontal
        body.append(z.line((N, 0, i), (N, N, i), gl, gs))      # +x face, vertical
        body.append(z.line((i, 0, N), (i, N, N), gl, gs))      # +z face, vertical
        body.append(z.line((0, i, N), (N, i, N), gl, gs))      # +z face, horizontal
    body += z.cuboid(0, 0, 0, N, N, N, ("none", "none", "none"), BLUE, 2.5)

    TX, TY, TZ = 5, 15, 3          # highlighted threadIdx (on the top face, visible)
    body += z.cuboid(TX, TY, TZ, 1, 1, 1, ("#fdba74", "#fb923c", "#ea580c"), "#9a3412", 1.8)

    # zoom axes
    for i in (0, N - 1):
        px, py = z.p(i + 0.5, 0, N)
        body.append(text(px - 8, py + 16, str(i), 14, MUTED, "middle"))
        px, py = z.p(N, 0, i + 0.5)
        body.append(text(px + 8, py + 16, str(i), 14, MUTED, "middle"))
        px, py = z.p(0, i + 0.5, N)
        body.append(text(px - 12, py + 5, str(i), 14, MUTED, "end"))
    px, py = z.p(N / 2, 0, N)
    body.append(text(px - 26, py + 42, "threadIdx.x", 16, ORANGE, "middle", "bold", MONO, rot=30))
    px, py = z.p(N, 0, N / 2)
    body.append(text(px + 26, py + 42, "threadIdx.z", 16, ORANGE, "middle", "bold", MONO, rot=-30))
    px, py = z.p(0, N / 2, N)
    body.append(text(px - 40, py, "threadIdx.y", 16, ORANGE, "middle", "bold", MONO, rot=-90))

    # ---- callouts -------------------------------------------------------
    cx, cy = w.p(HX + 1, HY + 0.5, HZ + 0.5)          # right face of highlighted subchunk
    body.append(line(cx, cy, 550, cy, BLUE, 2))
    body.append(dot(cx, cy, BLUE))
    body.append(text(560, cy - 6, "CUDA block (MC subchunk)", 18, BLUE, weight="bold", halo=True))
    body.append(text(560, cy + 18, f"blockIdx = ({HX}, {HY}, {HZ})", 15, MUTED, family=MONO, halo=True))
    body.append(text(560, cy + 38, "blockDim = (16, 16, 16)", 15, MUTED, family=MONO, halo=True))

    tx, ty = z.p(TX + 0.5, TY + 1, TZ + 0.5)
    body.append(line(tx, ty, tx, 112, ORANGE, 2))
    body.append(dot(tx, ty, ORANGE))
    body.append(text(tx + 12, 112, "CUDA thread (MC block)", 19, ORANGE, weight="bold", halo=True))
    body.append(text(tx + 12, 134, f"threadIdx = ({TX}, {TY}, {TZ})", 15, MUTED, family=MONO, halo=True))

    # ---- formulas -------------------------------------------------------
    body.append(line(40, 722, W - 40, 722, "#d1d5db", 1))
    for n, (axis, ax, bx, tx_) in enumerate((("x", HX, 16, TX), ("y", HY, 16, TY), ("z", HZ, 16, TZ))):
        yy = 758 + n * 28
        body.append(text(40, yy,
                         f"{tsp('blockIdx.' + axis, BLUE)} * {tsp('blockDim.' + axis, BLUE)} + "
                         f"{tsp('threadIdx.' + axis, ORANGE)}  =  "
                         f"{tsp(ax, BLUE)} * {tsp(bx, BLUE)} + {tsp(tx_, ORANGE)}  =  "
                         f"{tsp(ax * bx + tx_, INK)}",
                         18, INK, family=MONO, weight="normal"))
        body.append(text(760, yy,
                         f"world {axis} = {tsp('subchunk.' + axis, BLUE)} * 16 + "
                         f"{tsp('offset_in_subchunk', ORANGE)}",
                         18, INK, family=MONO))
    body.append(text(40, 858,
                     f"flat array index (x is the fast axis):  {tsp('(z * height + y) * width + x', INK)}",
                     18, MUTED, family=MONO, weight="normal"))
    body.append(text(40, 690, "A real MC chunk (16x16x256) is a column of 16 subchunks: a group of CUDA blocks, "
                              "not one block.", 14, MUTED))
    return svg(W, H, body, "A CUDA grid, block and thread drawn as a Minecraft world, subchunk and block")


# --------------------------------------------------------------------------
# 02: the 1D index calculation on a strip of blocks
# --------------------------------------------------------------------------
def fig_1d():
    W, H = 1000, 470
    cw, x0, y0, ch = 14, 52, 190, 34
    nchunks, per = 4, 16
    BI, TI = 2, 5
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
        body.append(text(cx, y0 - 44, f"blockIdx.x = {c}", 16, BLUE if hot else MUTED, "middle",
                         "bold" if hot else "normal", MONO))
        if hot:
            body.append(text(cx, y0 - 26, "(MC subchunk)", 13, BLUE, "middle"))

    # cells
    for i in range(nchunks * per):
        c = i // per
        fill = "#dbeafe" if c == BI else "#f3f4f6"
        body.append(rect(x0 + i * cw, y0, cw, ch, fill, "#9ca3af", 0.6))
    for c in range(nchunks + 1):
        body.append(line(x0 + c * per * cw, y0 - 6, x0 + c * per * cw, y0 + ch + 6, BLUE, 2.5, cap="butt"))
    body.append(rect(x0 + tid * cw, y0, cw, ch, "#fdba74", ORANGE, 3))

    # global index ruler (every 8)
    for i in range(0, nchunks * per + 1, 8):
        body.append(text(x0 + i * cw, y0 + ch + 20, str(i), 12, MUTED, "middle", family=MONO))

    # tid callout
    body.append(text(x0 + (tid + 0.5) * cw, y0 - 8, f"tid = {tid}", 16, ORANGE, "middle", "bold", MONO))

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
    body.append(text(xd + 14, b2 + 66, "MC: offset inside the subchunk", 14, MUTED, "start"))

    # formulas
    body.append(line(40, 372, W - 40, 372, "#d1d5db", 1))
    body.append(text(40, 408,
                     f"{tsp('CUDA', MUTED)}  tid = {tsp('blockIdx.x', BLUE)} * {tsp('blockDim.x', BLUE)} + "
                     f"{tsp('threadIdx.x', ORANGE)}  =  {tsp(BI, BLUE)} * {tsp(per, BLUE)} + {tsp(TI, ORANGE)}  =  {tid}",
                     19, INK, family=MONO))
    body.append(text(40, 442,
                     f"{tsp('MC', MUTED)}    block_x = {tsp('subchunk.x', BLUE)} * 16 + "
                     f"{tsp('block_x_offset_inside_subchunk', ORANGE)}",
                     19, INK, family=MONO))
    return svg(W, H, body, "The 1D CUDA thread index tid = blockIdx.x * blockDim.x + threadIdx.x on a row of Minecraft blocks")


# --------------------------------------------------------------------------
# 03: warps and lanes inside a subchunk
# --------------------------------------------------------------------------
def fig_warp():
    W, H = 1200, 700
    cs, gx, gy = 30, 70, 120           # cell size, grid origin (top-left)
    N = 16
    body = [text(40, 48, "Warps and lanes inside a subchunk", 28, INK, weight="bold"),
            text(40, 76, "The slice z = 0 of a 16x16x16 block, seen from the front (y is up, like Minecraft).", 17, MUTED)]

    tints = ("#dcfce7", "#bbf7d0")
    for yy in range(N):
        warp = yy // 2
        for xx in range(N):
            px, py = gx + xx * cs, gy + (N - 1 - yy) * cs
            fill = GREEN if warp == 0 else tints[warp % 2]
            body.append(rect(px, py, cs, cs, fill, "#ffffff" if warp == 0 else "#86efac", 1))
    # lane ids on warp 0
    for yy in (0, 1):
        for xx in range(N):
            lane = xx + 16 * yy
            px, py = gx + xx * cs + cs / 2, gy + (N - 1 - yy) * cs + cs / 2 + 5
            body.append(text(px, py, str(lane), 12, "#ffffff", "middle", "bold", MONO))
    # warp boundaries
    for k in range(N // 2 + 1):
        py = gy + k * cs * 2
        body.append(line(gx, py, gx + N * cs, py, GREEN, 2, cap="butt"))
    body.append(rect(gx, gy, N * cs, N * cs, "none", GREEN, 3))
    # warp labels
    for k in range(N // 2):
        py = gy + (N - 1 - 2 * k - 0.5) * cs + cs / 2 + 5
        body.append(text(gx + N * cs + 14, py, f"warp {k}", 15, GREEN if k == 0 else MUTED, "start",
                         "bold" if k == 0 else "normal", MONO))
    # axes
    body.append(line(gx, gy + N * cs + 14, gx + N * cs, gy + N * cs + 14, ORANGE, 2))
    body.append(text(gx + N * cs / 2, gy + N * cs + 38, "threadIdx.x  0 .. 15", 16, ORANGE, "middle", "bold", MONO))
    body.append(line(gx - 14, gy + N * cs, gx - 14, gy, ORANGE, 2))
    body.append(text(gx - 26, gy + N * cs / 2, "threadIdx.y  0 .. 15", 16, ORANGE, "middle", "bold", MONO, rot=-90))

    # explanation panel
    ex = 660
    body.append(text(ex, 128, "Warp 0 = the first 32 threads", 20, GREEN, weight="bold"))
    body.append(text(ex, 152, "two strips of 16 blocks, side by side", 16, MUTED))
    body.append(text(ex, 206, f"{tsp('linear', INK)} = threadIdx.x", 17, INK, family=MONO))
    body.append(text(ex + 78, 230, "+ threadIdx.y * blockDim.x", 17, INK, family=MONO))
    body.append(text(ex + 78, 254, "+ threadIdx.z * blockDim.x * blockDim.y", 17, INK, family=MONO))
    body.append(text(ex, 300, f"{tsp('warp', GREEN)} = linear / 32", 18, INK, family=MONO))
    body.append(text(ex, 328, f"{tsp('lane', GREEN)} = linear % 32", 18, INK, family=MONO))
    body.append(text(ex, 372, "For this 16-wide block:", 16, MUTED))
    body.append(text(ex, 398, f"lane = threadIdx.x + 16 * (threadIdx.y % 2)", 17, INK, family=MONO))
    body.append(text(ex, 448, "All 32 lanes run the same instruction", 16, INK))
    body.append(text(ex, 470, "at the same moment, like one /fill on a strip.", 16, INK))
    body.append(text(ex, 506, "If lanes disagree on an if/else, the warp", 16, INK))
    body.append(text(ex, 528, "runs both branches, masking the others.", 16, INK))
    body.append(text(ex, 574, "x is the fast axis: neighbouring lanes should", 16, INK))
    body.append(text(ex, 596, "touch neighbouring memory (coalescing).", 16, INK))
    body.append(text(ex, 640, "Real blocks cap at 1024 threads = 32 warps,", 15, MUTED))
    body.append(text(ex, 660, "so a full 16x16x16 subchunk (4096) is illegal.", 15, MUTED))
    return svg(W, H, body, "Warps and lane IDs inside a Minecraft subchunk slice")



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
    W, H = 1320, 800
    body = [text(40, 48, "Streaming multiprocessors: the worker pool", 28, INK, weight="bold"),
            text(40, 76, "A GPU is many SMs. The grid is a queue of blocks, and a scheduler hands them out.", 17, MUTED)]

    # queue (the grid)
    qx, qy, cs = 40, 150, 56
    body.append(text(qx, qy - 30, "CUDA grid", 19, BLUE, weight="bold"))
    body.append(text(qx, qy - 10, "MC: the queue of chunk tasks", 15, MUTED))
    for i in range(12):
        cx_, cy_ = qx + (i % 4) * (cs + 8), qy + (i // 4) * (cs + 8)
        done = i < 8
        body.append(rr(cx_, cy_, cs, cs, "#e5e7eb" if done else "#bfdbfe", "#9ca3af" if done else BLUE, 2, 8))
        body.append(text(cx_ + cs / 2, cy_ + cs / 2 + 5, f"b{i}", 16, MUTED if done else BLUE, "middle",
                         "normal" if done else "bold", MONO))
    body.append(text(qx, qy + 3 * (cs + 8) + 14, "grey = already handed to an SM", 14, MUTED))
    body.append(text(qx, qy + 3 * (cs + 8) + 34, "blue = still waiting in the queue", 14, MUTED))

    # scheduler
    sx, sy, sw_, sh = 350, 215, 170, 150
    body.append(rr(sx, sy, sw_, sh, "#f3f4f6", INK, 2, 12))
    body.append(text(sx + sw_ / 2, sy + 40, "Block scheduler", 18, INK, "middle", "bold"))
    body.append(text(sx + sw_ / 2, sy + 64, "MC: the pool's", 15, MUTED, "middle"))
    body.append(text(sx + sw_ / 2, sy + 83, "dispatcher", 15, MUTED, "middle"))
    body.append(text(sx + sw_ / 2, sy + 112, "next block goes to", 14, INK, "middle"))
    body.append(text(sx + sw_ / 2, sy + 130, "any SM with room", 14, INK, "middle"))
    body += arrow(qx + 4 * (cs + 8) + 4, 270, sx - 4, 285, INK)
    # bus from the scheduler through the gap between the SM rows
    bus_y, bus_x = 420, 600
    body.append(line(sx + sw_, sy + sh / 2, bus_x, sy + sh / 2, "#9ca3af", 1.5))
    body.append(line(bus_x, sy + sh / 2, bus_x, bus_y, "#9ca3af", 1.5))
    body.append(line(bus_x, bus_y, 1130, bus_y, "#9ca3af", 1.5))
    for cx_ in (790, 1130):
        body += arrow(cx_, bus_y, cx_, 400 + 2, "#9ca3af", 1.5)
        body += arrow(cx_, bus_y, cx_, 440 - 2, "#9ca3af", 1.5)

    # SMs
    boxes = [(640, 110), (980, 110), (640, 440), (980, 440)]
    res = [(0, 4), (1, 5), (2, 6), (3, 7)]
    for n, ((bx, by), (r1, r2)) in enumerate(zip(boxes, res)):
        bw, bh = 300, 290
        body.append(rr(bx, by, bw, bh, "#ffffff", INK, 2, 14))
        body.append(text(bx + 16, by + 30, f"SM {n}", 19, INK, weight="bold"))
        body.append(text(bx + bw - 16, by + 30, "MC: one worker", 14, MUTED, "end"))
        body.append(text(bx + 16, by + 62, "resident blocks (occupancy)", 14, MUTED))
        for k, b in enumerate((r1, r2)):
            body.append(rr(bx + 16 + k * 134, by + 72, 124, 54, "#bfdbfe", BLUE, 2.5, 8))
            body.append(text(bx + 16 + k * 134 + 62, by + 105, f"block b{b}", 16, BLUE, "middle", "bold", MONO))
        body.append(rr(bx + 16, by + 142, bw - 32, 26, "#fed7aa", ORANGE, 1.5, 6))
        body.append(text(bx + bw / 2, by + 160, "shared memory (per block)", 14, "#9a3412", "middle"))
        body.append(rr(bx + 16, by + 176, bw - 32, 26, "#e5e7eb", "#6b7280", 1.5, 6))
        body.append(text(bx + bw / 2, by + 194, "register file (shared by all warps)", 14, INK, "middle"))
        for k in range(8):
            body.append(rr(bx + 16 + k * 34, by + 218, 28, 22, GREEN if k in (0, 1) else "#bbf7d0", GREEN, 1.2, 4))
        body.append(text(bx + 16, by + 262, "green = warps; the SM switches to a ready", 13, MUTED))
        body.append(text(bx + 16, by + 278, "warp while others wait on memory", 13, MUTED))

    # legend
    body.append(line(40, 580, 560, 580, "#d1d5db", 1))
    rows = [("SM (NVIDIA) = CU / WGP (AMD)", "a worker thread in the pool"),
            ("a block stays on one SM", "until it finishes (no migration)"),
            ("occupancy", "how many blocks fit on an SM at once"),
            ("RTX 4090", "128 SMs = 128 workers")]
    for i, (a, b) in enumerate(rows):
        body.append(text(40, 612 + i * 44, a, 16, INK, weight="bold", family=MONO))
        body.append(text(40, 632 + i * 44, b, 15, MUTED))
    body.append(text(40, 790, "Unlike a CPU worker, an SM keeps many warps in flight at once.", 15, MUTED))
    return svg(W, H, body, "The grid as a queue, the block scheduler as a dispatcher, and SMs as workers")


# --------------------------------------------------------------------------
# 05: warp behaviour: lockstep, divergence, shuffle, coalescing
# --------------------------------------------------------------------------
def fig_warp_behaviour():
    W, H = 1120, 1040
    c, x0, N = 24, 60, 32
    body = [text(40, 48, "What a warp does: four things to know", 28, INK, weight="bold"),
            text(40, 76, "Each strip below is warp 0 flattened: lanes 0 to 31 (two 16-block strips side by side).", 17, MUTED)]

    def strip(y, fills, numbers=True, stroke="#ffffff", op=None):
        out = []
        for i in range(N):
            o = op[i] if op else 1
            out.append(rect(x0 + i * c, y, c, c, fills[i], stroke, 1).replace("/>", f' opacity="{o}"/>'))
            if numbers:
                out.append(text(x0 + i * c + c / 2, y + c / 2 + 4, str(i), 10, "#ffffff" if fills[i] in (GREEN, "#6b7280", "#a16207") else INK,
                                "middle", "normal", MONO))
        return out

    side = x0 + N * c + 16

    # 1 lockstep
    y = 140
    body.append(text(40, y - 30, "1. Lockstep: one instruction, 32 lanes, same moment", 20, GREEN, weight="bold"))
    body += strip(y, [GREEN] * N)
    body.append(text(x0, y + c + 24, "MC: one /fill command applied to a whole strip of blocks, not 32 separate scripts.", 15, INK))

    # 2 divergence
    y = 290
    stone, dirt = "#6b7280", "#a16207"
    kinds = [stone if (i < 10 or i >= 20) else dirt for i in range(N)]
    body.append(text(40, y - 30, "2. Divergence:  if (block == STONE) A(); else B();", 20, GREEN, weight="bold"))
    body += strip(y, kinds)
    body.append(text(side, y + 17, "the lanes' blocks", 14, MUTED))
    body += strip(y + 46, kinds, numbers=False, op=[1 if k == stone else 0.15 for k in kinds])
    body.append(text(side, y + 46 + 17, "pass 1: run A, dirt lanes masked off", 14, INK))
    body += strip(y + 80, kinds, numbers=False, op=[1 if k == dirt else 0.15 for k in kinds])
    body.append(text(side, y + 80 + 17, "pass 2: run B, stone lanes masked off", 14, INK))
    body.append(text(x0, y + 80 + c + 26, "The warp pays for both passes. A strip of all stone (or all dirt) pays for one.", 15, INK))

    # 3 shuffle
    y = 600
    body.append(text(40, y - 74, "3. Lane ID and shuffles: lanes read each other directly", 20, GREEN, weight="bold"))
    body += strip(y, [GREEN] * N)
    a, b = x0 + 20.5 * c, x0 + 5.5 * c
    body.append(f'<path d="M {a:.1f} {y - 3:.1f} Q {(a + b) / 2:.1f} {y - 64:.1f} {b:.1f} {y - 14:.1f}" '
                f'fill="none" stroke="{ORANGE}" stroke-width="2.5"/>')
    body.append(f'<polygon points="{b:.1f},{y - 3:.1f} {b - 6:.1f},{y - 15:.1f} {b + 6:.1f},{y - 15:.1f}" fill="{ORANGE}"/>')
    body.append(text((a + b) / 2, y - 44, "__shfl_sync(mask, v, 20): lane 5 gets lane 20's v", 15, ORANGE, "middle", "bold", MONO, halo=True))
    body.append(text(x0, y + c + 24, "lane = linear % 32 (here threadIdx.x + 16 * (threadIdx.y % 2)). No memory involved:", 15, INK))
    body.append(text(x0, y + c + 44, "MC: a block in one strip reading a value straight from a block in the neighbouring strip.", 15, INK))

    # 4 coalescing
    y = 760
    body.append(text(40, y - 36, "4. Coalescing: neighbouring lanes should touch neighbouring memory", 20, GREEN, weight="bold"))
    for k, (label, good) in enumerate((("good: lane i reads address i", True), ("bad: lane i reads address 5*i % 32", False))):
        yy = y + k * 150
        body += strip(yy, [GREEN] * N, numbers=False)
        body += strip(yy + 72, ["#e5e7eb"] * N, numbers=False, stroke="#9ca3af")
        for i in range(N):
            j = i if good else (i * 5) % N
            body.append(line(x0 + i * c + c / 2, yy + c, x0 + j * c + c / 2, yy + 72,
                             "#16a34a" if good else "#dc2626", 1.4))
        body.append(text(side, yy + 17, "lanes", 14, MUTED))
        body.append(text(side, yy + 72 + 17, "memory", 14, MUTED))
        body.append(text(x0, yy - 8 if k else yy - 8, label, 15, GREEN if good else "#dc2626", weight="bold", family=MONO) if k else "")
        body.append(text(side, yy + 46, "1 wide transaction" if good else "many transactions", 14,
                         GREEN if good else "#dc2626", weight="bold"))
    body.append(text(x0, y - 8, "good: lane i reads address i", 15, GREEN, weight="bold", family=MONO))
    body.append(text(x0, y + 142, "", 1))
    return svg(W, H, body, "Warp lockstep, divergence, lane shuffles and memory coalescing")


# --------------------------------------------------------------------------
# 06: order, sync and shared memory
# --------------------------------------------------------------------------
def fig_order():
    W, H = 1200, 890
    body = [text(40, 48, "Inside a block you can sync. Between blocks you cannot.", 28, INK, weight="bold"),
            text(40, 76, "Same rule as Minecraft: a chunk must not depend on which neighbour happened to load first.", 17, MUTED)]

    # A: inside one block
    body.append(text(40, 130, "Inside one block (MC subchunk)", 20, BLUE, weight="bold"))
    body.append(rr(40, 148, 520, 190, "#eff6ff", BLUE, 2.5, 12))
    for i in range(10):
        body.append(rr(60 + i * 49, 166, 40, 30, "#fdba74", ORANGE, 1.5, 5))
        body.append(text(60 + i * 49 + 20, 186, f"t{i}", 13, "#9a3412", "middle", "normal", MONO))
    body.append(line(52, 222, 548, 222, INK, 2.5, "8 6", "butt"))
    body.append(text(300, 216, "__syncthreads()", 15, INK, "middle", "bold", MONO, halo=True))
    body.append(text(300, 240, "every thread of this block waits here", 14, MUTED, "middle"))
    body.append(rr(60, 262, 480, 34, "#fed7aa", ORANGE, 1.5, 6))
    body.append(text(300, 284, "__shared__ memory: fast, visible to the whole block", 15, "#9a3412", "middle"))
    body.append(text(40, 362, "MC: the workers inside one subchunk can pause together and share a scratchpad.", 15, INK))

    # B: between blocks
    body.append(text(640, 130, "Between blocks: no order, no waiting", 20, BLUE, weight="bold"))
    runs = (("run 1", [3, 0, 2, 1]), ("run 2", [1, 3, 0, 2]))
    for k, (name, order) in enumerate(runs):
        yy = 160 + k * 60
        body.append(text(640, yy + 30, name, 16, MUTED, family=MONO))
        for i, b in enumerate(order):
            body.append(rr(720 + i * 84, yy, 72, 44, "#bfdbfe", BLUE, 2, 8))
            body.append(text(720 + i * 84 + 36, yy + 28, f"block {b}", 15, BLUE, "middle", "bold", MONO))
        body += arrow(720 + 4 * 84 + 4, yy + 22, 720 + 4 * 84 + 40, yy + 22, "#9ca3af", 1.5)
    body.append(text(1100, 192, "time", 14, MUTED))
    body.append(text(640, 306, "block 0 reads what block 1 wrote?  data race: undefined result", 15, "#dc2626", weight="bold"))
    body.append(text(640, 330, "(atomics fix single operations, not the order)", 14, MUTED))
    body.append(text(640, 362, "MC: chunk load order near the player is not fixed either.", 15, INK))

    # C: launches as generation stages (gantt)
    body.append(line(40, 400, W - 40, 400, "#d1d5db", 1))
    body.append(text(40, 440, "Kernel launches are the only global sync (MC: generation stages)", 20, BLUE, weight="bold"))
    gx, gy, rowh, sc = 130, 510, 56, 2.0
    sms = ["SM 0", "SM 1", "SM 2"]
    k1 = [[("b0", 100), ("b3", 80), ("b6", 60)], [("b1", 60), ("b4", 120), ("b7", 70)], [("b2", 90), ("b5", 70)]]
    k2 = [[("b0", 70), ("b3", 90), ("b6", 50)], [("b1", 110), ("b4", 60), ("b7", 50)], [("b2", 60), ("b5", 100), ("b8", 40)]]
    ends = [sum(w for _, w in r) for r in k1]
    barrier = gx + max(ends) * sc + 14
    for r, name in enumerate(sms):
        yy = gy + r * rowh
        body.append(text(gx - 14, yy + 28, name, 15, MUTED, "end", family=MONO))
        xx = gx
        for lab, wd in k1[r]:
            body.append(rr(xx, yy, wd * sc - 4, 44, "#bfdbfe", BLUE, 2, 8))
            body.append(text(xx + wd * sc / 2 - 2, yy + 28, lab, 14, BLUE, "middle", "bold", MONO))
            xx += wd * sc
        if xx < barrier - 14:
            body.append(rr(xx, yy, barrier - 14 - xx, 44, "#f3f4f6", "#d1d5db", 1, 8))
            body.append(text((xx + barrier - 14) / 2, yy + 27, "idle", 13, MUTED, "middle"))
        xx = barrier + 14
        for lab, wd in k2[r]:
            body.append(rr(xx, yy, wd * sc - 4, 44, "#99f6e4", "#0f766e", 2, 8))
            body.append(text(xx + wd * sc / 2 - 2, yy + 28, lab, 14, "#0f766e", "middle", "bold", MONO))
            xx += wd * sc
    body.append(line(barrier, gy - 22, barrier, gy + 3 * rowh, INK, 3, cap="butt"))
    body.append(text(barrier, gy - 30, "end of launch 1", 14, INK, "middle", "bold", MONO))
    body.append(text(gx, gy - 30, "launch 1 (e.g. structures)", 15, BLUE, weight="bold"))
    body.append(text(barrier + 14, gy + 3 * rowh + 24, "launch 2 (e.g. features): starts after all of launch 1 is done", 15, "#0f766e", weight="bold"))
    body.append(text(40, 760, "MC: ChunkStatus stages. A chunk advances to the next stage only when its neighbours reached the previous one.", 15, INK))
    body.append(text(40, 790, "Order inside a launch is free; order between launches is guaranteed.", 15, INK))
    body.append(text(40, 830, "Best of all, make each block depend only on its own inputs, like per-chunk seeded worldgen:", 15, INK))
    body.append(text(40, 854, "then the order stops mattering and no sync is needed.", 15, INK))
    return svg(W, H, body, "Shared memory and syncthreads inside a block, no ordering between blocks, kernel launches as stages")


if __name__ == "__main__":
    for name, fn in (("01-world.svg", fig_world), ("02-index-1d.svg", fig_1d), ("03-warp.svg", fig_warp),
                     ("04-sm-scheduler.svg", fig_sm), ("05-warp-behaviour.svg", fig_warp_behaviour),
                     ("06-order-and-sync.svg", fig_order)):
        (OUT / name).write_text(fn(), encoding="utf-8")
        print("wrote", OUT / name)
