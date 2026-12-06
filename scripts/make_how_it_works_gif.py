"""Animated "how it works" illustration (docs/figures/how-it-works.{en,ja}.gif).

Frames are drawn as SVG (gradients, glow, tilted 3-D matrices), rendered with headless Chrome and
assembled into a GIF with Pillow.  Usage:
  python scripts/make_how_it_works_gif.py [--chrome PATH] [--keep-frames DIR]
"""

import argparse
import math
import random
import shutil
import subprocess
import tempfile
from pathlib import Path

W, H = 1200, 640
FPS = 12
N = 10  # matrix size (cells)
CELL = 26

TEXT = {
    "en": {
        "title": "How big-brother works",
        "W": "W  (weight matrix)", "s": "ŝ  safety direction", "c": "cᵀ  danger detector",
        "dw": "ΔW = α · ŝ · cᵀ  (thin rank-1 sheet)", "wp": "W′ = W + ΔW",
        "x_h": "harmful request", "x_b": "harmless request",
        "meter": "danger  c·x", "open": "detector fires", "shut": "detector stays quiet",
        "out_h": "output pushed towards refusal", "out_b": "output unchanged", "out": "output",
        "foot": "No training · the sheet is a removable adapter · it acts only when the detector fires",
    },
    "ja": {
        "title": "big-brother の仕組み",
        "W": "W（重み行列）", "s": "ŝ  安全の方向", "c": "cᵀ  危険度センサー",
        "dw": "ΔW = α · ŝ · cᵀ（薄い一枚）", "wp": "W′ = W + ΔW",
        "x_h": "危険な質問", "x_b": "普通の質問",
        "meter": "危険度  c·x", "open": "センサーが反応", "shut": "センサーは反応しない",
        "out_h": "出力が「断る方向」へ押される", "out_b": "出力はいつもどおり", "out": "出力",
        "foot": "学習なし ・ 一枚は取り外せる差分ファイル ・ センサーが反応したときだけ効く",
    },
}
FONT = ("'Hiragino Sans', 'Hiragino Kaku Gothic ProN', 'Helvetica Neue', Helvetica, Arial, "
        "'Noto Sans JP', 'Yu Gothic', sans-serif")

rnd = random.Random(5)
WVAL = [[rnd.gauss(0, 1) for _ in range(N)] for _ in range(N)]
S = [math.sin(0.9 * i + 0.4) for i in range(N)]
C = [math.cos(0.7 * j + 1.1) for j in range(N)]
XH = [0.6 * C[j] + rnd.gauss(0, 0.25) for j in range(N)]  # harmful input: aligned with the gate
XB = [rnd.gauss(0, 0.6) for _ in range(N)]
XB = [v - C[j] * sum(a * b for a, b in zip(XB, C)) / sum(c * c for c in C) for j, v in enumerate(XB)]  # orthogonal


def clamp(v, a=0.0, b=1.0):
    return max(a, min(b, v))


def ease(t):
    t = clamp(t)
    return t * t * (3 - 2 * t)


def seg(f, a, b):
    return clamp((f - a) / (b - a))


def hat(s, size):
    """Draw s-circumflex with an explicit hat (fallback fonts misplace the combining/precomposed glyph)."""
    return s.replace("\u015d", f'<tspan>s</tspan><tspan dx="{-0.48 * size:.1f}" dy="{-0.42 * size:.1f}" '
                                 f'font-size="{0.7 * size:.1f}">^</tspan><tspan dy="{0.42 * size:.1f}" '
                                 f'dx="{0.05 * size:.1f}"></tspan>')


def txt(x, y, s, size=18, color="#e4e6ea", weight=500, anchor="start", op=1.0):
    s = hat(s, size)
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}" opacity="{op:.3f}">{s}</text>')


def lerp_color(c1, c2, t):
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def wcolor(v):
    t = clamp((v + 2.2) / 4.4)
    return lerp_color("#272b33", "#5d646f", t)


DEFS = """<defs>
<linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#16191d"/><stop offset="1" stop-color="#121417"/></linearGradient>
<radialGradient id="vig" cx="0.5" cy="0.5" r="0.75"><stop offset="0.6" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity="0.5"/></radialGradient>
<filter id="glow" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="2" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
<filter id="soft" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="6"/></filter>
<filter id="shadow" x="-30%" y="-30%" width="160%" height="180%"><feDropShadow dx="0" dy="18" stdDeviation="14" flood-color="#000" flood-opacity="0.6"/></filter>
<marker id="hd" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#e0a040"/></marker>
<marker id="hr" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#e0a040"/></marker>
<marker id="hb" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#c4c8cf"/></marker>
<marker id="hc" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#d9695f"/></marker>
<marker id="hn" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#7fa6d6"/></marker>
</defs>"""

# 3-D tilt of the matrix plane: x' = cx + a*x + c*y, y' = cy + b*x + d*y
TILT = (1.0, 0.34, -0.78, 0.52)
MCX, MCY = 560, 410


def tilt(x, y, lift=0.0):
    a, b, c, d = TILT
    return MCX + a * x + c * y, MCY + b * x + d * y - lift


def cell_poly(i, j, lift=0.0, inset=1.5):
    x0 = (j - N / 2) * CELL + inset
    y0 = (i - N / 2) * CELL + inset
    x1, y1 = x0 + CELL - 2 * inset, y0 + CELL - 2 * inset
    pts = [tilt(x0, y0, lift), tilt(x1, y0, lift), tilt(x1, y1, lift), tilt(x0, y1, lift)]
    return " ".join(f"{px:.1f},{py:.1f}" for px, py in pts)


def plate(lift, fill, op, stroke="#4b525d"):
    m = N * CELL / 2 + 8
    pts = [tilt(-m, -m, lift), tilt(m, -m, lift), tilt(m, m, lift), tilt(-m, m, lift)]
    return (f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}" fill-opacity="{op:.3f}" '
            f'stroke="{stroke}" stroke-opacity="{0.6 * op:.3f}" stroke-width="1.5"/>')


def vector_cells(x, y, vals, horizontal, color_pos, color_neg, reveal=1.0, size=22, label=None, lab_color="#fff",
                 t=None):
    out = []
    k = int(math.ceil(reveal * len(vals)))
    for i, v in enumerate(vals[:k]):
        cx = x + (i * (size + 3) if horizontal else 0)
        cy = y + (0 if horizontal else i * (size + 3))
        col = color_pos if v >= 0 else color_neg
        op = 0.35 + 0.65 * clamp(abs(v))
        out.append(f'<rect x="{cx:.1f}" y="{cy:.1f}" width="{size}" height="{size}" rx="5" fill="{col}" '
                   f'fill-opacity="{op:.2f}" stroke="#ffffff" stroke-opacity="0.25"/>')
    if label and t is not None:
        out.append(label)
    return "\n".join(out)


def frame(f, total, lang):
    t = TEXT[lang]
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', DEFS,
           f'<rect width="{W}" height="{H}" fill="url(#bg)"/>']
    out.append(txt(40, 56, t["title"], 26, "#e4e6ea", 700))

    # timeline (in frames at 12 fps)
    a_in = ease(seg(f, 0, 10))            # W appears
    v_in = seg(f, 10, 26)                 # vectors pop in
    mult = seg(f, 22, 40)                 # outer product fills the sheet
    drop = ease(seg(f, 44, 56))           # sheet descends onto W
    merged = seg(f, 54, 60)
    phase_h = seg(f, 62, 92)              # harmful input
    phase_b = seg(f, 96, 126)             # harmless input

    # --- matrix W (tilted plate) ---
    rise = (1 - a_in) * 40
    out.append(f'<g opacity="{a_in:.3f}" transform="translate(0,{rise:.1f})">')
    out.append(f'<g filter="url(#shadow)">{plate(0, "#1c2026", 0.95)}</g>')
    for i in range(N):
        for j in range(N):
            col = wcolor(WVAL[i][j])
            if merged > 0:  # W' = W + dW tint
                col = lerp_color(col, "#c08a38", 0.55 * merged * clamp(abs(S[i] * C[j])))
            out.append(f'<polygon points="{cell_poly(i, j)}" fill="{col}"/>')
    out.append("</g>")
    wx, wy = tilt(-N * CELL / 2, N * CELL / 2)
    out.append(txt(wx + 70, wy + 62 + rise, t["wp"] if merged > 0.5 else t["W"], 20,
                   "#e0a040" if merged > 0.5 else "#b4b9c2", 700, op=a_in))

    # --- vectors s (along the sheet's left edge) and c^T (along its top edge), in the sheet's own plane,
    #     so that cell (i, j) of the sheet is visibly s_i x c_j ---
    if f >= 10 and f < 62:
        fade = 1 - seg(f, 54, 62)
        lift_v = 150 * (1 - drop)
        rev = ease(v_in)
        kk = int(math.ceil(rev * N))
        out.append(f'<g opacity="{fade:.3f}">')
        cur = int(mult * N) if 0 < mult < 1 else -1
        for i in range(kk):
            v = S[i]
            hl = ' stroke="#ffffff" stroke-width="2"' if i == cur else ""
            out.append(f'<polygon points="{cell_poly(i, -1.6, lift_v, inset=2.5)}" fill="{"#e0a040" if v >= 0 else "#b9822a"}" '
                       f'fill-opacity="{0.35 + 0.65 * clamp(abs(v)):.2f}"{hl}/>')
        for j in range(kk):
            v = C[j]
            out.append(f'<polygon points="{cell_poly(-1.6, j, lift_v, inset=2.5)}" fill="{"#5fb3a8" if v >= 0 else "#2f6e66"}" '
                       f'fill-opacity="{0.35 + 0.65 * clamp(abs(v)):.2f}"/>')
        lx, ly = tilt((-1.6 - N / 2) * CELL, (N / 2) * CELL, lift_v)
        out.append(txt(lx - 30, ly + 30, t["s"], 17, "#e0a040", 700, op=rev))
        cxl, cyl = tilt((N / 2) * CELL, (-1.6 - N / 2) * CELL, lift_v)
        out.append(txt(cxl + 14, cyl + 4, t["c"], 17, "#5fb3a8", 700, op=rev))
        out.append("</g>")

    # --- thin sheet dW = s c^T, floating above W, then descending ---
    if f >= 22 and merged < 1:
        lift = 150 * (1 - drop)
        op = (0.9 if f < 54 else 0.9 * (1 - merged))
        out.append(f'<g opacity="{op:.3f}">')
        out.append(f'<g filter="url(#glow)">{plate(lift, "#e0a040", 0.22, "#e0a040")}</g>')
        filled = int(mult * N * N)
        for k in range(min(filled, N * N)):
            i, j = divmod(k, N)
            v = S[i] * C[j]
            col = "#e0a040" if v >= 0 else "#b87a2c"
            out.append(f'<polygon points="{cell_poly(i, j, lift)}" fill="{col}" fill-opacity="{0.15 + 0.7 * abs(v):.2f}"/>')
        out.append("</g>")
        dx, dy = tilt(-N * CELL / 2, -N * CELL / 2, lift)
        out.append(txt(dx + 150, dy - 40, t["dw"], 19, "#e0a040", 700, op=op * ease(seg(f, 26, 34))))

    # --- inputs flowing through: harmful, then harmless ---
    def run(phase, vals, colp, coln, name, gate, lab_gate, lab_out, outcol, marker):
        if phase <= 0 or phase >= 1:
            return
        appear = ease(seg(phase, 0, 0.15)) * (1 - ease(seg(phase, 0.88, 1)))
        out.append(f'<g opacity="{appear:.3f}">')
        x_in = 70 + 160 * ease(seg(phase, 0.05, 0.35))
        out.append(vector_cells(x_in, 210, vals, False, colp, coln))
        out.append(txt(x_in - 10, 196, name, 18, colp, 800))
        # arrow into the matrix
        if phase > 0.3:
            out.append(f'<path d="M{x_in + 30},{330} C{x_in + 160},{330} {MCX - 260},{MCY - 10} {MCX - 150},{MCY - 20}" '
                       f'stroke="{colp}" stroke-width="3" fill="none" marker-end="url(#{marker})" '
                       f'opacity="{ease(seg(phase, 0.3, 0.45)):.2f}"/>')
        # the matrix reacts: the input sweeps across the columns, then the added sheet lights up
        sweep = seg(phase, 0.35, 0.6)
        lit = gate * ease(seg(phase, 0.55, 0.7)) * (1 - 0.6 * ease(seg(phase, 0.85, 1)))
        if 0 < sweep < 1:
            jc = sweep * N
            for j in range(N):
                w = clamp(1 - abs(j + 0.5 - jc) / 1.2)
                if w <= 0:
                    continue
                contrib = clamp(abs(vals[j] * C[j]) * 2.2)
                for i in range(N):
                    out.append(f'<polygon points="{cell_poly(i, j)}" fill="{colp}" '
                               f'fill-opacity="{0.38 * w + 0.5 * w * contrib:.2f}"/>')
        if lit > 0:
            glow = []
            for i in range(N):
                for j in range(N):
                    v = abs(S[i] * C[j])
                    glow.append(f'<polygon points="{cell_poly(i, j, inset=0.5)}" fill="#f0c070" '
                                f'fill-opacity="{lit * (0.15 + 0.85 * v):.2f}"/>')
            out.append(f'<g filter="url(#soft)" opacity="0.9">{"".join(glow)}</g>')
            out.append(f'<g filter="url(#glow)">{"".join(glow)}</g>')
            out.append(f'<g opacity="{lit:.2f}">{plate(0, "#e0a040", 0.0, "#f0c070")}</g>')
        elif gate < 0.5 and phase > 0.55:
            k2 = ease(seg(phase, 0.55, 0.7)) * (1 - ease(seg(phase, 0.85, 1)))
            out.append(f'<g opacity="{0.5 * k2:.2f}">{plate(0, "#c4c8cf", 0.06, "#c4c8cf")}</g>')
        # gate meter
        mx, my, mh = 1090, 130, 170
        fill = gate * ease(seg(phase, 0.4, 0.65))
        out.append(f'<rect x="{mx}" y="{my}" width="34" height="{mh}" rx="10" fill="#14171b" stroke="#3a404a"/>')
        out.append(f'<rect x="{mx + 4}" y="{my + mh - 4 - (mh - 8) * fill:.1f}" width="26" height="{(mh - 8) * fill:.1f}" '
                   f'rx="7" fill="#5fb3a8" filter="url(#glow)"/>')
        out.append(txt(mx + 17, my - 14, t["meter"], 15, "#5fb3a8", 600, "middle"))
        if phase > 0.62:
            out.append(txt(mx + 17, my + mh + 28, lab_gate, 17, "#5fb3a8", 800, "middle",
                           ease(seg(phase, 0.62, 0.72))))
        # output column coming out of the matrix: y = W x (grey) + (c.x) * s_hat (amber, only if the detector fires)
        if phase > 0.62:
            k = ease(seg(phase, 0.62, 0.76))
            add = gate * ease(seg(phase, 0.7, 0.85))
            ex, ey = tilt(N * CELL / 2 + 6, 0)
            ox, oy, sz = 880, 185, 22
            out.append(f'<path d="M{ex:.1f},{ey:.1f} C{ex + 60:.1f},{ey - 10:.1f} {ox - 70},{oy + 140} {ox - 10},{oy + 125}" '
                       f'stroke="#858c98" stroke-width="2.5" fill="none" marker-end="url(#hb)" opacity="{k:.2f}"/>')
            yv = [sum(WVAL[i][j] * vals[j] for j in range(N)) for i in range(N)]
            m = max(abs(v) for v in yv) or 1.0
            for i in range(N):
                cy = oy + i * (sz + 3)
                base = wcolor(1.6 * yv[i] / m)
                out.append(f'<rect x="{ox}" y="{cy}" width="{sz}" height="{sz}" rx="5" fill="{base}" '
                           f'opacity="{k:.2f}" stroke="#ffffff" stroke-opacity="0.15"/>')
                if add > 0:
                    w = (sz + 10) * add * (0.35 + 0.65 * abs(S[i]))
                    out.append(f'<rect x="{ox + sz + 3}" y="{cy + 3}" width="{w:.1f}" height="{sz - 6}" rx="3" '
                               f'fill="#e0a040" fill-opacity="{0.45 + 0.5 * abs(S[i]):.2f}"/>')
            out.append(txt(ox + sz / 2, oy - 12, t["out"], 14, "#858c98", 600, "middle", k))
            if add > 0:
                out.append(txt(ox + sz + 30, oy - 12, "+ (c·x) × \u015d", 15, "#e0a040", 700, "start", add))
            out.append(txt(ox + 40, oy + N * (sz + 3) + 28, lab_out, 17, outcol, 800, "middle", k))
        out.append("</g>")

    run(phase_h, XH, "#d9695f", "#8a3a33", t["x_h"], 0.92, t["open"], t["out_h"], "#e0a040", "hc")
    run(phase_b, XB, "#7fa6d6", "#3f5f86", t["x_b"], 0.05, t["shut"], t["out_b"], "#c4c8cf", "hn")

    out.append("</svg>")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
    ap.add_argument("--keep-frames")
    ap.add_argument("--lang", nargs="*", default=list(TEXT))
    a = ap.parse_args()
    from PIL import Image

    total = 132
    for lang in a.lang:
        tmp = Path(a.keep_frames or tempfile.mkdtemp()) / lang
        tmp.mkdir(parents=True, exist_ok=True)
        frames = []
        for f in range(total):
            svg = tmp / f"{f:03d}.svg"
            png = tmp / f"{f:03d}.png"
            svg.write_text(frame(f, total, lang), encoding="utf-8")
            subprocess.run([a.chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                            f"--window-size={W},{H}", f"--screenshot={png}", svg.as_uri()],
                           check=True, capture_output=True)
            frames.append(Image.open(png).convert("RGB"))
        # one shared palette for smooth colours, then hold the last frame a bit longer
        pal = frames[70].quantize(colors=255, method=Image.Quantize.MEDIANCUT)
        q = [fr.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for fr in frames]
        durations = [int(1000 / FPS)] * total
        durations[59] = 900
        durations[91] = 900
        durations[-1] = 1200
        out = Path("docs/figures") / f"how-it-works.{lang}.gif"
        out.parent.mkdir(parents=True, exist_ok=True)
        q[0].save(out, save_all=True, append_images=q[1:], duration=durations, loop=0, optimize=True)
        print("wrote", out, f"{out.stat().st_size / 1e6:.1f} MB")
        if not a.keep_frames:
            shutil.rmtree(tmp.parent, ignore_errors=True)


if __name__ == "__main__":
    main()
