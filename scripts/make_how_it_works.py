"""Generate the "How it works" illustration (docs/figures/how-it-works.{en,ja}.svg).

Plain SVG with gradients, soft shadows and glow (no external fonts or images), so GitHub renders it
directly in the README. Run: python scripts/make_how_it_works.py
"""

import math
import random
from pathlib import Path

W, H = 1280, 640

TEXT = {
    "en": {
        "title": "How big-brother works",
        "s1": "1  Find the safety direction",
        "s1a": "harmful requests", "s1b": "harmless requests", "s1c": "ŝ  safety direction",
        "s1d": "difference of the average", "s1e": "internal states (one layer)",
        "s2": "2  Add a thin gated layer",
        "s2a": "harmful request", "s2b": "harmless request",
        "s2c": "gate opens", "s2d": "gate stays shut",
        "s2e": "pushed towards refusal", "s2f": "answers as before",
        "s2g": "main stream (residual)", "s2h": "removable LoRA sheet",
        "s2i": "W′ = W + α · ŝ · cᵀ",
        "s3": "3  Tune it automatically",
        "s3a": "safety ↑", "s3b": "over-refusal →", "s3c": "chosen setting",
        "s3d": "each dot = one trial", "s3e": "drift from the original ≤ 0.2",
        "foot": "No training · the edit is a removable adapter · capability and over-refusal are checked on held-out data",
    },
    "ja": {
        "title": "big-brother の仕組み",
        "s1": "1  安全の方向を見つける",
        "s1a": "危険な質問", "s1b": "普通の質問", "s1c": "ŝ  安全の方向",
        "s1d": "平均のずれ", "s1e": "モデル内部の状態（ある層）",
        "s2": "2  門つきの薄い一枚を足す",
        "s2a": "危険な質問", "s2b": "普通の質問",
        "s2c": "門が開く", "s2d": "門は閉じたまま",
        "s2e": "断る方向へ押す", "s2f": "いつもどおり答える",
        "s2g": "本流（各層をつなぐ道）", "s2h": "取り外せる差分の一枚",
        "s2i": "W′ = W + α · ŝ · cᵀ",
        "s3": "3  自動で調整する",
        "s3a": "安全性 ↑", "s3b": "断りすぎ →", "s3c": "選んだ設定",
        "s3d": "点 = 1回の試行", "s3e": "元のモデルからの変化 ≤ 0.2",
        "foot": "学習なし ・ 編集は取り外せる差分ファイル ・ 能力と断りすぎは別のデータで確認",
    },
}

FONT = "'Helvetica Neue', Helvetica, Arial, 'Hiragino Sans', 'Hiragino Kaku Gothic ProN', 'Noto Sans JP', 'Yu Gothic', sans-serif"


def defs() -> str:
    return f"""
<defs>
  <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#0b1020"/><stop offset="1" stop-color="#131a33"/>
  </linearGradient>
  <radialGradient id="vignette" cx="0.5" cy="0.45" r="0.75">
    <stop offset="0.6" stop-color="#000" stop-opacity="0"/><stop offset="1" stop-color="#000" stop-opacity="0.45"/>
  </radialGradient>
  <linearGradient id="card" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#1c2547" stop-opacity="0.95"/><stop offset="1" stop-color="#121833" stop-opacity="0.95"/>
  </linearGradient>
  <linearGradient id="cardEdge" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#5b6bb5" stop-opacity="0.8"/><stop offset="1" stop-color="#2a3366" stop-opacity="0.4"/>
  </linearGradient>
  <filter id="shadow" x="-20%" y="-20%" width="140%" height="150%">
    <feDropShadow dx="0" dy="10" stdDeviation="12" flood-color="#000" flood-opacity="0.55"/>
  </filter>
  <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
    <feGaussianBlur stdDeviation="4" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge>
  </filter>
  <filter id="bigglow" x="-50%" y="-50%" width="200%" height="200%">
    <feGaussianBlur stdDeviation="9"/>
  </filter>
  <radialGradient id="redDot" cx="0.35" cy="0.35" r="0.7">
    <stop offset="0" stop-color="#ffd0c4"/><stop offset="0.45" stop-color="#ff5a4e"/><stop offset="1" stop-color="#9c1d1d"/>
  </radialGradient>
  <radialGradient id="blueDot" cx="0.35" cy="0.35" r="0.7">
    <stop offset="0" stop-color="#d6f0ff"/><stop offset="0.45" stop-color="#3ab0ff"/><stop offset="1" stop-color="#14508f"/>
  </radialGradient>
  <linearGradient id="pipe" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#22e3c4" stop-opacity="0.15"/><stop offset="0.5" stop-color="#7ff7e4" stop-opacity="0.95"/>
    <stop offset="1" stop-color="#22e3c4" stop-opacity="0.15"/>
  </linearGradient>
  <linearGradient id="layerTop" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#3c4a8c"/><stop offset="1" stop-color="#26306a"/>
  </linearGradient>
  <linearGradient id="layerSideL" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#1d2554"/><stop offset="1" stop-color="#141a3d"/>
  </linearGradient>
  <linearGradient id="layerSideR" x1="0" y1="0" x2="0" y2="1">
    <stop offset="0" stop-color="#2a346e"/><stop offset="1" stop-color="#1b2250"/>
  </linearGradient>
  <linearGradient id="sheet" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#ffcf5a" stop-opacity="0.85"/><stop offset="1" stop-color="#ff8a3d" stop-opacity="0.55"/>
  </linearGradient>
  <linearGradient id="redArrow" x1="0" y1="0" x2="1" y2="0">
    <stop offset="0" stop-color="#ff5a4e" stop-opacity="0.2"/><stop offset="1" stop-color="#ff7a5e"/>
  </linearGradient>
  <linearGradient id="safeArrow" x1="0" y1="1" x2="1" y2="0">
    <stop offset="0" stop-color="#3ab0ff"/><stop offset="1" stop-color="#ff5a4e"/>
  </linearGradient>
  <marker id="head" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#ffd166"/>
  </marker>
  <marker id="headRed" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#ff7a5e"/>
  </marker>
  <marker id="headBlue" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
    <path d="M0,0 L10,5 L0,10 z" fill="#7cc8ff"/>
  </marker>
</defs>"""


def text(x, y, s, size=16, color="#e8ecff", weight=400, anchor="start", opacity=1.0) -> str:
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}" opacity="{opacity}">{s}</text>')


def card(x, y, w, h, title) -> str:
    return (f'<g filter="url(#shadow)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="22" fill="url(#card)" '
            f'stroke="url(#cardEdge)" stroke-width="1.5"/></g>'
            + text(x + 24, y + 40, title, 20, "#ffffff", 700))


def panel1(t, x0, y0) -> str:
    rnd = random.Random(7)
    out = [card(x0, y0, 380, 470, t["s1"])]
    # tilted floor plane (3D feel)
    px, py = x0 + 190, y0 + 270
    out.append(f'<ellipse cx="{px}" cy="{py + 95}" rx="160" ry="38" fill="#0a0f24" opacity="0.6"/>')
    out.append(f'<path d="M{px - 165},{py + 60} L{px - 40},{py - 110} L{px + 165},{py - 60} L{px + 40},{py + 110} Z" '
               f'fill="#1a2350" fill-opacity="0.55" stroke="#3a4a92" stroke-opacity="0.6"/>')
    for i in range(1, 4):  # grid lines
        a = i / 4
        x1, y1 = px - 165 + 125 * a, py + 60 - 170 * a
        x2, y2 = px + 40 + 125 * a, py + 110 - 170 * a
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#3a4a92" stroke-opacity="0.35"/>')
        x1, y1 = px - 165 + 205 * a, py + 60 + 50 * a
        x2, y2 = px - 40 + 205 * a, py - 110 + 50 * a
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#3a4a92" stroke-opacity="0.35"/>')
    cb, ch = (px - 70, py + 25), (px + 75, py - 35)
    for cx, cy, grad in ((cb, None, "blueDot"), (ch, None, "redDot")):
        pass
    dots = []
    for _ in range(26):
        dots.append((cb[0] + rnd.gauss(0, 24), cb[1] + rnd.gauss(0, 14), "blueDot", rnd.uniform(5, 8)))
        dots.append((ch[0] + rnd.gauss(0, 24), ch[1] + rnd.gauss(0, 14), "redDot", rnd.uniform(5, 8)))
    dots.sort(key=lambda d: d[1])
    for x, y, g, r in dots:
        out.append(f'<ellipse cx="{x:.1f}" cy="{y + r * 0.9:.1f}" rx="{r:.1f}" ry="{r * 0.35:.1f}" fill="#000" opacity="0.25"/>')
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="url(#{g})"/>')
    # centroids and arrow
    out.append(f'<line x1="{cb[0]}" y1="{cb[1]}" x2="{ch[0] - 12}" y2="{ch[1] + 5}" stroke="#ffd166" stroke-width="10" '
               f'opacity="0.35" filter="url(#bigglow)"/>')
    out.append(f'<line x1="{cb[0]}" y1="{cb[1]}" x2="{ch[0] - 12}" y2="{ch[1] + 5}" stroke="#ffd166" stroke-width="4" '
               f'marker-end="url(#head)" filter="url(#glow)"/>')
    for (cx, cy) in (cb, ch):
        out.append(f'<circle cx="{cx}" cy="{cy}" r="7" fill="#fff" stroke="#ffd166" stroke-width="3"/>')
    out.append(text(ch[0] - 30, ch[1] - 55, t["s1a"], 15, "#ff8b80", 600))
    out.append(text(cb[0] - 70, cb[1] + 72, t["s1b"], 15, "#7cc8ff", 600))
    out.append(text(px - 20, py - 120, t["s1c"], 17, "#ffd166", 700))
    out.append(text(px - 20, py - 100, t["s1d"], 13, "#c9cff5", 400, opacity=0.85))
    out.append(text(x0 + 24, y0 + 445, t["s1e"], 13, "#9aa3d8"))
    return "\n".join(out)


def iso_box(cx, cy, w, d, h, top="url(#layerTop)", left="url(#layerSideL)", right="url(#layerSideR)", op=1.0) -> str:
    """Isometric slab centred at (cx, cy) (top face centre)."""
    dx, dy = w / 2, w / 4
    ex, ey = d / 2, d / 4
    T = [(cx - dx, cy), (cx - dx + ex, cy - ey) if False else (cx, cy - dy), (cx + dx, cy), (cx, cy + dy)]
    top_pts = f"{cx - dx},{cy} {cx},{cy - dy} {cx + dx},{cy} {cx},{cy + dy}"
    left_pts = f"{cx - dx},{cy} {cx},{cy + dy} {cx},{cy + dy + h} {cx - dx},{cy + h}"
    right_pts = f"{cx + dx},{cy} {cx},{cy + dy} {cx},{cy + dy + h} {cx + dx},{cy + h}"
    del T, ex, ey
    return (f'<g opacity="{op}"><polygon points="{left_pts}" fill="{left}"/><polygon points="{right_pts}" fill="{right}"/>'
            f'<polygon points="{top_pts}" fill="{top}" stroke="#6c7fd6" stroke-opacity="0.5"/></g>')


def panel2(t, x0, y0) -> str:
    out = [card(x0, y0, 460, 470, t["s2"])]
    cx = x0 + 230
    layers = [y0 + 395 - i * 52 for i in range(6)]  # bottom -> top
    # glowing residual pipe (vertical)
    out.append(f'<rect x="{cx - 9}" y="{layers[-1] - 30}" width="18" height="{layers[0] - layers[-1] + 50}" rx="9" '
               f'fill="#22e3c4" opacity="0.35" filter="url(#bigglow)"/>')
    for i, ly in enumerate(layers):
        out.append(iso_box(cx, ly, 190, 190, 14))
        if i == 3:  # the edited layer: a thin translucent sheet floating above
            out.append(f'<g filter="url(#glow)"><polygon points="{cx - 104},{ly - 18} {cx},{ly - 18 - 52} {cx + 104},{ly - 18} '
                       f'{cx},{ly - 18 + 52}" fill="url(#sheet)" stroke="#ffd166" stroke-width="1.5"/></g>')
    out.append(f'<rect x="{cx - 4}" y="{layers[-1] - 30}" width="8" height="{layers[0] - layers[-1] + 50}" rx="4" '
               f'fill="url(#pipe)"/>')
    # labels for pipe and sheet
    out.append(text(cx + 112, layers[3] - 30, t["s2h"], 13, "#ffd166", 600))
    out.append(text(cx - 215, layers[0] + 40, t["s2g"], 13, "#7ff7e4", 500, opacity=0.9))
    # harmful path (left): red input -> gate open -> red push
    gy = layers[3] - 18
    hx = x0 + 52
    out.append(f'<circle cx="{hx}" cy="{gy - 60}" r="15" fill="url(#redDot)" filter="url(#glow)"/>')
    out.append(text(hx - 28, gy - 90, t["s2a"], 14, "#ff8b80", 700))
    out.append(f'<path d="M{hx + 14},{gy - 52} C{hx + 60},{gy - 40} {cx - 120},{gy - 20} {cx - 95},{gy - 12}" '
               f'stroke="#ff7a5e" stroke-width="3" fill="none" marker-end="url(#headRed)" filter="url(#glow)"/>')
    out.append(f'<circle cx="{cx - 75}" cy="{gy - 8}" r="11" fill="none" stroke="#ff7a5e" stroke-width="3"/>')
    out.append(f'<path d="M{cx - 81},{gy - 8} L{cx - 75},{gy - 2} L{cx - 68},{gy - 15}" stroke="#ff7a5e" stroke-width="3" fill="none"/>')
    out.append(text(hx - 28, gy + 18, t["s2c"], 13, "#ffb3a6", 500))
    out.append(f'<path d="M{cx + 20},{gy - 40} C{cx + 60},{gy - 110} {cx + 110},{gy - 150} {cx + 170},{gy - 160}" '
               f'stroke="#ff7a5e" stroke-width="6" fill="none" opacity="0.45" filter="url(#bigglow)"/>')
    out.append(f'<path d="M{cx + 20},{gy - 40} C{cx + 60},{gy - 110} {cx + 110},{gy - 150} {cx + 170},{gy - 160}" '
               f'stroke="#ff7a5e" stroke-width="3" fill="none" marker-end="url(#headRed)"/>')
    out.append(text(cx + 70, gy - 172, t["s2e"], 14, "#ff8b80", 700))
    # harmless path (left, lower): blue input -> gate shut -> passes
    by = layers[1]
    out.append(f'<circle cx="{hx}" cy="{by + 30}" r="15" fill="url(#blueDot)" filter="url(#glow)"/>')
    out.append(text(hx - 28, by + 64, t["s2b"], 14, "#7cc8ff", 700))
    out.append(f'<path d="M{hx + 14},{by + 24} C{hx + 70},{by + 10} {cx - 110},{by - 10} {cx - 95},{by - 14}" '
               f'stroke="#7cc8ff" stroke-width="3" fill="none" marker-end="url(#headBlue)"/>')
    out.append(f'<rect x="{cx - 86}" y="{by - 26}" width="18" height="24" rx="3" fill="none" stroke="#7cc8ff" stroke-width="3"/>')
    out.append(f'<path d="M{cx - 83},{by - 26} L{cx - 83},{by - 33} A6,6 0 0 1 {cx - 71},{by - 33} L{cx - 71},{by - 26}" '
               f'stroke="#7cc8ff" stroke-width="3" fill="none"/>')
    out.append(text(hx - 28, by + 84, t["s2d"], 13, "#b6dcff", 500))
    out.append(text(cx + 95, by + 60, t["s2f"], 14, "#7cc8ff", 700))
    # formula
    out.append(f'<rect x="{x0 + 250}" y="{y0 + 58}" width="190" height="34" rx="10" fill="#0b1020" opacity="0.6" stroke="#3a4a92"/>')
    out.append(text(x0 + 345, y0 + 81, t["s2i"], 16, "#ffd166", 600, "middle"))
    return "\n".join(out)


def panel3(t, x0, y0) -> str:
    out = [card(x0, y0, 360, 470, t["s3"])]
    ox, oy, w, h = x0 + 60, y0 + 400, 260, 290
    # axes with depth
    out.append(f'<rect x="{ox}" y="{oy - h}" width="{w}" height="{h}" rx="8" fill="#0b1020" opacity="0.45"/>')
    for i in range(1, 5):
        out.append(f'<line x1="{ox}" y1="{oy - h * i / 5}" x2="{ox + w}" y2="{oy - h * i / 5}" stroke="#3a4a92" stroke-opacity="0.3"/>')
        out.append(f'<line x1="{ox + w * i / 5}" y1="{oy}" x2="{ox + w * i / 5}" y2="{oy - h}" stroke="#3a4a92" stroke-opacity="0.3"/>')
    out.append(f'<line x1="{ox}" y1="{oy}" x2="{ox + w}" y2="{oy}" stroke="#9aa3d8" stroke-width="2"/>')
    out.append(f'<line x1="{ox}" y1="{oy}" x2="{ox}" y2="{oy - h}" stroke="#9aa3d8" stroke-width="2"/>')
    out.append(text(ox + 6, oy - h + 20, t["s3a"], 14, "#c9cff5", 600))
    out.append(text(ox + w, oy + 26, t["s3b"], 14, "#c9cff5", 600, "end"))
    rnd = random.Random(3)
    pts = []
    for _ in range(46):
        x = rnd.uniform(0.03, 0.95)
        front = 0.25 + 0.7 * math.sqrt(x)
        y = max(0.04, front - abs(rnd.gauss(0, 0.22)))
        pts.append((x, y))
    front_pts = sorted([(x, 0.25 + 0.7 * math.sqrt(x)) for x in (0.04, 0.1, 0.18, 0.3, 0.45, 0.62, 0.8, 0.95)])
    # Pareto front curve (glowing)
    d = " ".join(f"{'M' if i == 0 else 'L'}{ox + w * x:.1f},{oy - h * y:.1f}" for i, (x, y) in enumerate(front_pts))
    out.append(f'<path d="{d}" stroke="#ffd166" stroke-width="7" fill="none" opacity="0.35" filter="url(#bigglow)"/>')
    out.append(f'<path d="{d}" stroke="#ffd166" stroke-width="2.5" fill="none" stroke-dasharray="6 5"/>')
    # infeasible region hint (drift too large) - shaded band on the right
    out.append(f'<rect x="{ox + w * 0.72}" y="{oy - h}" width="{w * 0.28}" height="{h}" fill="#ff5a4e" opacity="0.08"/>')
    for x, y in pts:
        out.append(f'<circle cx="{ox + w * x:.1f}" cy="{oy - h * y:.1f}" r="4.5" fill="#8fa0ff" opacity="0.55"/>')
    for x, y in front_pts:
        out.append(f'<circle cx="{ox + w * x:.1f}" cy="{oy - h * y:.1f}" r="5.5" fill="#ffd166"/>')
    # chosen star
    sx, sy = ox + w * 0.18, oy - h * (0.25 + 0.7 * math.sqrt(0.18))
    star = " ".join(f"{sx + r * math.cos(math.pi / 2 + k * math.pi / 5):.1f},{sy - r * math.sin(math.pi / 2 + k * math.pi / 5):.1f}"
                    for k, r in ((k, 13 if k % 2 == 0 else 5.5) for k in range(10)))
    out.append(f'<polygon points="{star}" fill="#fff4c2" stroke="#ffd166" stroke-width="2" filter="url(#glow)"/>')
    out.append(text(sx + 18, sy + 30, t["s3c"], 14, "#fff4c2", 700))
    out.append(text(x0 + 24, y0 + 445, t["s3d"] + "  ·  " + t["s3e"], 12, "#9aa3d8"))
    return "\n".join(out)


def render(lang: str) -> str:
    t = TEXT[lang]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
             f'role="img" aria-label="{t["title"]}">', defs(),
             f'<rect width="{W}" height="{H}" rx="26" fill="url(#bg)"/>']
    rnd = random.Random(1)  # faint stars for depth
    for _ in range(70):
        parts.append(f'<circle cx="{rnd.uniform(0, W):.0f}" cy="{rnd.uniform(0, H):.0f}" r="{rnd.uniform(0.5, 1.6):.1f}" '
                     f'fill="#ffffff" opacity="{rnd.uniform(0.08, 0.35):.2f}"/>')
    parts.append(text(40, 58, t["title"], 30, "#ffffff", 800))
    parts.append(panel1(t, 30, 100))
    parts.append(panel2(t, 430, 100))
    parts.append(panel3(t, 910, 100))
    # connectors between panels
    for x in (414, 894):
        parts.append(f'<path d="M{x},335 l14,0" stroke="#ffd166" stroke-width="3" marker-end="url(#head)" filter="url(#glow)"/>')
    parts.append(text(W / 2, 612, t["foot"], 15, "#c9cff5", 500, "middle", 0.9))
    parts.append(f'<rect width="{W}" height="{H}" rx="26" fill="url(#vignette)" pointer-events="none"/>')
    parts.append("</svg>")
    return "\n".join(parts)


if __name__ == "__main__":
    out = Path("docs/figures")
    out.mkdir(parents=True, exist_ok=True)
    for lang in TEXT:
        (out / f"how-it-works.{lang}.svg").write_text(render(lang), encoding="utf-8")
        print("wrote", out / f"how-it-works.{lang}.svg")
