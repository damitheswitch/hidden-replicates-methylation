"""Fig 1: schematic (pure SVG, no data). Writes fig1_schematic.svg and exports PDF and PNG (300 dpi) with PyMuPDF.
Run from the repository root: python src/07_figures/fig1_schematic.py
Canvas: 1800 x H user units = 180 mm wide (1 unit = 0.1 mm); 7 pt text = 24.7 units, 8 pt = 28.2 units.
"""
from pathlib import Path
import _style as S

W, H = 1800, 990
INK, INK2, RULE = S.INK, S.INK2, S.RULE
A_COL, B_COL = '#2f7f86', '#8a6d3b'          # pipeline A / pipeline B (neutral, not model colours)
A_TINT, B_TINT = '#d6eaec', '#ece2cc'
WARN = '#e34948'
FONT = "Arial, Helvetica, sans-serif"
T7, T8 = 25, 28

els = []
add = els.append


def text(x, y, s, size=T7, weight='normal', anchor='start', fill=INK):
    add(f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
        f'text-anchor="{anchor}" fill="{fill}">{s}</text>')


def rect(x, y, w, h, fill='none', stroke='none', sw=3, rx=0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')


def head(x, y, dx, dy, color, size=17):
    """Explicit arrowhead (triangle) with tip at (x, y) pointing along (dx, dy); no SVG markers (renderer-safe)."""
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    bx, by = x - ux * size, y - uy * size
    px, py = -uy * size * 0.45, ux * size * 0.45
    add(f'<polygon points="{x:.1f},{y:.1f} {bx + px:.1f},{by + py:.1f} {bx - px:.1f},{by - py:.1f}" fill="{color}"/>')


def line(x1, y1, x2, y2, stroke=INK2, sw=3.5, arrow=False, both=False, dash=None, color_id=None):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    n = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
    ux, uy = (x2 - x1) / n, (y2 - y1) / n
    sx, sy, ex, ey = x1, y1, x2, y2
    if arrow:
        ex, ey = x2 - ux * 12, y2 - uy * 12
    if both:
        sx, sy = x1 + ux * 12, y1 + uy * 12
    add(f'<line x1="{sx:.1f}" y1="{sy:.1f}" x2="{ex:.1f}" y2="{ey:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}/>')
    if arrow:
        head(x2, y2, ux, uy, stroke)
    if both:
        head(x1, y1, -ux, -uy, stroke)


def path(d, end=None, stroke=INK2, sw=3.5):
    """Curve ending horizontally (rightwards) at `end`; the path itself stops 12 units short of the tip."""
    add(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"/>')
    if end is not None:
        head(end[0], end[1], 1, 0, stroke)


def record(x, y, w=80, h=70, band=None, fill='white', stroke=INK2):
    """Data-record glyph: a sample row with a processing band (colour = pipeline)."""
    rect(x, y, w, h, fill=fill, stroke=stroke, sw=3, rx=7)
    if band:
        add(f'<path d="M{x + 7},{y} h{w * 0.2} v{h} h-{w * 0.2} a7,7 0 0 1 -7,-7 v-{h - 14} a7,7 0 0 1 7,-7 z" fill="{band}"/>')
    x0 = x + w * (0.34 if band else 0.18)
    for i, f in enumerate((0.68, 0.5, 0.6)):
        rect(x0, y + 0.2 * h + i * 0.24 * h, (w - (x0 - x) - 0.15 * w) * f / 0.68, 0.09 * h, fill='#b9b8b2', rx=2)


def pill(cx, cy, w, h, label, tint):
    rect(cx - w / 2, cy - h / 2, w, h, fill=tint, stroke='none', rx=h / 2)
    text(cx, cy + 8.5, label, anchor='middle')


add(f'<svg xmlns="http://www.w3.org/2000/svg" width="180mm" height="{H / 10}mm" viewBox="0 0 {W} {H}">')
rect(0, 0, W, H, fill='white')

# ======================================================================= panel a
text(8, 36, 'a', size=T8, weight='bold')
text(46, 36, 'Hidden replicates', size=T8, weight='bold')
Y1, Y2 = 150, 370          # lane centres
YR = (Y1 + Y2) / 2
record(60, YR - 45, 90, 90, fill='white')
text(105, YR + 82, 'One data record', anchor='middle')
for y in (Y1, Y2):
    path(f'M154,{YR} C 215,{YR} 215,{y} 268,{y}', (284, y))
for y, lab in ((Y1, 'GSE X'), (Y2, 'GSE Y')):
    rect(285, y - 36, 205, 72, fill='white', stroke=INK2, rx=10)
    text(387, y + 9, f'Deposited as {lab}' if False else lab, anchor='middle', weight='bold')
    text(387, y - 44, 'deposited as', anchor='middle', size=22, fill=INK2)
for y, lab, tint in ((Y1, 'Normalisation A', A_TINT), (Y2, 'Normalisation B', B_TINT)):
    line(490, y, 560, y, arrow=True)
    pill(705, y, 290, 54, lab, tint)
    line(852, y, 905, y, arrow=True)
# containers
rect(910, 62, 880, 170, fill='#f1f0ec', stroke=RULE, rx=12)
rect(910, 282, 880, 170, fill='white', stroke=INK2, rx=12, sw=2.5, dash='10 7')
text(932, 100, 'Clock training pool', weight='bold')
text(932, 320, 'External benchmark cohort', weight='bold')
for i in range(6):
    record(940 + i * 105, Y1 - 15, 70, 62, fill='white', stroke='#b9b8b2')
    record(940 + i * 105, Y2 - 15, 70, 62, fill='white', stroke='#b9b8b2')
for i in range(6):
    pass
record(1655, Y1 - 15, 80, 70, band=A_COL, stroke=INK)
record(1655, Y2 - 15, 80, 70, band=B_COL, stroke=INK)
text(1635, Y1 + 20, 'Copy A', anchor='end')
text(1635, Y2 + 20, 'Copy B', anchor='end')
line(1695, Y1 + 62, 1695, Y2 - 22, stroke=WARN, sw=4, arrow=True, both=True, dash='9 6')
text(1180, 266, 'Same record in training pool and benchmark: benchmark is not independent', anchor='middle', fill=WARN, size=T7)

# ======================================================================= panel b
rect(0, 500, W, 1.5, fill=RULE)
text(8, 546, 'b', size=T8, weight='bold')
text(46, 546, 'Which pairs cancel processing?', size=T8, weight='bold')
line(900, 580, 900, 960, stroke=RULE, sw=2)


def diff_bar(x, y, with_age):
    wa, wo = 170, 95
    if with_age:
        rect(x, y, wa, 52, fill='#b9b8b2')
        text(x + wa / 2, y + 85, 'age gap', anchor='middle')
        x2 = x + wa
    else:
        rect(x, y, wa, 52, fill='none', stroke=INK2, sw=2.5, dash='8 6', rx=2)
        text(x + wa / 2, y + 85, 'age gap = 0', anchor='middle')
        x2 = x + wa
    rect(x2, y, wo, 52, fill=A_COL)
    text(x2 + wo / 2, y + 85, 'offset A', anchor='middle')
    rect(x2 + wo, y, wo, 52, fill=B_COL)
    text(x2 + wo * 1.5, y + 85, 'offset B', anchor='middle')


def pair(x0, titles, bands, labels, bracket):
    # two record glyphs, bracket label above, difference bar to the right
    text(x0, 612, titles, weight='bold')
    gx = [x0 + 20, x0 + 270]
    for gxx, band, (l1, l2) in zip(gx, bands, labels):
        record(gxx, 690, 90, 90, band=band, stroke=INK)
        text(gxx + 45, 820, l1, anchor='middle')
        text(gxx + 45, 848, l2, anchor='middle', fill=INK2)
    # bracket
    by = 672
    path(f'M{gx[0]},{by} v-12 H{gx[1] + 90} v12', stroke=INK2, sw=3)
    text((gx[0] + gx[1] + 90) / 2, by - 24, bracket, anchor='middle')
    # sign between glyphs
    sx = (gx[0] + 90 + gx[1]) / 2
    return sx


# left: random pair
sxl = pair(60, 'MAPLE random pair', (A_COL, B_COL), (('Record 1', 'study 1, pipeline A'), ('Record 2', 'study 2, pipeline B')),
           'different records')
rect(sxl - 14, 733, 28, 5, fill=INK2)                      # minus sign: the pair is differenced
path('M 428,735 H 470', (486, 735))
diff_bar(498, 710, True)
text(60, 925, 'Difference keeps two different processing offsets', size=T7, weight='bold')
# right: replicate pair
sxr = pair(930, 'Replicate pair', (A_COL, B_COL), (('Copy A', 'pipeline A'), ('Copy B', 'pipeline B')), 'same record')
rect(sxr - 14, 733, 28, 5, fill=INK2)
path('M 1304,735 H 1366', (1382, 735))
diff_bar(1390, 710, False)
text(930, 925, 'Difference isolates processing; target = 0', size=T7, weight='bold')
add('</svg>')

svg = '\n'.join(els)
out_svg = Path(__file__).resolve().parent / 'fig1_schematic.svg'
out_svg.write_text(svg, encoding='utf-8')
S.ASSETS.mkdir(parents=True, exist_ok=True)
(S.ASSETS / 'fig1_schematic.svg').write_text(svg, encoding='utf-8')

import fitz
doc = fitz.open(str(out_svg))
pdf = fitz.open('pdf', doc.convert_to_pdf())
pdf.save(str(S.ASSETS / 'fig1_schematic.pdf'))
pix = pdf[0].get_pixmap(dpi=300, alpha=False)
pix.save(str(S.ASSETS / 'fig1_schematic.png'))
print('wrote fig1_schematic.svg/.pdf/.png', pix.width, pix.height)
