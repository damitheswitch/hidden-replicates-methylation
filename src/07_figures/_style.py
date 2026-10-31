"""Shared style for the hidden-replicates figures.

Run a figure script from the repository root:  python src/07_figures/figN_<name>.py
Data are read from DATA_DIR/v7b (env var DATA_DIR, default <repo>/data); PDF/PNG outputs go to paper/figures/,
intermediate plotted-value dumps to build/ (git-ignored).
"""
import os
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get('DATA_DIR', REPO / 'data'))
V7B = DATA_DIR / 'v7b'
ASSETS = REPO / 'paper' / 'figures'
BUILD = REPO / 'build'
ASSETS.mkdir(parents=True, exist_ok=True)
BUILD.mkdir(parents=True, exist_ok=True)

MM = 1 / 25.4
W2, W1 = 180 * MM, 88 * MM            # double / single column, inches

COHORTS = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']

# ---- palette (one role per colour, identical in every figure) -------------------------------
INK, INK2, MUTED, RULE = '#1f1f1e', '#52514e', '#8a8984', '#d9d8d3'
COL = {
    'cp300': '#2a78d6',      # MAPLE, pair-trained (blue)
    'dp300': '#eb6834',      # no-pair MLP (orange)
    'A1': '#1baf7a',         # ridge (aqua)
    'released': '#6b6a66',   # released checkpoint (neutral slate)
    'enet': '#6250d6',       # replicate-trained elastic net (violet)
    # additional arms (used only where they appear)
    'noise': '#e87ba4',      # input-noise arm (magenta)
    'mixup': '#eda100',      # mixup arm (amber)
    'cpWpb': '#184f95',      # within-cluster partner pairing (dark blue)
    'cpXpb': '#86b6ef',      # cross-cluster partner pairing (light blue)
}
LABEL = {'cp300': 'cp300 (MAPLE)', 'dp300': 'dp300 (no pair)', 'A1': 'A1 (ridge)',
         'released': 'released', 'enet': 'replicate elastic net'}
# cohort identities (only used where cohorts are drawn as separate lines): marker + neutral colour
COH_STYLE = {
    'GSE55763': dict(color='#1f1f1e', marker='o'),
    'GSE87571': dict(color='#8a6d3b', marker='s'),
    'GSE210254': dict(color='#2f7f86', marker='^'),
    'GSE72680': dict(color='#a14a76', marker='D'),
    'GSE40279': dict(color='#7b8b2e', marker='v'),
    'GSE210255': dict(color='#8a8984', marker='P'),
}


def setup():
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
        'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
        'legend.fontsize': 7, 'axes.titlesize': 7,
        'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'text.color': INK,
        'xtick.color': INK2, 'ytick.color': INK2,
        'axes.grid': False, 'legend.frameon': False,
        'legend.handlelength': 1.4, 'legend.handletextpad': 0.4, 'legend.borderpad': 0.2,
        'legend.labelspacing': 0.25, 'legend.columnspacing': 1.0,
        'lines.linewidth': 1.0, 'lines.markersize': 3.5,
        'figure.dpi': 100, 'savefig.dpi': 300, 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'axes.unicode_minus': True, 'mathtext.default': 'regular',
    })


def panel(fig, ax, letter, dx=-0.055, dy=0.03):
    """Bold lower-case panel letter, placed above-left of the axes in figure coordinates."""
    bb = ax.get_position()
    fig.text(bb.x0 + dx * 0 - 0.0, bb.y1 + dy, letter, fontsize=8, fontweight='bold', va='bottom', ha='right')


def panel_at(fig, x_in, y_in, letter):
    """Panel letter at absolute figure position (inches from bottom-left)."""
    w, h = fig.get_size_inches()
    fig.text(x_in / w, y_in / h, letter, fontsize=8, fontweight='bold', va='top', ha='left')


def zero_line(ax, y=0.0, **kw):
    ax.axhline(y, color=INK2, lw=0.6, zorder=1, **kw)


def save(fig, stem):
    pdf, png = ASSETS / f'{stem}.pdf', ASSETS / f'{stem}.png'
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    print('wrote', pdf, png)
