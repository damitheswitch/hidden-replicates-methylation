"""Fig 2: benchmark overlap. Run from the repository root: python src/07_figures/fig2_overlap.py
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mp
from matplotlib.lines import Line2D
import _style as S

S.setup()
BUILD = S.BUILD
STEP_JSON = S.V7B / 'step_function.json'

# ---------------- panel a: fraction of identical-age nearest training rows -------------------
EDGES = [-np.inf, 0.99, 0.995, 0.9975, 0.999, 0.99999, np.inf]
BIN_LAB = ['<0.99', '0.99–\n0.995', '0.995–\n0.9975', '0.9975–\n0.999', '0.999–\n0.99999', '≥0.99999']
A_COH = S.COHORTS + ['GSE210255']


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


if STEP_JSON.exists():
    raw = json.load(open(STEP_JSON))['cohorts']
    step = {}
    for g, v in raw.items():
        rows = []
        for r in v['bins']:
            n, k = r['n'], r['n_same_age']
            lo, hi = wilson(k, n) if n else (None, None)
            rows.append({'bin': r['bin'], 'n': n, 'k_same_age': k, 'frac': (r['frac_same_age'] if n else None),
                         'lo': lo, 'hi': hi})
        step[g] = rows
    src_a = ('v7b/step_function.json (src/02_overlap_audit/step_function_table.py) '
             "(['cohorts'][GSE]['bins'][i]: n, n_same_age, frac_same_age); Wilson 95% CI computed here")
else:
    step = {}
    for g in A_COH:
        p = S.V7B / 'cohorts_mi' / f'{g}_sim.npz'
        if not p.exists():
            continue
        s = np.load(p, allow_pickle=True)
        ages = np.load(S.V7B / 'cohorts_mi' / f'{g}_agesf.npy')[s['valid']]   # agesf is longer than best_r when valid has False
        r, am = s['best_r'], s['argmax_age']
        same = np.abs(am - ages) < 0.5
        rows = []
        for i in range(6):
            m = (r >= EDGES[i]) & (r < EDGES[i + 1])
            n, k = int(m.sum()), int(same[m].sum())
            lo, hi = wilson(k, n) if n else (None, None)
            rows.append({'bin': BIN_LAB[i].replace('\n', ''), 'n': n, 'k_same_age': k,
                         'frac': (k / n if n else None), 'lo': lo, 'hi': hi})
        step[g] = rows
    src_a = 'v7b/cohorts_mi/<GSE>_sim.npz (best_r, argmax_age, valid) and <GSE>_agesf.npy[valid]; Wilson 95% CI'

# ---------------- panel b / c data ---------------------------------------------------------
expo = json.load(open(S.V7B / 'w13_review_checks.json'))['exposure_split']
leak = json.load(open(S.V7B / 'w5_leak.json'))

fig = plt.figure(figsize=(S.W2, 64 * S.MM))
gs = fig.add_gridspec(1, 3, width_ratios=[2.8, 2.9, 1.65], left=0.062, right=0.995, bottom=0.2, top=0.9, wspace=0.4)
axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))


def msz(n):
    return 1.6 + 0.19 * np.sqrt(n)


# a
plotted_a = {}
for k, g in enumerate(A_COH):
    if g not in step:
        continue
    st = S.COH_STYLE[g]
    dx = (k - 2.5) * 0.075
    fr = np.array([np.nan if r['frac'] is None else r['frac'] for r in step[g]])
    for b in range(6):                              # horizontal level within each bin, riser to the next non-empty bin
        if np.isnan(fr[b]):
            continue
        axa.plot([b - 0.42, b + 0.42], [fr[b]] * 2, color=st['color'], lw=0.8, alpha=0.85, zorder=2, solid_capstyle='butt')
        if b + 1 < 6 and not np.isnan(fr[b + 1]):
            axa.plot([b + 0.42, b + 0.58], [fr[b], fr[b + 1]], color=st['color'], lw=0.5, alpha=0.5, zorder=2)
    for b, r in enumerate(step[g]):
        if r['n'] == 0:
            continue
        axa.errorbar(b + dx, r['frac'], yerr=[[r['frac'] - r['lo']], [r['hi'] - r['frac']]], fmt='none',
                     ecolor=st['color'], elinewidth=0.5, capsize=0, alpha=0.8, zorder=3)
        axa.plot(b + dx, r['frac'], marker=st['marker'], ms=msz(r['n']), mfc=st['color'], mec='white', mew=0.3,
                 ls='none', zorder=4)
    plotted_a[g] = step[g]
axa.set_xticks(range(6))
axa.set_xticklabels(BIN_LAB, fontsize=5.8)
axa.set_xlim(-0.55, 5.55)
axa.set_ylim(-0.04, 1.04)
axa.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
axa.set_xlabel('Nearest-neighbour correlation, best_r')
axa.set_ylabel('Nearest training row has identical age')
hand = [Line2D([], [], color=S.COH_STYLE[g]['color'], marker=S.COH_STYLE[g]['marker'], ms=4, lw=0.8, mec='white',
               mew=0.3, label=g) for g in A_COH if g in step]
leg = axa.legend(handles=hand, loc='upper left', bbox_to_anchor=(0.0, 0.88), ncol=1, fontsize=6.5, handlelength=1.8)
axa.add_artist(leg)
szh = [Line2D([], [], marker='o', ms=msz(n_), mfc='#bdbcb7', mec='white', ls='none', label=f'n = {n_}')
       for n_ in (10, 100, 1000)]
axa.legend(handles=szh, loc='lower right', bbox_to_anchor=(1.0, 0.16), fontsize=6.5, labelspacing=0.5,
           handletextpad=0.3)

# b: exposure split, age-matched MAE(copies) - MAE(clean); fitted = pool twin in train_clean (filled), not fitted (open)
MIN_N = 20
mod_off = {'cp300': -0.12, 'dp300': 0.0, 'A1': 0.12}
grp_off = {'seen': -0.2, 'unseen': 0.2}
plotted_b, omitted_b = {}, []
for gi, g in enumerate(S.COHORTS):
    for grp in ('seen', 'unseen'):
        for m in ('cp300', 'dp300', 'A1'):
            r = expo[g][f'{m}_{grp}']
            if r is None:
                omitted_b.append(f'{g} {m} {grp}: empty')
                continue
            if r['n'] < MIN_N:
                omitted_b.append(f"{g} {m} {grp}: n = {r['n']} < {MIN_N}")
                continue
            xx = gi + grp_off[grp] + mod_off[m]
            y, lo, hi = r['diff'], r['lo'], r['hi']
            filled = grp == 'seen'
            axb.errorbar(xx, y, yerr=[[y - lo], [hi - y]], fmt='o', ms=3.4, color=S.COL[m], mfc=S.COL[m] if filled else 'white',
                         mec=S.COL[m], mew=0.9, elinewidth=0.9, capsize=1.3, capthick=0.7, zorder=3)
            plotted_b.setdefault(m, {}).setdefault(g, {})[grp] = {'n': r['n'], 'diff': y, 'lo': lo, 'hi': hi}
S.zero_line(axb)
axb.set_xticks(np.arange(5))
axb.set_xticklabels([f"GSE\n{g[3:]}" for g in S.COHORTS], fontsize=6.5)
axb.set_xlim(-0.6, 4.6)
axb.set_ylim(-2.9, 1.5)
axb.set_ylabel('MAE(copies) − MAE(clean),\nage-matched (yr)')
hb = [Line2D([], [], marker='o', ms=3.4, color=S.COL[m], mec=S.COL[m], ls='none', label=S.LABEL[m].split(' ')[0]) for m in ('cp300', 'dp300', 'A1')]
hb += [Line2D([], [], marker='o', ms=3.4, color=S.INK2, mfc=S.INK2, ls='none', label='fitted'),
       Line2D([], [], marker='o', ms=3.4, color=S.INK2, mfc='white', ls='none', label='not fitted')]
axb.legend(handles=hb, loc='upper left', bbox_to_anchor=(0.0, 1.03), ncol=3, fontsize=6.3, columnspacing=0.8,
           handletextpad=0.2, labelspacing=0.3)

# c
groups = [('shared', f"Shared\ngroup\n(n = {leak['n_shared']})"),
          ('notshared', f"Not shared\ngroup\n(n = {leak['n_notshared']:,})")]
regimes = [('train_full', ['cp_full_0', 'cp_full_1']), ('train_clean', ['cp300_0', 'cp300_1'])]
bw = 0.34
plotted_c = {}
for gi, (gk, glab) in enumerate(groups):
    for ri, (rk, runs) in enumerate(regimes):
        vals = np.array([leak[r][gk]['mae'] for r in runs])
        xc = gi + (ri - 0.5) * (bw + 0.03)
        axc.bar(xc, vals.mean(), width=bw, color=S.COL['cp300'] if rk == 'train_clean' else '#e4eefb',
                edgecolor=S.COL['cp300'], linewidth=0.8, hatch=None if rk == 'train_clean' else '////', zorder=2)
        axc.plot([xc] * 2, vals, 'o', ms=2.6, color=S.INK, mec='white', mew=0.3, zorder=4)
        plotted_c.setdefault(rk, {})[gk] = {'mean_of_2_seeds': float(vals.mean()), 'seeds': [float(v) for v in vals]}
axc.set_xticks([0, 1])
axc.set_xticklabels([g[1] for g in groups], fontsize=6.5)
axc.set_ylabel('Validation MAE (yr)')
axc.set_xlim(-0.55, 1.55)
axc.set_ylim(0, 3.9)
axc.legend(handles=[mp.Patch(fc='#e4eefb', ec=S.COL['cp300'], hatch='////', lw=0.8, label='train_full'),
                    mp.Patch(fc=S.COL['cp300'], ec=S.COL['cp300'], lw=0.8, label='train_clean'),
                    Line2D([], [], marker='o', ms=2.6, color=S.INK, ls='none', label='seed')],
           loc='upper left', bbox_to_anchor=(0.0, 1.04), fontsize=6.5, ncol=1, columnspacing=0.8,
           handlelength=1.2)

for ax, L in [(axa, 'a'), (axb, 'b'), (axc, 'c')]:
    bb = ax.get_position()
    fig.text(bb.x0 - 0.048, 0.985, L, fontsize=8, fontweight='bold', va='top', ha='left')
S.save(fig, 'fig2_overlap')
json.dump({'a_source': src_a, 'a': plotted_a, 'b': plotted_b, 'b_omitted': omitted_b, 'c': plotted_c,
           'c_n': {'shared': leak['n_shared'], 'notshared': leak['n_notshared']}},
          open(BUILD / 'fig2_plotted.json', 'w'), indent=1)
