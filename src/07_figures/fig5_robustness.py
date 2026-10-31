"""Fig 5: processing robustness and the replicate-trained elastic net. Run from the repository root: python src/07_figures/fig5_robustness.py

R2b (w12_r2b_replicate_enet.json) is plotted only once the file carries a 'verdict' key (run finished).
"""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import _style as S

S.setup()
V = S.V7B
BUILD = S.BUILD
out = {}

# ------------------------------------------------------------------ data
w6 = pd.read_csv(V / 'w6_sensitivity.csv')
w8 = pd.read_csv(V / 'w8_sens_B.csv')
r2 = json.load(open(V / 'w12_r2_replicate_enet.json'))
r2b = json.load(open(V / 'w12_r2b_replicate_enet.json'))
R2B_DONE = 'verdict' in r2b
out['r2b_complete'] = R2B_DONE
out['r2b_verdict'] = r2b.get('verdict')
out['r2b_n_runs_in_file'] = len(r2b['runs'])

fig = plt.figure(figsize=(S.W2, 104 * S.MM))
gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.0], left=0.075, right=0.99, bottom=0.105, top=0.9,
                      wspace=0.30, hspace=0.62)
axa = fig.add_subplot(gs[0, :])
axb = fig.add_subplot(gs[1, 0])
axc = fig.add_subplot(gs[1, 1])

# ------------------------------------------------------------------ a: variant spread
# (key, colour key, label, source) ; released / A1 from w6_sensitivity.csv (mean_sd, sens_centered),
# dp300 / input noise / cp300 3-seed ensembles from w8_sens_B.csv (sens_sd, sens_centered)
models = [('released', 'released', 'released', 'w6'), ('A1', 'A1', 'A1', 'w6'),
          ('dp300_ens3', 'dp300', 'dp300', 'w8'), ('noise_0p01_ens3', 'noise', 'input\nnoise', 'w8'),
          ('cp300_ens3', 'cp300', 'cp300', 'w8')]
cohs = ['GSE87571', 'GSE210254']
out['a'] = {}
pos = []
for ci, g in enumerate(cohs):
    for mi, (key, ck, lab, src) in enumerate(models):
        x = ci * 6.3 + mi
        if src == 'w6':
            r = w6[(w6.gse == g) & (w6.model == key)].iloc[0]
            cen, raw = r['sens_centered'], r['mean_sd']
        else:
            r = w8[(w8.gse == g) & (w8.model == key)].iloc[0]
            cen, raw = r['sens_centered'], r['sens_sd']
        axa.bar(x, cen, width=0.72, color=S.COL[ck], zorder=2)
        axa.plot(x, raw, 'o', ms=4.2, mfc='white', mec=S.INK, mew=0.9, zorder=4)
        axa.text(x, cen / 2, f'{cen:.2f}', ha='center', va='center', fontsize=6, color=S.INK if ck == 'noise' else 'white', zorder=5)
        out['a'][f'{g}|{key}'] = {'sens_centered': float(cen), 'raw_sd': float(raw), 'source': src}
        pos.append((x, lab))
axa.set_xticks([p[0] for p in pos])
axa.set_xticklabels([p[1] for p in pos], fontsize=6.5)
for ci, g in enumerate(cohs):
    axa.text(ci * 6.3 + 2, -0.42, g, ha='center', va='top', fontsize=7, clip_on=False)
axa.set_xlim(-0.7, 6.3 + 4.7)
axa.set_ylim(0, 1.5)
axa.set_ylabel('Per-sample prediction spread\nacross 4 variants (yr)')
axa.legend(handles=[mp for mp in [
    plt.Rectangle((0, 0), 1, 1, fc=S.INK2, label='Variant mean shift removed'),
    Line2D([], [], marker='o', ms=4.2, mfc='white', mec=S.INK, mew=0.9, ls='none', label='Raw sd')]],
    loc='upper left', ncol=2, fontsize=6.5, bbox_to_anchor=(0.0, 1.0), columnspacing=1.2)

# ------------------------------------------------------------------ b: elastic-net frontier
def runs_of(d):
    base_alpha = d['alpha']
    rr = []
    for r in d['runs']:
        shr = r['kind'] == 'shrink'
        ratio = r['alpha'] / base_alpha
        lab = (f'α×{ratio:.2g}' if ratio >= 1 else f'α/{1 / ratio:.2g}') if shr else f"λ={r['lam']:g}"
        rr.append(dict(kind=r['kind'], lam=r['lam'], alpha_ratio=ratio, label=lab, x=r['cd_val_pooled'],
                       y=r['clean_mae_mean'], s87=r['GSE87571_w6_spread'], s210=r['GSE210254_w6_spread']))
    return rr


sets = [('R2', runs_of(r2), True)]
if R2B_DONE:
    sets.append(('R2b', runs_of(r2b), False))
out['b'] = {nm: rr for nm, rr, _ in sets}
base = [r for r in sets[0][1] if r['kind'] == 'lam' and r['lam'] == 0][0]
axb.axvline(0.8 * base['x'], color=S.RULE, lw=0.7, ls=(0, (3, 2)), zorder=0)
axb.axhline(base['y'] + 0.1, color=S.RULE, lw=0.7, ls=(0, (3, 2)), zorder=0)
axb.fill_between([0.7, 0.8 * base['x']], [3.1, 3.1], [base['y'] + 0.1] * 2, color='#efeef4', lw=0, zorder=0)
axb.set_xlim(0.78, 1.38)
axb.set_ylim(3.18, 4.05)
seen = set()
for nm, rr, filled in sets:
    for r in rr:
        mk = 'o' if r['kind'] == 'lam' else '^'
        ms = 4.6 if r['kind'] == 'lam' else 5.2
        if filled:
            axb.plot(r['x'], r['y'], mk, ms=ms, mfc=S.COL['enet'], mec='white', mew=0.4, zorder=4)
        else:
            axb.plot(r['x'], r['y'], mk, ms=ms + 1.5, mfc='none', mec=S.COL['enet'], mew=1.0, zorder=5)
        key = (round(r['x'], 4), round(r['y'], 4))
        if not filled and r['kind'] == 'lam' and r['lam'] >= 100:
            continue                                  # R2b lambda 100-3000 sit on top of R2 lambda = 100 (labelled once)
        if key in seen:
            continue
        seen.add(key)
        off = {'λ=0': (5, 3, 'left', 'bottom'), 'λ=0.1': (5, -3, 'left', 'top'), 'λ=1': (0, 5, 'center', 'bottom'),
               'λ=10': (0, -6, 'center', 'top'), 'λ=100': (0, 6, 'center', 'bottom'),
               'α/4': (0, -6, 'center', 'top'), 'α×4': (-6, 0, 'right', 'center')}.get(r['label'], (4, 4, 'left', 'bottom'))
        lab_ = 'λ=100–3000' if (r['label'] == 'λ=100' and R2B_DONE) else r['label']
        axb.annotate(lab_, (r['x'], r['y']), xytext=off[:2], textcoords='offset points', fontsize=6,
                     color=S.INK2, ha=off[2], va=off[3])
axb.set_xlabel('Pooled val-twin copy disagreement (yr)')
axb.set_ylabel('Mean clean-cohort MAE (yr)')
hb = [Line2D([], [], marker='o', ms=4.6, mfc=S.COL['enet'], mec='white', ls='none', label='R2, λ sweep'),
      Line2D([], [], marker='^', ms=5.2, mfc=S.COL['enet'], mec='white', ls='none', label='R2, shrink control')]
if R2B_DONE:
    hb += [Line2D([], [], marker='o', ms=6.1, mfc='none', mec=S.COL['enet'], mew=1.0, ls='none', label='R2b, λ sweep'),
           Line2D([], [], marker='^', ms=6.7, mfc='none', mec=S.COL['enet'], mew=1.0, ls='none', label='R2b, shrink control')]
axb.legend(handles=hb, loc='upper left', fontsize=6.3, labelspacing=0.2, handletextpad=0.2)

# ------------------------------------------------------------------ c: W6 spread vs lambda (log-x, lambda = 0 at left)
lam_pos = lambda L: -1.5 if L == 0 else np.log10(L)
SHR_X = {True: -2.7, False: -2.25}      # shrink controls: alpha/4 (True), alpha x4 (False), left of the axis break
tick_l = [0, 0.1, 1, 10, 100, 1000, 3000]
maxlam = max(r['lam'] for _, rr, _ in sets for r in rr)
out['c'] = {}
for nm, rr, filled in sets:
    lam_runs = sorted([r for r in rr if r['kind'] == 'lam'], key=lambda r: r['lam'])
    for field, mk, ls, cl in [('s87', 'o', '-', 'GSE87571'), ('s210', 's', (0, (3, 1.5)), 'GSE210254')]:
        xs = [lam_pos(r['lam']) for r in lam_runs]
        ys = [r[field] for r in lam_runs]
        k0 = 0 if filled else 1                      # R2b: no segment from lambda = 0 to 100 (R2 lambda = 0 run is the same fit)
        axc.plot(xs[k0:], ys[k0:], ls=ls, color=S.COL['enet'], lw=0.9, zorder=2)
        axc.plot(xs, ys, mk, ms=4.2 if filled else 6.0, mfc=S.COL['enet'] if filled else 'none', mec='white' if filled else S.COL['enet'],
                 mew=0.4 if filled else 1.0, ls='none', zorder=4)
        out['c'][f'{nm}|{cl}'] = {f"{r['lam']:g}": float(r[field]) for r in lam_runs}
        for r in [q for q in rr if q['kind'] == 'shrink']:
            xs_ = SHR_X[r['alpha_ratio'] < 1]
            axc.plot(xs_, r[field], mk, ms=4.2 if filled else 6.0, mfc=S.COL['enet'] if filled else 'none',
                     mec='white' if filled else S.COL['enet'], mew=0.4 if filled else 1.0, ls='none', zorder=4)
            out['c'][f"{nm}|{cl}|shrink {r['label']}"] = float(r[field])
axc.axvline(-1.95, color=S.RULE, lw=0.6, zorder=0)
tl = [t for t in tick_l if t <= maxlam]
axc.set_xticks([SHR_X[True], SHR_X[False]] + [lam_pos(t) for t in tl])
axc.set_xticklabels(['α/4', 'α×4'] + [{1000: '1k', 3000: '3k'}.get(t, f'{t:g}') for t in tl], fontsize=6.5)
axc.set_xlim(-3.0, np.log10(maxlam) + 0.35)
axc.text((SHR_X[True] + SHR_X[False]) / 2, 1.01, 'shrink controls', fontsize=6, color=S.INK2, ha='center', va='bottom', transform=axc.get_xaxis_transform())
axc.set_xlabel('Replicate penalty λ (λ = 0 at left)')
axc.set_ylabel('Per-sample spread across\n4 variants (yr)')
hc = [Line2D([], [], color=S.COL['enet'], lw=0.9, marker='o', ms=3.8, label='GSE87571'),
      Line2D([], [], color=S.COL['enet'], lw=0.9, ls=(0, (3, 1.5)), marker='s', ms=3.8, label='GSE210254'),
]
axc.legend(handles=hc, loc='upper right', fontsize=6.3, labelspacing=0.2, handletextpad=0.3)

for ax, L, dx, yy in [(axa, 'a', 0.058, 0.995), (axb, 'b', 0.058, 0.47), (axc, 'c', 0.058, 0.47)]:
    bb = ax.get_position()
    fig.text(bb.x0 - dx, yy, L, fontsize=8, fontweight='bold', va='top', ha='left')
S.save(fig, 'fig5_robustness')
json.dump(out, open(BUILD / 'fig5_plotted.json', 'w'), indent=1)
