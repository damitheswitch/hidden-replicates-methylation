"""Fig 3: copy disagreement between benchmark samples and their training-pool twins. Run from the repository root: python src/07_figures/fig3_copy_disagreement.py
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
CACHE = BUILD / 'fig3_a_shift_cache.npz'

# ---------------- panel a: type-II minus type-I mean residual (same logic as w12_found_replicates_pilot.py) --------
# pair = benchmark sample (copy A) and its most similar training-pool row (copy B), 0.9975 < best_r < 0.99999
# D = copy A - copy B over the 70,110 CpGs;  shift = mean_{type II probes} D - mean_{type I probes} D
if CACHE.exists():
    shifts = {g: np.load(CACHE)[g] for g in S.COHORTS}
else:
    X = np.load(V / 'npz_X.npy', mmap_mode='r')
    cpgs = np.load(V / 'npz_cpgs.npy', allow_pickle=True).astype(str)
    ann = pd.read_csv(V / 'w11_scratch/ann/GPL13534_full.txt', sep='\t', skiprows=39,
                      usecols=['ID', 'Infinium_Design_Type'], low_memory=False)
    dt = dict(zip(ann.ID, ann.Infinium_Design_Type))
    typ2 = np.array([dt.get(c) == 'II' for c in cpgs])
    shifts = {}
    for g in S.COHORTS:
        s = np.load(V / f'cohorts_mi/{g}_sim.npz', allow_pickle=True)
        Xc = np.load(V / f'cohorts_mi/{g}_Xf.npy', mmap_mode='r')[s['valid']]
        r, idx = s['best_r'], s['argmax_idx']
        hi = np.where((r > 0.9975) & (r < 0.99999))[0]
        D = np.asarray(Xc[hi], np.float64) - np.asarray(X[idx[hi]], np.float64)
        shifts[g] = D[:, typ2].mean(1) - D[:, ~typ2].mean(1)
        print(g, len(hi), 'type II probes', int(typ2.sum()), 'of', len(typ2), flush=True)
    np.savez(CACHE, **shifts)
pilot = json.load(open(V / 'w12_found_replicates_pilot.json'))

# ---------------- panel b data ---------------------------------------------------------------
cdb = json.load(open(V / 'w12_cd_bootstrap.json'))
B_COH = [g for g in S.COHORTS if cdb[g]['n_val_twins'] > 0] + ['pooled']

# ---------------- panel c data (logic of w12_cd_bootstrap.py) ----------------------------------
g = 'GSE55763'
s = np.load(V / f'cohorts_mi/{g}_sim.npz', allow_pickle=True)
r, key = s['best_r'], s['argmax_key'].astype(str)
pos = {k: i for i, k in enumerate(json.load(open(V / 'splits.json'))['val'])}
hv = np.array([i for i in np.where((r > 0.9975) & (r < 0.99999))[0] if key[i] in pos], int)
j = np.array([pos[key[i]] for i in hv])
w = np.load(V / f'w5_cohort_preds_{g}.npz')
val = np.load(V / 'w5_val_preds.npz')
pa = np.mean([w[f'cp300_{k}'][hv] for k in range(5)], 0)      # copy A: benchmark sample
pb = np.mean([val[f'cp300_{k}'][j] for k in range(5)], 0)     # copy B: validation-split training-pool twin

fig = plt.figure(figsize=(S.W2, 62 * S.MM))
gs = fig.add_gridspec(1, 3, width_ratios=[2.0, 2.3, 1.7], left=0.085, right=0.985, bottom=0.22, top=0.92, wspace=0.42)
axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

# a
SC = 1e3
rng = np.random.default_rng(0)
plotted_a = {}
for i, gg in enumerate(S.COHORTS):
    v = shifts[gg] * SC
    vp = axa.violinplot(v, positions=[i], widths=0.8, showextrema=False)
    for b in vp['bodies']:
        b.set_facecolor('#cfcec9'); b.set_edgecolor('none'); b.set_alpha(0.7)
    axa.plot(i + rng.uniform(-0.17, 0.17, len(v)), v, '.', ms=1.3, color=S.INK2, alpha=0.35, mew=0, zorder=3, rasterized=True)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    axa.plot([i - 0.22, i + 0.22], [med] * 2, color=S.INK, lw=1.2, zorder=5)
    plotted_a[gg] = {'n_pairs': int(len(v)), 'median_e-3': float(med), 'q25_e-3': float(q1), 'q75_e-3': float(q3),
                     'mean_e-3': float(v.mean()), 'frac_positive': float((v > 0).mean())}
S.zero_line(axa)
axa.set_xticks(range(5))
axa.set_xticklabels([f"GSE\n{x[3:]}\nn={len(shifts[x])}" for x in S.COHORTS], fontsize=6.5)
axa.set_ylabel('Type II − type I residual,\nA − B (β × $10^{-3}$)')
axa.set_xlim(-0.6, 4.6)

# b
n_m = {'cp300': -0.22, 'dp300': 0.0, 'A1': 0.22}
order = ['dp300', 'cp300', 'A1']
off = {m: (k - 1) * 0.24 for k, m in enumerate(order)}
xs = []
for k, gg in enumerate(B_COH):
    xs.append(k if gg != 'pooled' else k + 0.6)
plotted_b = {}
for m in order:
    y = np.array([cdb[gg][m]['mean'] for gg in B_COH])
    lo = np.array([cdb[gg][m]['lo'] for gg in B_COH])
    hi_ = np.array([cdb[gg][m]['hi'] for gg in B_COH])
    xx = np.array(xs) + off[m]
    axb.errorbar(xx, y, yerr=[y - lo, hi_ - y], fmt='o', ms=3.6, color=S.COL[m], mec='white', mew=0.4,
                 elinewidth=0.9, capsize=1.6, capthick=0.7, zorder=3)
    plotted_b[m] = {gg: [float(a), float(b), float(c)] for gg, a, b, c in zip(B_COH, y, lo, hi_)}
axb.axvline(3.8, color=S.RULE, lw=0.6, zorder=0)
axb.set_xticks(xs)
axb.set_xticklabels([(f"GSE\n{gg[3:]}\nn={cdb[gg]['n_val_twins']}" if gg != 'pooled' else f"Pooled\n\nn={cdb[gg]['n_val_twins']:,}")
                     for gg in B_COH], fontsize=6.5)
axb.set_xlim(-0.6, xs[-1] + 0.6)
axb.set_ylim(0, None)
axb.set_ylabel('Copy disagreement, |pred A − pred B| (yr)')
axb.legend(handles=[Line2D([], [], marker='o', ms=3.6, color=S.COL[m], mec='white', mew=0.4, ls='none', label=S.LABEL[m])
                    for m in order], loc='upper left', fontsize=6.5)

# c
lim = [float(min(pa.min(), pb.min()) - 2), float(max(pa.max(), pb.max()) + 2)]
axc.plot(lim, lim, color=S.INK2, lw=0.7, zorder=1)
axc.scatter(pb, pa, s=5, color=S.COL['cp300'], alpha=0.55, linewidths=0, zorder=3, rasterized=True)
axc.set_xlim(lim); axc.set_ylim(lim); axc.set_aspect('equal')
axc.set_xlabel('Copy B prediction (pool twin, yr)')
axc.set_ylabel('Copy A prediction (GSE55763, yr)')
axc.text(0.04, 0.96, f'n = {len(pa)}', transform=axc.transAxes, va='top', fontsize=6.5)
plotted_c = {'n': int(len(pa)), 'mean_abs_diff': float(np.abs(pa - pb).mean()),
             'pearson_r': float(np.corrcoef(pa, pb)[0, 1]), 'lim': lim}

for ax, L in [(axa, 'a'), (axb, 'b'), (axc, 'c')]:
    bb = ax.get_position()
    fig.text(bb.x0 - (0.07 if L == 'a' else 0.055), 0.99, L, fontsize=8, fontweight='bold', va='top', ha='left')
S.save(fig, 'fig3_copy_disagreement')
json.dump({'a': plotted_a, 'b': plotted_b, 'b_n': {gg: cdb[gg]['n_val_twins'] for gg in B_COH}, 'c': plotted_c,
           'pilot_same_sign_frac': {gg: pilot[gg]['typeII_minus_typeI_shift_same_sign_frac'] for gg in S.COHORTS}},
          open(BUILD / 'fig3_plotted.json', 'w'), indent=1)
