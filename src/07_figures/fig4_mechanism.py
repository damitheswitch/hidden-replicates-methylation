"""Fig 4: MAPLE mechanism. Run from the repository root: python src/07_figures/fig4_mechanism.py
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

fig = plt.figure(figsize=(S.W2, 118 * S.MM))
gs = fig.add_gridspec(2, 2, left=0.075, right=0.99, bottom=0.115, top=0.955, wspace=0.27, hspace=0.55)
axa, axb, axc, axd = (fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2))

# ------------------------------------------------------------------ a: decoder variance shares (w4_decomp.csv)
dec = pd.read_csv(V / 'w4_decomp.csv').set_index('set')
sets = S.COHORTS + ['heldout']
comp = [('share_row', 'Row', 'o', S.INK, 'full'), ('share_col', 'Column', 's', '#8a8984', 'full'),
        ('share_int', 'Interaction', 'D', '#8a6d3b', 'full')]
xa = np.arange(len(sets))
out['a'] = {}
for k, (col, lab, mk, c, _) in enumerate(comp):
    y = np.array([dec.loc[s_, col] for s_ in sets])
    axa.plot(xa + (k - 1) * 0.2, y, mk, ms=4, color=c, mec='white', mew=0.4, label=lab, zorder=3)
    out['a'][col] = {s_: float(v) for s_, v in zip(sets, y)}
axa.set_yscale('log')
axa.set_ylim(2e-6, 3)
axa.set_xticks(xa)
axa.set_xticklabels([f'GSE\n{s_[3:]}' for s_ in S.COHORTS] + ['Held-out\nval'], fontsize=6.5)
axa.set_xlim(-0.6, len(sets) - 0.4)
axa.set_ylabel('Share of decoder-matrix variance')
axa.legend(loc='center right', bbox_to_anchor=(1.0, 0.62), fontsize=6.5, handletextpad=0.2)
axa.axvline(4.5, color=S.RULE, lw=0.6, zorder=0)

# ------------------------------------------------------------------ b: held-out MAE by arm (w8_metrics_B.json)
m8 = json.load(open(V / 'w8_metrics_B.json'))['val']
bs = json.load(open(V / 'w8_bootstrap_B.json'))
arms = [('dp300', 'dp300', 'dp300\n(no pair)'), ('noise_0p01', 'noise', 'Input noise\nsd 0.01'),
        ('mixA_0p2', 'mixup', 'Mixup\nα = 0.2'), ('cp300', 'cp300', 'cp300\n(MAPLE)')]
out['b'] = {}
for i, (key, ck, lab) in enumerate(arms):
    seeds = np.array([m8[f'{key}_{s_}']['mae'] for s_ in range(3)])
    ens = m8[f'{key}_ens3']['mae']
    axb.plot([i + 0.0] * 3 + np.array([-0.12, 0, 0.12]), seeds, 'o', ms=2.6, mfc='white', mec=S.COL[ck], mew=0.9, zorder=3)
    axb.plot(i, ens, 'D', ms=5.5, color=S.COL[ck], mec='white', mew=0.5, zorder=4)
    out['b'][key] = {'ens3': float(ens), 'seeds': [float(v) for v in seeds]}
for i, key in [(1, 'noise_0p01'), (2, 'mixA_0p2')]:
    d = bs[f'val:{key}_ens3-dp300_ens3_dupgroups']
    out['b'][key]['diff_vs_dp300_ens3'] = [d['mae_diff_mean'], d['mae_diff_p2.5'], d['mae_diff_p97.5']]
    axb.text(i, 2.0, (f"Δ {d['mae_diff_mean']:+.3f}\n[{d['mae_diff_p2.5']:+.3f}, {d['mae_diff_p97.5']:+.3f}]").replace('-', '−'),
             ha='center', va='center', fontsize=6, color=S.INK2)
axb.text(0, 2.0, 'reference', ha='center', va='center', fontsize=6, color=S.INK2)
cp_diff = m8['cp300_ens3']['mae'] - m8['dp300_ens3']['mae']
out['b']['cp300']['diff_vs_dp300_ens3_point'] = float(cp_diff)
axb.text(3, 2.0, (f'Δ {cp_diff:+.3f}' + '\n(no CI stored)').replace('-', '−'), ha='center', va='center', fontsize=6, color=S.INK2)
axb.axhline(m8['dp300_ens3']['mae'], color=S.COL['dp300'], lw=0.6, ls=(0, (3, 2)), zorder=1)
axb.set_xticks(range(4))
axb.set_xticklabels([a[2] for a in arms], fontsize=6.5)
axb.set_xlim(-0.5, 3.5)
axb.set_ylim(1.85, 3.9)
axb.set_ylabel('Held-out validation MAE (yr)')
axb.text(-0.45, 3.86, 'Weight decay (1e-4, 1e-5):\nidentical to dp300', fontsize=6.3, color=S.INK2, va='top')
axb.legend(handles=[Line2D([], [], marker='D', ms=4.5, color=S.INK2, ls='none', label='3-seed ensemble'),
                    Line2D([], [], marker='o', ms=2.8, mfc='white', mec=S.INK2, ls='none', label='seed')],
           loc='upper left', bbox_to_anchor=(0.0, 0.82), fontsize=6.5, handletextpad=0.2)

# ------------------------------------------------------------------ c: pairing on external cohorts (w10_pairing_bootstrap.json, s0r)
pb = json.load(open(V / 'w10_pairing_bootstrap.json'))
parms = [('cp300', 'Random pairs (cp300)'), ('cpWpb', 'Within-cluster pairs'), ('cpXpb', 'Cross-cluster pairs')]
xc = np.arange(5)
out['c'] = {}
for k, (a, lab) in enumerate(parms):
    d = [pb[f'cohort:{g}:s0r:{a}-dp300_ens2'] for g in S.COHORTS]
    y = np.array([r['mae_diff_mean'] for r in d])
    lo = np.array([r['mae_diff_p2.5'] for r in d])
    hi = np.array([r['mae_diff_p97.5'] for r in d])
    axc.errorbar(xc + (k - 1) * 0.22, y, yerr=[y - lo, hi - y], fmt='o', ms=3.6, color=S.COL[a], mec='white', mew=0.4,
                 elinewidth=0.9, capsize=1.5, capthick=0.7, zorder=3)
    out['c'][a] = {g: [float(u), float(v), float(w)] for g, u, v, w in zip(S.COHORTS, y, lo, hi)}
S.zero_line(axc)
axc.set_xticks(xc)
axc.set_xticklabels([f'GSE\n{g[3:]}' for g in S.COHORTS], fontsize=6.5)
axc.set_xlim(-0.6, 4.6)
axc.set_ylim(-1.0, 1.15)
axc.set_ylabel('MAE relative to dp300 (yr)')
axc.legend(handles=[Line2D([], [], marker='o', ms=3.6, color=S.COL[a], mec='white', mew=0.4, ls='none', label=lab)
                    for a, lab in parms], loc='upper left', bbox_to_anchor=(0.0, 1.04), fontsize=6.3, handletextpad=0.2,
           labelspacing=0.15)

# ------------------------------------------------------------------ d: label-shift dose response + tau (w10_pairing_metrics.json, w10_frontier.json)
tc = json.load(open(V / 'w10_pairing_metrics.json'))['three_curve_val_ens2']
fr = json.load(open(V / 'w10_frontier.json'))['offset_scale_estimate']['val_heldout']
ofs = json.load(open(V / 'w10_frontier.json'))['offset_scale_estimate']
TAU = {}
for nm, key in (('train', 'train'), ('held-out', 'val_heldout')):
    e = ofs[key]
    TAU[nm] = dict(tau_mom=e['ens5']['tau_mom'], tau_dl=e['ens5']['tau_dl'], null_min=min(e['perm_null_tau_mom']),
                   null_max=max(e['perm_null_tau_mom']), n_null=len(e['perm_null_tau_mom']), n_clusters=e['ens5']['n_clusters'])
lv = [('s0r', 0.0), ('s1', 1.0), ('s3', 3.0)]
out['d'] = {'tau': TAU, 'level_key_used_for_s0': 's0r',
            'held_out_tau_mom_per_seed': [v['tau_mom'] for v in ofs['val_heldout']['per_seed'].values()],
            'train_tau_mom_per_seed': [v['tau_mom'] for v in ofs['train']['per_seed'].values()]}
axd.axvspan(TAU['held-out']['null_min'], TAU['held-out']['null_max'], color='#ecebe7', lw=0, zorder=0)
axd.axvspan(TAU['train']['null_min'], TAU['train']['null_max'], color='#d3d2cc', lw=0, zorder=0.1)
axd.axvline(TAU['held-out']['tau_mom'], color=S.INK2, lw=0.8, ls=(0, (3, 2)), zorder=1)
axd.axvline(TAU['train']['tau_mom'], color=S.INK, lw=0.9, zorder=1)
for k, (a, lab) in enumerate([('cp300', 'cp300'), ('cpWpb', 'Within-cluster'), ('cpXpb', 'Cross-cluster')]):
    xs_ = np.array([v for _, v in lv]) + (k - 1) * 0.07
    y = np.array([tc[key][a]['g'] for key, _ in lv])
    lo = np.array([tc[key][a]['ci95'][0] for key, _ in lv])
    hi = np.array([tc[key][a]['ci95'][1] for key, _ in lv])
    axd.errorbar(xs_, y, yerr=[y - lo, hi - y], fmt='-o', ms=3.6, lw=0.9, color=S.COL[a], mec='white', mew=0.4,
                 elinewidth=0.9, capsize=1.5, capthick=0.7, zorder=3)
    out['d'][a] = {key: [float(u), float(v), float(w)] for (key, _), u, v, w in zip(lv, y, lo, hi)}
S.zero_line(axd)
axd.set_xticks([0, 1, 3])
axd.set_xlim(-0.35, 3.35)
axd.set_ylim(-0.62, 0.16)
axd.set_xlabel('Injected cluster-offset sd, s (yr)')
axd.set_ylabel('Held-out MAE relative to dp300 (yr)')
axd.text(0.86, 0.15, f"held-out: τ = {TAU['held-out']['tau_mom']:.2f} (null max {TAU['held-out']['null_max']:.2f})", fontsize=6.3, color=S.INK2, va='top', ha='left')
axd.text(0.86, 0.085, f"train: τ = {TAU['train']['tau_mom']:.2f} (null max {TAU['train']['null_max']:.2f})", fontsize=6.3, color=S.INK, va='top', ha='left')
axd.legend(handles=[Line2D([], [], marker='o', ms=3.6, color=S.COL[a], mec='white', mew=0.4, lw=0.9, label=lab)
                    for a, lab in [('cp300', 'Random pairs (cp300)'), ('cpWpb', 'Within-cluster pairs'),
                                   ('cpXpb', 'Cross-cluster pairs')]],
           loc='lower right', bbox_to_anchor=(1.0, 0.0), fontsize=6.3, handletextpad=0.2, labelspacing=0.15)

for ax, L, dx in [(axa, 'a', 0.062), (axb, 'b', 0.058), (axc, 'c', 0.062), (axd, 'd', 0.058)]:
    bb = ax.get_position()
    fig.text(bb.x0 - dx, bb.y1 + 0.045, L, fontsize=8, fontweight='bold', va='top', ha='left')
S.save(fig, 'fig4_mechanism')
json.dump(out, open(BUILD / 'fig4_plotted.json', 'w'), indent=1)
