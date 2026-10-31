"""W10 P7a: accuracy-robustness frontier (zero GPU). R from w9_sens_dir.csv (same definition as
scripts/w9_sens_dir.py L102-L103, ratio of sample means, b_1.0 / d); MAE from per-sample predictions
recomputed with w6_eval.load_models / w6_eval.load_ridge on w6_<GSE>_<variant>_X.npy (checked against w6_metrics.csv).
Bootstrap: 10k sample resamples, common indices across variants, pairs, models; seed 20261031."""
import os, sys, json, itertools
import numpy as np, pandas as pd
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models', '05_preprocessing_variants')]
import maple_arms as M, w6_eval as W
GSES = ['GSE87571', 'GSE210254']; VARS = ['raw', 'swan', 'bmiq', 'gmqn']; NB = 10000
ck = W.load_models(); ridge = W.load_ridge()
sd = pd.read_csv(os.path.join(V7B, 'w9_sens_dir.csv'))
wm = pd.read_csv(os.path.join(V7B, 'w6_metrics.csv'))
out = {'script': 'scripts/w10_frontier.py', 'n_boot': NB, 'cells': {}, 'dominance_pairs': {}, 'joint_bootstrap_cp_vs_dp': {}}
rows = []
rng = np.random.default_rng(20261031)
for gse in GSES:
    gsm = json.load(open(os.path.join(V7B, f'w6_{gse}_gsm_eval.json')))
    z = dict(np.load(os.path.join(V7B, 'cohorts_mi', f'{gse}_preds.npz'), allow_pickle=True))
    sim = np.load(os.path.join(V7B, 'cohorts_mi', f'{gse}_sim.npz'), allow_pickle=True)
    kept = np.where(sim['best_r'] <= 0.995)[0]
    cols = json.load(open(os.path.join(V7B, 'cohorts_mi', f'{gse}_colsf.json')))
    cols_v = [c for c, v in zip(cols, sim['valid']) if v]; kept_gsm = [cols_v[i] for i in kept]
    ye_kept = z['ages'].astype(np.float64)[kept]
    ye = np.array([ye_kept[kept_gsm.index(g)] for g in gsm]); n = len(ye)
    AE = {}   # model -> (4, n) abs error
    for v in VARS:
        X = np.load(os.path.join(V7B, f'w6_{gse}_{v}_X.npy'))
        P = {nm: M.load_predict(p, X, 'cpu') for nm, p in ck.items() if nm != 'cp300dec'}
        for r_, (w, b) in ridge.items(): P[r_] = X.astype(np.float64) @ w + b
        for arm in ('cp300', 'dp300'):
            P[arm + '_ens5'] = np.mean([P[f'{arm}_{s}'] for s in range(5)], 0)
        for nm, p in P.items(): AE.setdefault(nm, []).append(np.abs(ye - p))
    AE = {k: np.array(v) for k, v in AE.items()}
    # sanity vs w6_metrics.csv
    chk = max(abs(AE[nm][vi].mean() - wm[(wm.gse == gse) & (wm.variant == v) & (wm.model == nm)].mae.iloc[0])
              for nm in AE for vi, v in enumerate(VARS))
    out.setdefault('max_abs_diff_vs_w6_metrics', {})[gse] = float(chk)
    sg = sd[sd.gse == gse]; pairs = list(itertools.combinations(VARS, 2))
    # per model unit (seed-level for nn): (6, n) arrays of |b|,|d|
    def bd(nm):
        a = []; d = []
        for u, v in pairs:
            g = sg[(sg.u == u) & (sg.v == v) & (sg.model == nm)].sort_values('i')
            a.append(np.abs(g['b_1.0'].values)); d.append(np.abs(g['d'].values))
        return np.array(a), np.array(d)
    BD = {nm: bd(nm) for nm in sg.model.unique()}
    idx = rng.integers(0, n, size=(NB, n))
    def Rboot(units):   # mean over units of mean-over-pairs R, on resamples; also point
        pts = []; bs = []
        for nm in units:
            a, d = BD[nm]
            pts.append(np.mean(a.mean(1) / d.mean(1)))
            bs.append(np.mean(a[:, idx].mean(2) / d[:, idx].mean(2), 0))
        return float(np.mean(pts)), np.mean(bs, 0)
    def Mboot(nm):
        a = AE[nm].mean(0)    # per-sample MAE over 4 variants
        return float(a.mean()), a[idx].mean(1)
    models = {'cp300': ([f'cp300_{s}' for s in range(5)], 'cp300_ens5'), 'dp300': ([f'dp300_{s}' for s in range(5)], 'dp300_ens5'),
              'A1': (['A1'], 'A1'), 'A2': (['A2'], 'A2')}
    res = {}
    for nm, (units, mn) in models.items():
        r_pt, r_bs = Rboot(units); m_pt, m_bs = Mboot(mn)
        res[nm] = {'mean_R_6pairs': r_pt, 'R_ci95': [float(np.percentile(r_bs, 2.5)), float(np.percentile(r_bs, 97.5))],
                   'mean_MAE_4variants': m_pt, 'MAE_ci95': [float(np.percentile(m_bs, 2.5)), float(np.percentile(m_bs, 97.5))]}
        res[nm]['_r_bs'] = r_bs; res[nm]['_m_bs'] = m_bs
    rel = wm[(wm.gse == gse) & (wm.model == 'released')].mae.mean()
    out['cells'][gse] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in res.items()}
    out['cells'][gse]['released'] = {'mean_R_6pairs': None, 'mean_MAE_4variants': float(rel),
                                      'note': 'released checkpoint not in w9_sens_dir.csv; R not computed'}
    for a, b in itertools.permutations(['cp300', 'dp300', 'A1', 'A2'], 2):
        ra, rb, ma, mb = (res[a]['mean_R_6pairs'], res[b]['mean_R_6pairs'], res[a]['mean_MAE_4variants'], res[b]['mean_MAE_4variants'])
        out['dominance_pairs'].setdefault(gse, {})[f'{a}_dominates_{b}'] = bool(ra < rb and ma < mb)
    # joint bootstrap
    c, d_ = res['cp300'], res['dp300']
    dR = c['_r_bs'] - d_['_r_bs']; dM = c['_m_bs'] - d_['_m_bs']
    out['joint_bootstrap_cp_vs_dp'][gse] = {
        'point_dR': res['cp300']['mean_R_6pairs'] - res['dp300']['mean_R_6pairs'],
        'point_dMAE': res['cp300']['mean_MAE_4variants'] - res['dp300']['mean_MAE_4variants'],
        'frac_cp_dominates_dp': float(((dR < 0) & (dM < 0)).mean()),
        'frac_cp_lower_R': float((dR < 0).mean()), 'frac_cp_lower_MAE': float((dM < 0).mean()),
        'dR_ci95': [float(np.percentile(dR, 2.5)), float(np.percentile(dR, 97.5))],
        'dMAE_ci95': [float(np.percentile(dM, 2.5)), float(np.percentile(dM, 97.5))]}
    for nm, v in out['cells'][gse].items():
        rows.append({'gse': gse, 'model': nm, 'mean_R_6pairs': v['mean_R_6pairs'], 'mean_MAE_4variants': v['mean_MAE_4variants']})
pd.DataFrame(rows).to_csv(os.path.join(V7B, 'w10_frontier.csv'), index=False)
json.dump(out, open(os.path.join(V7B, 'w10_frontier.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
