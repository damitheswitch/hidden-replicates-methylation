"""W9 P0 — join ewastools QC outputs (kernel_out_w9_p0/) with the similarity rule.
Rule (ours): best_r > 0.995 AND nearest-training age identical to the cohort age (|diff| < 1e-3)
   from cohorts_mi/<GSE>_sim.npz (best_r, argmax_age) and cohorts_mi/<GSE>_preds.npz (ages).
Tool flags:
  T1 (primary, G6)  ewastools enumerate_sample_donors: sample shares a donor group with >=1 other sample in the cohort
                    (w9_p0_<GSE>_donors.csv: donor_group_size > 1)
  T2 (secondary)    ewastools sample_failure (ctrl_failed) in w9_p0_<GSE>_samples.csv
  T3 (secondary, own implementation, pre-specified before output was seen)
                    nearest-neighbour genotype mismatch <= 0.05 over jointly called rs probes (>=40 jointly called);
                    calls from the 65 rs-probe betas (<0.25 -> 0, 0.25-0.75 -> 1, >0.75 -> 2, else uncalled: beta in (0.25,0.75) is 1 here)
Scores: snp_outlier_logodds (ewastools snp_outliers), nn_mismatch (T3).
Outputs: w9_dupqc_<GSE>.csv, w9_dupqc_concordance.json.
"""
import os, sys, json
import numpy as np, pandas as pd
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('05_preprocessing_variants',)]
OUT = os.path.join(V7B, 'kernel_out_w9_p0')
THR = 0.05; MINJ = 40


def idx_map(gse, cols_v):
    if gse == 'GSE87571':
        import w6_eval as W
        x2 = W.x2gsm_map(gse); return [x2.get(c) for c in cols_v]
    return [c.split('_')[0] for c in cols_v]


def nn_mismatch(snpbeta):
    B = snpbeta.values.astype(float)            # probes x samples
    G = np.where(B < 0.25, 0, np.where(B > 0.75, 2, 1)).astype(float)
    # beta between thresholds is treated as heterozygous call; NaN -> uncalled
    G[np.isnan(B)] = np.nan
    n = G.shape[1]; best = np.full(n, np.nan); nj_best = np.zeros(n, int)
    for i in range(n):
        ok = ~np.isnan(G[:, [i]]) & ~np.isnan(G)
        mm = ((G[:, [i]] != G) & ok).sum(0); nj = ok.sum(0)
        rate = np.where(nj >= MINJ, mm / np.maximum(nj, 1), np.nan); rate[i] = np.nan
        if np.isfinite(rate).any():
            j = np.nanargmin(rate); best[i] = rate[j]; nj_best[i] = nj[j]
    return best, nj_best


def sstat(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return {'n': int(len(x)), 'mean': float(x.mean()) if len(x) else None,
            'median': float(np.median(x)) if len(x) else None,
            'min': float(x.min()) if len(x) else None, 'max': float(x.max()) if len(x) else None}


def main():
    res = {'script': 'scripts/w9_dupqc.py', 'cohorts': {}}
    for gse in ('GSE87571', 'GSE210254'):
        sim = np.load(os.path.join(V7B, 'cohorts_mi', f'{gse}_sim.npz'), allow_pickle=True)
        z = np.load(os.path.join(V7B, 'cohorts_mi', f'{gse}_preds.npz'), allow_pickle=True)
        cols = json.load(open(os.path.join(V7B, 'cohorts_mi', f'{gse}_colsf.json')))
        cols_v = [c for c, v in zip(cols, sim['valid']) if v]
        gsm = idx_map(gse, cols_v)
        df = pd.DataFrame({'gsm': gsm, 'col': cols_v, 'age': z['ages'].astype(float),
                           'best_r': sim['best_r'].astype(float), 'argmax_age': sim['argmax_age'].astype(float)})
        df['rule'] = (df.best_r > 0.995) & ((df.age - df.argmax_age).abs() < 1e-3)
        s = pd.read_csv(os.path.join(OUT, f'w9_p0_{gse}_samples.csv'))
        d = pd.read_csv(os.path.join(OUT, f'w9_p0_{gse}_donors.csv'))
        sb = pd.read_csv(os.path.join(OUT, f'w9_p0_{gse}_snpbeta.csv'), index_col=0)
        mm, nj = nn_mismatch(sb)
        t = pd.DataFrame({'gsm': sb.columns, 'nn_mismatch': mm, 'nn_njoint': nj})
        df = df.merge(s[['gsm', 'ctrl_failed', 'sex_X', 'sex_Y']], on='gsm', how='left') \
               .merge(d[['gsm', 'donor_group_size', 'snp_outlier_logodds']], on='gsm', how='left') \
               .merge(t, on='gsm', how='left')
        df['T1'] = df.donor_group_size > 1
        df['T2'] = df.ctrl_failed.astype(bool)
        df['T3'] = df.nn_mismatch <= THR
        df.to_csv(os.path.join(V7B, f'w9_dupqc_{gse}.csv'), index=False)
        c = {'n_samples': int(len(df)), 'n_unmatched_to_tool': int(df.donor_group_size.isna().sum()),
             'n_rule_pos': int(df.rule.sum()), 'n_best_r_gt_0995': int((df.best_r > 0.995).sum())}
        for T in ('T1', 'T2', 'T3'):
            tab = pd.crosstab(df[T], df.rule).reindex(index=[False, True], columns=[False, True], fill_value=0)
            c[T] = {'table_rows_toolflag_cols_rule': tab.values.tolist(),
                    'rule_pos_flagged': int(tab.loc[True, True]), 'rule_pos_total': int(tab[True].sum()),
                    'rate': float(tab.loc[True, True] / tab[True].sum()) if tab[True].sum() else None}
        for sc in ('snp_outlier_logodds', 'nn_mismatch'):
            c[f'score_{sc}'] = {'rule_pos': sstat(df.loc[df.rule, sc]), 'rule_neg': sstat(df.loc[~df.rule, sc]),
                                'T1_flagged': sstat(df.loc[df.T1, sc]), 'T1_unflagged': sstat(df.loc[~df.T1, sc])}
        c['nn_mismatch_quantiles_all'] = {str(q): float(np.nanquantile(df.nn_mismatch, q)) for q in (0, .01, .05, .5)}
        res['cohorts'][gse] = c
    pooled = {T: [sum(res['cohorts'][g][T]['rule_pos_flagged'] for g in res['cohorts']),
                  sum(res['cohorts'][g][T]['rule_pos_total'] for g in res['cohorts'])] for T in ('T1', 'T2', 'T3')}
    res['G6'] = {'definition': '>=80% of rule-positive samples flagged by tool; primary tool flag T1 (within-cohort duplicate screen, enumerate_sample_donors)',
                 'pooled_flagged_over_total': pooled,
                 'rate_T1': pooled['T1'][0] / pooled['T1'][1] if pooled['T1'][1] else None,
                 'pass_T1': bool(pooled['T1'][1] and pooled['T1'][0] / pooled['T1'][1] >= 0.8),
                 'not_evaluated': 'cohort-vs-training genotype comparison (no training IDATs); QC flags are within-cohort only'}
    json.dump(res, open(os.path.join(V7B, 'w9_dupqc_concordance.json'), 'w'), indent=1)
    print(json.dumps(res['G6'], indent=1))
    for g, c in res['cohorts'].items():
        print(g, {k: c[k] for k in ('n_samples', 'n_unmatched_to_tool', 'n_rule_pos')},
              {T: (c[T]['rule_pos_flagged'], c[T]['rule_pos_total']) for T in ('T1', 'T2', 'T3')})


if __name__ == '__main__':
    main()
