"""Wave-3 CPU task 1: rebuild all five cohort matrices with OFFICIAL test-side
imputation semantics (the MAPLE blood_test_data.py path):
  - ref CpGs absent from the file            -> 0.0 pad  (order_cpg_to_ref_fill0_2)
  - NaN cells in present ref CpGs            -> per-cohort CpG mean
       (impute_methy: SimpleImputer(keep_empty_features=True), by_project=False;
        verified sklearn 1.9.1 fills all-NaN columns with 0.0)
vs the old cohorts_full/ matrices where BOTH cases were 0-filled.

Per cohort the matrix is assembled over ALL samples parsed from the file(s)
(mean over every parsed sample, before valid-age filtering), then the same
valid mask + centred-cosine overlap sims are recomputed on the NEW matrix.

Writes cohorts_mi/<GSE>_Xf.npy (float32, n_parsed x 70110), _agesf.npy,
_colsf.json, _sim.npz and wave3_impute_report.json with per-cohort:
  n_parsed, n_ref_cpgs_present, n_absent_cpgs, nan_cell_frac
  (NaN cells / present-cpg cells), n_nan_cells, n_model_cpgs_with_nan,
  n_allnan_cpgs, n_valid, and rules_n under the recomputed sims.
"""
import os, sys, json, re, time
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('01_data',)]
import geo_parse as G
from prep_cohort import sm_meta, read_beta
from v5_cohort_build import load_npz_ref, sims

OUT = os.path.join(V7B, 'cohorts_mi'); os.makedirs(OUT, exist_ok=True)


def read_beta_fast(path, col_filter, refset):
    """read_beta() but prefix-checks the probe id before splitting the line —
    much faster on the multi-GB beta files (only ref-CpG rows are split fully).
    Returns (ids, keep, rows, names, truncated) with NaN preserved in rows."""
    f = G.open_gz(path)
    header = f.readline().rstrip('\n')
    while header.startswith('!') or header.startswith('#'):
        header = f.readline().rstrip('\n')
    if header.startswith('"'):
        cells = re.findall(r'"([^"]*)"', header)
        sep = ' ' if '\t' not in header else '\t'
        cols = [c for c in cells] if '\t' not in header else \
               [c.strip().strip('"') for c in header.split('\t')]
    else:
        sep = '\t' if header.count('\t') >= header.count(',') else ','
        cols = [c.strip().strip('"') for c in header.split(sep)]
    bidx = [i for i, c in enumerate(cols) if i > 0 and col_filter(c)]
    names = [cols[i] for i in bidx]
    ids = []; keep = []; rows = []
    NA = ('', 'NA', 'NaN', 'nan')
    for line in f:
        if not line.strip():
            continue
        if sep == '\t':
            pid = line[:line.index('\t')].strip().strip('"')
        elif sep == ',':
            pid = line[:line.index(',')].strip().strip('"')
        else:
            m = re.match(r'"?([^"\s]+)"?', line)
            pid = m.group(1) if m else ''
        i = len(ids); ids.append(pid)
        if pid not in refset:
            continue
        keep.append(i)
        if sep == ' ':
            vals = re.findall(r'"([^"]*)"', line)
            vals = (vals if len(vals) >= 2 else line.split())[1:]
            rows.append([float(vals[j - 1]) if j - 1 < len(vals) and vals[j - 1] not in NA
                         else np.nan for j in bidx])
        else:
            p = line.split(sep)
            rows.append([float(p[j]) if j < len(p) and p[j].strip().strip('"') not in NA
                         else np.nan for j in bidx])
    f.close()
    return ids, keep, rows, names, False


def mat_from(ids, keep, rows, ref):
    """rows (list of value lists, NaN preserved) -> (M (n_present,n_samp) f32, col_of)."""
    pos_map = {c: i for i, c in enumerate(map(str, ref))}
    col_of = np.array([pos_map[ids[j]] for j in keep], dtype=np.int64)
    assert len(set(col_of.tolist())) == len(col_of), 'dup ref cpg in file'
    M = np.array(rows, dtype=np.float32)
    return M, col_of


def parse_gse40279(v7b):
    """Fast series-matrix parse (prefix-check per line), NaN preserved.
    Returns (M, col_of, names=gsm, ages, cols=gsm)."""
    path = os.path.join(MIP, 'geo', 'GSE40279_series_matrix.txt.gz')
    ref, refset = G.ref_cpgs(v7b)
    f = G.open_gz(path)
    gsm = None; char = []
    for line in f:
        if line.startswith('!Sample_geo_accession'):
            gsm = [t.strip().strip('"') for t in line.rstrip('\n').split('\t')[1:]]
        elif line.startswith('!Sample_characteristics_ch1'):
            char.append(line)
        elif line.startswith('!series_matrix_table_begin'):
            break
    ages = G.parse_ages_from_char(char, len(gsm))
    header = f.readline().rstrip('\n')              # ID_REF \t GSM... table header
    pos_map = {c: i for i, c in enumerate(map(str, ref))}
    ids = []; col_of = []; rows = []
    n = len(header.split('\t')) - 1
    for line in f:
        if line.startswith('!series_matrix_table_end'):
            break
        pid = line[:line.index('\t')].strip().strip('"')
        if pid in refset:
            p = line.rstrip('\n').split('\t')
            ids.append(pid)
            col_of.append(pos_map[pid])
            rows.append([float(x.strip('"')) if x.strip('"') not in ('', 'NA', 'NaN', 'nan', 'null')
                         else np.nan for x in p[1:n + 1]])
    f.close()
    col_of = np.array(col_of, dtype=np.int64)
    assert len(set(col_of.tolist())) == len(col_of)
    M = np.array(rows, dtype=np.float32)
    assert M.shape[1] == len(gsm)
    return M, col_of, gsm, ages, list(gsm)


def parts_for(gse):
    """returns list of (M, col_of, names) blocks + ages + cols (aligned to stacked rows)."""
    ref, refset = G.ref_cpgs(V7B)
    if gse == 'GSE55763':
        SM = os.path.join(MIP, 'geo', 'GSE55763_series_matrix.txt.gz')
        f = G.open_gz(SM); title = gsm = None; chars = []
        for line in f:
            if line.startswith('!Sample_title'):
                title = [x.strip().strip('"') for x in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_geo_accession'):
                gsm = [x.strip().strip('"') for x in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_characteristics_ch1'):
                chars.append(line)
            elif line.startswith('!series_matrix_table_begin'):
                break
        f.close()
        ages_sm = G.parse_ages_from_char(chars, len(gsm))
        sx2 = {}
        for tt, a_ in zip(title, ages_sm):
            m = re.search(r'(\d{10}_R\d{2}C\d{2})', tt or '')
            if m: sx2[m.group(1)] = a_
        ids, keep, rows, names, tr = read_beta_fast(os.path.join(V7B, 'GSE55763_normalized_betas.txt.gz'),
                                               lambda c: 'Pval' not in c and 'pval' not in c, refset)
        M, col_of = mat_from(ids, keep, rows, ref)
        ages = np.array([sx2.get(nm, np.nan) for nm in names], np.float32)
        return [(M, col_of, names)], ages, names
    if gse == 'GSE87571':
        title, gsm, ages_sm, supp = sm_meta(os.path.join(V7B, 'GSE87571_sm.gz'))
        blocks = []; names_all = []
        for m_ in ['GSE87571_m1.gz', 'GSE87571_m2.gz']:
            ids, keep, rows, names, tr = read_beta_fast(os.path.join(V7B, m_), lambda c: not c.endswith('.1'), refset)
            blocks.append(mat_from(ids, keep, rows, ref) + (names,))
            names_all += names
        tpos = {}
        for i, tt in enumerate(title):
            mm = re.match(r'X(\d+)', tt or '')
            if mm: tpos[f'X{mm.group(1)}'] = i
        ages = np.array([ages_sm[tpos[c]] if c in tpos else np.nan for c in names_all], np.float32)
        return blocks, ages, names_all
    if gse == 'GSE210254':
        title, gsm, ages_sm, supp = sm_meta(os.path.join(V7B, 'GSE210254_sm.gz'))
        ids, keep, rows, names, tr = read_beta_fast(os.path.join(V7B, 'GSE210254_beta.gz'),
                                               lambda c: c.startswith('Methylation'), refset)
        M, col_of = mat_from(ids, keep, rows, ref)
        idx = [int(re.search(r'(\d+)$', nm).group(1)) - 1 for nm in names]
        ages = np.array([ages_sm[i] if 0 <= i < len(ages_sm) else np.nan for i in idx], np.float32)
        cols = [gsm[i] if 0 <= i < len(gsm) else nm for i, nm in zip(idx, names)]
        return [(M, col_of, names)], ages, cols
    if gse == 'GSE72680':
        ids, keep, rows, names, tr = read_beta_fast(os.path.join(V7B, 'GSE72680_beta.gz'),
                                               lambda c: 'PVal' not in c and 'Pval' not in c, refset)
        M, col_of = mat_from(ids, keep, rows, ref)
        sx2g = json.load(open(os.path.join(V7B, 'GSE72680_sx2gsm.json')))
        _, gsm_sm, ages_sm, _ = sm_meta(os.path.join(V7B, 'GSE72680_sm.gz'))
        sm_g2a = {g_: a_ for g_, a_ in zip(gsm_sm, ages_sm)}
        ages = np.array([sm_g2a.get(sx2g.get(nm, ''), np.nan) for nm in names], np.float32)
        cols = [sx2g.get(nm, nm) for nm in names]
        return [(M, col_of, names)], ages, cols
    if gse == 'GSE40279':
        M, col_of, names, ages, cols = parse_gse40279(V7B)
        return [(M, col_of, names)], ages, cols
    raise ValueError(gse)


def build(gse, ref):
    Xn, y_npz, keys = ref
    t = time.time()
    blocks, ages, cols = parts_for(gse)
    n_ref = 70110
    n_samp = sum(M_.shape[1] for M_, _, _ in blocks)
    assert len(ages) == len(cols) == n_samp
    X = np.zeros((n_samp, n_ref), dtype=np.float32)
    rep = {'n_parsed': int(n_samp), 'blocks': []}
    present_union = set(); nan_cpgs = set()
    n_nan_tot = 0; n_cells_tot = 0
    r0 = 0
    for M_, col_of, names in blocks:
        nan = np.isnan(M_)
        cnt = (~nan).sum(1)
        s = np.where(nan, 0.0, M_).sum(1)
        col_mean = np.where(cnt > 0, s / np.maximum(cnt, 1), 0.0).astype(np.float32)  # SimpleImputer equiv.
        if nan.any():
            M_[nan] = np.broadcast_to(col_mean[:, None], M_.shape)[nan]
        m = M_.shape[1]
        sub = X[r0:r0 + m]
        for r_i, col in enumerate(col_of):
            sub[:, col] = M_[r_i]
        present_union.update(col_of.tolist())
        nan_cpgs.update(col_of[nan.any(1)].tolist())
        rep['blocks'].append({'n_samp': int(m), 'n_present': int(len(col_of)),
                              'n_nan_cells': int(nan.sum()),
                              'n_cpgs_with_nan': int(nan.any(1).sum()),
                              'n_allnan_cpgs': int(nan.all(1).sum())})
        n_nan_tot += int(nan.sum()); n_cells_tot += M_.size
        r0 += m
        del M_
    rep['n_ref_cpgs_present'] = len(present_union)
    rep['n_absent_cpgs'] = n_ref - len(present_union)
    rep['n_nan_cells'] = n_nan_tot
    rep['nan_cell_frac'] = n_nan_tot / n_cells_tot if n_cells_tot else 0.0
    rep['n_model_cpgs_with_nan'] = len(nan_cpgs)
    rep['n_allnan_cpgs'] = int(sum(b['n_allnan_cpgs'] for b in rep['blocks']))

    valid = np.isfinite(ages) & (ages >= 0)
    Xe = X[valid]; ye = ages[valid]
    best, arg, n995, same = sims(Xe, Xn, ye, y_npz)
    sim = {'best_r': best, 'argmax_idx': arg, 'argmax_key': np.array(keys)[arg],
           'argmax_age': y_npz[arg], 'n_over_0995': n995, 'any_same_age': same,
           'valid': valid}
    np.save(os.path.join(OUT, f'{gse}_Xf.npy'), X.astype(np.float32))
    np.save(os.path.join(OUT, f'{gse}_agesf.npy'), np.asarray(ages, np.float32))
    json.dump(list(map(str, cols)), open(os.path.join(OUT, f'{gse}_colsf.json'), 'w'))
    np.savez(os.path.join(OUT, f'{gse}_sim.npz'), **sim)
    same_arg = np.abs(sim['argmax_age'] - ye) < 1e-6
    rep['n_valid'] = int(valid.sum())
    rep['rules_n'] = {'none': int(valid.sum()),
                      'alt': int((~((best > 0.998) | ((best > 0.995) & same_arg))).sum()),
                      'current': int((best <= 0.995).sum())}
    old = os.path.join(V7B, 'cohorts_full', f'{gse}_sim.npz')
    if os.path.exists(old):
        osim = np.load(old, allow_pickle=True)
        ob = osim['best_r']; ovalid = osim['valid']
        rep['rules_n_old'] = {'none': int(len(ob)), 'current': int((ob <= 0.995).sum())}
        if len(ovalid) == len(ages):
            osame = np.abs(osim['argmax_age'] - ages[ovalid]) < 1e-6
            rep['rules_n_old']['alt'] = int((~((ob > 0.998) | ((ob > 0.995) & osame))).sum())
    print(f'SAVED {gse}: X{X.shape} valid={rep["n_valid"]} present={rep["n_ref_cpgs_present"]} '
          f'absent={rep["n_absent_cpgs"]} nanfrac={rep["nan_cell_frac"]:.5f} '
          f'nan_cpgs={rep["n_model_cpgs_with_nan"]} rules_n={rep["rules_n"]} '
          f'({time.time()-t:.0f}s)', flush=True)
    return rep


if __name__ == '__main__':
    gses = sys.argv[1:] or ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
    ref = load_npz_ref()
    report = {}
    for g in gses:
        report[g] = build(g, ref)
    json.dump(report, open(os.path.join(V7B, 'wave3_impute_report.json'), 'w'), indent=1)
    print('DONE -> wave3_impute_report.json', flush=True)
