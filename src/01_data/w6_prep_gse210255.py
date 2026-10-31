"""w6 prep for GSE210255 (EPIC, Addendum A2).
1) fetch series matrix + Beta_value_EPIC supp -> gsm/ages/X(70110)
2) kept set = valid age & max cosine vs npz train <= 0.995  (same rule as prep_cohort)
3) fixed 500-sample subset via np.random.default_rng(0) -> w6_GSE210255_subset.json
4) per-GSM idat.gz download (single-stream curl) -> w6_idat/GSE210255_idat/
5) write cohorts_mi artifacts {GSE}_Xf/agesf/colsf so w6_eval G3+eval work
Run: python src/01_data/w6_prep_gse210255.py [stage]   stages: meta|idat|all
"""
import os, sys, json, gzip, re, subprocess, time
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('01_data',)]
import geo_parse as G

GSE = 'GSE210255'
BASE = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE210nnn/GSE210255'
SM = os.path.join(V7B, f'{GSE}_sm.gz')
BETA = os.path.join(V7B, f'{GSE}_beta.gz')
IDIR = os.path.join(V7B, 'w6_idat', f'{GSE}_idat')
os.makedirs(IDIR, exist_ok=True)

def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)

def dl(url, dest, min_bytes=1000, expected=None):
    """single-stream curl with resume; treats dest as complete only when it
    reaches `expected` bytes (or >= min_bytes when expected is None)."""
    def done():
        return os.path.exists(dest) and os.path.getsize(dest) >= (expected or min_bytes)
    for _ in range(60):
        if done():
            return True
        subprocess.run(['curl', '-sSL', '-C', '-', '--retry', '3', '-o', dest, url])
        time.sleep(3)
    return done()

def sm_titles(sm_path):
    """!Sample_title row from series matrix -> list of titles."""
    import gzip as _gz
    with _gz.open(sm_path, 'rt', errors='replace') as f:
        for line in f:
            if line.startswith('!Sample_title'):
                return [t.strip().strip('"') for t in line.rstrip('\n').split('\t')[1:]]
    raise SystemExit('no !Sample_title')

PARSED = os.path.join(V7B, f'{GSE}_beta_parsed.npz')

def load_beta_parsed():
    """Vectorized parse of the 9.4GB beta gz -> cache npz.
    Returns (cols list, None, X (samples x 70110) float32, cov)."""
    if os.path.exists(PARSED):
        z = np.load(PARSED, allow_pickle=True)
        log('beta parse cache hit')
        return list(z['cols']), None, z['X'], int(z['cov'])
    import pandas as pd
    ref, refset = G.ref_cpgs(V7B)
    ref = [str(c) for c in ref]
    pos = {c: i for i, c in enumerate(ref)}
    log('beta parse (vectorized, ~5min)...')
    t0 = time.time()
    parts = []
    with pd.read_csv(BETA, sep=r'\s+', compression='gzip', index_col=0,
                     chunksize=40000, engine='c') as rd:
        for ch in rd:
            m = ch.index.astype(str).isin(refset)
            if m.any():
                parts.append(ch.loc[m])
    df = pd.concat(parts) if parts else pd.DataFrame()
    cols = list(df.columns)
    X = np.full((len(cols), len(ref)), np.nan, dtype=np.float32)
    hit = [i for i, c in enumerate(df.index.astype(str)) if c in pos]
    col_of = [pos[c] for c in df.index.astype(str) if c in pos]
    M = df.to_numpy(np.float32, na_value=np.nan)
    for r_i, c_i in enumerate(col_of):
        X[:, c_i] = M[r_i, :len(cols)]
    X = np.where(np.isnan(X), 0.0, X).astype(np.float32)
    cov = len(col_of)
    log('parsed rows', len(df), 'ref hits', cov, 'in', round(time.time() - t0), 's')
    np.savez_compressed(PARSED, cols=np.array(cols, dtype=object), X=X, cov=cov)
    return cols, None, X, cov

def stage_meta():
    if not dl(f'{BASE}/matrix/{GSE}_series_matrix.txt.gz', SM):
        # alt path some series use
        dl(f'{BASE}/suppl/../matrix/{GSE}_series_matrix.txt.gz', SM)
    if not os.path.exists(SM):
        raise SystemExit('series matrix fetch failed')
    import prep_cohort as P
    title, gsm, ages, supp_f = P.sm_meta(SM)
    log('gsm', len(gsm), 'ages valid', int(np.isfinite(ages).sum()))
    if not os.path.exists(BETA) or os.path.getsize(BETA) < 9444620456:
        log('beta file download (9.4GB)...')
        dl(f'{BASE}/suppl/{GSE}_Beta_value_EPIC.txt.gz', BETA, expected=9444620456)
    cols, ages_b, X, cov = load_beta_parsed()
    # beta cols are 'Methylation_EPIC_<n>'; map via !Sample_title
    # 'Methylation_EPIC_sample<n>' -> GSM at same position (GEO convention).
    titles = sm_titles(SM)
    t2i = {t: i for i, t in enumerate(titles)}
    keep_cols, cols2 = [], []
    for i, c in enumerate(cols):
        m = re.search(r'Methylation_EPIC_(\d+)', str(c))
        g = gsm[t2i[f'Methylation_EPIC_sample{m.group(1)}']] \
            if m and f'Methylation_EPIC_sample{m.group(1)}' in t2i else None
        if g is not None:
            keep_cols.append(i); cols2.append(g)
    X = X[keep_cols]                       # X is (samples, 70110)
    log('beta cols', len(cols2), 'cpg_cov', cov)

    sm_i = {g: i for i, g in enumerate(gsm)}
    ages2 = np.array([ages[sm_i[g]] for g in cols2], dtype=np.float32)
    valid = np.isfinite(ages2) & (ages2 >= 0)
    Xe, ye, cxs = X[valid], ages2[valid], [c for c, v in zip(cols2, valid) if v]
    log('valid-age rows', len(cxs))

    # decontamination: cosine vs training rows (same as prep_cohort) —
    # keep full sim fields so w6_eval masks work like v5_cohort_build.
    Xall = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
    y_npz = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float32)
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    Xn = np.asarray(Xall) - np.asarray(Xall).mean(1, keepdims=True)
    Xn /= (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-9)
    Xe2 = Xe - Xe.mean(1, keepdims=True)   # samples x cpgs
    Xe2 /= (np.linalg.norm(Xe2, axis=1, keepdims=True) + 1e-9)
    best = np.full(len(Xe2), -1.0); arg = np.zeros(len(Xe2), np.int64)
    n995 = np.zeros(len(Xe2), np.int32); same = np.zeros(len(Xe2), bool)
    for i in range(0, len(Xe2), 128):
        S = Xe2[i:i + 128] @ Xn.T
        j = S.argmax(1)
        best[i:i + 128] = S[np.arange(len(j)), j]
        arg[i:i + 128] = j
        m = S > 0.995
        n995[i:i + 128] = m.sum(1)
        for r_, c in enumerate(range(i, min(i + 128, len(Xe2)))):
            if m[r_].any():
                same[c] = bool(np.any(np.abs(y_npz[m[r_]] - ye[c]) < 1e-6))
    keepm = best <= 0.995
    log('kept after decontam', int(keepm.sum()), '/', len(keepm))

    # cohorts_mi artifacts: ALL rows (w6_eval applies sim['valid'] then kept)
    np.save(os.path.join(V7B, 'cohorts_mi', f'{GSE}_Xf.npy'), X.astype(np.float32))
    np.save(os.path.join(V7B, 'cohorts_mi', f'{GSE}_agesf.npy'), ages2.astype(np.float32))
    json.dump(list(map(str, cols2)),
              open(os.path.join(V7B, 'cohorts_mi', f'{GSE}_colsf.json'), 'w'))
    np.savez(os.path.join(V7B, 'cohorts_mi', f'{GSE}_sim.npz'),
             best_r=best, argmax_idx=arg, argmax_key=np.array(keys)[arg],
             argmax_age=y_npz[arg], n_over_0995=n995, any_same_age=same,
             valid=valid)
    np.savez(os.path.join(V7B, 'cohorts_mi', f'{GSE}_preds.npz'),
             cols=np.array(cxs), ages=ye)
    json.dump({'n_total': len(cols2), 'valid_age': int(valid.sum()),
               'excluded': int((~keepm).sum()), 'n_eval': int(keepm.sum()),
               'cpg_cov': int(cov), 'platform': 'EPIC'},
              open(os.path.join(V7B, f'{GSE}_prep.json'), 'w'), indent=1)

    # fixed 500-sample subset (default_rng(0)) over kept positions
    kept_idx = np.flatnonzero(keepm)
    rng = np.random.default_rng(0)
    n_sub = min(500, len(kept_idx))
    sub = rng.choice(kept_idx, size=n_sub, replace=False)
    sub_gsm = [cxs[i] for i in sub]
    json.dump({'gse': GSE, 'rng': 'default_rng(0)', 'n': len(sub_gsm), 'gsms': sub_gsm},
              open(os.path.join(V7B, f'w6_{GSE}_subset.json'), 'w'), indent=1)
    log('subset saved', len(sub_gsm))
    return sub_gsm

def stage_idat(sub_gsm=None):
    if sub_gsm is None:
        sub = json.load(open(os.path.join(V7B, f'w6_{GSE}_subset.json')))
        sub_gsm = sub['gsms']
    # per-GSM filenames from the series filelist.txt
    fl = subprocess.run(['curl', '-sS', f'{BASE}/suppl/filelist.txt'],
                        capture_output=True, text=True).stdout
    want = {}
    for g in sub_gsm:
        want[g] = [ln.split('\t')[1] for ln in fl.splitlines()
                   if ln.startswith('File\t') and ln.split('\t')[1].split('_')[0] == g]
    todo = []
    for g, files in want.items():
        for fn in files:
            if fn.lower().endswith(('.idat', '.idat.gz')):
                todo.append((g, fn))
    log('idat files to fetch', len(todo))
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time(); done = [0]; fails = []
    def one(gfn):
        g, fn = gfn
        sub7 = g[:7] + 'nnn'
        url = f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{sub7}/{g}/suppl/{fn}'
        dest = os.path.join(IDIR, fn)
        r = dl(url, dest)
        done[0] += 1
        if not r: fails.append((g, fn))
        if done[0] % 40 == 0:
            log(f'{done[0]}/{len(todo)} fails={len(fails)} rate={done[0]/(time.time()-t0)*60:.1f}/min')
    with ThreadPoolExecutor(max_workers=6) as ex:   # same deviation as w7 pass-2
        list(ex.map(one, todo))
    log('idat stage done', len(todo) - len(fails), '/', len(todo), 'files in', IDIR)
    for g, fn in fails: log('FAILED', g, fn)

if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'all'
    sub = None
    if stage in ('meta', 'all'):
        sub = stage_meta()
    if stage in ('idat', 'all'):
        stage_idat(sub)
