"""Part 2: parse GEO series_matrix or supp beta file -> (gsm, age, X[70110]).
Memory-safe: keeps only ref-CpG rows during streaming parse.
Official order_cpg_to_ref_fill0_2 semantics: ref CpGs absent -> 0.
"""
import numpy as np, gzip, re, os

_REF = None; _REFSET = None
def ref_cpgs(v7b):
    global _REF, _REFSET
    if _REF is None:
        _REF = np.load(os.path.join(v7b,'npz_cpgs.npy'), allow_pickle=True)
        _REFSET = set(map(str,_REF))
    return _REF, _REFSET

def open_gz(path):
    return gzip.open(path,'rt',encoding='utf-8',errors='replace') if str(path).endswith('.gz') else open(path,encoding='utf-8',errors='replace')

def parse_ages_from_char(char_lines, n):
    ages=[np.nan]*n
    for line in char_lines:
        fields=[f.strip().strip('"') for f in line.rstrip('\n').split('\t')[1:]]
        for i,f in enumerate(fields[:n]):
            if np.isnan(ages[i]):
                m = re.search(r'age\D{0,15}?(\d{1,3}(?:\.\d+)?)', f, re.I)
                if m: ages[i]=float(m.group(1))
    return np.array(ages,dtype=np.float32)

def _rows_to_X(ids, keep_idx, rows, ref, n):
    """ids: all ids; keep_idx: positions in ids that are ref cpgs; rows[i]: values."""
    pos_map = {c:i for i,c in enumerate(map(str,ref))}
    col_of = [pos_map[ids[j]] for j in keep_idx]
    assert len(set(col_of))==len(col_of), 'dup ref cpg in file'
    X = np.zeros((n, len(ref)), dtype=np.float32)
    if rows:
        M = np.array(rows, dtype=np.float32)
        M = np.where(np.isnan(M), 0.0, M)
        for r_i, col in enumerate(col_of):
            X[:, col] = M[r_i, :n]
    return X, len(col_of)

def cohort_from_matrix(path, v7b):
    ref, refset = ref_cpgs(v7b)
    f=open_gz(path); gsm=None; char=[]; ids=[]; keep=[]; rows=[]; started=False
    for line in f:
        if not started:
            if line.startswith('!Sample_geo_accession'):
                gsm=[t.strip().strip('"') for t in line.rstrip('\n').split('\t')[1:]]
            elif line.startswith('!Sample_characteristics_ch1'):
                char.append(line)
            elif line.startswith('!series_matrix_table_begin'):
                started=True; continue
            continue
        if line.startswith('!series_matrix_table_end'): break
        p=line.rstrip('\n').split('\t'); pid=p[0].strip().strip('"')
        i=len(ids); ids.append(pid)
        if pid in refset:
            keep.append(i)
            rows.append([float(x.strip('"')) if x.strip('"') not in ('','NA','NaN','nan','null') else np.nan for x in p[1:]])
    f.close()
    n=len(gsm)
    ages = parse_ages_from_char(char, n)
    X, cov = _rows_to_X(ids, keep, rows, ref, n)
    return gsm, ages, X, cov

def cohort_from_supp(path, v7b):
    ref, refset = ref_cpgs(v7b)
    f=open_gz(path); header=f.readline().rstrip('\n')
    while header.startswith('!') or header.startswith('#'):
        header=f.readline().rstrip('\n')
    sep = '\t' if header.count('\t')>=header.count(',') else ','
    cols=[c.strip().strip('"') for c in header.split(sep)]
    ids=[]; keep=[]; rows=[]
    for line in f:
        p=line.rstrip('\n').split(sep); pid=p[0].strip().strip('"')
        i=len(ids); ids.append(pid)
        if pid in refset:
            keep.append(i)
            rows.append([float(x.strip('"')) if x.strip('"') not in ('','NA','NaN','nan','null') else np.nan for x in p[1:]])
    f.close()
    n=len(cols)-1
    X, cov = _rows_to_X(ids, keep, rows, ref, n)
    return cols[1:], None, X, cov
