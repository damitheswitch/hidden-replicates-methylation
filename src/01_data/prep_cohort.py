"""Generic cohort prep: series-matrix ages + supp betas -> aligned X, ages, cols, keep mask.
Handles three formats seen in v7b cohorts:
  sentrix+Detection Pval (GSE55763/72680), X{i}+.1 pval (GSE87571), quoted-space order (GSE210254).
Usage: python prep_cohort.py GSE87571
Saves <GSE>_X.npy _ages.npy _cols.json _prep.json
"""
import os, sys, json, re, gzip
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP=os.path.dirname(V7B)
sys.path.insert(0,os.path.join(MIP,'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('01_data',)]
import geo_parse as G
NPZ=os.path.join(MIP,'MAPLE','train_dataset','epiAge_traindata.npz')

def sm_meta(sm_path):
    f=G.open_gz(sm_path); title=gsm=None; chars=[]; supp=[]
    for line in f:
        if line.startswith('!Sample_title'): title=[t.strip().strip('"') for t in line.rstrip('\n').split('\t')[1:]]
        elif line.startswith('!Sample_geo_accession'): gsm=[t.strip().strip('"') for t in line.rstrip('\n').split('\t')[1:]]
        elif line.startswith('!Sample_characteristics_ch1'): chars.append(line)
        elif line.startswith('!Sample_supplementary_file'): supp.append(line)
        elif line.startswith('!series_matrix_table_begin'): break
    f.close()
    n=len(gsm)
    ages=G.parse_ages_from_char(chars,n)
    supp_f=[t.strip().strip('"') for l in supp for t in l.rstrip('\n').split('\t')[1:]]
    return title,gsm,ages,supp_f

def read_beta(path, col_filter):
    """stream beta file; col_filter(name)->bool keeps beta cols only. Returns ids,rows kept cols."""
    try:
        f=G.open_gz(path); header=f.readline().rstrip('\n')
        while header.startswith('!') or header.startswith('#'):
            header=f.readline().rstrip('\n')
    except EOFError:
        return [],[],[],[],True
    if header.startswith('"'):
        cells=re.findall(r'"([^"]*)"',header)
        sep=' ' if '\t' not in header else '\t'
        cols=[c for c in cells] if '\t' not in header else [c.strip().strip('"') for c in header.split('\t')]
    else:
        sep='\t' if header.count('\t')>=header.count(',') else ','
        cols=[c.strip().strip('"') for c in header.split(sep)]
    bidx=[i for i,c in enumerate(cols) if i>0 and col_filter(c)]
    names=[cols[i] for i in bidx]
    ref,refset=G.ref_cpgs(V7B)
    ids=[];keep=[];rows=[];truncated=False
    try:
        for line in f:
            if not line.strip(): continue
            if sep==' ':
                cells=re.findall(r'"([^"]*)"',line)
                if len(cells)<2: cells=line.split()
                pid=cells[0].strip('"'); vals=cells[1:]
                i=len(ids); ids.append(pid)
                if pid in refset:
                    keep.append(i)
                    rows.append([float(vals[j-1]) if j-1<len(vals) and vals[j-1] not in ('NA','NaN','nan','') else np.nan for j in bidx])
            else:
                p=line.split(sep); pid=p[0].strip().strip('"')
                i=len(ids); ids.append(pid)
                if pid in refset:
                    keep.append(i)
                    rows.append([float(p[j]) if j<len(p) and p[j].strip().strip('"') not in ('','NA','NaN','nan') else np.nan for j in bidx])
    except EOFError:
        truncated=True
    f.close()
    return ids,keep,rows,names,truncated

def main(gse):
    sm=os.path.join(V7B,f'{gse}_sm.gz')
    title,gsm,ages_sm,supp_f=sm_meta(sm)
    ref,refset=G.ref_cpgs(V7B)
    trunc_note=[]
    if gse=='GSE87571':
        Xs=[]; names_all=[]; covall=0
        for m_ in ['GSE87571_m1.gz','GSE87571_m2.gz']:
            ids,keep,rows,names,tr=read_beta(os.path.join(V7B,m_),lambda c:not c.endswith('.1'))
            X,cov=G._rows_to_X(ids,keep,rows,ref,len(names))
            covall=max(covall,cov)
            if tr: trunc_note.append(m_+':truncated_'+str(len(ids))+'rows')
            Xs.append(X); names_all+=names
        X=np.vstack(Xs)   # m1/m2 are sample splits -> vstack
        cols=names_all
        tpos={}
        for i,t in enumerate(title):
            mm=re.match(r'X(\d+)',t or '')
            if mm: tpos[f'X{mm.group(1)}']=i
        ages=np.array([ages_sm[tpos[c]] if c in tpos else np.nan for c in cols],dtype=np.float32)
    elif gse=='GSE72680':
        ids,keep,rows,names,tr=read_beta(os.path.join(V7B,'GSE72680_beta.gz'),lambda c:'PVal' not in c and 'Pval' not in c)
        X,covall=G._rows_to_X(ids,keep,rows,ref,len(names))
        if tr: trunc_note.append('beta:truncated_'+str(len(ids))+'rows')
        # no sentrix->gsm path in this series matrix (supp=NONE) -> POSITIONAL assumption
        if len(names)==len(ages_sm):
            ages=ages_sm.copy()
            trunc_note.append('age_mapping=POSITIONAL_ASSUMPTION(beta col order == series matrix order)')
            cols=[gsm[i] for i in range(len(names))]
        else:
            ages=np.full(len(names),np.nan); cols=names
    elif gse=='GSE210254':
        ids,keep,rows,names,tr=read_beta(os.path.join(V7B,'GSE210254_beta.gz'),lambda c:c.startswith('Methylation'))
        if tr: trunc_note.append('beta:truncated_'+str(len(ids))+'rows')
        X,covall=G._rows_to_X(ids,keep,rows,ref,len(names))
        idx=[int(re.search(r'(\d+)$',n_).group(1))-1 for n_ in names]
        ages=np.array([ages_sm[i] if 0<=i<len(ages_sm) else np.nan for i in idx],dtype=np.float32)
        cols=[gsm[i] if 0<=i<len(gsm) else n_ for i,n_ in zip(idx,names)]
    valid=np.isfinite(ages)&(ages>=0)
    print(f'{gse}: cols={len(cols)} cov={covall} valid_age={int(valid.sum())} beta=[{np.nanmin(X):.4f},{np.nanmax(X):.4f}]',flush=True)
    d=np.load(NPZ,allow_pickle=True)['data'].item()
    keys=sorted(d.keys(),key=lambda k:(k.split('_')[0],int(k.split('_')[1])))
    Xall=np.stack([d[k]['feature'] for k in keys]).astype(np.float32); del d
    Xn=Xall-Xall.mean(1,keepdims=True); Xn/=(np.linalg.norm(Xn,axis=1,keepdims=True)+1e-9)
    Xe=X[valid]; ye=ages[valid]; cxs=[c for c,v in zip(cols,valid) if v]
    Xe2=Xe-Xe.mean(1,keepdims=True); Xe2/=(np.linalg.norm(Xe2,axis=1,keepdims=True)+1e-9)
    best=np.zeros(len(Xe2))
    for i in range(0,len(Xe2),256): best[i:i+256]=(Xe2[i:i+256]@Xn.T).max(1)
    keepm=best<=0.995
    np.save(os.path.join(V7B,f'{gse}_X.npy'),Xe[keepm])
    np.save(os.path.join(V7B,f'{gse}_ages.npy'),ye[keepm])
    json.dump([c for c,k in zip(cxs,keepm) if k],open(os.path.join(V7B,f'{gse}_cols.json'),'w'))
    json.dump({'n_total':len(cols),'valid_age':int(valid.sum()),'excluded':int((~keepm).sum()),
               'n_eval':int(keepm.sum()),'cpg_cov':int(covall),'notes':trunc_note,
               'beta_min':float(np.nanmin(X)),'beta_max':float(np.nanmax(X))},
              open(os.path.join(V7B,f'{gse}_prep.json'),'w'),indent=1)
    print('DONE',gse,{'n_eval':int(keepm.sum()),'excluded':int((~keepm).sum())},flush=True)

if __name__=='__main__':
    main(sys.argv[1])
