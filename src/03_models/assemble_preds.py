"""Rebuild master preds.csv from all production prediction sources (excludes smoke/dryrun).
Arm names normalized to {A1,A2,B,pair,nopair,released}_{clean,full}; released has no seed."""
import os, csv, glob, json
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP=os.path.dirname(V7B)
NPZ=os.path.join(MIP,'MAPLE','train_dataset','epiAge_traindata.npz')
out=os.path.join(V7B,'preds.csv')
rows=[]

NORM={'A1':'A1_clean','A2':'A2_clean','B':'B_clean','pair':'pair_clean','nopair':'nopair_clean',
      'released':'released','released_ckpt':'released'}

# 1) held-out val preds from kernels
for f in glob.glob(os.path.join(V7B,'out_*/preds_val_*.csv')):
    if 'smoke' in f: continue
    with open(f) as fh:
        for r in csv.DictReader(fh):
            r['arm']=NORM.get(r['arm'],r['arm']); rows.append(r)

# 2) ridge/enet val preds (npy) — keys are val_0..val_2548, ages from npz
d=np.load(NPZ,allow_pickle=True)['data'].item()
vkeys=[f'val_{i}' for i in range(2549)]
vages=np.array([float(np.asarray(d[k]['target']).ravel()[0]) for k in vkeys]); del d
for f,arm in [('pred_clean_A1_val.npy','A1_clean'),('pred_full_A1_val.npy','A1_full'),
              ('pred_clean_A2_val.npy','A2_clean'),('pred_full_A2_val.npy','A2_full'),
              ('enet_val_preds.npy','B_clean')]:
    p=os.path.join(V7B,f)
    if not os.path.exists(p): continue
    pr=np.load(p)
    for k,t,y in zip(vkeys,vages,pr):
        rows.append({'key':k,'split':'val','seed':'-','arm':arm,'true_age':float(t),'pred_age':float(y)})

# 3) external cohort preds: preds_<GSE>_<arm>_s<seed>.csv (canonical header; skip legacy 3-col)
for f in glob.glob(os.path.join(V7B,'preds_GSE*_s*.csv')):
    with open(f) as fh:
        for r in csv.DictReader(fh):
            r['arm']=NORM.get(r['arm'],r['arm']); rows.append(r)

seen=set(); keep=[]
for r in rows:
    k=(r['key'],r['split'],r['seed'],r['arm'])
    if k in seen: continue
    seen.add(k); keep.append(r)
with open(out,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['key','split','seed','arm','true_age','pred_age'])
    w.writeheader(); w.writerows(keep)
import collections
c=collections.Counter((r['split'],r['arm']) for r in keep)
for k,v in sorted(c.items()): print(k,v)
print('total',len(keep))
