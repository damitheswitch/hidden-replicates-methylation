"""v7b analysis: read Kaggle outputs -> metrics.csv, per-arm tables, paired bootstrap CIs.
Bootstrap: 10,000 resamples; Part1 resamples dup GROUPS, Part2 resamples samples;
predictions averaged over seeds first; 95% CI of diff in MAE and MedAE for C-D, C-A, D-A, C-B.
"""
import os, json, csv, re
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
def load_preds(path):
    rows=list(csv.DictReader(open(path)))
    return rows

def metric_pairs(yt,yp):
    yt=np.asarray(yt,float); yp=np.asarray(yp,float)
    return np.abs(yt-yp)

def boot_ci(ae_a, ae_b, group_ids=None, n_boot=10000, seed=0):
    """paired bootstrap: resample groups (if given) else rows. Returns diffs of mean/median AE (a-b)."""
    rng=np.random.default_rng(seed)
    if group_ids is not None:
        ug=np.unique(group_ids)
        diffs_m=[]; diffs_md=[]
        for _ in range(n_boot):
            g=rng.choice(ug,len(ug),replace=True)
            idx=np.concatenate([np.where(group_ids==gg)[0] for gg in g])
            da=ae_a[idx]; db=ae_b[idx]
            diffs_m.append(da.mean()-db.mean()); diffs_md.append(np.median(da)-np.median(db))
    else:
        n=len(ae_a); diffs_m=[]; diffs_md=[]
        for _ in range(n_boot):
            idx=rng.integers(0,n,n)
            diffs_m.append(ae_a[idx].mean()-ae_b[idx].mean())
            diffs_md.append(np.median(ae_a[idx])-np.median(ae_b[idx]))
    def ci(x): return (float(np.percentile(x,2.5)),float(np.percentile(x,97.5)),float(np.mean(x)))
    return {'mae_diff':ci(diffs_m),'medae_diff':ci(diffs_md)}

def main():
    preds=load_preds(os.path.join(V7B,'preds.csv'))
    # organize: (split,arm) -> {key: [preds across seeds]}
    import collections
    P=collections.defaultdict(lambda: collections.defaultdict(list))
    T={}
    for r in preds:
        P[(r['split'],r['arm'])][r['key']].append(float(r['pred_age']))
        T[r['key']]=float(r['true_age'])
    # metrics.csv
    def agg(split,arm):
        d=P[(split,arm)]; ks=sorted(d)
        yt=np.array([T[k] for k in ks]); yp=np.array([np.mean(d[k]) for k in ks])
        ae=np.abs(yt-yp); bins={}
        for lo,hi in [(0,20),(20,40),(40,60),(60,80),(80,1e9)]:
            m=(yt>=lo)&(yt<hi)
            if m.sum()>0: bins[f'{lo}-{hi if hi<1e9 else "plus"}']=round(float(np.median(ae[m])),3)
        r=np.corrcoef(yt,yp)[0,1] if yt.std()>0 and yp.std()>0 else np.nan
        return dict(n=len(ks),mae=round(float(ae.mean()),4),medae=round(float(np.median(ae)),4),
                    mean_signed_error=round(float((yp-yt).mean()),4),r=round(float(r),4),bins=bins)
    arms=sorted({a for _,a in P})
    splits=sorted({s for s,_ in P})
    with open(os.path.join(V7B,'metrics.csv'),'w',newline='') as f:
        w=csv.writer(f); w.writerow(['split','arm','n','mae','medae','mean_signed_error','r','medae_bins'])
        for s in splits:
            for a in arms:
                if (s,a) in P:
                    m=agg(s,a); w.writerow([s,a,m['n'],m['mae'],m['medae'],m['mean_signed_error'],m['r'],json.dumps(m['bins'])])
    # bootstrap comparisons
    grp={r['key']:int(r['group_id']) for r in csv.DictReader(open(os.path.join(V7B,'..','v7','dup_groups.csv')))}
    comps=[('pair_clean','nopair_clean','C-D'),('pair_clean','A1_clean','C-A1'),
           ('pair_clean','A2_clean','C-A2'),('nopair_clean','A1_clean','D-A1'),
           ('nopair_clean','A2_clean','D-A2'),('pair_clean','B_clean','C-B')]
    cis={}
    for s in splits:
        for a,b,nm in comps:
            if (s,a) not in P or (s,b) not in P: continue
            ka=sorted(P[(s,a)]); kb=sorted(P[(s,b)]); ks=sorted(set(ka)&set(kb))
            if not ks: continue
            ae_a=np.array([np.abs(np.mean(P[(s,a)][k])-T[k]) for k in ks])
            ae_b=np.array([np.abs(np.mean(P[(s,b)][k])-T[k]) for k in ks])
            gids=np.array([grp.get(k,-(i+1)) for i,k in enumerate(ks)]) if s=='val' else None
            cis[f'{s}:{nm}']=boot_ci(ae_a,ae_b,gids)
            cis[f'{s}:{nm}']['n']=len(ks)
    json.dump(cis,open(os.path.join(V7B,'bootstrap_ci.json'),'w'),indent=1)
    print(json.dumps(cis,indent=1)[:4000])

if __name__=='__main__':
    main()
