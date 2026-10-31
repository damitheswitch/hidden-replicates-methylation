"""v7b Arm B retry (review-approved reduced spec): top-2000 CpGs, l1_ratio=0.5,
alphas=12, GroupKFold(3), 15-min wall cap -> timeout = skip."""
import os, json, csv, threading, time
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP=os.path.dirname(V7B)
NPZ=os.path.join(MIP,'MAPLE','train_dataset','epiAge_traindata.npz')

def main():
    import sklearn
    from sklearn.linear_model import ElasticNetCV
    from sklearn.model_selection import GroupKFold
    sp=json.load(open(os.path.join(V7B,'splits.json')))
    isp=json.load(open(os.path.join(V7B,'inner_split.json')))
    grp={r['key']:int(r['group_id']) for r in csv.DictReader(open(os.path.join(V7B,'..','v7','dup_groups.csv')))}
    d=np.load(NPZ,allow_pickle=True)['data'].item()
    keys=sorted(d.keys(),key=lambda k:(k.split('_')[0],int(k.split('_')[1])))
    ki={k:i for i,k in enumerate(keys)}
    tr=sp['train_clean']
    Xtr=np.stack([d[k]['feature'] for k in tr]).astype(np.float32)
    ytr=np.array([float(np.ravel(d[k]['target'])[0]) for k in tr])
    Xte=np.stack([d[k]['feature'] for k in sp['val']]).astype(np.float32)
    yte=np.array([float(np.ravel(d[k]['target'])[0]) for k in sp['val']])
    del d
    gtr=np.array([grp[k] for k in tr])
    Xc=Xtr-Xtr.mean(0); yc=ytr-ytr.mean()
    num=(Xc*yc[:,None]).sum(0); den=np.sqrt((Xc**2).sum(0)*(yc**2).sum()); den[den==0]=1
    cor=np.abs(num/den); top=np.argsort(-cor)[:2000]
    Xs=np.ascontiguousarray(Xtr[:,top])
    res={}
    def _fit():
        try: sklearn.set_config(enable_metadata_routing=True)
        except Exception: pass
        en=ElasticNetCV(l1_ratio=0.5,alphas=12,cv=GroupKFold(3),max_iter=5000,n_jobs=-1,random_state=0)
        res['m']=en.fit(Xs,ytr,groups=gtr)
    t0=time.time(); th=threading.Thread(target=_fit,daemon=True); th.start(); th.join(timeout=900)
    if th.is_alive():
        json.dump({'status':'timeout_15min','spec':'top2000_l1.5_a12'},open(os.path.join(V7B,'enet_info.json'),'w'))
        print('TIMEOUT 15min -> skipped'); return
    if 'm' not in res:
        json.dump({'status':'error'},open(os.path.join(V7B,'enet_info.json'),'w')); return
    en=res['m']; p=en.predict(Xte[:,top]); ae=np.abs(yte-p)
    info={'status':'ok','spec':'top2000_l1.5_a12','alpha':float(en.alpha_),
          'n_nonzero':int((en.coef_!=0).sum()),'fit_s':round(time.time()-t0,1),
          'test':{'n':len(yte),'mae':float(ae.mean()),'medae':float(np.median(ae)),
                  'mse':float((p-yte).mean()),'r':float(np.corrcoef(yte,p)[0,1])}}
    np.savez(os.path.join(V7B,'enet_model.npz'),top=top,coef=en.coef_,intercept=en.intercept_)
    np.save(os.path.join(V7B,'enet_val_preds.npy'),p)
    json.dump(info,open(os.path.join(V7B,'enet_info.json'),'w'),indent=1)
    print(json.dumps(info,indent=1))

if __name__=='__main__':
    main()
