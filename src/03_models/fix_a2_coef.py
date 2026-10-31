"""Patch A2 exported coefs: correct raw-space weight is (Xa - mu*sum(a))/sd^2.
Re-solves the scaled dual for the stored alphas, verifies val MAE matches gram-path numbers.
"""
import os, json, csv
import numpy as np

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP=os.path.dirname(V7B)
NPZ=os.path.join(MIP,'MAPLE','train_dataset','epiAge_traindata.npz')

d=np.load(NPZ,allow_pickle=True)['data'].item()
keys=sorted(d.keys(),key=lambda k:(k.split('_')[0],int(k.split('_')[1])))
ki={k:i for i,k in enumerate(keys)}
X=np.stack([d[k]['feature'] for k in keys]).astype(np.float32)
y=np.array([float(np.ravel(d[k]['target'])[0]) for k in keys]); del d
sp=json.load(open(os.path.join(V7B,'splits.json')))
val=np.array([ki[k] for k in sp['val']])

def scaled_gram(T,E,mu,sd):
    w=(1.0/(sd*sd)).astype(np.float32)
    XT=X[T]*w; K=XT@X[E].T
    mDw=mu*w
    K=K-(X[T]@mDw)[:,None]-(X[E]@mDw)[None,:]+float(mu@mDw)
    return K.astype(np.float64)

for tag,tkeys,alpha,exp_mae in [('clean',sp['train_clean'],1000.0,3.041),
                                ('full',sp['train'],3162.0,2.658)]:
    rows=np.array([ki[k] for k in tkeys])
    mu=X[rows].mean(0,dtype=np.float64)
    sd=X[rows].std(0).astype(np.float64); sd[sd==0]=1.0
    Ktt=scaled_gram(rows,rows,mu,sd)
    ytr=y[rows]; yc=ytr-ytr.mean()
    a=np.linalg.solve(Ktt+alpha*np.eye(len(rows)),yc)
    Kte=scaled_gram(rows,val,mu,sd)
    pv=Kte.T@a+ytr.mean()
    mae=float(np.abs(y[val]-pv).mean())
    Xa=X[rows].T@a
    w=(Xa-mu*np.sum(a))/(sd*sd); b=float(ytr.mean()-mu@w)
    # verify raw-space pred reproduces gram pred
    pv2=X[val]@w+b
    print(tag,'alpha',alpha,'gramMAE',round(mae,4),'exp',exp_mae,
          'rawpath maxdiff',float(np.abs(pv-pv2).max()),flush=True)
    np.savez(os.path.join(V7B,f'coef_{tag}_A2.npz'),w=w.astype(np.float64),b=b)
print('done')
