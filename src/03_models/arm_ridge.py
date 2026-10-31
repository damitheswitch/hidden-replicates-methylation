"""Arm A: RidgeCV-equivalent via exact dual ridge solve.
Spec: RidgeCV(alphas=logspace(-2,5,15), fit_intercept=True, cv=GroupKFold(5) by dup
group) on train_clean; A1 no scaling, A2 StandardScaler(per-fold); select alpha by
inner CV only (RidgeCV default scoring with explicit cv = mean R2 over folds).
Dual form: solve (K + aI) c = yc ; pred_E = K_ET c + ybar. Same estimator.
Gram over all 11313 rows computed ONCE (float32); centered kernels from
G - u - u' + m.m ; A2 builds per-fold column-weighted gram on fold rows only.
"""
import numpy as np, json, os, csv as _csv, time
from sklearn.model_selection import GroupKFold

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
os.chdir(V7B)   # relative paths below ('../v7/...') assume the v7b working directory
t00 = time.time()
X = np.asarray(np.load(os.path.join(V7B,'npz_X.npy'), mmap_mode='r'), dtype=np.float32)
y = np.load(os.path.join(V7B,'npz_y.npy')).astype(np.float64)
keys = json.load(open(os.path.join(V7B,'npz_keys.json')))
ki = {k:i for i,k in enumerate(keys)}
grp = {r['key']:int(r['group_id']) for r in _csv.DictReader(open('../v7/dup_groups.csv'))}
sp = json.load(open(os.path.join(V7B,'splits.json')))
ALPHAS = np.logspace(-2,5,15)
N, P = X.shape
print('X loaded %.0fs'%(time.time()-t00), flush=True)

colsum = X.sum(0, dtype=np.float64); colsum2 = (X.astype(np.float64)**2).sum(0)  # (P,)
G = X @ X.T  # (N,N) float32
print('gram %.0fs'%(time.time()-t00), flush=True)

def r2(yt, yp):
    yt=np.asarray(yt,float); ss=((yt-yt.mean())**2).sum()
    return 1-((yt-yp)**2).sum()/ss if ss>0 else 0.0

def fold_stats(tr_rows):
    return X[tr_rows].mean(0,dtype=np.float64)

def centered_gram(T_rows, E_rows, mu):
    """K[i,j] = (x_i - mu).(x_j - mu) for i in T, j in E using raw gram."""
    uT = X[T_rows] @ mu            # (nT,)
    uE = X[E_rows] @ mu            # (nE,)
    K = G[np.ix_(T_rows, E_rows)].astype(np.float64) - uT[:,None] - uE[None,:] + float(mu@mu)
    return K

def scaled_gram(T_rows, E_rows, mu, sd):
    """per-fold standardized gram; needs weighted inner product."""
    w = (1.0/(sd*sd)).astype(np.float32)
    XT = X[T_rows]*w                # (nT,P) column-scaled
    K = XT @ X[E_rows].T
    uT = XT.sum(1)/1.0              # sum_p w_p x_ip = x_i . w
    # (x_i-mu)D(x_j-mu) = x_iDx_j - (x_iDw? careful) expand:
    # = x_iDx_j - mu D x_j - x_i D mu + mu D mu
    mDw = mu*w
    K = K - (X[T_rows]@mDw)[:,None] - (X[E_rows]@mDw)[None,:] + float(mu@mDw)
    return K.astype(np.float64)

def solve_predict(Ktt, Kte, ytr, alpha):
    n=Ktt.shape[0]; yc=ytr-ytr.mean()
    A = Ktt + alpha*np.eye(n)
    a = np.linalg.solve(A, yc)
    return Kte.T @ a + ytr.mean()

def eig_alpha(Ktt, ytr, alpha):
    """single-alpha dual coef via eigh of Ktt (reusable across alphas via eig)."""
    pass

def cv_pick(rows, groups, scale):
    gkf=GroupKFold(5); scores={a:[] for a in ALPHAS}
    for tri,tei in gkf.split(np.zeros(len(rows)), groups=groups):
        tr=np.array([rows[i] for i in tri]); te=np.array([rows[i] for i in tei])
        mu = X[tr].mean(0,dtype=np.float64)
        if scale:
            sd = X[tr].std(0).astype(np.float64); sd[sd==0]=1.0
            Ktt = scaled_gram(tr,tr,mu,sd); Kte = scaled_gram(tr,te,mu,sd)
        else:
            Ktt = centered_gram(tr,tr,mu); Kte = centered_gram(tr,te,mu)
        ytrf = y[tr]; yc=ytrf-ytrf.mean()
        lam,Q = np.linalg.eigh(Ktt)
        Qty = Q.T @ yc
        for a in ALPHAS:
            coef = Q @ (Qty/(lam+a))
            scores[a].append(r2(y[te], Kte.T @ coef + ytrf.mean()))
    mean_r2={a:float(np.mean(s)) for a,s in scores.items()}
    best=max(mean_r2,key=mean_r2.get)
    return best, mean_r2

def fit_final(rows, eval_rows, alpha, scale):
    mu = X[rows].mean(0,dtype=np.float64)
    if scale:
        sd=X[rows].std(0).astype(np.float64); sd[sd==0]=1.0
        Ktt=scaled_gram(rows,rows,mu,sd); Kte=scaled_gram(rows,eval_rows,mu,sd)
    else:
        Ktt=centered_gram(rows,rows,mu); Kte=centered_gram(rows,eval_rows,mu)
    ytr=y[rows]; yc=ytr-ytr.mean(); n=len(rows)
    a=np.linalg.solve(Ktt+alpha*np.eye(n), yc)
    # effective coef on raw x for external cohorts:
    # pred=(x-mu).w + ybar ; w = Xc^T a = X^T a - mu*sum(a) ; scaled: w_p*=1/sd
    Xa = X[rows].T @ a
    if scale:
        w = (Xa - mu*np.sum(a))/(sd*sd)
        b = ytr.mean() - float(mu@ (w))
    else:
        w = Xa - mu*np.sum(a)
        b = ytr.mean() - float(mu@w)
    pred = Kte.T@a + ytr.mean()
    return pred, w, b

val_rows = np.array([ki[k] for k in sp['val']])
for tag,tkeys in [('clean',sp['train_clean']),('full',sp['train'])]:
    rows=np.array([ki[k] for k in tkeys]); groups=np.array([grp[k] for k in tkeys])
    for scale in [False,True]:
        nm='A2' if scale else 'A1'
        best,mean_r2 = cv_pick(rows,groups,scale)
        pred,w,b = fit_final(rows,val_rows,best,scale)
        np.save(os.path.join(V7B,f'pred_{tag}_{nm}_val.npy'),pred)
        np.savez(os.path.join(V7B,f'coef_{tag}_{nm}.npz'),w=w,b=b)
        json.dump({'alpha':float(best),'mean_r2':{str(a):v for a,v in mean_r2.items()}},
                  open(os.path.join(V7B,f'cv_{tag}_{nm}.json'),'w'))
        mae=float(np.abs(pred-y[val_rows]).mean()); med=float(np.median(np.abs(pred-y[val_rows])))
        print(f'{tag} {nm} alpha={best:.4g} cvR2={mean_r2[best]:.4f} test MAE={mae:.3f} MedAE={med:.3f} t={time.time()-t00:.0f}s',flush=True)
print('DONE', time.time()-t00, flush=True)
