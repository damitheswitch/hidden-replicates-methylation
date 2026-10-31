# w10 worker = w9_worker.py + w7 dispatch for cpWpb/cpXpb (identical to w78_worker.py L88-90). Label-shift code unchanged.
# (orig header) w9 worker (label-shift injection; derived from w78_worker.py): runs jobs JSON. Dispatch:
#   job.train_fn=='w7' -> w7_arms.train_maple_w7 (arm cpW/cpX; needs labels)
#   job.train_fn=='w8' -> w8_arms.train_maple_w8 (dp300+reg)
#   job has 'tr_idx'/'iv_idx' -> explicit index lists (7.5 folds)
# argv: w78_worker.py <jobs.json> <out_root>
import os, sys, json, time, csv
import numpy as np

WORK = '/kaggle/working'; K0 = time.time()
def log(*a): print(f'[wk {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s gpu={os.environ.get("CUDA_VISIBLE_DEVICES","-")}]', *a, flush=True)

def find(name):
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs: return os.path.join(root, name)
    raise FileNotFoundError(name)

MAPLE = os.path.join(WORK, 'MAPLE')
sys.path.insert(0, MAPLE); sys.path.insert(0, os.path.dirname(find('maple_arms.py')))
sys.path.insert(0, os.path.dirname(find('w5_arms.py'))); sys.path.insert(0, os.path.dirname(find('w7_arms.py')))
sys.path.insert(0, os.path.dirname(find('w8_arms.py')))
import torch, maple_arms as M, w5_arms, w7_arms, w8_arms

t = time.time()
keys = json.load(open(find('npz_keys.json')))
NPZ = os.path.join(WORK, 'epiAge_traindata.npz')
data = np.load(NPZ, allow_pickle=True); d = data['data'].item()
N = len(keys)
Xall = np.zeros((N, 70110), dtype=np.float32); yall = np.zeros(N, dtype=np.float32)
for i, k in enumerate(keys):
    Xall[i] = d[k]['feature']; yall[i] = float(np.ravel(d[k]['target'])[0])
del d, data
import gc; gc.collect()
sp = json.load(open(find('splits.json'))); isp = json.load(open(find('inner_split.json')))
ki = {k: i for i, k in enumerate(keys)}
itr = np.array([ki[k] for k in isp['inner_train']]); iv = np.array([ki[k] for k in isp['inner_val']])
val = np.array([ki[k] for k in sp['val']])
assert len(itr) == 7357 and len(iv) == 806 and len(val) == 2549

# --- W9 label shift: per-pseudo-batch-cluster additive offsets on TRAIN-SIDE ages only
import csv as _csv
_clu = {r['key']: int(r['cluster']) for r in _csv.DictReader(open(find('w7_pseudobatch.csv')))}
CLU = np.array([_clu.get(k, -1) for k in keys])
assert (CLU[itr] >= 0).all() and (CLU[iv] >= 0).all()
def shifted_labels(level):
    rs = np.random.RandomState(int(level * 1000 + 7))
    off = rs.normal(0.0, float(level), size=100)
    ys = yall.copy()
    m = np.zeros(N, bool); m[itr] = True; m[iv] = True
    ys[m] = yall[m] + off[CLU[m]].astype(np.float32)
    return ys, off
log('load_s', round(time.time() - t, 1))
log('env', {'torch': torch.__version__, 'ndev': torch.cuda.device_count(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'cvd': os.environ.get('CUDA_VISIBLE_DEVICES')})
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# labels for 7.4 jobs; fname selects w7_labels.csv (gse_label) or w7_pseudobatch.csv (cluster)
LABS = {}
def labels_for(tidx, fname='w7_labels.csv'):
    if fname not in LABS:
        import csv as _c
        lab = {}
        hdr = open(find(fname)).readline()
        col = 'cluster' if 'cluster' in hdr else 'gse_label'
        for r in _c.DictReader(open(find(fname))):
            lab[r['key']] = r[col]
        g2i = {g: i for i, g in enumerate(sorted(set(lab.values())))}
        LABS[fname] = np.array([g2i.get(lab.get(k, ''), -1) for k in keys])
    return LABS[fname][tidx]

def metr(yt, yp):
    ae = np.abs(np.asarray(yt, float) - np.asarray(yp, float))
    return {'n': int(len(yt)), 'mae': float(ae.mean()), 'medae': float(np.median(ae)),
            'mse': float((np.asarray(yp) - np.asarray(yt)).mean())}

def write_val_preds(arm, seed, preds):
    f = os.path.join(WORK, f'preds_val_{arm}_{seed}.csv')
    with open(f, 'w', newline='') as fo:
        w = csv.writer(fo); w.writerow(['key', 'split', 'seed', 'arm', 'true_age', 'pred_age'])
        w.writerows([sp['val'][i], 'val', seed, arm, float(yall[val[i]]), float(preds[i])]
                    for i in range(len(val)))
    return f

def main():
    jobs = json.load(open(sys.argv[1]))['jobs']; outroot = sys.argv[2]
    SESSION_WALL = float(os.environ.get('W5_SESSION_WALL_S', 10000))
    for job in jobs:
        if time.time() - K0 > SESSION_WALL:
            log('wall exceeded, skip', job); continue
        A = str(job['arm']); S = int(job['seed']); LV = float(job['shift'])
        TAG = f"{A}_sh{int(LV)}"
        ysh, OFF = shifted_labels(LV)
        PAT = int(job.get('patience', 300)); WL = float(job.get('wall_min', 55)) * 60
        tidx = np.array(job['tr_idx']) if 'tr_idx' in job else itr
        sidx = np.array(job['iv_idx']) if 'iv_idx' in job else iv
        assert len(np.intersect1d(tidx, sidx)) == 0
        lab = labels_for(tidx, job.get('labels', 'w7_labels.csv')) \
            if A in ('cpW', 'cpX', 'cpWpb', 'cpXpb') else None
        if A == 'cpW':
            frac = float((lab[tidx[:50]] == lab[tidx[:50]]).mean())  # sanity only
        log('job', {k: v for k, v in job.items() if 'idx' not in k}, 'n_tr', len(tidx), 'n_sel', len(sidx))
        out_dir = os.path.join(WORK, outroot, 'run', TAG, f'seed{S}'); os.makedirs(out_dir, exist_ok=True)
        fn = {'w7': w7_arms.train_maple_w7}.get(job.get('train_fn'), w5_arms.train_maple_w5)
        kw = {}
        if job.get('train_fn') == 'w7': kw['lab'] = lab
        def on_ckpt(meta, A=A, S=S, out_dir=out_dir, TAG=TAG):
            cp = meta['ckpt'] if 'ckpt' in meta else os.path.join(out_dir, f'best_{A}_seed{S}.pt')
            p = M.load_predict(cp, np.asarray(Xall[val]), DEV)
            f = write_val_preds(TAG, S, p)
            m = metr(yall[val], p)
            with open(os.path.join(WORK, f'log_{TAG}_{S}.jsonl'), 'a') as fo:
                fo.write(json.dumps({'event': 'ckpt', 'epoch': meta['best_epoch'], 'val': m}) + '\n')
            log('ckpt->val preds:', m)
            return f
        try:
            meta, hist = fn(np.asarray(Xall[tidx]), ysh[tidx], None,
                            np.asarray(Xall[sidx]), ysh[sidx], A, S, out_dir,
                            max_epoch=int(job.get('max_epoch', 6000)), wall_limit_s=WL,
                            ckpt_cb=on_ckpt, patience=PAT,
                            hval=(np.asarray(Xall[val]), yall[val]), **kw)
            p = M.load_predict(meta['ckpt'], np.asarray(Xall[val]), DEV)
            write_val_preds(TAG, S, p)
            fit = {}
            for nm, ix in (('train', tidx), ('inner_val', sidx)):
                pt = M.load_predict(meta['ckpt'], np.asarray(Xall[ix]), DEV)
                fit[nm] = {'mae_vs_shifted': metr(ysh[ix], pt)['mae'], 'mae_vs_true': metr(yall[ix], pt)['mae'],
                           'mean_resid_vs_shifted': float((pt - ysh[ix]).mean()),
                           'corr_pred_offset': float(np.corrcoef(pt - yall[ix], ysh[ix] - yall[ix])[0, 1]) if LV > 0 else None}
            json.dump({'meta': meta, 'shift': LV, 'offsets_sd_emp': float(OFF.std()), 'offsets': OFF.tolist(),
                       'final': {'val': metr(yall[val], p)}, 'train_fit': fit},
                      open(os.path.join(WORK, f'run_{TAG}_{S}.json'), 'w'), default=str)
            log('DONE', TAG, S, 'best', meta['best_epoch'], round(meta['best_mae'], 4))
        except Exception as e:
            log('JOB FAILED', A, S, repr(e))

if __name__ == '__main__':
    main()
