# w5 worker: trains every job in jobs JSON. Spawned by kernel.py once per GPU
# (CUDA_VISIBLE_DEVICES already set by parent) or standalone for sequential.
# argv: w5_worker.py <jobs.json> <out_root>
# job fields: arm, seed, patience, wall_min, train('inner'|'full'), sel('inner'|'val')
import os, sys, json, time, csv
import numpy as np

WORK = '/kaggle/working'
LOCAL = os.environ.get('W5_LOCAL')            # local CPU dry-run root (v7b)
if LOCAL:
    WORK = os.path.join(LOCAL, 'out_W5LOCAL'); os.makedirs(WORK, exist_ok=True)

def find(name):
    if LOCAL:
        p = os.path.join(LOCAL, name)
        if os.path.exists(p): return p
        p = os.path.join(LOCAL, 'scripts', name)
        if os.path.exists(p): return p
        raise FileNotFoundError(name)
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs:
            return os.path.join(root, name)
    raise FileNotFoundError(name)

MAPLE = os.environ.get('W5_MAPLE') or os.path.join(WORK, 'MAPLE')
sys.path.insert(0, MAPLE)
sys.path.insert(0, os.path.dirname(find('maple_arms.py')))
sys.path.insert(0, os.path.dirname(find('w5_arms.py')))
import torch
import maple_arms as M
import w5_arms as W5

K0 = time.time()
def log(*a):
    print(f'[wk {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s gpu={os.environ.get("CUDA_VISIBLE_DEVICES","-")}]', *a, flush=True)

DRY = os.environ.get('W5_DRY') == '1'

# ---------------- data ----------------
t = time.time()
if LOCAL:
    keys = json.load(open(os.path.join(LOCAL, 'npz_keys.json')))
    yall = np.load(os.path.join(LOCAL, 'npz_y.npy')).astype(np.float32)
    Xall = np.load(os.path.join(LOCAL, 'npz_X.npy'), mmap_mode='r')
    N = len(keys)
else:
    keys = json.load(open(find('npz_keys.json')))
    NPZ = os.path.join(WORK, 'epiAge_traindata.npz')
    data = np.load(NPZ, allow_pickle=True); d = data['data'].item()
    N = len(keys)
    Xall = np.zeros((N, 70110), dtype=np.float32); yall = np.zeros(N, dtype=np.float32)
    for i, k in enumerate(keys):
        Xall[i] = d[k]['feature']; yall[i] = float(np.ravel(d[k]['target'])[0])
    del d, data
    import gc; gc.collect()
log('load_s', round(time.time() - t, 1))

sp = json.load(open(find('splits.json')))
isp = json.load(open(find('inner_split.json')))
ki = {k: i for i, k in enumerate(keys)}
itr = np.array([ki[k] for k in isp['inner_train']])
iv = np.array([ki[k] for k in isp['inner_val']])
val = np.array([ki[k] for k in sp['val']])
itf = np.array([ki[k] for k in sp['train']])
if DRY:
    itr, iv, val, itf = itr[:500], iv[:100], val[:64], itf[:500]
    log('DRY subsets', len(itr), len(iv), len(val), len(itf))
else:
    assert len(itr) == 7357 and len(iv) == 806 and len(val) == 2549 and len(itf) == 8764, \
        (len(itr), len(iv), len(val), len(itf))
log('env', {'torch': torch.__version__, 'cuda': torch.cuda.is_available(),
            'ndev': torch.cuda.device_count(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            'cvd': os.environ.get('CUDA_VISIBLE_DEVICES')})

def metr(yt, yp):
    ae = np.abs(np.asarray(yt, float) - np.asarray(yp, float))
    return {'n': int(len(yt)), 'mae': float(ae.mean()), 'medae': float(np.median(ae)),
            'mse': float((np.asarray(yp) - np.asarray(yt)).mean()),
            'r': float(np.corrcoef(yt, yp)[0, 1]) if np.std(yt) > 0 and np.std(yp) > 0 else None}

def write_val_preds(arm, seed, preds, tag, sel_keys):
    f = os.path.join(WORK, f'preds_val_{arm}_{seed}{tag}.csv')
    with open(f, 'w', newline='') as fo:
        w = csv.writer(fo); w.writerow(['key', 'split', 'seed', 'arm', 'true_age', 'pred_age'])
        w.writerows([sel_keys[i], 'val', seed, arm, float(yall[val[i]]), float(preds[i])]
                    for i in range(len(val)))
    return f

# ---------------- smoke mode ----------------
def smoke(seed):
    """2-epoch run + inner-val eval; writes smoke JSON. Returns inner-val MAE."""
    out = os.path.join(WORK, f'smoke_{os.environ.get("CUDA_VISIBLE_DEVICES","cpu")}_{seed}')
    meta, hist = W5.train_maple_w5(np.asarray(Xall[itr]), yall[itr], None,
                                   np.asarray(Xall[iv]), yall[iv], 'cp300', seed, out,
                                   max_epoch=2, wall_limit_s=None, patience=100)
    p = M.load_predict(meta['ckpt'], np.asarray(Xall[iv]),
                       'cuda' if torch.cuda.is_available() else 'cpu')
    m = metr(yall[iv], p)
    res = {'seed': seed, 'cvd': os.environ.get('CUDA_VISIBLE_DEVICES'),
           'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
           'ival_mae': m['mae'], 't': round(time.time() - K0, 1),
           'ckpt': meta['ckpt']}
    json.dump(res, open(os.path.join(WORK, f'smoke_{os.environ.get("CUDA_VISIBLE_DEVICES","cpu")}_{seed}.json'), 'w'))
    log('SMOKE', res)
    return res

# ---------------- run ----------------
def main():
    jobs = json.load(open(sys.argv[1]))['jobs']
    outroot = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else 'run'
    if mode == 'smoke':
        smoke(int(jobs[0].get('seed', 77)) if jobs else 77)
        return
    SESSION_WALL = float(os.environ.get('W5_SESSION_WALL_S', 10000))
    sel_keys = sp['val']
    for job in jobs:
        if time.time() - K0 > SESSION_WALL:
            log('session wall exceeded; skipping', job); continue
        A = str(job['arm']); S = int(job['seed'])
        PAT = int(job.get('patience', 300)); WL = float(job.get('wall_min', 55)) * 60
        full = job.get('train', 'inner') == 'full'
        selv = job.get('sel', 'inner') == 'val'
        tidx = itf if full else itr
        sidx = val if selv else iv
        # asserts on every shape/index split/sample count
        assert len(np.intersect1d(tidx, sidx)) == 0 and len(np.intersect1d(tidx, val)) == 0, (A, S)
        log('job', job, 'n_tr', len(tidx), 'n_sel', len(sidx))
        out_dir = os.path.join(WORK, outroot, 'run', A, f'seed{S}')
        os.makedirs(out_dir, exist_ok=True)

        def on_ckpt(meta, A=A, S=S, out_dir=out_dir):
            cp = meta['ckpt'] if 'ckpt' in meta else os.path.join(out_dir, f'best_{A}_seed{S}.pt')
            p = M.load_predict(cp, np.asarray(Xall[val]),
                               'cuda' if torch.cuda.is_available() else 'cpu')
            f = write_val_preds(A, S, p, '_clean', sel_keys)
            m = metr(yall[val], p)
            with open(os.path.join(WORK, f'log_{A}_{S}.jsonl'), 'a') as fo:
                fo.write(json.dumps({'event': 'ckpt', 'epoch': meta['best_epoch'],
                                     'val': m, 'train_s': meta['train_s'],
                                     'time_limited': meta['time_limited']}) + '\n')
            log('ckpt->val preds:', f, m)
            return f
        try:
            meta, hist = W5.train_maple_w5(np.asarray(Xall[tidx]), yall[tidx], None,
                                           np.asarray(Xall[sidx]), yall[sidx], A, S, out_dir,
                                           max_epoch=int(job.get('max_epoch', 6000)),
                                           wall_limit_s=WL, ckpt_cb=on_ckpt, patience=PAT,
                                           hval=(np.asarray(Xall[val]), yall[val]) if not selv else None)
            p = M.load_predict(meta['ckpt'], np.asarray(Xall[val]),
                               'cuda' if torch.cuda.is_available() else 'cpu')
            write_val_preds(A, S, p, '_clean', sel_keys)
            json.dump({'meta': meta, 'final': {'val': metr(yall[val], p)}},
                      open(os.path.join(WORK, f'run_{A}_{S}.json'), 'w'), default=str)
            log('DONE job', A, S, 'best', meta['best_epoch'], round(meta['best_mae'], 4))
        except Exception as e:
            log('JOB FAILED', A, S, repr(e))

if __name__ == '__main__':
    main()
