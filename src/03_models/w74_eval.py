"""Wave-7.4 local eval (addendum A4f): cpWpb/cpXpb/cp300/dp300 s0-2 from the
w78 kernel ckpts -> held-out val + 5 cohorts at k0/k50. CPU, no training.
Outputs: w74_metrics.json, w74_val_preds.npz.
"""
import os, sys, json, zlib, collections
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import maple_arms as M

OUT = os.path.join(V7B, 'cohorts_mi')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
NREP = 200
ARMS = ['cpWpb', 'cpXpb', 'cp300', 'dp300']

def find_ckpts():
    m = {}
    for arm in ARMS:
        for s in (0, 1, 2):
            for root in ('kernel_out_w78', 'kernel_out_w78v3'):
                for part in ('part0', 'part1', 'seq'):
                    p = os.path.join(V7B, root, part, 'run', arm, f'seed{s}',
                                     f'best_{arm}_seed{s}.pt')
                    if os.path.exists(p) and os.path.getsize(p) > 1000:
                        m[f'{arm}_{s}'] = p
    return m

def metr(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float); ae = np.abs(yt - yp)
    return {'n': int(len(yt)), 'mae': float(ae.mean()), 'medae': float(np.median(ae)),
            'mse': float((yp - yt).mean())}

def k50_mae(ye, p, kept, gse):
    rng = np.random.default_rng(zlib.crc32(f'{gse}|processed|k50'.encode()) & 0x7fffffff)
    n = len(ye); out = []
    for rep in range(NREP):
        a = rng.choice(n, size=50, replace=False)
        non = np.setdiff1d(np.arange(n), a, assume_unique=False)
        d = float(np.mean(p[a] - ye[a]))
        out.append(float(np.abs(ye[non] - (p[non] - d)).mean()))
    return {'mae_mean': float(np.mean(out)), 'mae_p2.5': float(np.percentile(out, 2.5)),
            'mae_p97.5': float(np.percentile(out, 97.5))}

def main():
    ck = find_ckpts()
    print('ckpts:', sorted(ck), flush=True)
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    ki = {k: i for i, k in enumerate(keys)}
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
    Xall = np.asarray(np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r'), dtype=np.float32)
    vidx = np.array([ki[k] for k in sp['val']])
    Xv = np.ascontiguousarray(Xall[vidx]); yv = y[vidx]

    preds_v = {}; res = {'val': {}, 'cohorts': {}}
    for name, p in sorted(ck.items()):
        pv = M.load_predict(p, Xv, 'cpu')
        preds_v[name] = pv
        res['val'][name] = metr(yv, pv)
        print('val', name, res['val'][name], flush=True)
    np.savez(os.path.join(V7B, 'w74_val_preds.npz'), y=yv,
             **{k: v.astype(np.float32) for k, v in preds_v.items()})

    cohort_preds = collections.defaultdict(dict)
    for gse in GSES:
        fp = os.path.join(OUT, f'{gse}_preds.npz')
        if not os.path.exists(fp):
            print('skip', gse, flush=True); continue
        z = dict(np.load(fp, allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = z['ages'].astype(np.float64)
        Xc = np.ascontiguousarray(np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']].astype(np.float32))
        res['cohorts'][gse] = {'n_kept': int(len(kept)), 'models': {}}
        for name, pth in sorted(ck.items()):
            pc = M.load_predict(pth, Xc, 'cpu')
            cohort_preds[gse][name] = pc
            res['cohorts'][gse]['models'][name] = {'k0': metr(ye[kept], pc[kept]),
                                                   'k50': k50_mae(ye, pc, kept, gse)}
            print(gse, name, res['cohorts'][gse]['models'][name]['k0'], flush=True)
    json.dump(res, open(os.path.join(V7B, 'w74_metrics.json'), 'w'), indent=1)
    print('wrote w74_metrics.json', flush=True)

if __name__ == '__main__':
    main()
