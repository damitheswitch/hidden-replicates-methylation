"""Wave-3 CPU analysis (decoder-as-age-difference-estimator), model = cp300dec s0 ckpt.
D(l_x, l_a) = saved decoder applied to [l_x, l_a, l_x - l_a] exactly as in the
pairwise training step (ContrastiveDescriminator, 3*LATENT input), encoder and
decoder in eval mode; D output un-normalized by *AGE_NORM.

T1 external cohorts (current rule best_r<=0.995): for each target x,
   pred = mean_a [age_a + 100*D(l_x,l_a)] over wave-2 identical anchor draws
   (rng=default_rng(crc32(gse|k)), k in {5,10,20,50}, 200 reps, anchors drawn
   from kept, targets = kept minus anchors). Same checkpoint's predictor with
   offset and linear correction on the SAME anchors, plus k=0. MAE/MedAE with
   p2.5/p97.5 over reps.
T2 held-out val (n=2549): same procedure, anchors = random k from train_clean
   (8163; rng=default_rng(crc32('val'|k))), targets = all val rows, 200 reps.
T3 antisymmetry on held-out: 10,000 random pairs (i!=j),
   mean/sd of 100*(D(l_a,l_b)+D(l_b,l_a)) and pearson(100*D(l_a,l_b), age_a-age_b).
Writes wave3_decoder.json / wave3_decoder_table.txt.
"""
import os, sys, json, zlib
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models',)]
import torch
import maple_arms as M
from models.CT import ContrastiveEncoder, ContrastiveDescriminator
from models.FC import FCNet_H

OUT = os.path.join(V7B, 'cohorts_full')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
KS = [5, 10, 20, 50]
NREP = 200
CKPT = os.path.join(V7B, 'out_W3DEC', 'run', 'cp300dec', 'seed0', 'best_cp300dec_seed0.pt')
AGE_NORM = 100.0
if os.environ.get('W3_SMOKE'):            # plumbing-only smoke: tiny reps/subset
    NREP = 3
    GSES = ['GSE87571']


def metr(yt, yp):
    ae = np.abs(np.asarray(yt, float) - np.asarray(yp, float))
    return float(ae.mean()), float(np.median(ae))


def agg(rows):
    rows = np.asarray(rows)
    return {'mae_mean': float(rows[:, 0].mean()), 'mae_p2.5': float(np.percentile(rows[:, 0], 2.5)),
            'mae_p97.5': float(np.percentile(rows[:, 0], 97.5)),
            'medae_mean': float(rows[:, 1].mean()), 'medae_p2.5': float(np.percentile(rows[:, 1], 2.5)),
            'medae_p97.5': float(np.percentile(rows[:, 1], 97.5))}


def load_triplet(ckpt, feat=70110):
    encoder = ContrastiveEncoder(feature_channel=feat, hidden_list=M.ENC_HID, h_dim=M.LATENT)
    decoder = ContrastiveDescriminator(feature_channel=M.LATENT * 3, hidden_list=M.DEC_HID, h_dim=1)
    predictor = FCNet_H(feature_channel=M.LATENT, output_channel=1, hidden_list=M.DEC_HID,
                        if_bn=False, if_dp=False)
    sd = torch.load(ckpt, map_location='cpu')
    encoder.load_state_dict(sd['encoder_state_dict'])
    decoder.load_state_dict(sd['descriminator_state_dict'])
    predictor.load_state_dict(sd['predictor_state_dict'])
    encoder.eval(); decoder.eval(); predictor.eval()
    return encoder, decoder, predictor


@torch.no_grad()
def encode(encoder, X, chunk=4096):
    out = []
    for i in range(0, len(X), chunk):
        out.append(encoder(torch.from_numpy(np.ascontiguousarray(X[i:i + chunk]))).numpy())
    return np.concatenate(out).astype(np.float64)


@torch.no_grad()
def predict(predictor, L):
    return predictor(torch.from_numpy(L.astype(np.float32))).numpy().ravel() * AGE_NORM


@torch.no_grad()
def D_rows(decoder, Lx, La_row):
    """100*D(l_x, l_a) for every target row in Lx against one anchor row La_row (32,)."""
    n = len(Lx)
    e1 = torch.from_numpy(Lx.astype(np.float32))
    e2 = torch.from_numpy(np.broadcast_to(La_row.astype(np.float32), (n, len(La_row))).copy())
    return decoder(torch.concat([e1, e2, e1 - e2], dim=1)).numpy().ravel() * AGE_NORM


@torch.no_grad()
def D_pairs(decoder, La, Lb):
    """100*D(l_a, l_b) for paired rows La[i], Lb[i]."""
    e1 = torch.from_numpy(La.astype(np.float32)); e2 = torch.from_numpy(Lb.astype(np.float32))
    return decoder(torch.concat([e1, e2, e1 - e2], dim=1)).numpy().ravel() * AGE_NORM


def anchor_eval(ye, p, L, a, tidx, decoder):
    """anchors a (k,)/targets tidx (n,) are positions into ye/p/L."""
    d = float(np.mean(p[a] - ye[a]))
    off = metr(ye[tidx], p[tidx] - d)
    va = float(np.var(p[a]))
    if va > 0:
        b = float(np.cov(p[a], ye[a])[0, 1] / va); ic = float(ye[a].mean() - b * p[a].mean())
    else:
        b, ic = 1.0, float(np.mean(ye[a] - p[a]))
    lin = metr(ye[tidx], ic + b * p[tidx])
    pd_ = np.mean([ye[a[j]] + D_rows(decoder, L[tidx], L[a[j]]) for j in range(len(a))], axis=0)
    return off, lin, metr(ye[tidx], pd_)


def task1(encoder, decoder, predictor):
    res = {}
    for gse in GSES:
        z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]      # current rule over valid rows
        ye = z['ages'].astype(np.float64)[kept]
        Xf = np.load(os.path.join(OUT, f'{gse}_Xf.npy'), mmap_mode='r')[sim['valid']]
        Xc = np.ascontiguousarray(Xf[kept].astype(np.float32))
        L = encode(encoder, Xc)                        # latents for kept rows only
        p = predict(predictor, L)
        allpos = np.arange(len(kept))
        ent = {'k0': dict(zip(('n', 'mae', 'medae'), (int(len(kept)),) + metr(ye, p)))}
        for k in KS:
            rng = np.random.default_rng(zlib.crc32(f'{gse}|k{k}'.encode()) & 0x7fffffff)
            offs, lins, decs = [], [], []
            for rep in range(NREP):
                a = rng.choice(len(kept), size=k, replace=False)
                tidx = np.setdiff1d(allpos, a, assume_unique=False)
                off, lin, dec = anchor_eval(ye, p, L, a, tidx, decoder)
                offs.append(off); lins.append(lin); decs.append(dec)
            ent[f'k{k}_offset'] = agg(offs)
            ent[f'k{k}_decoder'] = agg(decs)
            if k >= 20:
                ent[f'k{k}_linear'] = agg(lins)
        res[gse] = {'n_kept': int(len(kept)), 'cp300dec': ent}
        print('T1', gse, 'kept', len(kept), 'k0 mae %.4f' % ent['k0']['mae'], flush=True)
    return res


def task2(encoder, decoder, predictor):
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    ki = {k: i for i, k in enumerate(keys)}
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
    Xall = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
    vidx = np.array([ki[k] for k in sp['val']])
    tcidx = np.array([ki[k] for k in sp['train_clean']])
    Xv = np.ascontiguousarray(Xall[vidx].astype(np.float32)); yv = y[vidx]
    Xt = np.ascontiguousarray(Xall[tcidx].astype(np.float32)); yt = y[tcidx]
    Lv = encode(encoder, Xv); Lt = encode(encoder, Xt)
    pv = predict(predictor, Lv); pt = predict(predictor, Lt)
    ent = {'k0': dict(zip(('n', 'mae', 'medae'), (int(len(yv)),) + metr(yv, pv)))}
    for k in KS:
        rng = np.random.default_rng(zlib.crc32(f'val|k{k}'.encode()) & 0x7fffffff)
        offs, lins, decs = [], [], []
        for rep in range(NREP):
            a = rng.choice(len(tcidx), size=k, replace=False)
            d = float(np.mean(pt[a] - yt[a]))
            va_ = float(np.var(pt[a]))
            if va_ > 0:
                b = float(np.cov(pt[a], yt[a])[0, 1] / va_); ic = float(yt[a].mean() - b * pt[a].mean())
            else:
                b, ic = 1.0, float(np.mean(yt[a] - pt[a]))
            off = metr(yv, pv - d)
            lin = metr(yv, ic + b * pv)
            pd_ = np.mean([yt[a[j]] + D_rows(decoder, Lv, Lt[a[j]]) for j in range(k)], axis=0)
            offs.append(off); lins.append(lin); decs.append(metr(yv, pd_))
        ent[f'k{k}_offset'] = agg(offs)
        ent[f'k{k}_decoder'] = agg(decs)
        if k >= 20:
            ent[f'k{k}_linear'] = agg(lins)
    print('T2 val', ent['k0'], flush=True)
    return {'val': {'n': int(len(yv)), 'cp300dec': ent}}, Lv, Lt, yv, yt


def task3(decoder, Lv, yv):
    rng = np.random.default_rng(zlib.crc32(b'val|antisym') & 0x7fffffff)
    i = rng.integers(0, len(yv), 10000); j = rng.integers(0, len(yv), 10000)
    eq = i == j
    while eq.any():
        j[eq] = rng.integers(0, len(yv), int(eq.sum())); eq = i == j
    d_ab = D_pairs(decoder, Lv[i], Lv[j])
    d_ba = D_pairs(decoder, Lv[j], Lv[i])
    s = d_ab + d_ba
    true_diff = yv[i] - yv[j]
    out = {'n_pairs': int(len(i)),
           'antisym_sum_mean': float(s.mean()), 'antisym_sum_sd': float(s.std(ddof=1)),
           'd_ab_mean': float(d_ab.mean()), 'd_ab_sd': float(d_ab.std(ddof=1)),
           'true_diff_mean': float(true_diff.mean()), 'true_diff_sd': float(true_diff.std(ddof=1)),
           'pearson_dab_vs_truediff': float(np.corrcoef(d_ab, true_diff)[0, 1])}
    print('T3', out, flush=True)
    return out


def lines_for(ent, model='cp300dec'):
    L = []
    k0 = ent['k0']
    L.append(f'{model:9s} 0  -       {k0["mae"]:.4f}                      {k0["medae"]:.4f}')
    for k in KS:
        for corr in ('offset', 'decoder', 'linear'):
            key = f'k{k}_{corr}'
            if key not in ent:
                continue
            e = ent[key]
            L.append(f'{model:9s} {k:<2d} {corr:7s} {e["mae_mean"]:.4f} [{e["mae_p2.5"]:.4f},{e["mae_p97.5"]:.4f}]'
                     f'  {e["medae_mean"]:.4f} [{e["medae_p2.5"]:.4f},{e["medae_p97.5"]:.4f}]')
    return L


def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else CKPT
    assert os.path.exists(ckpt), ckpt
    encoder, decoder, predictor = load_triplet(ckpt)
    res = task1(encoder, decoder, predictor)
    if os.environ.get('W3_SMOKE'):
        res['antisym'] = {'smoke': True}
        json.dump(res, open(os.path.join(V7B, 'wave3_decoder_smoke.json'), 'w'), indent=1)
        print('SMOKE DONE', flush=True)
        return
    t2, Lv, Lt, yv, yt = task2(encoder, decoder, predictor)
    res['val'] = t2['val']
    res['antisym'] = task3(decoder, Lv, yv)
    json.dump(res, open(os.path.join(V7B, 'wave3_decoder.json'), 'w'), indent=1)
    lines = []
    for gse in GSES:
        lines.append(f'### {gse}  kept={res[gse]["n_kept"]}')
        lines.append('model  k  corr    MAE mean [p2.5,p97.5]        MedAE mean [p2.5,p97.5]')
        lines += lines_for(res[gse]['cp300dec'])
        lines.append('')
    lines.append(f'### held-out val  n={res["val"]["n"]} (anchors=train_clean)')
    lines.append('model  k  corr    MAE mean [p2.5,p97.5]        MedAE mean [p2.5,p97.5]')
    lines += lines_for(res['val']['cp300dec'])
    a = res['antisym']
    lines += ['', f"antisym: n={a['n_pairs']}  sum mean={a['antisym_sum_mean']:+.4f} sd={a['antisym_sum_sd']:.4f}"
                  f"  pearson(D(a,b), age_a-age_b)={a['pearson_dab_vs_truediff']:.4f}"]
    open(os.path.join(V7B, 'wave3_decoder_table.txt'), 'w').write('\n'.join(lines))
    print('DONE -> wave3_decoder.json/.txt', flush=True)


if __name__ == '__main__':
    main()
