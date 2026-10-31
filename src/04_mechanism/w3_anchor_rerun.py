"""Wave-3 CPU task 3a: rerun wave-2 k=50 anchor-offset rows on mean-imputed
cohorts (cohorts_mi preds + recomputed sims, current rule). Same protocol as
w2_analysis.task1: rng=default_rng(crc32(gse|k)), 200 reps, anchors from kept,
targets = kept minus anchors. Models = the 9 task models + pair/nopair ens.
Writes wave3_anchor_mi.json and wave3_anchor_mi_table.txt (new vs old k50).
Also reruns the cp300dec decoder rows (w3_decoder_eval task1) on the new
matrices -> wave3_decoder_mi.json / _table.txt (all k: offset+decoder,
linear at k>=20).
"""
import os, sys, json, zlib
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('04_mechanism',)]

OUT = os.path.join(V7B, 'cohorts_mi')
GSES = ['GSE55763', 'GSE87571', 'GSE210254', 'GSE72680', 'GSE40279']
MODELS = ['A1', 'A2', 'released', 'cp300_0', 'cp300_1', 'dp300_0', 'dp300_1',
          'cp300_ens', 'dp300_ens', 'pair_ens', 'nopair_ens']
NREP = 200


def metr(yt, yp):
    ae = np.abs(np.asarray(yt, float) - np.asarray(yp, float))
    return float(ae.mean()), float(np.median(ae))


def agg(rows):
    rows = np.asarray(rows)
    return {'mae_mean': float(rows[:, 0].mean()),
            'mae_p2.5': float(np.percentile(rows[:, 0], 2.5)),
            'mae_p97.5': float(np.percentile(rows[:, 0], 97.5)),
            'medae_mean': float(rows[:, 1].mean()),
            'medae_p2.5': float(np.percentile(rows[:, 1], 2.5)),
            'medae_p97.5': float(np.percentile(rows[:, 1], 97.5))}


def anchor_k50():
    res = {}
    for gse in GSES:
        z = dict(np.load(os.path.join(OUT, f'{gse}_preds.npz'), allow_pickle=True))
        sim = np.load(os.path.join(OUT, f'{gse}_sim.npz'), allow_pickle=True)
        kept = np.where(sim['best_r'] <= 0.995)[0]
        ye = z['ages'].astype(np.float64)
        res[gse] = {'n_kept': int(len(kept)), 'models': {}}
        for mn in MODELS:
            if mn not in z:
                print('  skip', gse, mn); continue
            p = z[mn].astype(np.float64)
            rng = np.random.default_rng(zlib.crc32(f'{gse}|k50'.encode()) & 0x7fffffff)
            offs = []
            for rep in range(NREP):
                a = rng.choice(len(kept), size=50, replace=False)
                aidx = kept[a]
                non = np.setdiff1d(kept, aidx, assume_unique=False)
                d = float(np.mean(p[aidx] - ye[aidx]))
                offs.append(metr(ye[non], p[non] - d))
            res[gse]['models'][mn] = agg(offs)
        print('k50', gse, 'kept', len(kept), flush=True)
    json.dump(res, open(os.path.join(V7B, 'wave3_anchor_mi.json'), 'w'), indent=1)

    if not os.path.exists(os.path.join(V7B, 'wave2_anchor.json')):   # zero-fill-era run is not part of this release
        print('wave2_anchor.json not available; skipping old-vs-new table', flush=True); return
    old = json.load(open(os.path.join(V7B, 'wave2_anchor.json')))
    lines = ['cohort     model        n      MAE new/old [p2.5,p97.5 new]              MedAE new/old']
    for gse in GSES:
        for mn in MODELS:
            if mn not in res[gse]['models']: continue
            nw = res[gse]['models'][mn]
            ol = old[gse]['models'].get(mn, {}).get('k50_offset')
            if ol is None:
                lines.append(f'{gse:10s} {mn:11s} {res[gse]["n_kept"]:5d}  '
                             f'{nw["mae_mean"]:6.4f}/  n/a   '
                             f'[{nw["mae_p2.5"]:6.4f},{nw["mae_p97.5"]:6.4f}]   '
                             f'{nw["medae_mean"]:6.4f}/  n/a')
                continue
            lines.append(f'{gse:10s} {mn:11s} {res[gse]["n_kept"]:5d}  '
                         f'{nw["mae_mean"]:6.4f}/{ol["mae_mean"]:6.4f} '
                         f'[{nw["mae_p2.5"]:6.4f},{nw["mae_p97.5"]:6.4f}]   '
                         f'{nw["medae_mean"]:6.4f}/{ol["medae_mean"]:6.4f}')
    open(os.path.join(V7B, 'wave3_anchor_mi_table.txt'), 'w').write('\n'.join(lines))
    print('DONE -> wave3_anchor_mi.json/_table.txt', flush=True)


def decoder_rerun():
    import w3_decoder_eval as W
    W.OUT = OUT
    encoder, decoder, predictor = W.load_triplet(W.CKPT)
    res = W.task1(encoder, decoder, predictor)
    json.dump(res, open(os.path.join(V7B, 'wave3_decoder_mi.json'), 'w'), indent=1)
    if not os.path.exists(os.path.join(V7B, 'wave3_decoder.json')):   # zero-fill-era run is not part of this release
        print('wave3_decoder.json not available; skipping old-vs-new table', flush=True); return
    old = json.load(open(os.path.join(V7B, 'wave3_decoder.json')))
    lines = []
    for gse in GSES:
        lines.append(f'### {gse}  kept={res[gse]["n_kept"]} (old kept={old[gse]["n_kept"]})')
        lines.append('k   corr    MAE mean [p2.5,p97.5] new | old            MedAE mean new | old')
        for corr in ('offset', 'decoder', 'linear'):
            key = f'k50_{corr}'
            nw = res[gse]['cp300dec'].get(key); ol = old[gse]['cp300dec'].get(key)
            if nw and ol:
                lines.append(f'50  {corr:7s} {nw["mae_mean"]:.4f} [{nw["mae_p2.5"]:.4f},{nw["mae_p97.5"]:.4f}]'
                             f' | {ol["mae_mean"]:.4f}   {nw["medae_mean"]:.4f} | {ol["medae_mean"]:.4f}')
        lines.append('')
    open(os.path.join(V7B, 'wave3_decoder_mi_table.txt'), 'w').write('\n'.join(lines))
    print('DONE -> wave3_decoder_mi.json/_table.txt', flush=True)


if __name__ == '__main__':
    which = sys.argv[1:] or ['anchor', 'decoder']
    if 'anchor' in which:
        anchor_k50()
    if 'decoder' in which:
        decoder_rerun()
