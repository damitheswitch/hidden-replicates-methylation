"""Wave-7 local CPU analyses (7.2 pair statistics, 7.3 embedding variance by project).
Needs: w7_labels.csv (from kaggle wave-7.1), dup_groups.csv, npz files, ckpts.
7.2: expected + simulated (1000 epochs, seed 0) fraction of pair-batch pairs
     where both samples share a GSE label, using the official sampler
     (perm1,perm2 = randperm(n)[:1500] each epoch).
7.3: for cp300 s0-4, dp300 s0-4, released: embeddings l over all train_clean
     rows; per-dim R^2 of GSE one-hot after regressing out age (cubic) + sex;
     mean and variance-weighted mean over dims; same on first 10 PCs of raw X.
Outputs: w7_pair_stats.json, w7_emb_var.csv, w7_labels_readme.json
"""
import os, sys, json, csv
import numpy as np
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models', '04_mechanism')]
import torch
import maple_arms as M
from models.CT import ContrastiveEncoder
from models.FC import FCNet_H

np.random.seed(0); torch.manual_seed(0)


LABELS_PATH = os.environ.get('W7_LABELS') or os.path.join(V7B, 'w7_labels.csv')
TAG = os.environ.get('W7_TAG', '')

def load_labels():
    lab = {}
    first = open(LABELS_PATH).readline()
    if 'cluster' in first:  # pseudo-batch labels (no confidence/is_seed cols)
        for r in csv.DictReader(open(LABELS_PATH)):
            lab[r['key']] = (f"pb{r['cluster']}", 1.0, False)
    else:
        for r in csv.DictReader(open(LABELS_PATH)):
            lab[r['key']] = (r['gse_label'], float(r['confidence']), r['is_seed'] == 'True')
    return lab


def pair_stats(y, lab_codes, n, seed=0, epochs=1000, bs=1500):
    """official pair sampler: two independent shuffled batches of bs."""
    exp = float(sum(c * (c - 1) for c in np.bincount(lab_codes) if c > 0)
                / (n * (n - 1)))
    g = torch.Generator(device='cpu'); g.manual_seed(seed)
    fr = []
    for e in range(epochs):
        i1 = torch.randperm(n, generator=g)[:bs].numpy()
        i2 = torch.randperm(n, generator=g)[:bs].numpy()
        fr.append(float((lab_codes[i1] == lab_codes[i2]).mean()))
    return {'expected': exp, 'sim_mean': float(np.mean(fr)), 'sim_sd': float(np.std(fr, ddof=1)),
            'sim_min': float(np.min(fr)), 'sim_max': float(np.max(fr)), 'epochs': epochs, 'bs': bs}


def r2_by_design(Z, D):
    """R^2 of each column of Z explained by design matrix D (with intercept)."""
    D1 = np.column_stack([np.ones(len(D)), D])
    beta, *_ = np.linalg.lstsq(D1, Z, rcond=None)
    resid = Z - D1 @ beta
    tss = ((Z - Z.mean(axis=0)) ** 2).sum(axis=0)
    rss = (resid ** 2).sum(axis=0)
    return 1 - rss / np.where(tss == 0, np.nan, tss), tss


def emb_variance(name, L, gse_codes, age, sex):
    # residualise embedding on age^3 + sex (design), then R^2 of GSE one-hot
    a3 = np.column_stack([age, age ** 2, age ** 3])
    sex_d = np.zeros((len(sex), 1)); sex_d[sex == 'M', 0] = 1
    D0 = np.column_stack([a3, sex_d])
    _, tss = r2_by_design(L, D0)
    beta, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(D0)), D0]), L, rcond=None)
    Lr = L - np.column_stack([np.ones(len(D0)), D0]) @ beta
    G = np.zeros((len(L), int(np.max(gse_codes)) + 1))
    for i, gcode in enumerate(gse_codes):
        G[i, gcode] = 1
    r2, _ = r2_by_design(Lr, G)
    var = Lr.var(axis=0)
    return {'model': name, 'mean_r2': float(np.nanmean(r2)),
            'varw_r2': float(np.nansum(r2 * var) / np.nansum(var))}


def main():
    lab = load_labels()
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json')))
    ki = {k: i for i, k in enumerate(keys)}
    sp = json.load(open(os.path.join(V7B, 'splits.json')))
    y = np.load(os.path.join(V7B, 'npz_y.npy')).astype(np.float64)
    sex_all = np.load(os.path.join(V7B, 'npz_sex.npy'), allow_pickle=True)
    Xall = np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')
    tci = np.array([ki[k] for k in sp['train_clean']])
    gses = sorted({v[0] for v in lab.values()})
    g2i = {g: i for i, g in enumerate(gses)}
    tc_lab = np.array([g2i.get(lab.get(k, ('?', 0, False))[0], -1) for k in sp['train_clean']])
    unlab = int((tc_lab < 0).sum())
    tc_lab_safe = tc_lab.copy(); tc_lab_safe[tc_lab_safe < 0] = max(g2i.values()) + 1
    print('train_clean rows:', len(tci), 'unlabelled:', unlab, 'n_gse:', len(gses), flush=True)

    # ---- 7.2 ----
    stats = pair_stats(y[tci], tc_lab_safe, len(tci))
    json.dump({'pair_stats_train_clean': stats, 'n_unlabelled': unlab,
               'labels': LABELS_PATH,
               'note': 'expected = sum_g C(n_g,2)/C(N,2) analytic; simulated = 1000 epochs official sampler'},
              open(os.path.join(V7B, f'w7_pair_stats{TAG}.json'), 'w'), indent=1)
    print('7.2', stats, flush=True)

    # ---- 7.3 ----
    Xt = np.ascontiguousarray(Xall[tci].astype(np.float32))
    yt, sx = y[tci], np.asarray(sex_all[tci]).astype(str)
    rows = []
    ckpts = {}
    for s, d in [(0, 'out_W1C'), (1, 'out_W1D')] + [(s, f'out_W5C_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'cp300', f'seed{s}', f'best_cp300_seed{s}.pt')
        if os.path.exists(p): ckpts[f'cp300_{s}'] = p
    for s, d in [(0, 'out_W1A'), (1, 'out_W1B')] + [(s, f'out_W5D_s{s}') for s in (2, 3, 4)]:
        p = os.path.join(V7B, d, 'run', 'dp300', f'seed{s}', f'best_dp300_seed{s}.pt')
        if os.path.exists(p): ckpts[f'dp300_{s}'] = p
    rp = os.path.join(MIP, 'MAPLE', 'checkpoints', 'Age_ckpt.pt')
    if os.path.exists(rp): ckpts['released'] = rp
    for name, p in sorted(ckpts.items()):
        enc = ContrastiveEncoder(feature_channel=70110, hidden_list=M.ENC_HID, h_dim=M.LATENT)
        sd = torch.load(p, map_location='cpu')
        enc.load_state_dict(sd['encoder_state_dict']); enc.eval()
        import w3_decoder_eval as W
        L = W.encode(enc, Xt)
        rows.append(emb_variance(name, L, tc_lab_safe, yt, sx))
        print('7.3', rows[-1], flush=True)
    # reference: first 10 PCs of raw X
    from sklearn.decomposition import PCA
    PC = PCA(n_components=10, svd_solver='randomized', random_state=0).fit_transform(Xt)
    rows.append({**emb_variance('rawX_pc10', PC, tc_lab_safe, yt, sx), 'model': 'rawX_pc10'})
    import pandas as pd
    pd.DataFrame(rows).to_csv(os.path.join(V7B, f'w7_emb_var{TAG}.csv'), index=False)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
