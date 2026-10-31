"""W9 P1 — nuisance-direction sensitivity. No training; local CPU.
Models: cp300 s0-4, dp300 s0-4 (w6_eval.load_models), ridge A1/A2 (linear reference).
Data: w6_<GSE>_<variant>_X.npy (kept samples, test-side imputation already applied by w6_eval.align_variant)
      for GSE87571 (n=300) and GSE210254 (n=263); held-out val rows of npz_X.npy for d_age.
Per sample i, variant pair (u,v) [u<v in raw,swan,bmiq,gmqn], Delta=x^v-x^u, dhat=Delta/||Delta||:
  a   yhat(x^v)-yhat(x^u)
  b_s [yhat(x^u + s*||Delta||*dhat) - yhat(x^u)] / (s*||Delta||),  s in {0.25,0.5,1.0}
  c   ||grad yhat(x^u)||_2
  d   grad yhat(x^u) . d_age,  d_age = normalised mean input-gradient of yhat over the held-out set
  e_s ||f(x^u + s*||Delta||*dhat) - f(x^u)|| / (s*||Delta||)   (f = encoder embedding)
Primary: R = mean_i|b_1.0| / mean_i|d|  (ratio of sample means) per cohort x pair x model.
Outputs: w9_sens_dir.csv (per-sample rows), w9_sens_dir_summary.json.
"""
import os, sys, json, itertools, time
import numpy as np, torch
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')   # working directory: pipeline inputs and outputs (see data/README.md)
MIP = os.path.dirname(V7B)
sys.path.insert(0, os.path.join(MIP, 'MAPLE')); sys.path[:0] = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), _d) for _d in ('03_models', '05_preprocessing_variants')]
import maple_arms as M
import w6_eval as W
from models.CT import ContrastiveEncoder
from models.FC import FCNet_H

torch.set_num_threads(os.cpu_count() or 4)
GSES = ['GSE87571', 'GSE210254']; VARS = ['raw', 'swan', 'bmiq', 'gmqn']
STEPS = [0.25, 0.5, 1.0]; NBOOT = 10000


def build(ckpt):
    enc = ContrastiveEncoder(feature_channel=70110, hidden_list=M.ENC_HID, h_dim=M.LATENT)
    pred = FCNet_H(feature_channel=M.LATENT, output_channel=1, hidden_list=M.DEC_HID, if_bn=False, if_dp=False)
    sd = torch.load(ckpt, map_location='cpu')
    enc.load_state_dict(sd['encoder_state_dict']); pred.load_state_dict(sd['predictor_state_dict'])
    enc.eval(); pred.eval()
    for p in list(enc.parameters()) + list(pred.parameters()): p.requires_grad_(False)
    return enc, pred


class Net:
    def __init__(self, kind, **kw):
        self.kind = kind
        if kind == 'nn': self.enc, self.pred = build(kw['ckpt'])
        else: self.w = torch.from_numpy(kw['w'].astype(np.float32)); self.b = float(kw['b'])
    def y(self, x): return (self.pred(self.enc(x)) * M.AGE_NORM).squeeze(-1) if self.kind == 'nn' else x @ self.w + self.b
    def f(self, x): return self.enc(x) if self.kind == 'nn' else None
    def grad(self, x):
        if self.kind == 'lin': return self.w.expand(len(x), -1).clone()
        x = x.clone().requires_grad_(True); self.y(x).sum().backward(); return x.grad.detach()


def chunked(fn, X, bs=100):
    return torch.cat([fn(X[i:i + bs]) for i in range(0, len(X), bs)])


def grads(net, X, bs=100):
    return torch.cat([net.grad(X[i:i + bs]) for i in range(0, len(X), bs)])


def main():
    t0 = time.time()
    ck = W.load_models(); ridge = W.load_ridge()
    models = {}
    for arm in ('cp300', 'dp300'):
        for s in range(5): models[f'{arm}_{s}'] = Net('nn', ckpt=ck[f'{arm}_{s}'])
    for k, (w, b) in ridge.items(): models[k] = Net('lin', w=w, b=b)
    keys = json.load(open(os.path.join(V7B, 'npz_keys.json'))); ki = {k: i for i, k in enumerate(keys)}
    val = np.array([ki[k] for k in json.load(open(os.path.join(V7B, 'splits.json')))['val']])
    Xval = torch.from_numpy(np.asarray(np.load(os.path.join(V7B, 'npz_X.npy'), mmap_mode='r')[np.sort(val)]))
    print('val', Xval.shape, flush=True)
    dage = {}
    for nm, net in models.items():
        g = grads(net, Xval).mean(0); dage[nm] = g / g.norm()
    print('d_age done', round(time.time() - t0), flush=True)
    rows = []
    for gse in GSES:
        Xs = {v: torch.from_numpy(np.load(os.path.join(V7B, f'w6_{gse}_{v}_X.npy'))) for v in VARS}
        n = len(Xs['raw'])
        for u, v in itertools.combinations(VARS, 2):
            Xu, Xv = Xs[u], Xs[v]; D = Xv - Xu; dn = D.norm(dim=1); Dh = D / dn[:, None]
            for nm, net in models.items():
                with torch.no_grad():
                    yu = chunked(net.y, Xu); yv = chunked(net.y, Xv); fu = chunked(net.f, Xu) if net.kind == 'nn' else None
                g = grads(net, Xu); gn = g.norm(dim=1); d = g @ dage[nm]
                rec = {'a': (yv - yu).numpy(), 'c': gn.numpy(), 'd': d.numpy(), 'dn': dn.numpy()}
                for s in STEPS:
                    t = s * dn
                    with torch.no_grad():
                        xt = Xu + t[:, None] * Dh
                        yt = chunked(net.y, xt)
                        rec[f'b_{s}'] = ((yt - yu) / t).numpy()
                        if net.kind == 'nn':
                            ft = chunked(net.f, xt); rec[f'e_{s}'] = ((ft - fu).norm(dim=1) / t).numpy()
                for i in range(n):
                    r = {'gse': gse, 'u': u, 'v': v, 'model': nm, 'i': i}
                    r.update({k: float(a[i]) for k, a in rec.items()}); rows.append(r)
            print(gse, u, v, 'done', round(time.time() - t0), flush=True)
    import pandas as pd
    df = pd.DataFrame(rows); df.to_csv(os.path.join(V7B, 'w9_sens_dir.csv'), index=False)
    summarise(df)


def ratio(df_m, col='b_1.0', den='d'):
    return np.abs(df_m[col].values).mean() / np.abs(df_m[den].values).mean()


def summarise(df):
    rng = np.random.default_rng(20261030)
    out = {'script': 'scripts/w9_sens_dir.py', 'primary': 'R = mean|b_1.0| / mean|d| (ratio of sample means)',
           'n_boot': NBOOT, 'cells': {}, 'seed_matched_cp_minus_dp': {}}
    cols = {'R_b1': ('b_1.0', 'd'), 'R_b0.5': ('b_0.5', 'd'), 'R_b0.25': ('b_0.25', 'd'),
            'R_a': ('a', 'd'), 'R_c': ('c', 'd'), 'E_e1_over_c': ('e_1.0', 'c')}
    for (gse, u, v), g in df.groupby(['gse', 'u', 'v']):
        n = g['i'].nunique(); idx = rng.integers(0, n, size=(NBOOT, n))
        piv = {nm: {c: gm.sort_values('i')[c].values for c in ('a', 'c', 'd', 'b_0.25', 'b_0.5', 'b_1.0', 'e_1.0', 'dn')
                    if c in gm.columns} for nm, gm in g.groupby('model')}
        def boot(nm, num, den):
            a = np.abs(piv[nm][num]); b = np.abs(piv[nm][den])
            return (a[idx].mean(1) / b[idx].mean(1))
        cell = f'{gse}|{u}|{v}'; out['cells'][cell] = {}
        for nm in piv:
            e = {'n': int(n), 'mean_dn': float(piv[nm]['dn'].mean())}
            for lab, (num, den) in cols.items():
                if num.startswith('e_') and nm in ('A1', 'A2'): continue
                pt = float(np.abs(piv[nm][num]).mean() / np.abs(piv[nm][den]).mean())
                bs = boot(nm, num, den); e[lab] = {'est': pt, 'ci': [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
            out['cells'][cell][nm] = e
        diffs = []
        out['seed_matched_cp_minus_dp'][cell] = {}
        for s in range(5):
            bc, bd = boot(f'cp300_{s}', 'b_1.0', 'd'), boot(f'dp300_{s}', 'b_1.0', 'd')
            pt = out['cells'][cell][f'cp300_{s}']['R_b1']['est'] - out['cells'][cell][f'dp300_{s}']['R_b1']['est']
            out['seed_matched_cp_minus_dp'][cell][f'seed{s}'] = {'est': pt, 'ci': [float(np.percentile(bc - bd, 2.5)), float(np.percentile(bc - bd, 97.5))]}
            diffs.append(bc - bd)
        md = np.mean(diffs, 0); pt = float(np.mean([out['seed_matched_cp_minus_dp'][cell][f'seed{s}']['est'] for s in range(5)]))
        out['seed_matched_cp_minus_dp'][cell]['mean_over_seeds'] = {'est': pt, 'ci': [float(np.percentile(md, 2.5)), float(np.percentile(md, 97.5))]}
    json.dump(out, open(os.path.join(V7B, 'w9_sens_dir_summary.json'), 'w'), indent=1)
    print('summary written')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summarise':
        import pandas as pd; summarise(pd.read_csv(os.path.join(V7B, 'w9_sens_dir.csv')))
    else:
        main()
