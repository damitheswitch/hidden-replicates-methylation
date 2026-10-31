"""Wave-7 training module. Extends w5_arms with GSE-conditioned pair partners:
  cpW (within): partner for batch sample i = uniform draw from OTHER train rows
    sharing i's GSE label; rows in singleton-GSEs contribute no pair (masked out
    of the pair loss).
  cpX (cross): partner = uniform draw from train rows with a different GSE label.
Everything else identical to cp300 (patience 300, decoder saved, official recipe).
Labels: integer array lab[i] (>=0); unlabelled rows lab<0 are treated as their
own singleton group (same-GSE partner impossible under cpW -> skipped).
Partner RNG: np.random.default_rng(seed*1000+epoch) per epoch — deterministic.
"""
import os, sys, json, time
import numpy as np
import torch, torch.nn as nn, torch.optim as optim

from models.CT import ContrastiveEncoder, ContrastiveDescriminator
from models.FC import FCNet_H
from utils.model_helper import ModelUtils, get_regularization
from utils.evaluate_helper import methylage_evaluate_score

ENC_HID = [1024,1024,512,512,256,256,64,64]
DEC_HID = [32,32,16,16]
LATENT = 32
BS = 1500; LR = 1e-4; AGE_NORM = 100.0; HUBER = 5.0
VAL_INTERVAL = 10; PATIENCE = 100; MAX_EPOCH = 6000

def set_seed(seed):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def _eval_on(encoder, predictor, Xg, y_np, device, n=None, gen=None):
    encoder.eval(); predictor.eval()
    idx = torch.randperm(len(Xg), generator=gen, device=device) if gen is not None else torch.arange(len(Xg),device=device)
    if n: idx = idx[:n]
    with torch.no_grad():
        p = predictor(encoder(Xg[idx])) * AGE_NORM
    tt = torch.from_numpy(y_np[idx.cpu().numpy()].reshape(-1,1).astype(np.float32)).to(device)
    mae, rmse, r, medae = methylage_evaluate_score(p.view(-1,1).cpu(), tt.cpu())
    return mae, rmse, r, medae

def eval_full(encoder, predictor, Xg, y_np, device, chunk=15000):
    encoder.eval(); predictor.eval()
    preds=[]
    with torch.no_grad():
        for i in range(0, len(Xg), chunk):
            preds.append((predictor(encoder(Xg[i:i+chunk]))*AGE_NORM).cpu().numpy().ravel())
    preds=np.concatenate(preds)
    t=torch.from_numpy(preds.reshape(-1,1)); tt=torch.from_numpy(y_np.reshape(-1,1).astype(np.float32))
    mae,rmse,r,medae = methylage_evaluate_score(t,tt)
    return mae,rmse,r,medae,preds

def _label_pools(lab, mode):
    """returns allowed partners per row: list of np arrays.
    cpW: same label, excl self (empty if singleton); cpX: different label."""
    n = len(lab)
    if mode == 'cpX':
        pools = [None] * n
        by = {}
        for i, l in enumerate(lab):
            by.setdefault(l, []).append(i)
        allidx = np.arange(n)
        for i, l in enumerate(lab):
            pools[i] = np.setdiff1d(allidx, np.asarray(by[l]), assume_unique=True)
        return pools
    # cpW
    by = {}
    for i, l in enumerate(lab):
        by.setdefault(l, []).append(i)
    return [np.setdiff1d(np.asarray(by[l]), np.array([i]), assume_unique=True)
            for i, l in enumerate(lab)]

def train_maple_w7(Xtr, ytr, ktr, Xiv, yiv, arm, seed, out_dir,
                   max_epoch=MAX_EPOCH, device=None, wall_limit_s=None,
                   ckpt_cb=None, patience=PATIENCE, hval=None, lab=None):
    """Identical to w5_arms.train_maple_w5 plus cpW/cpX arms.
    lab: per-train-row GSE code array (required for cpW/cpX)."""
    assert arm in ('pair','nopair','d1','d1b','dp300','cp300','cp300dec','cp_full','cpW','cpX','cpWpb','cpXpb')
    eff_arm = {'cpWpb': 'cpW', 'cpXpb': 'cpX'}.get(arm, arm)
    if eff_arm in ('cpW', 'cpX'):
        assert lab is not None and len(lab) == len(Xtr), 'lab required for cpW/cpX'
        pools = _label_pools(np.asarray(lab), eff_arm)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(out_dir, exist_ok=True)
    set_seed(seed)
    feature_size = Xtr.shape[1]
    encoder = ContrastiveEncoder(feature_channel=feature_size, hidden_list=ENC_HID, h_dim=LATENT).to(device)
    decoder = ContrastiveDescriminator(feature_channel=LATENT*3, hidden_list=DEC_HID, h_dim=1).to(device)
    predictor = FCNet_H(feature_channel=LATENT, output_channel=1, hidden_list=DEC_HID, if_bn=False, if_dp=False).to(device)
    crit = nn.HuberLoss(delta=HUBER/AGE_NORM)
    opt_contrast = optim.Adam([
        {'params': encoder.parameters(), 'lr': LR},
        {'params': decoder.parameters(), 'lr': LR}])
    opt_pred = optim.Adam([
        {'params': encoder.parameters(), 'lr': LR*0.5},
        {'params': predictor.parameters(), 'lr': LR*0.2}])
    Xg = torch.from_numpy(np.ascontiguousarray(Xtr)).to(device)
    yg = torch.from_numpy(np.ascontiguousarray(ytr.reshape(-1,1))).to(device)
    Xivg = torch.from_numpy(np.ascontiguousarray(Xiv)).to(device)
    Xhg = yhg = None
    if hval is not None:
        Xhg = torch.from_numpy(np.ascontiguousarray(hval[0])).to(device)
        yhg = np.asarray(hval[1], dtype=np.float32)
    n = len(Xg)
    g = torch.Generator(device=device); g.manual_seed(seed)
    best_mae, best_epoch = 100.0, 0
    pair_steps = sup_steps = extra_steps = 0
    time_limited = False
    t_pair = t_sup = t_eval = t_extra = 0.0
    same_gse_frac = 0.0; pair_batches = 0
    hist = {'epoch':[], 'train_mae':[], 'val_mae':[], 'hval_mae':[], 'epoch_s':[]}
    ckpt_path = os.path.join(out_dir, f'best_{arm}_seed{seed}.pt')
    hist_path = os.path.join(out_dir, f'hist_{arm}_seed{seed}.json')
    t0=time.time(); t_ep=t0
    def batches(perm):
        for i in range(0, n, BS):
            yield perm[i:i+BS]
    def write_hist(extra=None):
        m = {'arm':arm,'seed':seed,'best_epoch':best_epoch,'best_mae':float(best_mae),
             'pair_steps':pair_steps,'sup_steps':sup_steps,'extra_steps':extra_steps,
             'patience':patience,
             'train_s':round(time.time()-t0,1),'t_pair':round(t_pair,1),
             't_sup':round(t_sup,1),'t_eval':round(t_eval,1),'t_extra':round(t_extra,1),
             'time_limited':time_limited,'stopped_epoch':epoch,
             'same_gse_frac': same_gse_frac / max(1, pair_batches)}
        if extra: m.update(extra)
        with open(hist_path,'w') as f:
            json.dump({'meta':m,'hist':hist},f)
        return m
    for epoch in range(1, max_epoch+1):
        encoder.train(); decoder.train(); predictor.train()
        if arm in ('pair','cp300','cp300dec','cp_full'):
            tt=time.time()
            perm1 = torch.randperm(n, generator=g, device=device)
            perm2 = torch.randperm(n, generator=g, device=device)
            idx1 = perm1[:BS]; idx2 = perm2[:BS]
            f=Xg[idx1]; f2=Xg[idx2]; t=yg[idx1]/AGE_NORM; t2=yg[idx2]/AGE_NORM
            e1=encoder(f); e2=encoder(f2)
            cat=torch.concat([e1,e2,e1-e2],dim=1)
            pred=decoder(cat); loss=crit(pred,(t-t2))
            opt_contrast.zero_grad(); loss.backward(); opt_contrast.step()
            pair_steps+=1; t_pair+=time.time()-tt
        elif eff_arm in ('cpW','cpX'):
            tt=time.time()
            perm1 = torch.randperm(n, generator=g, device=device)
            idx1 = perm1[:min(BS,n)]
            rngp = np.random.default_rng(seed * 1000 + epoch)
            i1 = idx1.cpu().numpy()
            i2 = np.empty(len(i1), dtype=np.int64); ok = np.ones(len(i1), bool)
            for jj, ii in enumerate(i1):
                pool = pools[ii]
                if len(pool) == 0:
                    ok[jj] = False; i2[jj] = ii
                else:
                    i2[jj] = pool[rngp.integers(len(pool))]
            same_gse_frac += float((np.asarray(lab)[i1] == np.asarray(lab)[i2]).mean())
            pair_batches += 1
            i1 = i1[ok]; i2 = i2[ok]
            if len(i1):
                idx1 = torch.from_numpy(i1).to(device); idx2 = torch.from_numpy(i2).to(device)
                f=Xg[idx1]; f2=Xg[idx2]; t=yg[idx1]/AGE_NORM; t2=yg[idx2]/AGE_NORM
                e1=encoder(f); e2=encoder(f2)
                cat=torch.concat([e1,e2,e1-e2],dim=1)
                pred=decoder(cat); loss=crit(pred,(t-t2))
                opt_contrast.zero_grad(); loss.backward(); opt_contrast.step()
            pair_steps+=1; t_pair+=time.time()-tt
        if epoch % VAL_INTERVAL == 0:
            tt=time.time()
            for _ in range(VAL_INTERVAL):
                perm = torch.randperm(n, generator=g, device=device)
                for idx in batches(perm):
                    f=Xg[idx]; t=yg[idx]/AGE_NORM
                    p=predictor(encoder(f))
                    gl=crit(p,t)
                    opt_pred.zero_grad(); gl.backward(); opt_pred.step()
                    sup_steps+=1
            t_sup+=time.time()-tt; tt=time.time()
            tr_mae,_,_,_ = _eval_on(encoder,predictor,Xg,ytr,device,n=BS,gen=g)
            va_mae,_,_,_ = eval_full(encoder,predictor,Xivg,yiv,device)[:4]
            hv = float('nan')
            if Xhg is not None:
                hv = eval_full(encoder,predictor,Xhg,yhg,device)[0]
            t_eval+=time.time()-tt
            hist['epoch'].append(epoch); hist['train_mae'].append(float(tr_mae)); hist['val_mae'].append(float(va_mae))
            hist['hval_mae'].append(float(hv))
            hist['epoch_s'].append(round(time.time()-t_ep,2)); t_ep=time.time()
            print(f'[{arm} s{seed}] ep{epoch} valMAE={va_mae:.3f} hvalMAE={hv:.3f} best={best_mae:.3f} @{best_epoch} {time.time()-t0:.0f}s',flush=True)
            if va_mae < best_mae:
                best_mae=va_mae; best_epoch=epoch
                if best_mae < 3:
                    sd={'encoder_state_dict':encoder.state_dict(),
                        'predictor_state_dict':predictor.state_dict(),
                        'descriminator_state_dict':decoder.state_dict()}
                    torch.save(sd, ckpt_path)
                    if ckpt_cb:
                        ckpt_cb(write_hist({'event':'best_ckpt'}))
                else:
                    write_hist()
            if epoch - best_epoch >= patience:
                break
        if wall_limit_s and time.time()-t0 > wall_limit_s:
            time_limited=True
            print(f'[{arm} s{seed}] WALL LIMIT at ep{epoch} {time.time()-t0:.0f}s',flush=True)
            break
    if not os.path.exists(ckpt_path):
        sd={'encoder_state_dict':encoder.state_dict(),
            'predictor_state_dict':predictor.state_dict(),
            'descriminator_state_dict':decoder.state_dict()}
        torch.save(sd, ckpt_path)
    meta = write_hist({'ckpt':ckpt_path})
    return meta, hist
