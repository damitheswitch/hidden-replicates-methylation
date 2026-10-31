"""v7b arms C/D: faithful replica of MAPLE_train.py::train_age using official classes.
Deviations required by spec: train on inner_train, early-stop/best-ckpt on inner_val
(NOT val_*); arm D skips the pairwise step only; explicit seeding (seeds 0-4).
Implementation notes (math identical to official DataLoader path, faster):
  - training batches drawn by torch.randperm(generator=seed) instead of DataLoader
    shuffle -> identical random-batch semantics; data preloaded to GPU once
    (no per-sample python collation; does not change the model or losses).
  - official evaluate_age() uses the FIRST batch of each shuffled loader
    (train loader bs=1500 -> 1500 samples; val loader bs=15000 -> all val rows).
    We replicate exactly: train eval on a fresh random 1500-subset,
    inner-val eval on all 806 rows.
Official recipe: bs 1500, lr 1e-4, enc 0.5x/pred 0.2x, huber delta 5/100,
age_norm 100, 1 pair step/epoch, 10 supervised full passes per val_interval(10),
best ckpt = min inner-val MAE (official gate: save only if mae<3), patience 100.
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
    """official-style single 'batch' eval: first n rows of a shuffled pass."""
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

def train_maple(Xtr, ytr, ktr, Xiv, yiv, arm, seed, out_dir,
                max_epoch=MAX_EPOCH, device=None, wall_limit_s=None,
                ckpt_cb=None, patience=PATIENCE):
    """ckpt_cb(meta_dict) called at every best-ckpt save -> incremental preds/logs.
    wall_limit_s: break out of epoch loop when exceeded -> meta['time_limited']=True.
    arms: pair | nopair | d1 (nopair + 1 extra supervised encoder-only step/epoch)
          | d1b (nopair + 1 extra step/epoch on aux absolute-age head) | dp300 (=nopair)
          | cp300 (=pair) | cp300dec (=pair; decoder-saving rerun arm)."""
    assert arm in ('pair','nopair','d1','d1b','dp300','cp300','cp300dec')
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
    opt_extra = aux_head = None
    if arm == 'd1':
        opt_extra = optim.Adam(encoder.parameters(), lr=LR)
    elif arm == 'd1b':
        aux_head = FCNet_H(feature_channel=LATENT, output_channel=1,
                           hidden_list=DEC_HID, if_bn=False, if_dp=False).to(device)
        opt_extra = optim.Adam(list(encoder.parameters())+list(aux_head.parameters()), lr=LR)
    Xg = torch.from_numpy(np.ascontiguousarray(Xtr)).to(device)
    yg = torch.from_numpy(np.ascontiguousarray(ytr.reshape(-1,1))).to(device)
    Xivg = torch.from_numpy(np.ascontiguousarray(Xiv)).to(device)
    n = len(Xg)
    g = torch.Generator(device=device); g.manual_seed(seed)
    best_mae, best_epoch = 100.0, 0
    pair_steps = sup_steps = extra_steps = 0
    time_limited = False
    t_pair = t_sup = t_eval = t_extra = 0.0
    hist = {'epoch':[], 'train_mae':[], 'val_mae':[], 'epoch_s':[]}
    ckpt_path = os.path.join(out_dir, f'best_{arm}_seed{seed}.pt')
    hist_path = os.path.join(out_dir, f'hist_{arm}_seed{seed}.json')
    t0=time.time(); t_ep=t0
    def batches(perm):
        for i in range(0, n, BS):   # drop_last=False like official
            yield perm[i:i+BS]
    def write_hist(extra=None):
        m = {'arm':arm,'seed':seed,'best_epoch':best_epoch,'best_mae':float(best_mae),
             'pair_steps':pair_steps,'sup_steps':sup_steps,'extra_steps':extra_steps,
             'patience':patience,
             'train_s':round(time.time()-t0,1),'t_pair':round(t_pair,1),
             't_sup':round(t_sup,1),'t_eval':round(t_eval,1),'t_extra':round(t_extra,1),
             'time_limited':time_limited,'stopped_epoch':epoch}
        if extra: m.update(extra)
        with open(hist_path,'w') as f:
            json.dump({'meta':m,'hist':hist},f)
        return m
    for epoch in range(1, max_epoch+1):
        encoder.train(); decoder.train(); predictor.train()
        if arm in ('pair','cp300','cp300dec'):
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
        if arm in ('d1','d1b'):
            tt=time.time()
            perm = torch.randperm(n, generator=g, device=device)
            idx = perm[:BS]
            f=Xg[idx]; t=yg[idx]/AGE_NORM
            if arm=='d1':
                predictor.requires_grad_(False)
                p=predictor(encoder(f)); loss=crit(p,t)
                opt_extra.zero_grad(); loss.backward(); opt_extra.step()
                predictor.requires_grad_(True)
            else:
                p=aux_head(encoder(f)); loss=crit(p,t)
                opt_extra.zero_grad(); loss.backward(); opt_extra.step()
            extra_steps+=1; t_extra+=time.time()-tt
        if epoch % VAL_INTERVAL == 0:
            tt=time.time()
            for _ in range(VAL_INTERVAL):           # 10 full supervised passes
                perm = torch.randperm(n, generator=g, device=device)
                for idx in batches(perm):
                    f=Xg[idx]; t=yg[idx]/AGE_NORM
                    p=predictor(encoder(f))
                    gl=crit(p,t)
                    opt_pred.zero_grad(); gl.backward(); opt_pred.step()
                    sup_steps+=1
            t_sup+=time.time()-tt; tt=time.time()
            tr_mae,_,_,_ = _eval_on(encoder,predictor,Xg,ytr,device,n=BS,gen=g)   # official: first train batch
            va_mae,_,_,_ = eval_full(encoder,predictor,Xivg,yiv,device)[:4]       # official: all val rows
            t_eval+=time.time()-tt
            hist['epoch'].append(epoch); hist['train_mae'].append(float(tr_mae)); hist['val_mae'].append(float(va_mae))
            hist['epoch_s'].append(round(time.time()-t_ep,2)); t_ep=time.time()
            print(f'[{arm} s{seed}] ep{epoch} valMAE={va_mae:.3f} best={best_mae:.3f} @{best_epoch} {time.time()-t0:.0f}s',flush=True)
            if va_mae < best_mae:
                best_mae=va_mae; best_epoch=epoch
                if best_mae < 3:
                    sd={'encoder_state_dict':encoder.state_dict(),
                        'predictor_state_dict':predictor.state_dict(),
                        'descriminator_state_dict':decoder.state_dict()}
                    if aux_head is not None: sd['aux_head_state_dict']=aux_head.state_dict()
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
    if not os.path.exists(ckpt_path):   # official: end-of-loop save if best never <3
        sd={'encoder_state_dict':encoder.state_dict(),
            'predictor_state_dict':predictor.state_dict(),
            'descriminator_state_dict':decoder.state_dict()}
        if aux_head is not None: sd['aux_head_state_dict']=aux_head.state_dict()
        torch.save(sd, ckpt_path)
    meta = write_hist({'ckpt':ckpt_path})
    return meta, hist

def load_predict(ckpt, X, device=None):
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    feature_size = X.shape[1]
    encoder = ContrastiveEncoder(feature_channel=feature_size, hidden_list=ENC_HID, h_dim=LATENT).to(device)
    predictor = FCNet_H(feature_channel=LATENT, output_channel=1, hidden_list=DEC_HID, if_bn=False, if_dp=False).to(device)
    sd = torch.load(ckpt, map_location=device)
    encoder.load_state_dict(sd['encoder_state_dict']); predictor.load_state_dict(sd['predictor_state_dict'])
    Xg = torch.from_numpy(np.ascontiguousarray(X)).to(device)
    _,_,_,_,preds = eval_full(encoder,predictor,Xg,np.zeros(len(X),dtype=np.float32),device)
    return preds
