# %% v7b-v4: cfg-driven modes. cfg.json in maple-v7b-cfg dataset:
# {mode: smoke|probe|run, arm: pair|nopair, seed: 0, max_epoch: 6000, wall_min: 45}
# run mode = ONE (arm,seed) per kernel, 45min internal wall cap, incremental writes.
import os, sys, json, time, subprocess, re, csv, glob
import numpy as np

WORK='/kaggle/working'; MAPLE=os.path.join(WORK,'MAPLE')
IN=None; CFGD=None
for root,dirs,fs in os.walk('/kaggle/input'):
    if 'maple_arms.py' in fs: IN=root
    if 'cfg.json' in fs: CFGD=root
assert IN and CFGD, 'datasets missing'
cfg=json.load(open(os.path.join(CFGD,'cfg.json')))
MODE=cfg.get('mode','run'); ARM=cfg.get('arm','pair'); SEED=int(cfg.get('seed',0))
WALL=float(cfg.get('wall_min',45))*60; MAXE=int(cfg.get('max_epoch',6000))
PATIENCE=int(cfg.get('patience',100))
K0=time.time()
def log(*a): print(f'[{time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]',*a,flush=True)
notes={'cfg':cfg,'events':[],'deviations':[],'downloads':{}}
def dev(s): notes['deviations'].append(s); log('DEVIATION:',s)
def ev(k,v): notes['events'].append([k,v]); log(k,v)

subprocess.run(['git','clone','-q','https://github.com/Drizzle-Zhang/MAPLE.git',MAPLE],check=True)
subprocess.run(['git','-C',MAPLE,'checkout','-q','24bdbdda85f59e58752d817464fabca61eb50559'],check=True)
sys.path.insert(0,MAPLE); sys.path.insert(0,IN)
import torch
import maple_arms as M
import geo_parse as G
ev('env',{'torch':torch.__version__,'cuda':torch.cuda.is_available(),
          'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
try:
    import gdown
except ImportError:
    subprocess.run([sys.executable,'-m','pip','install','-q','gdown'],check=False)

NPZ=os.path.join(WORK,'epiAge_traindata.npz')
if not os.path.exists(NPZ) or os.path.getsize(NPZ)<1e9:
    t=time.time(); subprocess.run(['gdown','-q','1krIh0JC8ejN8gnQpJIHrkqnmINdc9Iyg','-O',NPZ],check=True)
    ev('npz_dl_s',round(time.time()-t,1))
ev('npz_bytes',os.path.getsize(NPZ))

t=time.time()
data=np.load(NPZ,allow_pickle=True); d=data['data'].item()
cpgs=np.asarray(data['cpgs']); np.save(os.path.join(WORK,'npz_cpgs.npy'),cpgs)
keys=json.load(open(os.path.join(IN,'npz_keys.json')))
sp=json.load(open(os.path.join(IN,'splits.json')))
isp=json.load(open(os.path.join(IN,'inner_split.json')))
ki={k:i for i,k in enumerate(keys)}; N=len(keys)
Xall=np.zeros((N,70110),dtype=np.float32); yall=np.zeros(N,dtype=np.float32)
for i,k in enumerate(keys):
    Xall[i]=d[k]['feature']; yall[i]=float(np.ravel(d[k]['target'])[0])
del d,data; import gc; gc.collect()
itr=np.array([ki[k] for k in isp['inner_train']]); iv=np.array([ki[k] for k in isp['inner_val']])
val=np.array([ki[k] for k in sp['val']])
ev('load_s',round(time.time()-t,1)); ev('shapes',{'itr':len(itr),'iv':len(iv),'val':len(val)})
assert len(itr)==7357 and len(iv)==806 and len(val)==2549

def metr(yt,yp):
    ae=np.abs(np.asarray(yt,float)-np.asarray(yp,float))
    return {'n':int(len(yt)),'mae':float(ae.mean()),'medae':float(np.median(ae)),
            'mse':float((np.asarray(yp)-np.asarray(yt)).mean()),
            'r':float(np.corrcoef(yt,yp)[0,1]) if np.std(yt)>0 and np.std(yp)>0 else None}

def write_val_preds(arm,seed,sub,preds,tag=''):
    f=os.path.join(WORK,f'preds_val_{arm}_{seed}{tag}.csv')
    with open(f,'w',newline='') as fo:
        w=csv.writer(fo); w.writerow(['key','split','seed','arm','true_age','pred_age'])
        w.writerows([sp['val'][i],'val',seed,f'{arm}_{sub}',float(yall[val[i]]),float(preds[i])] for i in range(len(val)))
    return f

# ============ SMOKE ============
if MODE=='smoke':
    ok=True
    for arm in ['pair','nopair']:
        meta,hist=M.train_maple(Xall[itr[:2000]],yall[itr[:2000]],None,Xall[iv],yall[iv],
                                arm,0,os.path.join(WORK,'smoke',arm),max_epoch=2,
                                device='cuda' if torch.cuda.is_available() else 'cpu')
        cp=meta['ckpt']; ok &= os.path.exists(cp)
        p=M.load_predict(cp,Xall[val[:256]],'cuda' if torch.cuda.is_available() else 'cpu')
        f=write_val_preds(arm,0,'smoke',np.concatenate([p,np.full(len(val)-256,np.nan)]),tag='_smoke')
        ok &= os.path.exists(f) and os.path.getsize(f)>1000
        ev('smoke_arm',{**meta,'predf':f})
    # external-eval code path on the bundled series-matrix stub
    try:
        stub=[os.path.join(r,'GSE55763_series_matrix.txt.gz') for r,_,fs in os.walk('/kaggle/input') if 'GSE55763_series_matrix.txt.gz' in fs]
        if stub:
            cols,ages,Xc,cov=G.cohort_from_matrix(stub[0],WORK)
            ev('smoke_ext_parse',{'rows':len(cols),'cpg_cov':int(cov),'ages':int(np.isfinite(ages).sum())})
        else:
            dev('series-matrix stub not in dataset')
    except Exception as e:
        dev(f'smoke ext eval failed: {e!r}'); ok=False
    # released-ckpt path
    try:
        arc=os.path.join(WORK,'ckpt_archive')
        subprocess.run(['gdown','-q','1cYjp4UqXEgM8QHV2p-qekoadW-37itH8','-O',arc],check=True)
        import zipfile,tarfile,shutil
        tgt=os.path.join(WORK,'Age_ckpt.pt'); found=False
        if zipfile.is_zipfile(arc):
            z=zipfile.ZipFile(arc)
            for nm in z.namelist():
                if nm.endswith('Age_ckpt.pt'):
                    with z.open(nm) as fi, open(tgt,'wb') as fo: shutil.copyfileobj(fi,fo)
                    found=True; break
        if not found:
            try:
                t=tarfile.open(arc)
                for m_ in t.getmembers():
                    if m_.name.endswith('Age_ckpt.pt'):
                        t.extract(m_,WORK); os.replace(os.path.join(WORK,m_.name),tgt); found=True; break
            except Exception: pass
        if not found: os.replace(arc,tgt)
        p=M.load_predict(tgt,Xall[val[:256]])
        ev('smoke_ckpt',{'found':os.path.exists(tgt),'pred_head':[round(float(x),2) for x in p[:4]]})
    except Exception as e:
        dev(f'ckpt path failed: {e!r}'); ok=False
    json.dump(notes,open(os.path.join(WORK,'notes_smoke.json'),'w'),default=str)
    ev('SMOKE_PASS' if ok else 'SMOKE_FAIL',os.listdir(WORK))
    sys.exit(0)

# ============ PROBE ============
if MODE=='probe':
    out={}
    for arm in ['pair','nopair']:
        t=time.time()
        meta,hist=M.train_maple(Xall[itr],yall[itr],None,Xall[iv],yall[iv],arm,0,
                                os.path.join(WORK,'probe',arm),max_epoch=30,
                                wall_limit_s=9*60)
        out[arm]={'wall':round(time.time()-t,1),'t_pair':meta['t_pair'],'t_sup':meta['t_sup'],
                  't_eval':meta['t_eval'],'stopped_epoch':meta['stopped_epoch'],
                  'epoch_s':hist['epoch_s'],'time_limited':meta['time_limited']}
        p=M.load_predict(meta['ckpt'],Xall[val])
        write_val_preds(arm,0,'clean',p,tag='_probe')
        out[arm]['val_probe']=metr(yall[val],p)
        ev('probe_arm',out[arm])
    json.dump({'probe':out,'notes':notes},open(os.path.join(WORK,'probe.json'),'w'),default=str)
    ev('PROBE_DONE',out)
    sys.exit(0)

# ============ RUN (one or more (arm,seed) jobs, sequential) ============
assert MODE=='run'
device='cuda' if torch.cuda.is_available() else 'cpu'
jobs=cfg.get('jobs') or [{'arm':ARM,'seed':SEED,'patience':PATIENCE,'wall_min':cfg.get('wall_min',45)}]
SESSION_WALL=float(cfg.get('session_wall_min',115))*60

for job in jobs:
    A=str(job['arm']); S=int(job['seed'])
    PAT=int(job.get('patience',PATIENCE)); W=float(job.get('wall_min',cfg.get('wall_min',45)))*60
    if time.time()-K0 > SESSION_WALL:
        dev(f'session wall exceeded; skipping job {A} s{S}'); continue
    out_dir=os.path.join(WORK,'run',A,f'seed{S}'); os.makedirs(out_dir,exist_ok=True)
    def on_ckpt(meta,A=A,S=S,out_dir=out_dir):
        p=M.load_predict(meta['ckpt'] if 'ckpt' in meta else
                         os.path.join(out_dir,f'best_{A}_seed{S}.pt'),Xall[val],device)
        f=write_val_preds(A,S,'clean',p)
        m=metr(yall[val],p)
        with open(os.path.join(WORK,f'log_{A}_{S}.jsonl'),'a') as fo:
            fo.write(json.dumps({'event':'ckpt','epoch':meta['best_epoch'],
                                 'val':m,'train_s':meta['train_s'],'time_limited':meta['time_limited']})+'\n')
        log('ckpt->val preds written:',f,m)
        return f
    try:
        meta,hist=M.train_maple(Xall[itr],yall[itr],None,Xall[iv],yall[iv],A,S,out_dir,
                                max_epoch=MAXE,wall_limit_s=W,ckpt_cb=on_ckpt,patience=PAT)
        ev('train_meta',meta)
        p=M.load_predict(meta['ckpt'],Xall[val],device)
        write_val_preds(A,S,'clean',p)
        final={'val':metr(yall[val],p)}
        json.dump({'meta':meta,'final':final},open(os.path.join(WORK,f'run_{A}_{S}.json'),'w'),default=str)
        ev('part1_done',{'arm':A,'seed':S,'epochs':meta['stopped_epoch'],'best':meta['best_epoch'],
                         **final['val'],'time_limited':meta['time_limited']})
    except Exception as e:
        dev(f'job {A} s{S} failed: {e!r}')

# External eval intentionally REMOVED from GPU kernels (Claude review):
# ckpts are already in out_dir -> kernel output; eval runs locally on CPU.
notes['external_eval']='deferred to local CPU eval against cached matrices'
json.dump(notes,open(os.path.join(WORK,'notes.json'),'w'),default=str)
ev('RUN_DONE',{'jobs':[f"{j['arm']}_{j['seed']}" for j in jobs],'wall_s':round(time.time()-K0,1)})
# slim outputs: drop multi-GB working artifacts not needed downstream
try:
    os.remove(NPZ)
except Exception: pass
try:
    import shutil; shutil.rmtree(MAPLE)
except Exception: pass
