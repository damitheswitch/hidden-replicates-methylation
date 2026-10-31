# maple-v7b-w78 parent: waves 7.4/7.5/8 GPU runs.
# cfg_w78.json: {mode:'run', jobs:[...]}; jobs with 'fold':true trigger fold
# computation here (w7_labels.csv + dup_groups.csv, union-find merge,
# GroupKFold(5) sorted by group size, GroupShuffleSplit 10% seed 0) and the
# parent's job list is EXPANDED into concrete tr_idx/iv_idx jobs.
import os, sys, json, time, subprocess
import numpy as np

WORK = '/kaggle/working'; MAPLE = os.path.join(WORK, 'MAPLE'); K0 = time.time()
def log(*a): print(f'[w78 {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)
def find(name):
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs: return os.path.join(root, name)
    raise FileNotFoundError(name)

cfg = json.load(open(find('cfg_w78.json')))
subprocess.run(['git', 'clone', '-q', 'https://github.com/Drizzle-Zhang/MAPLE.git', MAPLE], check=True)
subprocess.run(['git', '-C', MAPLE, 'checkout', '-q', '24bdbdda85f59e58752d817464fabca61eb50559'], check=True)
sys.path.insert(0, MAPLE)
import torch
try:
    import gdown
except ImportError:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown']); import gdown
NPZ = os.path.join(WORK, 'epiAge_traindata.npz')
if not os.path.exists(NPZ) or os.path.getsize(NPZ) < 1e9:
    t = time.time(); subprocess.run(['gdown', '-q', '1krIh0JC8ejN8gnQpJIHrkqnmINdc9Iyg', '-O', NPZ], check=True)
    log('npz_dl_s', round(time.time() - t, 1))
env = {'torch': torch.__version__, 'ndev': torch.cuda.device_count(),
       'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
log('env', env)
WORKER = find('w78_worker.py')

def expand_folds(jobs):
    """jobs with fold:true expand into per-fold tr_idx/iv_idx jobs."""
    import csv
    keys = json.load(open(find('npz_keys.json')))
    # label file for the fold grouping: job 'labels' overrides (pb fallback
    # uses cluster ids as stand-in batches); column auto-detected.
    labfile = next((j.get('labels') for j in jobs if j.get('labels')), 'w7_labels.csv')
    lab = {}
    hdr = open(find(labfile)).readline()
    col = 'cluster' if 'cluster' in hdr else 'gse_label'
    for r in csv.DictReader(open(find(labfile))):
        lab[r['key']] = r[col]
    dup = {}
    for r in csv.DictReader(open(find('dup_groups.csv'))):
        dup[r['key']] = int(r['group_id'])
    g2i = {g: i for i, g in enumerate(sorted(set(lab.values()) | {'?'}))}
    # union-find: merge GSE label groups with dup groups
    par = {}
    def findp(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def union(a, b):
        ra, rb = findp(a), findp(b)
        if ra != rb: par[rb] = ra
    for k in keys:
        g = lab.get(k, '?')
        union(('g', g), ('d', dup.get(k, -1)))
    roots = [findp(('g', lab.get(k, '?'))) for k in keys]
    r2i = {r: i for i, r in enumerate(set(roots))}
    groups = np.array([r2i[r] for r in roots], dtype=int)
    log('merged_groups', len(np.unique(groups)),
        'top_sizes', sorted(np.bincount(groups), reverse=True)[:8])
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit
    gkf = GroupKFold(n_splits=5)         # internally sorts groups by size
    fold_map = {}
    for f, (_, te) in enumerate(gkf.split(np.zeros((len(keys), 1)), groups=groups)):
        fold_map[f] = te
    out = []
    for job in jobs:
        if not job.get('fold'):
            out.append(job); continue
        for f in range(5):
            test = fold_map[f]
            tr = np.setdiff1d(np.arange(len(keys)), test, assume_unique=True)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=0)
            tri, ivi = next(gss.split(tr, groups=groups[tr]))
            j2 = dict(job)
            j2['tr_idx'] = tr[tri].tolist(); j2['iv_idx'] = tr[ivi].tolist()
            j2['test_idx'] = test.tolist()
            j2['arm'] = f"{job['arm']}_f{f}"
            j2.pop('fold', None)
            out.append(j2)
    return out, fold_map

def spawn(jobs, outroot, gpu='0'):
    jf = os.path.join(WORK, f'jobs_{outroot}.json')
    json.dump({'jobs': jobs}, open(jf, 'w'))
    env_ = dict(os.environ); env_['CUDA_VISIBLE_DEVICES'] = str(gpu)
    log('spawn', outroot, 'gpu', gpu, 'jobs', [f"{j['arm']}_s{j['seed']}" for j in jobs])
    return subprocess.Popen([sys.executable, WORKER, jf, outroot, 'run'], env=env_)

jobs, fold_assign = expand_folds(cfg['jobs'])
log('expanded jobs', [(j['arm'], j['seed']) for j in jobs])
ndev = env['ndev']
if ndev >= 2 and len(jobs) > 1:
    half = (len(jobs) + 1) // 2
    procs = [spawn(jobs[:half], 'part0', '0'), spawn(jobs[half:], 'part1', '1')]
    for p in procs: p.wait()
else:
    spawn(jobs, 'seq', '0').wait()
try: os.remove(NPZ)
except Exception: pass
import shutil; shutil.rmtree(MAPLE, ignore_errors=True)
log('RUN_DONE')
