# maple-v7b-w10: label-shift injection (P2).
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

cfg = json.load(open(find('cfg_w10.json')))
os.environ['W5_SESSION_WALL_S'] = '40000'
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
WORKER = find('w10_worker.py')

def spawn(jobs, outroot, gpu='0'):
    jf = os.path.join(WORK, f'jobs_{outroot}.json')
    json.dump({'jobs': jobs}, open(jf, 'w'))
    env_ = dict(os.environ); env_['CUDA_VISIBLE_DEVICES'] = str(gpu)
    log('spawn', outroot, 'gpu', gpu, 'jobs', [f"{j['arm']}_sh{j['shift']}_s{j['seed']}" for j in jobs])
    return subprocess.Popen([sys.executable, WORKER, jf, outroot, 'run'], env=env_)

jobs = cfg['jobs']
log('expanded jobs', [(j['arm'], j['shift'], j['seed']) for j in jobs])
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
