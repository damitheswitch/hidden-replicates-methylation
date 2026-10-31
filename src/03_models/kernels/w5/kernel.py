# maple-v7b-w5 parent orchestrator.
# cfg.json (maple-v7b-w5cfg dataset):
#   {mode: 'gate'|'run', jobs: [...], parallel: true, session_wall_s: 10000}
# gate mode: env probe -> optional dual-GPU smoke -> G2 retrain check -> gate.json
# run mode:  dispatch cfg jobs to 1 worker proc (sequential) or 2 procs (1/GPU,
#            CUDA_VISIBLE_DEVICES=0/1) when device_count>=2 and gate parallel_ok.
import os, sys, json, time, subprocess
import numpy as np

WORK = '/kaggle/working'; MAPLE = os.path.join(WORK, 'MAPLE')
LOCAL = os.environ.get('W5_LOCAL')
if LOCAL:
    WORK = os.path.join(LOCAL, 'out_W5LOCAL'); os.makedirs(WORK, exist_ok=True)
    MAPLE = os.environ.get('W5_MAPLE', MAPLE)
K0 = time.time()
def log(*a):
    print(f'[w5 {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)

def find(name):
    env = os.environ.get('W5_' + name.upper().replace('.', '_'))
    if env and os.path.exists(env):
        return env
    if LOCAL:
        for p in (os.path.join(LOCAL, name), os.path.join(LOCAL, 'scripts', name),
                  os.path.join(LOCAL, 'kaggle_w5cfg', name)):
            if os.path.exists(p): return p
        raise FileNotFoundError(name)
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs:
            return os.path.join(root, name)
    raise FileNotFoundError(name)

cfg = json.load(open(find('cfg.json')))
MODE = cfg.get('mode', 'gate')
WORKER = find('w5_worker.py')

# MAPLE clone (Kaggle only; locally use existing checkout at 24bdbdd)
if not LOCAL:
    subprocess.run(['git', 'clone', '-q', 'https://github.com/Drizzle-Zhang/MAPLE.git', MAPLE], check=True)
    subprocess.run(['git', '-C', MAPLE, 'checkout', '-q', '24bdbdda85f59e58752d817464fabca61eb50559'], check=True)

sys.path.insert(0, MAPLE)
import torch

NPZ = os.path.join(WORK, 'epiAge_traindata.npz')
if not LOCAL:
    try:
        import gdown
    except ImportError:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'])
        import gdown
    if not os.path.exists(NPZ) or os.path.getsize(NPZ) < 1e9:
        t = time.time()
        subprocess.run(['gdown', '-q', '1krIh0JC8ejN8gnQpJIHrkqnmINdc9Iyg', '-O', NPZ], check=True)
        log('npz_dl_s', round(time.time() - t, 1))

env = {'torch': torch.__version__, 'cuda': torch.cuda.is_available(),
       'ndev': torch.cuda.device_count(),
       'gpus': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
log('env', env)

def slim():
    try:
        os.remove(NPZ)
    except Exception:
        pass
    try:
        import shutil
        shutil.rmtree(MAPLE)
    except Exception:
        pass
    try:
        import shutil
        for d in os.listdir(WORK):
            if d.startswith('smoke_') and os.path.isdir(os.path.join(WORK, d)):
                shutil.rmtree(os.path.join(WORK, d))
    except Exception:
        pass


def spawn(jobs, outroot, mode='run', gpu='0', extra_env=None):
    jf = os.path.join(WORK, f'jobs_{outroot}.json')
    json.dump({'jobs': jobs}, open(jf, 'w'))
    env_ = dict(os.environ); env_['CUDA_VISIBLE_DEVICES'] = str(gpu)
    if extra_env: env_.update(extra_env)
    log('spawn', outroot, 'gpu', gpu, 'jobs', [f"{j['arm']}_s{j['seed']}" for j in jobs], 'mode', mode)
    return subprocess.Popen([sys.executable, WORKER, jf, outroot, mode], env=env_)

gate = {'env': env, 'parallel_ok': False, 'g2': None, 'pass': False, 'notes': []}

if MODE == 'gate':
    ndev = env['ndev']
    # ---- dual-GPU smoke (Part 1 rule) ----
    if ndev >= 2:
        p0 = spawn([{'arm': 'cp300', 'seed': 77}], 'smk0', 'smoke', gpu='0')
        p1 = spawn([{'arm': 'cp300', 'seed': 77}], 'smk1', 'smoke', gpu='1')
        t0 = time.time(); both = p0.poll() is None and p1.poll() is None
        p0.wait(); p1.wait()
        concurrent = both and (time.time() - t0) < 600
        r0 = json.load(open(os.path.join(WORK, 'smoke_0_77.json')))
        r1 = json.load(open(os.path.join(WORK, 'smoke_1_77.json')))
        ps = spawn([{'arm': 'cp300', 'seed': 77}], 'smkS', 'smoke', gpu='0'); ps.wait()
        rs = json.load(open(os.path.join(WORK, 'smoke_0_77.json')))
        d1 = abs(r0['ival_mae'] - r1['ival_mae'])
        d2 = abs(r1['ival_mae'] - rs['ival_mae'])
        gate['smoke'] = {'concurrent': bool(concurrent), 'gpu0': r0['ival_mae'],
                         'gpu1': r1['ival_mae'], 'single': rs['ival_mae'],
                         'd_gpu0_gpu1': d1, 'd_gpu1_single': d2}
        gate['parallel_ok'] = bool(concurrent and d1 < 1e-4 and d2 < 1e-4)
        log('smoke', gate['smoke'], 'parallel_ok', gate['parallel_ok'])
    else:
        gate['notes'].append('single-GPU session (ndev=%d); sequential runs' % ndev)
    # ---- G2: retrain cp300 s0 + dp300 s0, 20 epochs, vs W1 hists ----
    refc = json.load(open(find('hist_cp300_seed0.json')))
    refd = json.load(open(find('hist_dp300_seed0.json')))
    p = spawn([{'arm': 'cp300', 'seed': 0, 'max_epoch': 20, 'patience': 300, 'wall_min': 30},
               {'arm': 'dp300', 'seed': 0, 'max_epoch': 20, 'patience': 300, 'wall_min': 30}],
              'g2', 'run', gpu='0')
    p.wait()
    g2 = []
    ok = True
    for arm, ref in (('cp300', refc), ('dp300', refd)):
        h = json.load(open(os.path.join(WORK, 'g2', 'run', arm, 'seed0', f'hist_{arm}_seed0.json')))
        for e, v in zip(h['hist']['epoch'], h['hist']['val_mae']):
            if e in ref['hist']['epoch']:
                rv = ref['hist']['val_mae'][ref['hist']['epoch'].index(e)]
                g2.append({'arm': arm, 'epoch': e, 'new': v, 'ref': rv, 'diff': abs(v - rv)})
                ok &= abs(v - rv) <= 1e-4
    gate['g2'] = g2; gate['pass'] = ok
    log('G2', g2, 'pass', ok)
    json.dump(gate, open(os.path.join(WORK, 'gate.json'), 'w'), indent=1)
    log('GATE_DONE pass=', ok)
    slim()
    sys.exit(0)

assert MODE == 'run'
jobs = cfg['jobs']
gj = os.path.join(WORK, 'gate.json')
parallel_ok = False
if os.path.exists(gj):
    parallel_ok = json.load(open(gj)).get('parallel_ok', False)
parallel_ok = parallel_ok or bool(cfg.get('parallel_assume'))
ndev = env['ndev']
if ndev >= 2 and parallel_ok and len(jobs) > 1:
    half = (len(jobs) + 1) // 2
    procs = [spawn(jobs[:half], 'part0', 'run', gpu='0'),
             spawn(jobs[half:], 'part1', 'run', gpu='1')]
    for p in procs: p.wait()
    log('parallel runs finished')
else:
    if ndev >= 2 and not parallel_ok:
        log('2 GPUs present but parallel smoke not verified -> sequential on gpu0')
    p = spawn(jobs, 'seq', 'run', gpu='0'); p.wait()
    log('sequential runs finished')
log('RUN_DONE', [f"{j['arm']}_s{j['seed']}" for j in jobs])
slim()
