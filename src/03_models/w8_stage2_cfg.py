"""Build w8 stage-2 cfg from stage-1 results: per family (mixA/noise/wd), pick
the value with best INNER-val MAE (job best_mae), emit seeds 1,2 jobs."""
import json, glob, sys, os
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7b'))   # relative paths below assume the v7b working directory

HIST = sys.argv[1] if len(sys.argv) > 1 else 'kernel_out_w78'
FAM = {'mixA': 'mixA', 'noise': 'noise', 'wd': 'wd'}
res = {}
for f in glob.glob(HIST + '/part*/run/*/seed0/hist_*.json'):
    m = json.load(open(f))['meta']
    arm = m['arm']
    fam = arm.split('_')[0]
    res.setdefault(fam, []).append((m['best_mae'], arm, m['reg']['value']))
print(json.dumps(res, indent=1))
jobs = []
for fam, vals in res.items():
    vals.sort()
    mae, arm, v = vals[0]
    for s in (1, 2):
        jobs.append({'arm': arm, 'seed': s, 'patience': 300, 'wall_min': 110,
                     'max_epoch': 6000, 'train_fn': 'w8',
                     'reg': {'kind': FAM[fam], 'value': v}})
    print(f'{fam}: select {arm} (inner-val {mae:.4f})')
json.dump({'mode': 'run', 'jobs': jobs}, open('kaggle_w78cfg/cfg_w78_w8s2.json', 'w'), indent=1)
print('wrote kaggle_w78cfg/cfg_w78_w8s2.json')
