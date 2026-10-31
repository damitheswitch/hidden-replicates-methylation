"""Phase 0.4: all-pairs cosine sim (block matmul), same-person edges, connected components."""
import numpy as np, json, os, sys, time
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7 = os.path.join(DATA_DIR, 'v7')       # outputs (dup_groups.csv, dup_groups_stats.json)
V7B = os.path.join(DATA_DIR, 'v7b')     # inputs (npz_X.npy, npz_y.npy, npz_keys.json; see 01_data/export_npz.py)
os.makedirs(V7, exist_ok=True)
X = np.load(os.path.join(V7B,'npz_X.npy'), mmap_mode='r')
y = np.load(os.path.join(V7B,'npz_y.npy'))
keys = json.load(open(os.path.join(V7B,'npz_keys.json')))
n = X.shape[0]
Xn = np.asarray(X, dtype=np.float32)
Xn = Xn - Xn.mean(1, keepdims=True)
Xn /= np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8
Xn = np.ascontiguousarray(Xn)
parent = list(range(n))
def find(a):
    while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
    return a
def union(a,b):
    ra,rb=find(a),find(b)
    if ra!=rb: parent[ra]=rb
edges=0; t0=time.time(); B=768
for i0 in range(0, n, B):
    S = Xn[i0:i0+B] @ Xn.T          # B x n
    for bi in range(S.shape[0]):
        i = i0+bi
        row = S[bi]
        # candidate pairs j>i
        hi = np.where(row[i+1:] > 0.995)[0] + i + 1
        for j in hi:
            if row[j] > 0.998 or (row[j] > 0.995 and y[i]==y[j]):
                union(i,j); edges+=1
    print(f'block {i0}-{min(i0+B,n)} done edges={edges} {time.time()-t0:.0f}s', flush=True)
groups = {}
for i in range(n): groups.setdefault(find(i), []).append(i)
sizes = sorted((len(v) for v in groups.values()), reverse=True)
with open(os.path.join(V7,'dup_groups.csv'),'w') as w:
    w.write('key,group_id\n')
    for gi,(root,mem) in enumerate(sorted(groups.items(), key=lambda kv:-len(kv[1]))):
        for i in mem: w.write(f'{keys[i]},{gi}\n')
json.dump({'n':n,'n_groups':len(groups),'size_dist':{str(s):sizes.count(s) for s in sorted(set(sizes))},
           'n_edges':edges}, open(os.path.join(V7,'dup_groups_stats.json'),'w'), indent=1)
print('DONE groups',len(groups),'edges',edges,'sizes top',sizes[:10])
