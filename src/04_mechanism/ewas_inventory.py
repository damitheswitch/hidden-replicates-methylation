"""Fetch EWAS_db per-GSE GSM inventory (dir listings)."""
import os, urllib.request, re, concurrent.futures, json, time, pandas as pd
DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
os.chdir(os.path.join(DATA_DIR, 'v7'))   # relative paths below assume the v7 working directory (supp/MOESM4.csv)

BASE='https://download.cncb.ac.cn/ewas/datahub/EWAS_db/'
def listing(g, tries=4):
    for a in range(tries):
        try:
            d=urllib.request.urlopen(urllib.request.Request(BASE+g+'/',headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read().decode('utf-8','replace')
            return sorted(set(re.findall(r'(GSM\d+)\.txt', d)))
        except Exception:
            time.sleep(2*(a+1))
    return None

supp = pd.read_csv('supp/MOESM4.csv', skiprows=1); supp.columns=['split','gse','n','tissue']
gses = supp[supp.split=='train'].gse.unique().tolist()
out={}
with concurrent.futures.ThreadPoolExecutor(6) as ex:
    for g,res in zip(gses, ex.map(listing, gses)):
        out[g]=res
        print(g, 'ERR' if res is None else len(res), flush=True)
json.dump(out, open('ewas_db_inventory.json','w'))
print('gses listed:',sum(1 for v in out.values() if v),'total GSMs:',sum(len(v) for v in out.values() if v))
