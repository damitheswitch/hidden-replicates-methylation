# maple-v7b-w9p0: duplicate-QC concordance. ewastools workflow on raw IDATs of GSE87571 (GEO download)
# and GSE210254 (dataset maple-v7b-w6raw), batched to stay under RAM/disk limits.
import os, sys, json, time, re, glob, shutil, subprocess, tarfile, gzip, urllib.request
WORK = '/kaggle/working'; K0 = time.time(); BATCH = 100
def log(*a): print(f'[p0 {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)
def find(name):
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs: return os.path.join(root, name)
    raise FileNotFoundError(name)
RB = find('p0_batch.R'); RD = find('p0_donors.R')
notes = {'events': [], 'failures': []}
def sh(cmd, **kw):
    log('$', cmd if isinstance(cmd, str) else ' '.join(cmd)); return subprocess.run(cmd, **kw)
def save_notes(): json.dump(notes, open(os.path.join(WORK, 'p0_log.json'), 'w'), indent=1)

# ---- R + packages ----
if sh(['which', 'Rscript']).returncode != 0:
    sh(['apt-get', 'update', '-qq'])
    sh(['apt-get', 'install', '-y', '-qq', 'r-base-core', 'r-base-dev', 'libcurl4-openssl-dev', 'libssl-dev'])
osr = subprocess.run(['bash', '-c', '. /etc/os-release; echo $VERSION_CODENAME'], capture_output=True, text=True).stdout.strip() or 'bookworm'
inst = '''
ppm <- "https://packagemanager.posit.co/cran/__linux__/%s/latest"
for (p in c("data.table","remotes","jsonlite","magrittr","matrixStats","stringi","Rcpp"))
  if (!requireNamespace(p, quietly=TRUE))
    tryCatch(install.packages(p, repos=ppm), error=function(e) install.packages(p, repos="https://cloud.r-project.org"))
options(repos=c(CRAN=ppm))
if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager", repos=ppm)
BiocManager::install(c("illuminaio"), ask=FALSE, update=FALSE)
stopifnot(requireNamespace("illuminaio", quietly=TRUE))
remotes::install_github("hhhh5/ewastools", upgrade="never", dependencies=TRUE)
cat("EW_VERSION", as.character(packageVersion("ewastools")), "\\n")
''' % osr
open(os.path.join(WORK, 'install.R'), 'w').write(inst)
r = subprocess.run(['Rscript', os.path.join(WORK, 'install.R')], capture_output=True, text=True)
open(os.path.join(WORK, 'p0_install_stdout.txt'), 'w').write(r.stdout)
open(os.path.join(WORK, 'p0_install_stderr.txt'), 'w').write(r.stderr)
log(r.stdout[-1500:]); log(r.stderr[-2500:])
ok = subprocess.run(['Rscript', '-e', 'library(ewastools);cat("EW_OK")'], capture_output=True, text=True)
log('ewastools load:', ok.stdout, ok.stderr[-500:])
if 'EW_OK' not in ok.stdout:
    notes['failures'].append('ewastools not loadable'); save_notes(); sys.exit(0)

def process_batch(gse, bi, nb, files):
    """files: list of (stem, channel, src_path); copies/gunzips into batch dir, runs R."""
    bd = os.path.join(WORK, 'batch'); shutil.rmtree(bd, ignore_errors=True); os.makedirs(bd)
    for stem, ch, src in files:
        dst = os.path.join(bd, f'{stem}_{ch}.idat')
        if src.endswith('.gz'):
            with gzip.open(src, 'rb') as fi, open(dst, 'wb') as fo: shutil.copyfileobj(fi, fo)
        else:
            shutil.copyfile(src, dst)
    pre = os.path.join(WORK, f'p0_{gse}_b{bi}')
    r = subprocess.run(['Rscript', RB, bd, pre], capture_output=True, text=True)
    open(pre + '_stdout.txt', 'w').write(r.stdout); open(pre + '_stderr.txt', 'w').write(r.stderr)
    log(gse, 'batch', bi + 1, '/', nb, 'rc', r.returncode, r.stdout[-300:].replace('\n', ' '))
    if r.returncode != 0:
        notes['failures'].append(f'{gse} batch {bi} rc={r.returncode}: {r.stderr[-300:]}')
    shutil.rmtree(bd, ignore_errors=True)

def merge(gse):
    import pandas as pd
    key = lambda x: int(re.search(r'_b(\d+)_', x).group(1))
    fs = sorted(glob.glob(os.path.join(WORK, f'p0_{gse}_b*_samples.csv')), key=key)
    if not fs: return
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    df.to_csv(os.path.join(WORK, f'w9_p0_{gse}_samples.csv'), index=False)
    kinds = set()
    for f in glob.glob(os.path.join(WORK, f'p0_{gse}_b*_*.csv')):
        k = re.search(r'_b\d+_(.+)\.csv$', os.path.basename(f)).group(1)
        if k != 'samples': kinds.add(k)
    for k in sorted(kinds):
        parts = [pd.read_csv(f).set_index('probe_id') for f in sorted(glob.glob(os.path.join(WORK, f'p0_{gse}_b*_{k}.csv')), key=key)]
        pd.concat(parts, axis=1).to_csv(os.path.join(WORK, f'w9_p0_{gse}_{k}.csv'))
    sb = os.path.join(WORK, f'w9_p0_{gse}_snpbeta.csv')
    if os.path.exists(sb):
        r = subprocess.run(['Rscript', RD, sb, os.path.join(WORK, f'w9_p0_{gse}_donors.csv')], capture_output=True, text=True)
        open(os.path.join(WORK, f'p0_{gse}_donors_stdout.txt'), 'w').write(r.stdout + r.stderr)
        log(gse, 'donors rc', r.returncode, r.stdout[-300:], r.stderr[-300:])
        if r.returncode != 0: notes['failures'].append(f'{gse} donors rc={r.returncode}')
    log(gse, 'merged', len(df), 'samples; columns', list(df.columns))
    notes['events'].append([f'{gse}_columns', list(df.columns)])

# ---- GSE210254: from dataset ----
try:
    pr = {}
    for root, _, fs in os.walk('/kaggle/input'):
        for x in fs:
            m = re.match(r'(GSM\d+_.*)_(Grn|Red)\.idat(\.gz)?$', x)
            if m and 'GSE210254' in os.path.join(root, x):
                pr.setdefault(m.group(1), {})[m.group(2)] = os.path.join(root, x)
    pr = {k: v for k, v in pr.items() if len(v) == 2}
    log('GSE210254 pairs', len(pr)); notes['events'].append(['GSE210254_pairs', len(pr)])
    stems = sorted(pr); nb = (len(stems) + BATCH - 1) // BATCH
    for bi in range(nb):
        files = [(s, ch, pr[s][ch]) for s in stems[bi * BATCH:(bi + 1) * BATCH] for ch in ('Grn', 'Red')]
        process_batch('GSE210254', bi, nb, files)
    merge('GSE210254')
except Exception as e:
    notes['failures'].append(f'GSE210254: {e!r}'); log('FAIL', repr(e))
save_notes()

# ---- GSE87571: GEO RAW.tar download, random-access extraction by batch ----
try:
    base = 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE87nnn/GSE87571/suppl/'
    html = ''
    for t in range(4):
        try: html = urllib.request.urlopen(base, timeout=60).read().decode('utf-8', 'replace'); break
        except Exception as e: log('listing retry', repr(e)); time.sleep(15)
    raws = sorted(set(re.findall(r'href="([^"]*\.tar(?:\.gz)?)"', html))); log('raws', raws)
    dest = os.path.join(WORK, 'GSE87571_RAW.tar')
    t0 = time.time(); sh(['curl', '-sS', '--retry', '3', '-o', dest, base + raws[0]])
    log('download bytes', os.path.getsize(dest), 's', round(time.time() - t0))
    notes['events'].append(['GSE87571_tar_bytes', os.path.getsize(dest)])
    tf = tarfile.open(dest, 'r:'); pr = {}; members = {}
    for m in tf.getmembers():
        mm = re.match(r'(GSM\d+_.*)_(Grn|Red)\.idat(\.gz)?$', os.path.basename(m.name))
        if mm:
            pr.setdefault(mm.group(1), {})[mm.group(2)] = m.name; members[m.name] = m
    pr = {k: v for k, v in pr.items() if len(v) == 2}; log('GSE87571 pairs', len(pr))
    notes['events'].append(['GSE87571_pairs', len(pr)])
    tmp = os.path.join(WORK, 'ex'); stems = sorted(pr); nb = (len(stems) + BATCH - 1) // BATCH
    for bi in range(nb):
        shutil.rmtree(tmp, ignore_errors=True); os.makedirs(tmp); files = []
        for s in stems[bi * BATCH:(bi + 1) * BATCH]:
            for ch in ('Grn', 'Red'):
                nm = pr[s][ch]; out = os.path.join(tmp, os.path.basename(nm))
                with tf.extractfile(members[nm]) as fi, open(out, 'wb') as fo: shutil.copyfileobj(fi, fo)
                files.append((s, ch, out))
        process_batch('GSE87571', bi, nb, files)
    shutil.rmtree(tmp, ignore_errors=True)
    os.remove(dest); merge('GSE87571')
except Exception as e:
    notes['failures'].append(f'GSE87571: {e!r}'); log('FAIL', repr(e))

for f in glob.glob(os.path.join(WORK, 'p0_GSE*_b*_*.csv')): os.remove(f)
save_notes()
log('DONE')
