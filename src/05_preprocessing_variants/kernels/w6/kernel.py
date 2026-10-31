# maple-v7b-w6: wave-6 IDAT download + R preprocessing, one cohort per push.
# cfg_w6.json (maple-v7b-w6in dataset): {"gse": "GSE87571"}
# Steps: install R (apt) + Bioc pkgs (P3M binaries when available) ->
# GEO supp listing -> RAW.tar single-stream download (>=1MB/s after 2min) ->
# untar -> Rscript w6_preprocess.R -> verify outputs -> w6 log json.
import os, sys, json, time, subprocess, re, urllib.request, shutil

WORK = '/kaggle/working'; K0 = time.time()
def log(*a): print(f'[w6 {time.strftime("%H:%M:%S")} +{time.time()-K0:.0f}s]', *a, flush=True)

def find(name):
    for root, dirs, fs in os.walk('/kaggle/input'):
        if name in fs: return os.path.join(root, name)
    raise FileNotFoundError(name)

cfg = json.load(open(find('cfg_w6.json')))
GSE = cfg['gse']
RSCRIPT = find('w6_preprocess.R')
CPGS = find('npz_cpgs.txt')
notes = {'gse': GSE, 'events': [], 'deviations': [], 'downloads': {}}
def ev(k, v): notes['events'].append([k, v]); log(k, v)
def dev(s): notes['deviations'].append(s); log('DEVIATION:', s)

def sh(cmd, **kw):
    log('$', ' '.join(cmd) if isinstance(cmd, list) else cmd)
    return subprocess.run(cmd, **kw)

# ---------- 1. R + package install ----------
if sh(['which', 'Rscript']).returncode != 0:
    osr = sh(['apt-get', 'update', '-qq'])
    osr = sh(['apt-get', 'install', '-y', '-qq', 'r-base-core', 'r-base-dev'])
    ev('apt_rc', osr.returncode)
rver = subprocess.run(['Rscript', '-e', 'cat(R.version$major,R.version$minor)'],
                      capture_output=True, text=True).stdout.strip()
ev('r_version', rver)
osr = subprocess.run(['bash', '-c', '. /etc/os-release; echo $ID:$VERSION_CODENAME'],
                     capture_output=True, text=True).stdout.strip()
ev('distro', osr)
t0 = time.time()
install_r = f'''
repos_cran <- "https://cloud.r-project.org"
distro <- "{osr.split(':')[-1] or 'bookworm'}"
ppm_cran <- sprintf("https://packagemanager.posit.co/cran/__linux__/%s/latest", distro)
for (p in c("data.table","jsonlite","remotes","BiocManager","doParallel","foreach","mclust","RPMM"))
  if (!requireNamespace(p, quietly=TRUE))
    tryCatch(install.packages(p, repos=ppm_cran), error=function(e) install.packages(p, repos=repos_cran))
bv <- tryCatch(as.character(BiocManager::version()), error=function(e) "3.18")
ppm_bioc <- sprintf("https://packagemanager.posit.co/bioconductor/__linux__/%s/%s", distro, bv)
options(repos = c(CRAN = ppm_cran, BioC = ppm_bioc))
BiocManager::install(c("minfi","wateRmelon","IlluminaHumanMethylation450kanno.ilmn12.hg19",
                       "IlluminaHumanMethylation450kmanifest",
                       "IlluminaHumanMethylationEPICmanifest",
                       "IlluminaHumanMethylationEPICanno.ilm10b4.hg19"),
                     ask = FALSE, update = FALSE, Ncpus = 4)
if (!requireNamespace("gmqn", quietly = TRUE)) {{
  tg <- Sys.time()
  remotes::install_github("MengweiLi-project/gmqn", upgrade = "never")
  if (difftime(Sys.time(), tg, units="mins") > 45) cat("GMQN_INSTALL_OVER_45MIN\\n")
}}
cat("PKGS_DONE\\n")
'''
open(os.path.join(WORK, 'install_pkgs.R'), 'w').write(install_r)
osr = subprocess.run(['Rscript', os.path.join(WORK, 'install_pkgs.R')],
                     capture_output=True, text=True)
open(os.path.join(WORK, f'w6_{GSE}_install_stdout.txt'), 'w').write(osr.stdout)
open(os.path.join(WORK, f'w6_{GSE}_install_stderr.txt'), 'w').write(osr.stderr)
log(osr.stdout[-4000:]); log(osr.stderr[-1500:])
ev('pkg_install_min', round((time.time() - t0) / 60, 1))
ver = subprocess.run(['Rscript', '-e',
    'cat(paste(sapply(c("minfi","wateRmelon","gmqn"),function(p) tryCatch(as.character(packageVersion(p)),error=function(e) NA)),collapse=","))'],
    capture_output=True, text=True).stdout.strip()
ev('pkg_versions', ver)
GMQN_OK = len(ver.split(',')) >= 3 and ver.split(',')[2].strip() not in ('NA', '', 'Error')
# probe: does the manifest package actually LOAD in a fresh Rscript?
PLAT = {'GSE210255': 'epic', 'GSE196696': 'epic'}.get(GSE, '450k')
MANIFEST_PKG = 'IlluminaHumanMethylationEPICmanifest' if PLAT == 'epic' else 'IlluminaHumanMethylation450kmanifest'
mp = subprocess.run(['Rscript', '-e',
    f'cat(tryCatch({{library({MANIFEST_PKG}); "MANIFEST_OK"}}, error=function(e) conditionMessage(e)))'],
    capture_output=True, text=True)
ev('manifest_probe', (mp.stdout + '|' + mp.stderr[-300:]).strip())

# ---------- 2. GEO listing + download ----------
# If the RAW.tar is already present under /kaggle/input (uploaded as a dataset
# because Kaggle egress to ftp.ncbi.nlm.nih.gov is unreliable), skip the download.
stub = GSE[:5]
base = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{stub}nnn/{GSE}/suppl/'
local_tar = None
local_idat_dir = None
top = []
for root, dirs, fs in os.walk('/kaggle/input'):
    top.append((root, len(fs)))
    for f in fs:
        if f == f'{GSE}_RAW.tar':
            local_tar = os.path.join(root, f)
ev('input_tree', top[:40])
if not local_tar:
    # collect all .idat/.idat.gz files under /kaggle/input that belong to THIS
    # cohort. --dir-mode zip lands files in per-file dirs (GSM....idat/<file>),
    # so match by GSM (from filename or parent dir) against an optional
    # whitelist w6_{GSE}_gsms.json; without it, exclude other GSEs' named dirs.
    gsm_ok = None
    w = find(f'w6_{GSE}_gsms.json')
    if w:
        try: gsm_ok = set(json.load(open(w)))
        except Exception: gsm_ok = None
    local_idat_dir = []
    for root, dirs, fs in os.walk('/kaggle/input'):
        for x in fs:
            if not x.lower().endswith(('.idat', '.idat.gz')):
                continue
            path = os.path.join(root, x)
            m = re.search(r'GSM\d+', x) or re.search(r'GSM\d+', os.path.basename(root))
            if gsm_ok is not None:
                keep = bool(m) and m.group(0) in gsm_ok
            else:
                gse_in_path = re.search(r'GSE\d+', path)
                keep = (gse_in_path is None) or (gse_in_path.group(0) == GSE)
            if keep:
                local_idat_dir.append(path)
    local_idat_dir = local_idat_dir or None
html = ''
if local_tar:
    ev('idat_source', f'preloaded:{local_tar}')
    notes['downloads']['listing'] = [f'{GSE}_RAW.tar(preloaded)']
    notes['downloads']['result'] = 'preloaded'
elif local_idat_dir:
    ev('idat_source', f'preloaded_dir:{local_idat_dir}')
    notes['downloads']['listing'] = [f'{GSE}_RAW(preloaded_dir)']
    notes['downloads']['result'] = 'preloaded'
else:
    for _try in range(4):
        try:
            html = urllib.request.urlopen(base, timeout=60).read().decode('utf-8', 'replace')
            break
        except Exception as e:
            log(f'supp listing try {_try+1} failed: {e!r}'); time.sleep(15)
    if not html:
        dev('supp listing failed after 4 tries')
if local_tar:
    dest = os.path.join(WORK, f'{GSE}_RAW.tar')
    import shutil as _sh; _sh.copy(local_tar, dest)
    sz = os.path.getsize(dest)
    ev('dl_done', {'bytes': sz, 's': 0.0, 'mbps': -1, 'source': 'kaggle_dataset'})
elif local_idat_dir:
    dest = None
    ev('dl_done', {'bytes': -1, 's': 0.0, 'mbps': -1, 'source': 'kaggle_dataset_dir'})
else:
    raws = sorted(set(re.findall(r'href="([^"]*\.tar(?:\.gz)?)"', html)))
    notes['downloads']['listing'] = raws
    ev('raw_tars', raws)
    if not raws:
        notes['downloads']['result'] = 'no IDATs'
        json.dump(notes, open(os.path.join(WORK, f'w6_{GSE}_log.json'), 'w'), indent=1)
        sys.exit(0)
    url = base + raws[0]
    dest = os.path.join(WORK, f'{GSE}_RAW.tar')
    p = subprocess.Popen(['curl', '-sS', '-o', dest, url])
    t0 = time.time()
    while p.poll() is None:
        time.sleep(10)
        el = time.time() - t0
        if 120 <= el and (os.path.getsize(dest) if os.path.exists(dest) else 0) / 1e6 / el < 1:
            p.kill(); p.wait()
            mbps = os.path.getsize(dest) / 1e6 / el if os.path.exists(dest) else 0
            notes['downloads']['result'] = f'throughput {mbps:.2f} MB/s < 1 MB/s after 2 min - aborted'
            json.dump(notes, open(os.path.join(WORK, f'w6_{GSE}_log.json'), 'w'), indent=1)
            ev('dl_aborted', mbps); sys.exit(0)
    sz = os.path.getsize(dest); el = time.time() - t0
    ev('dl_done', {'bytes': sz, 's': round(el, 1), 'mbps': round(sz / 1e6 / el, 2)})

idir = os.path.join(WORK, f'{GSE}_idat'); os.makedirs(idir, exist_ok=True)
if local_idat_dir and not local_tar:
    # flat-link all idats into one dir so minfi can match _Grn/_Red pairs by basename;
    # gzip-integrity-check each .gz first - truncated downloads kill read.metharray.exp
    n_link = 0
    bad_idat = []
    cand = local_idat_dir
    # gzip-integrity-check every candidate; per basename keep the FIRST GOOD copy
    # (a fix-dataset can re-supply a file that a part-dataset holds truncated)
    good = {}
    med_sz = sorted(os.path.getsize(s) for s in cand)[len(cand) // 2] if cand else 0
    for src in cand:
        x = os.path.basename(src)
        par = os.path.basename(os.path.dirname(src))
        if par.lower().endswith(('.idat', '.idat.gz')):
            # per-file-dir layout: identity lives in the dir name
            x = par + ('.gz' if src.lower().endswith('.gz') and not par.lower().endswith('.gz') else '')
        if src.lower().endswith('.gz'):
            ok = subprocess.run(['gzip', '-t', src], capture_output=True).returncode == 0
        else:
            # uncompressed .idat (kaggle auto-decompresses .gz on upload):
            # truncated downloads land smaller; drop anything <97% of median
            # size (platform idat sizes cluster within ~0.1%)
            ok = os.path.getsize(src) > 0.97 * med_sz
        if ok:
            if x not in good:
                good[x] = src
        else:
            bad_idat.append(x)
    # drop a sample entirely unless BOTH _Grn and _Red survive (minfi pairs by stem)
    chans = {}
    for x in good:
        stem = re.sub(r'_(Grn|Red)\.idat(\.gz)?$', '', x, flags=re.I)
        chans.setdefault(stem, set()).add(re.search(r'_(Grn|Red)\.idat', x, flags=re.I).group(1).lower())
    bad_stems = {s for s, c in chans.items() if c != {'grn', 'red'}}
    for x, src in good.items():
        stem = re.sub(r'_(Grn|Red)\.idat(\.gz)?$', '', x, flags=re.I)
        if stem in bad_stems:
            continue
        tgt = os.path.join(idir, x)
        if not os.path.exists(tgt):
            try: os.symlink(src, tgt)
            except OSError: shutil.copy(src, tgt)
            n_link += 1
    ev('idat_links', n_link)
    ev('idat_corrupt', {'n_files': len(bad_idat), 'n_stems_dropped': len(bad_stems),
                        'files': bad_idat[:50]})
else:
    sh(['tar', '-xf', dest, '-C', idir]).check_returncode()
idats = []
for root, _, fs in os.walk(idir):
    idats += [os.path.join(root, f) for f in fs if f.lower().endswith(('.idat', '.idat.gz'))]
ev('n_idat', len(idats))
if not idats:
    notes['downloads']['result'] = 'RAW.tar contained no .idat files'
    json.dump(notes, open(os.path.join(WORK, f'w6_{GSE}_log.json'), 'w'), indent=1)
    sys.exit(0)
gsms = sorted(set(re.search(r'GSM\d+', os.path.basename(f)).group(0) for f in idats
                    if re.search(r'GSM\d+', os.path.basename(f))))
json.dump(gsms, open(os.path.join(WORK, f'w6_{GSE}_gsm.json'), 'w'))
ev('n_gsm', len(gsms))

# ---------- 3. R preprocessing ----------
variants = ([v.strip() for v in cfg.get('variants', '').split(',') if v.strip()]
            or (['raw', 'swan', 'bmiq'] + (['gmqn'] if GMQN_OK else [])))
if not GMQN_OK:
    dev('gmqn not installed/runnable - gmqn variant skipped')
osr = subprocess.run(['Rscript', RSCRIPT, GSE, idir, CPGS, WORK, ','.join(variants), PLAT],
                     capture_output=True, text=True)
open(os.path.join(WORK, f'w6_{GSE}_rscript_stdout.txt'), 'w').write(osr.stdout)
open(os.path.join(WORK, f'w6_{GSE}_rscript_stderr.txt'), 'w').write(osr.stderr)
log(osr.stdout[-4000:]); log(osr.stderr[-2000:])
ev('rscript_rc', osr.returncode)
outs = [f for f in os.listdir(WORK) if f.startswith(f'w6_{GSE}_')]
ev('outputs', outs)
notes['downloads']['result'] = 'ok'
json.dump(notes, open(os.path.join(WORK, f'w6_{GSE}_log.json'), 'w'), indent=1)

# ---------- 4. slim output ----------
if dest:
    try: os.remove(dest)
    except Exception: pass
import shutil; shutil.rmtree(idir, ignore_errors=True)
log('DONE', GSE)
