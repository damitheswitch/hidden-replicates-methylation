"""GSE72680: sentrix-id -> GSM and GSM -> age maps, from the GEO family SOFT file.

GSE72680's beta matrix is labelled by sentrix position (e.g. 6164647041_R01C01); the series matrix is
labelled by GSM. The SOFT file links the two through !Sample_description, and carries the age
characteristic. Writes GSE72680_sx2gsm.json and GSE72680_gsm2age.json into DATA_DIR/v7b.

Provenance note: the original maps were produced interactively and the code was not saved. This script
was reconstructed afterwards; its output was verified to be identical (contents and order) to the files
used for the paper.

Usage:  python src/01_data/make_gse72680_maps.py   (needs v7b/GSE72680_family.soft.gz)
"""
import os, re, gzip, json

DATA_DIR = os.environ.get('DATA_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data'))
V7B = os.path.join(DATA_DIR, 'v7b')

sx2gsm, gsm2age, cur = {}, {}, None
with gzip.open(os.path.join(V7B, 'GSE72680_family.soft.gz'), 'rt', errors='replace') as f:
    for line in f:
        line = line.rstrip('\n')
        if line.startswith('^SAMPLE = '):
            cur = line.split(' = ', 1)[1].strip()
        elif cur and line.startswith('!Sample_characteristics_ch1 = age:'):
            gsm2age[cur] = float(line.split(':', 1)[1].strip())
        elif cur and line.startswith('!Sample_description = '):
            v = line.split(' = ', 1)[1].strip()
            if re.fullmatch(r'\d{10}_R\d{2}C\d{2}', v):
                sx2gsm[v] = cur
json.dump(sx2gsm, open(os.path.join(V7B, 'GSE72680_sx2gsm.json'), 'w'))
json.dump(gsm2age, open(os.path.join(V7B, 'GSE72680_gsm2age.json'), 'w'))
print('GSE72680 maps:', len(sx2gsm), len(gsm2age))
