"""Wall-clock time and peak memory of audit(), one configuration per process.

Usage: python benchmarks/runtime.py N_TRAIN N_TEST N_CPGS MISSING_FRACTION
Uses random profiles: cost depends on the matrix shape and on whether values are missing,
not on the values. Time excludes building the inputs; peak memory includes them.
"""

import json
import os
import sys
import threading
import time

import numpy as np
import pandas as pd
import psutil

from methylaudit import audit

n_tr, n_te, p = map(int, sys.argv[1:4])
miss = float(sys.argv[4])
rng = np.random.default_rng(0)
mu = rng.beta(0.4, 0.4, p).astype(np.float32)[:, None]


def table(n, name):
    X = np.clip(mu + 0.03 * rng.standard_normal((p, n), dtype=np.float32), 0, 1)
    if miss:
        for k in range(n):
            X[rng.random(p) < miss, k] = np.nan
    return pd.DataFrame(
        X, [f"cg{i}" for i in range(p)], [f"{name}{i}" for i in range(n)]
    )


tr, te = table(n_tr, "a"), table(n_te, "b")
proc = psutil.Process()
peak, done = [proc.memory_info().rss], threading.Event()


def watch():
    while not done.wait(0.05):
        peak[0] = max(peak[0], proc.memory_info().rss)


base = proc.memory_info().rss
t = threading.Thread(target=watch, daemon=True)
t.start()
start = time.perf_counter()
audit(tr, te)
sec = time.perf_counter() - start
done.set()
t.join()
print(
    json.dumps(
        {
            "train": n_tr,
            "test": n_te,
            "cpgs": p,
            "missing": miss,
            "seconds": round(sec, 1),
            "input_gb": round(base / 1e9, 2),
            "peak_gb": round(peak[0] / 1e9, 2),
            "physical_cores": psutil.cpu_count(False),
            "logical_cores": os.cpu_count(),
        }
    )
)
