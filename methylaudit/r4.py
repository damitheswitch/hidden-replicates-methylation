"""Historical B1 R4 candidates from caller-preprocessed group matrices."""

import numpy as np
import pandas as pd


def historical_r4(
    raw_a,
    residual_a,
    raw_b,
    residual_b,
    *,
    margin=0.001,
    residual_floor=0.60,
    singleton_floor=0.9975,
):
    """Apply the historical reciprocal-best candidate rule to preprocessed groups.

    raw_a, raw_b: finite raw transformed sample matrices. residual_a, residual_b:
    aligned residual matrices. margin: required margin in either direction.
    residual_floor: minimum residual score. singleton_floor: raw score for a
    singleton comparison. Returns a DataFrame of reciprocal matches and flags.
    The caller must enforce distinct split or series groups; flags are candidates."""
    a = np.asarray(raw_a, np.float32)
    b = np.asarray(raw_b, np.float32)
    x = np.asarray(residual_a, np.float32)
    y = np.asarray(residual_b, np.float32)
    if (
        a.ndim != 2
        or b.ndim != 2
        or x.shape != a.shape
        or y.shape != b.shape
        or a.shape[1] != b.shape[1]
        or not len(a)
        or not len(b)
    ):
        raise ValueError("aligned nonempty transformed matrices required")
    if not all(np.isfinite(z).all() for z in (a, b, x, y)):
        raise ValueError("transformed matrices must be finite")
    q = a @ b.T
    s = x @ y.T
    f = q.argmax(1)
    rev = q.argmax(0)
    out = []
    for i, j in enumerate(f):
        if rev[j] != i:
            continue
        raw = q[i, j]
        ma = float(raw - np.partition(q[i], -2)[-2]) if len(b) > 1 else None
        mb = float(raw - np.partition(q[:, j], -2)[-2]) if len(a) > 1 else None
        aa = raw >= singleton_floor if ma is None else ma >= margin
        bb = raw >= singleton_floor if mb is None else mb >= margin
        out.append(
            {
                "i": i,
                "j": int(j),
                "raw": float(raw),
                "residual": float(s[i, j]),
                "margin_a": ma,
                "margin_b": mb,
                "accept_a": bool(aa),
                "accept_b": bool(bb),
                "r4": bool((aa or bb) and s[i, j] >= residual_floor),
            }
        )
    return pd.DataFrame(
        out,
        columns=[
            "i",
            "j",
            "raw",
            "residual",
            "margin_a",
            "margin_b",
            "accept_a",
            "accept_b",
            "r4",
        ],
    )
