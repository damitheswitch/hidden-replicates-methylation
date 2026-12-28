"""Input checks. A leakage screen must fail loudly: a silent mismatch reads as 'no reuse found'."""

import warnings

import numpy as np
import pandas as pd


ROUNDING = 1e-6  # beta values this far outside [0, 1] are rounding, not another scale


def check_matrix(df, name, value_scale="beta"):
    """Return a CpG-by-sample table with text identifiers, or raise ValueError.

    value_scale 'beta' requires values in [0, 1]; 'any' accepts other finite scales."""
    if value_scale not in ("beta", "any"):
        raise ValueError("value_scale must be 'beta' or 'any'")
    df = df.copy(deep=False)
    df.index = df.index.map(str)
    df.columns = df.columns.map(str)
    if df.index.has_duplicates:
        raise ValueError(f"{name}: feature identifiers must be unique")
    if df.columns.has_duplicates:
        raise ValueError(f"{name}: sample identifiers must be unique; use composite keys")
    if not df.shape[1]:
        raise ValueError(f"{name}: no samples")
    text = [c for c, t in zip(df.columns, df.dtypes) if not pd.api.types.is_numeric_dtype(t)]
    if text:
        raise ValueError(f"{name}: non-numeric values in {text[:3]}")
    low = high = np.nan
    for i in range(0, df.shape[1], 512):
        x = df.iloc[:, i : i + 512].to_numpy(np.float64, na_value=np.nan)
        if np.isinf(x).any():
            raise ValueError(f"{name}: infinite values; code missing values as NaN")
        low, high = np.fmin(low, np.fmin.reduce(x, None)), np.fmax(high, np.fmax.reduce(x, None))
    if value_scale == "beta" and (low < -ROUNDING or high > 1 + ROUNDING):
        raise ValueError(
            f"{name}: values from {low:.7g} to {high:.7g}, but beta values lie in [0, 1]. "
            "Check for M-values or missing-value codes, or set value_scale='any'"
        )
    return df


def check_meta(meta, ids, name, columns):
    """Return metadata with a text index that covers at least one sample, or raise ValueError."""
    if meta is None:
        return None
    meta = meta.copy(deep=False)
    meta.index = meta.index.map(str)
    if meta.index.has_duplicates:
        raise ValueError(f"{name}: sample identifiers must be unique")
    found = int(pd.Index(ids).isin(meta.index).sum())
    if not found:
        raise ValueError(f"{name}: no row matches a sample of its matrix")
    if found < len(ids):
        warnings.warn(f"{name}: {len(ids) - found} of {len(ids)} samples have no metadata", stacklevel=3)
    for c in columns:
        near = [x for x in meta.columns if str(x).lower() == c.lower()]
        if c not in meta.columns and near:
            raise ValueError(f"{name}: column {near[0]!r} found where {c!r} was expected")
    return meta


def check_columns(named, tables):
    """Refuse a column the user named that no metadata table holds.

    named: mapping of option to (column, default). A default column may be absent."""
    held = {c for t in tables if t is not None for c in t.columns}
    for option, (column, default) in named.items():
        if column != default and column not in held:
            raise ValueError(f"{option}={column!r}: no metadata table has this column")


def ages(values, name):
    """Ages as numbers. Text that is not a number is refused, not read as missing."""
    values = pd.Series(values, dtype=object)
    out = pd.to_numeric(values, errors="coerce")
    lost = values[out.isna() & values.notna()]
    if len(lost):
        raise ValueError(f"{name}: ages must be numbers, found {lost.iloc[0]!r}")
    return out.to_numpy(float)
