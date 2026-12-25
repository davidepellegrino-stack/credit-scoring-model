"""Population stability index (PSI) of a score between a reference and a new sample.

PSI = sum_i (a_i - e_i) * ln(a_i / e_i) over score bands i, with e_i the share of the reference
(development) loans in the band and a_i the share of the new loans. Band edges are quantiles of the
reference score, so every reference band holds the same share. Common rule of thumb in credit-risk
monitoring: below 0.10 stable, 0.10-0.25 some shift, above 0.25 a significant shift.
"""
import numpy as np
import pandas as pd

EPS = 1e-4          # floor on a band share so an empty band gives a finite, large contribution


def band_edges(reference, n_bands: int = 10) -> np.ndarray:
    """Interior quantile edges of the reference score (duplicates removed)."""
    q = np.quantile(np.asarray(reference, dtype=float), np.linspace(0, 1, n_bands + 1)[1:-1])
    return np.unique(q)


def psi_table(reference, new, n_bands: int = 10) -> pd.DataFrame:
    """Per-band shares of both samples and each band's PSI contribution."""
    edges = band_edges(reference, n_bands)
    ref_band = np.searchsorted(edges, np.asarray(reference, dtype=float), side="right")
    new_band = np.searchsorted(edges, np.asarray(new, dtype=float), side="right")
    k = len(edges) + 1
    e = np.maximum(np.bincount(ref_band, minlength=k) / len(ref_band), EPS)
    a = np.maximum(np.bincount(new_band, minlength=k) / len(new_band), EPS)
    return pd.DataFrame({"band": np.arange(1, k + 1), "reference_share": e, "new_share": a,
                         "psi": (a - e) * np.log(a / e)})


def psi(reference, new, n_bands: int = 10) -> float:
    return float(psi_table(reference, new, n_bands)["psi"].sum())


def feature_psi(reference, new, n_bands: int = 10) -> float:
    """PSI of one input variable. Numeric: quantile bands of the reference values plus a separate band
    for missing values. Categorical: one band per reference category; missing and categories unseen in
    the reference share one extra band. Same EPS floor as the score PSI."""
    ref, nw = pd.Series(reference), pd.Series(new)
    if pd.api.types.is_numeric_dtype(ref):
        edges = band_edges(ref.dropna(), n_bands) if ref.notna().any() else np.array([])
        k = len(edges) + 2                                    # value bands + missing band

        def code(s):
            c = np.searchsorted(edges, s.to_numpy(dtype=float), side="right")
            return np.where(s.isna().to_numpy(), len(edges) + 1, c)
    else:
        cats = pd.Index(ref.dropna().unique())
        k = len(cats) + 1                                     # categories + missing / unseen band

        def code(s):
            c = cats.get_indexer(s)
            return np.where(c < 0, len(cats), c)
    e = np.maximum(np.bincount(code(ref), minlength=k) / len(ref), EPS)
    a = np.maximum(np.bincount(code(nw), minlength=k) / len(nw), EPS)
    return float(((a - e) * np.log(a / e)).sum())


def psi_by_variable(reference: pd.DataFrame, new: pd.DataFrame, columns, n_bands: int = 10) -> pd.DataFrame:
    """PSI of each input variable, largest first, with the usual reading."""
    out = pd.DataFrame({"variable": list(columns),
                        "psi": [feature_psi(reference[c], new[c], n_bands) for c in columns]})
    out["verdict"] = out["psi"].map(verdict)
    return out.sort_values("psi", ascending=False, ignore_index=True)


def verdict(value: float) -> str:
    return "stable" if value < 0.10 else ("some shift" if value < 0.25 else "significant shift")
