"""Transforming expression values and running PCA on them.

Layout: tables come in as variables x samples (genes or isoforms in rows, like the expression
matrix); PCA is run on the transpose, so each SAMPLE is one point and each gene / isoform is one
variable."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRANSFORMS = ("log2", "clr", "none")


@dataclass
class PCAResult:
    scores: pd.DataFrame     # samples x PCs: where each sample sits
    loadings: pd.DataFrame   # variables x PCs: weight of each gene / isoform (each column has length 1)
    explained: pd.Series     # fraction of the total variance per PC, for ALL PCs (not only the kept ones)


def clr(values, pseudocount):
    """Centred log-ratio: log2(value + pseudocount) minus the sample's mean of those logs.

    Each value becomes "log2 fold above / below the average variable of this sample". Anything that
    multiplies a whole sample (such as the gene total that turns CPM into shares) cancels out, so
    CLR of CPM and CLR of shares are the same thing. (log2, not ln, so units are fold changes as in
    log2(CPM + 1); the base only rescales the PCs.)"""
    if pseudocount < 0:
        raise ValueError("The CLR pseudocount must not be negative.")
    values = values + pseudocount
    if (values <= 0).any().any():
        raise ValueError("CLR cannot take the log of 0: use a pseudocount above 0.")
    logged = np.log2(values)
    return logged - logged.mean(axis=0)


def transform_expression(values, transform, pseudocount=0.5):
    """"log2" = log2(value + 1), "clr" = centred log-ratio (uses `pseudocount`), "none" = unchanged."""
    if transform == "log2":
        return np.log2(values + 1)
    if transform == "clr":
        return clr(values, pseudocount)
    if transform == "none":
        return values
    raise ValueError(f'"{transform}" is not a transform: choose one of {", ".join(TRANSFORMS)}')


def remove_group_effect(values, groups):
    """Subtract each variable's mean within each group of samples (e.g. brain region), then add its
    overall mean back, so only the differences BETWEEN groups are removed."""
    by_sample = values.T
    group_means = by_sample.groupby(np.asarray(groups)).transform("mean")
    return (by_sample - group_means + by_sample.mean()).T


def run_pca(values, n_pcs, mean_centre=True, unit_variance=False):
    """PCA with samples as points. `values` = variables x samples, already transformed.

    mean_centre:   subtract each variable's mean. Without it PC1 mostly describes the average
                   sample, and "variance" below means sum of squares around 0.
    unit_variance: divide each variable by its SD, so every gene / isoform counts equally.
    n_pcs:         PCs to keep; fewer are returned if the data does not have that many."""
    if n_pcs < 1:
        raise ValueError("The number of PCs must be at least 1.")
    data = values.T
    if data.isna().any().any():
        raise ValueError("PCA input contains missing values.")

    if unit_variance:
        sd = data.std()
        varies = sd > 1e-12   # a constant variable has no variance to scale to 1
        if not varies.all():
            print(f"  Unit variance: dropped {(~varies).sum()} variables that never vary")
        data, sd = data.loc[:, varies], sd[varies]
    centred = data - data.mean() if mean_centre else data
    if unit_variance:
        centred = centred / sd

    u, singular, vt = np.linalg.svd(centred.to_numpy(dtype=float), full_matrices=False)
    # PCs beyond the rank of the data are rounding error (e.g. the last one after centring)
    size = np.abs(data.to_numpy(dtype=float)).max(initial=0)
    rank = int((singular > max(singular.max(initial=0), size) * 1e-10).sum())
    if rank == 0:
        raise ValueError("Nothing varies between samples, so there are no PCs.")
    u, singular, vt = u[:, :rank], singular[:rank], vt[:rank]

    # The sign of a PC is arbitrary: make the largest loading positive so re-runs look the same
    sign = np.sign(vt[np.arange(rank), np.abs(vt).argmax(axis=1)])
    u, vt = u * sign, vt * sign[:, None]

    names = [f"PC{i}" for i in range(1, rank + 1)]
    kept = names[:n_pcs]
    return PCAResult(
        scores=pd.DataFrame(u * singular, index=data.index, columns=names)[kept],
        loadings=pd.DataFrame(vt.T, index=data.columns, columns=names)[kept],
        explained=pd.Series(singular ** 2 / (singular ** 2).sum(), index=names),
    )


def eta_squared(scores, groups):
    """Fraction (0 to 1) of each PC's variance that lies between the groups (e.g. regions).
    By chance alone it is about (number of groups - 1) / (samples - 1)."""
    deviation = scores - scores.mean()
    between = deviation.groupby(np.asarray(groups)).transform("mean")
    return (between ** 2).sum() / (deviation ** 2).sum()


def r_squared(scores, values):
    """Fraction (0 to 1) of each PC's variance explained by a straight line in `values` (one number
    per sample, e.g. the gene's log2 total)."""
    return scores.corrwith(values) ** 2
