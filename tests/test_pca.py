"""
Unit tests for functions/pca/pca.py and functions/filtering/expression_filters.py on small made-up
tables (no data files).

Run with:   python tests/test_pca.py        (no pytest needed)
     or:    python -m pytest tests/         (if pytest is installed)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

ROOT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_FOLDER))

from functions.filtering.expression_filters import expressed_genes, filter_isoforms
from functions.pca.pca import clr, eta_squared, remove_group_effect, run_pca, transform_expression


def table(n_variables=8, n_samples=12):
    values = np.random.default_rng(0).gamma(2, 5, size=(n_variables, n_samples))
    return pd.DataFrame(values, [f"v{i}" for i in range(n_variables)], [f"s{i}" for i in range(n_samples)])


def test_matches_sklearn():
    """Same scores and variances as scikit-learn (signs are arbitrary), with and without scaling."""
    values = table()
    for unit_variance in (False, True):
        data = values.T
        if unit_variance:
            data = (data - data.mean()) / data.std()
        expected = PCA(5).fit(data)
        result = run_pca(values, 5, unit_variance=unit_variance)
        assert np.allclose(np.abs(result.scores), np.abs(expected.transform(data)))
        assert np.allclose(result.explained.iloc[:5], expected.explained_variance_ratio_)


def test_uncentred():
    """Without centring, scores x loadings rebuild the original values, not the centred ones."""
    values = table()
    result = run_pca(values, 99, mean_centre=False)
    assert np.allclose(result.scores @ result.loadings.T, values.T)


def test_number_of_pcs():
    assert run_pca(table(), 3).scores.shape == (12, 3)
    assert run_pca(table(8, 5), 99).scores.shape == (5, 4)          # centring uses up one PC
    assert run_pca(clr(table(), 0.5), 99).scores.shape == (12, 7)   # so does CLR


def test_constant_variable():
    values = table()
    values.loc["v0"] = 3.0
    assert "v0" not in run_pca(values, 3, unit_variance=True).loadings.index


def test_clr():
    values = table()
    assert np.allclose(clr(values, 0.5).sum(), 0)
    assert np.allclose(clr(values, 0), clr(values / values.sum() * 100, 0))   # gene total cancels out


def test_transforms():
    values = table()
    assert np.allclose(transform_expression(values, "log2"), np.log2(values + 1))
    assert transform_expression(values, "none").equals(values)
    try:
        transform_expression(values, "log10")
    except ValueError:
        return
    raise AssertionError("an unknown transform was accepted")


def test_remove_group_effect():
    values, groups = table(), list("aaaabbbbcccc")
    removed = remove_group_effect(values, groups)
    assert np.allclose(removed.mean(axis=1), values.mean(axis=1))
    assert np.allclose(eta_squared(run_pca(removed, 4).scores, groups), 0)


def test_filters():
    matrix = pd.DataFrame({"s1": [98, 2, 1, 0.5], "s2": [99, 1, 5, 0.5]}, ["a1", "a2", "b1", "c1"], dtype=float)
    genes = pd.Series({"c1": "C", "b1": "B", "a2": "A", "a1": "A"})   # different order from the matrix
    gene_cpm = matrix.groupby(genes[matrix.index], sort=False).sum()
    assert list(expressed_genes(gene_cpm, 1, 0.5)) == ["A", "B"]
    assert list(expressed_genes(gene_cpm, 1, 0.8)) == ["A"]   # B is exactly 1 in s1: must be ABOVE 1
    kept = filter_isoforms(matrix, genes, ["A"], 1.5)         # a2 = mean of 2% and 1% = exactly 1.5%
    assert list(kept.index) == ["a1", "a2"] and np.allclose(kept, [98.5, 1.5])
    assert list(filter_isoforms(matrix, genes, ["A"], 1.6).index) == ["a1"]


if __name__ == "__main__":
    tests = [value for name, value in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed: {test.__name__}")
    print(f"All {len(tests)} tests passed.")
