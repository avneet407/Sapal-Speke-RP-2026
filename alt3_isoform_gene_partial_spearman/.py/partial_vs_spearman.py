"""
Alternative to stage 3: partial Spearman for the isoform-gene tests, compared with plain Spearman.

Stage 3 tests every isoform's % share of gene A against the total CPM of gene B (plain Spearman).
Gene A and gene B already correlate (they passed 2b), so a share-vs-B correlation can appear just
because the share changes with gene A's own expression level, and gene A follows gene B.
Partial Spearman removes that route: it asks whether the isoform share still tracks gene B once
gene A's own total is accounted for.

Exactly the same tests as 3b are used (same genes, isoforms, samples, adult only, no region
control). For each isoform test:
  1. Keep the samples where the share exists (own gene CPM > 0), the same samples Spearman used.
  2. Rank the isoform share, the partner gene CPM and the isoform's own gene CPM across them.
  3. Fit the share ranks on the own-gene ranks (straight line) and keep the residuals.
     Do the same for the partner gene ranks.
  4. partial rho = correlation of the two sets of residuals.
     p-value = t-test with n - 3 degrees of freedom (n samples, 1 covariate).
Then the partial p-values get the same multiple-testing correction as 3b (BY, FDR 5%, one family
for all isoform-gene tests), and each test is put in one of four groups:
  both / spearman_only / partial_only / neither   (significant after correction)

Outputs (alt3_isoform_gene_partial_spearman/):
  CSV/partial_vs_spearman_<settings>.csv          - the 3b table plus the partial columns
  CSV/partial_vs_spearman_summary_<settings>.csv  - the counts printed at the end
  Figures/partial_vs_spearman_<settings>.png      - plain rho (x) vs partial rho (y)

Run with:
    python alt3_isoform_gene_partial_spearman/.py/partial_vs_spearman.py
"""

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")   # save figures without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import load_matrix, read_isoform_genes
from functions.hypothesis_testing.fdr import adjust_p_values
from functions.partial_spearman.partial_spearman import partial_p_value, residuals
from functions.spearman.spearman import correlate_columns


# --- Settings ---------------------------------------------------------------
INPUT_FILE = None
# None selects the latest corrected table from filter_isoform_gene.py (3b).
MHT_METHOD = "by"      # same as 3b
FDR_THRESHOLD = 0.05   # same as 3b

MATRIX_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv"
GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
INPUT_FOLDER = ROOT_FOLDER / "3b_isoform_gene_hypothesis_testing" / "CSV"
CSV_FOLDER = ROOT_FOLDER / "alt3_isoform_gene_partial_spearman" / "CSV"
FIGURES_FOLDER = ROOT_FOLDER / "alt3_isoform_gene_partial_spearman" / "Figures"

# Colours for the four groups (fixed order, so a group keeps its colour in every figure)
GROUP_COLOURS = {
    "both": "#257de0",            # blue
    "spearman_only": "#f47230",   # orange
    "partial_only": "#00b894",    # aqua
    "neither": "#c8c8c8",         # grey, background
}
GROUP_LABELS = {
    "both": "Significant in both",
    "spearman_only": "Spearman only",
    "partial_only": "Partial only",
    "neither": "Neither",
}


def find_input_file():
    """Return an explicitly configured input or the latest corrected 3b table."""
    if INPUT_FILE is not None:
        path = Path(INPUT_FILE)
        if not path.is_absolute():
            path = ROOT_FOLDER / path
        if not path.is_file():
            raise FileNotFoundError(f"Configured correlation CSV does not exist: {path}")
        return path

    candidates = list(INPUT_FOLDER.glob("isoform_gene_correlations_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No corrected table found in {INPUT_FOLDER}. Run filter_isoform_gene.py first or set INPUT_FILE."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def load_shares_and_gene_cpm(isoform_ids):
    """Adult samples only, genes = gene names, exactly as in isoform_gene_correlation.py (3a).
    Returns (isoform % share of its own gene, gene CPM, isoform -> gene name)."""
    expression = load_matrix(str(MATRIX_PATH))
    expression = expression[[sample for sample in expression.columns if "_Fetal_" not in sample]]

    isoform_gene = read_isoform_genes(GTF_PATH)[expression.index]
    gene_cpm = expression.groupby(isoform_gene, sort=False).sum()

    isoform_ids = pd.Index(isoform_ids)
    own_gene_cpm = gene_cpm.loc[isoform_gene[isoform_ids]].set_axis(isoform_ids)
    shares = expression.loc[isoform_ids].div(own_gene_cpm.where(own_gene_cpm > 0)) * 100
    return shares, gene_cpm, isoform_gene


def partial_spearman_for_isoform(share, own_gene, partners):
    """Partial Spearman of one isoform's share against several partner genes, accounting for the
    isoform's own gene total. share and own_gene: one value per sample; partners: partner genes x
    samples. Returns (partial rho, plain rho, n samples) arrays, one value per partner.
    The plain rho is the same Spearman as 3a, recalculated here as a check."""
    valid = np.isfinite(share)          # samples where the own gene is 0 have no share
    n_samples = int(valid.sum())
    n_partners = partners.shape[0]
    if n_samples < 4:                   # need at least 1 degree of freedom (n - 3)
        return np.full(n_partners, np.nan), np.full(n_partners, np.nan), n_samples

    # Ranks over the valid samples (ties get the average rank, same as spearmanr)
    share_ranks = rankdata(share[valid])[:, None]                 # samples x 1
    partner_ranks = rankdata(partners[:, valid], axis=1).T        # samples x partners
    own_ranks = rankdata(own_gene[valid])
    covariates = np.column_stack([np.ones(n_samples), own_ranks])

    # Plain Spearman = correlation of the centred ranks
    plain_rho = correlate_columns(
        share_ranks - share_ranks.mean(), partner_ranks - partner_ranks.mean(axis=0)
    )[0]
    # Partial Spearman = correlation of what the own-gene ranks can't explain
    partial_rho = correlate_columns(
        residuals(share_ranks, covariates), residuals(partner_ranks, covariates)
    )[0]
    return partial_rho, plain_rho, n_samples


def plot_comparison(tests, counts, path):
    """Left: every test as a density (hexbin). Right: only the tests significant in either
    method, coloured by group. Dashed y = x: partial and plain agree."""
    fig, (ax_all, ax_sig) = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)

    hexagons = ax_all.hexbin(
        tests["spearman_rho"], tests["partial_spearman_rho"], gridsize=70,
        extent=(-1, 1, -1, 1), bins="log", mincnt=1, cmap="Blues", zorder=2
    )
    fig.colorbar(hexagons, ax=ax_all, label="Number of tests (log scale)")
    ax_all.set_title(f"All isoform-gene tests (n = {len(tests):,})", fontsize=11)

    for group in ["spearman_only", "partial_only", "both"]:   # "both" drawn last, on top
        rows = tests.loc[tests["comparison_group"] == group]
        ax_sig.scatter(
            rows["spearman_rho"], rows["partial_spearman_rho"], s=10, alpha=0.6,
            color=GROUP_COLOURS[group], edgecolor="white", linewidth=0.3, zorder=2,
            label=f"{GROUP_LABELS[group]} ({counts[group]:,})"
        )
    ax_sig.set_title(f"Significant in either ({MHT_METHOD.upper()} FDR {FDR_THRESHOLD:.0%})", fontsize=11)
    ax_sig.legend(loc="upper left", fontsize=9, frameon=False)

    for ax in (ax_all, ax_sig):
        ax.axhline(0, color="#d0d0d0", linewidth=0.8, zorder=3)
        ax.axvline(0, color="#d0d0d0", linewidth=0.8, zorder=3)
        ax.plot([-1, 1], [-1, 1], color="grey", linestyle="--", linewidth=1, zorder=3)
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Spearman rho (isoform share vs partner gene)")
        ax.tick_params(labelleft=True)   # sharey hides the right panel's numbers otherwise
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    ax_all.set_ylabel("Partial Spearman rho (accounting for own gene CPM)")
    fig.suptitle("Isoform-gene tests: plain vs partial Spearman  (dashed line: y = x)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    input_path = find_input_file()
    settings_tag = input_path.stem.removeprefix("isoform_gene_correlations_")
    print(f"Reading: {input_path}", flush=True)
    results = pd.read_csv(input_path, float_precision="round_trip", low_memory=False)

    # ---- 1. Which isoform, own gene and partner gene each test uses ----
    a_is_isoform = results["component_a_type"] == "isoform_percent_share"
    b_is_isoform = results["component_b_type"] == "isoform_percent_share"
    isoform_tests = a_is_isoform | b_is_isoform
    tests = results.loc[isoform_tests].copy()
    a_side = a_is_isoform[isoform_tests]
    tests["isoform_id"] = np.where(a_side, tests["isoform_a_id"], tests["isoform_b_id"])
    tests["partner_gene"] = np.where(a_side, tests["gene_b"], tests["gene_a"])
    print(f"Isoform-gene tests: {len(tests):,}", flush=True)

    # ---- 2. Expression data, same as 3a ----
    print("Loading the expression matrix...", flush=True)
    shares, gene_cpm, isoform_gene = load_shares_and_gene_cpm(tests["isoform_id"].unique())

    # ---- 3. Partial Spearman, one isoform at a time (all its partners together) ----
    tests["partial_spearman_rho"] = np.nan
    tests["partial_p_value"] = np.nan
    plain_check = pd.Series(np.nan, index=tests.index)
    groups = tests.groupby("isoform_id").groups
    print(f"Calculating partial Spearman for {len(groups):,} isoforms...", flush=True)
    for isoform_id, row_index in groups.items():
        partners = tests.loc[row_index, "partner_gene"]
        partial_rho, plain_rho, n_samples = partial_spearman_for_isoform(
            shares.loc[isoform_id].to_numpy(),
            gene_cpm.loc[isoform_gene[isoform_id]].to_numpy(),
            gene_cpm.loc[partners].to_numpy(),
        )
        with np.errstate(divide="ignore", invalid="ignore"):   # rho of exactly +-1 gives p = 0
            p_values = partial_p_value(partial_rho, n_samples, n_covariates=1)
        tests.loc[row_index, "partial_spearman_rho"] = partial_rho
        tests.loc[row_index, "partial_p_value"] = p_values
        plain_check.loc[row_index] = plain_rho

    # Check: the plain rho recalculated here must match 3a's Spearman, else the samples differ
    difference = (plain_check - tests["spearman_rho"]).abs().max()
    print(f"Check - largest difference from 3a's Spearman rho: {difference:.2g}")
    if difference > 1e-9:
        raise ValueError("Recalculated Spearman does not match 3a: the inputs are not the same.")

    # ---- 4. Multiple-testing correction, same family and method as 3b ----
    tests["partial_adjusted_p_value"] = adjust_p_values(tests["partial_p_value"], MHT_METHOD)
    tests["partial_significant"] = tests["partial_adjusted_p_value"] < FDR_THRESHOLD
    spearman_sig = tests["mht_significant"].astype(bool)
    partial_sig = tests["partial_significant"]
    tests["comparison_group"] = np.select(
        [spearman_sig & partial_sig, spearman_sig & ~partial_sig, ~spearman_sig & partial_sig],
        ["both", "spearman_only", "partial_only"],
        default="neither",
    )

    # ---- 5. Summary ----
    counts = tests["comparison_group"].value_counts().reindex(GROUP_COLOURS, fill_value=0)
    both = tests.loc[tests["comparison_group"] == "both"]
    sign_flips = int((np.sign(both["spearman_rho"]) != np.sign(both["partial_spearman_rho"])).sum())
    spearman_hits = tests.loc[spearman_sig]
    shrink = (spearman_hits["partial_spearman_rho"].abs() - spearman_hits["spearman_rho"].abs()).median()
    summary = pd.Series({
        "isoform_gene_tests": len(tests),
        "finite_spearman_p": int(tests["p_value"].notna().sum()),
        "finite_partial_p": int(tests["partial_p_value"].notna().sum()),
        "significant_spearman": int(spearman_sig.sum()),
        "significant_partial": int(partial_sig.sum()),
        "significant_both": int(counts["both"]),
        "spearman_only": int(counts["spearman_only"]),
        "partial_only": int(counts["partial_only"]),
        "both_but_opposite_sign": sign_flips,
        "gene_pairs_with_significant_spearman": tests.loc[spearman_sig, "pair_id"].nunique(),
        "gene_pairs_with_significant_partial": tests.loc[partial_sig, "pair_id"].nunique(),
        "median_change_in_abs_rho_for_spearman_hits": round(float(shrink), 3),
    }, name="value", dtype=object)   # object: counts print as whole numbers
    print()
    print(summary.to_string())

    # ---- 6. Save ----
    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    FIGURES_FOLDER.mkdir(parents=True, exist_ok=True)
    new_columns = ["partial_spearman_rho", "partial_p_value", "partial_adjusted_p_value",
                   "partial_significant", "comparison_group"]
    output = results.join(tests[new_columns])   # gene-total rows get blanks in the new columns
    output_path = CSV_FOLDER / f"partial_vs_spearman_{settings_tag}.csv"
    output.to_csv(output_path, index=False)
    summary_path = CSV_FOLDER / f"partial_vs_spearman_summary_{settings_tag}.csv"
    summary.to_csv(summary_path, header=True, index_label="measure")
    figure_path = FIGURES_FOLDER / f"partial_vs_spearman_{settings_tag}.png"
    plot_comparison(tests, counts, figure_path)
    print(f"\nSaved table:   {output_path}")
    print(f"Saved summary: {summary_path}")
    print(f"Saved figure:  {figure_path}")


if __name__ == "__main__":
    main()
