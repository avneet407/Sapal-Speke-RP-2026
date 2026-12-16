"""
PCA of the 45 adult samples (fetal samples are dropped). Each point is one sample.

Two kinds of analysis, switched on and off in the settings:
  1. GENE PCA: variables = genes. Gene CPM = sum of all the gene's isoforms.
  2. ISOFORM PCA, once for each gene in GENES: variables = the isoforms of that gene. Run twice:
       absolute - isoform CPM. Samples differ in how much of each isoform there is, so a change in
                  the gene's overall expression shows up here.
       relative - isoform share of the gene. Samples differ in WHICH isoforms the gene uses,
                  whatever its overall expression.

Order of the steps: filter -> transform -> (remove region effect) -> centre / scale -> PCA.

Values are CPM, not TPM: each long read is a whole transcript, so there is no length to correct for.

How filtered-out isoforms are treated: they are dropped, and the shares of the kept isoforms are NOT
rescaled, so they are still out of the gene's full total. This matters for relative + "none" only:
CLR compares the kept isoforms with each other, so it is the same with or without rescaling.

CLR and zeros: CLR cannot take log(0), so CLR_PSEUDOCOUNT (in CPM) is added to every value first. It
matters most for lowly expressed genes, where 0.5 CPM is a noticeable share of the gene. If a result
changes when the pseudocount does, it rests on isoforms that are near zero.

Outputs (the settings are part of each file name, so different settings never overwrite each other):
  0_PCA/CSV/<genes or gene name>/       ..._scores.csv, ..._loadings.csv, ..._variance.csv
  0_PCA/Figures/<genes or gene name>/   ..._scree.png      variance explained per PC
                                        ..._scores.png     samples on PC1-PC2 and PC3-PC4
                                        ..._loadings.png   genes / isoforms that drive each PC
                                        ..._metadata.png   how much of each PC follows region / condition
                                        ..._biplot.png     samples + isoform arrows (isoform PCA only)
                                        ..._absolute_vs_relative.png       (isoform PCA only)
  Isoforms are numbered as in the other figures: #1 = highest mean share of its gene.

Run with:  python 0_PCA/.py/PCA.py
"""

# --- Imports ---------------------------------------------------------------
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import (
    disease_of, load_matrix, mean_isoform_share, rank_isoforms_by_share, read_isoform_genes, region_of,
)
from functions.filtering.expression_filters import expressed_genes, filter_isoforms
from functions.graphs import pca_plots
from functions.pca.pca import eta_squared, r_squared, remove_group_effect, run_pca, transform_expression


# --- Settings (change these, not the code below) ---------------------------
# What to run
RUN_GENE_PCA = True
RUN_ISOFORM_PCA = True
GENES = ["MEF2C", "PART1"]     # genes for the isoform PCA (gene names, as in the GTF)

# PCA options
MEAN_CENTRE = True             # subtract each gene's / isoform's mean
UNIT_VARIANCE = False          # True = scale each gene / isoform to variance 1, so all count equally
N_PCS = 10                     # number of PCs to keep (fewer if a gene has few isoforms)

# Filtering before the PCA
FILTER_GENES = True            # gene PCA: keep genes with
MIN_CPM = 1                    #   CPM > MIN_CPM in at least
MIN_FRACTION_SAMPLES = 0.8     #   this fraction of samples
FILTER_ISOFORMS = True         # isoform PCA: keep isoforms that make up on average
MIN_SHARE_PCT = 1.5            #   at least this % of their gene

# Transformation: "log2" = log2(CPM + 1), "clr" = centred log-ratio, "none" = untransformed
GENE_TRANSFORM = "log2"
ISOFORM_ABSOLUTE_TRANSFORM = "log2"   # ("clr" here would give the relative analysis again)
ISOFORM_RELATIVE_TRANSFORM = "clr"    # "clr" or "none" (= % shares; led by the major isoforms)
CLR_PSEUDOCOUNT = 0.5                 # CPM added to every value before CLR

# Other
REMOVE_REGION_EFFECT = False   # True = remove differences between brain regions before the PCA
TOP_LOADINGS = 15              # bars per PC in the loadings figure
BIPLOT_ARROWS = 8              # isoform arrows in the biplot
SHOW_FIGURES = False           # True = also open every figure in a window (there are many)

MATRIX_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv"
GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
CSV_FOLDER = ROOT_FOLDER / "0_PCA" / "CSV"
FIGURE_FOLDER = ROOT_FOLDER / "0_PCA" / "Figures"


def check_settings():
    """Stop straight away on a mistyped setting, before the slow loading."""
    allowed = {
        "GENE_TRANSFORM": (GENE_TRANSFORM, ("log2", "clr", "none")),
        "ISOFORM_ABSOLUTE_TRANSFORM": (ISOFORM_ABSOLUTE_TRANSFORM, ("log2", "clr", "none")),
        "ISOFORM_RELATIVE_TRANSFORM": (ISOFORM_RELATIVE_TRANSFORM, ("clr", "none")),
    }
    for name, (value, options) in allowed.items():
        if value not in options:
            raise ValueError(f'{name} is "{value}" but must be one of: {", ".join(options)}')
    if isinstance(GENES, str):
        raise ValueError('GENES must be a list, e.g. ["MEF2C"]')
    if not isinstance(N_PCS, int) or N_PCS < 1:
        raise ValueError("N_PCS must be a whole number, 1 or more")


def settings_tag(transform, filter_tag):
    """The part of the file name that records the settings, e.g. "log2_cpm1_frac80%"."""
    parts = [f"clr{CLR_PSEUDOCOUNT:g}" if transform == "clr" else transform, filter_tag]
    parts += ["uncentred"] * (not MEAN_CENTRE) + ["unitvar"] * UNIT_VARIANCE
    parts += ["noregion"] * REMOVE_REGION_EFFECT
    return "_".join(parts)


def save_figure(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.png", dpi=200, bbox_inches="tight")
    if not SHOW_FIGURES:
        plt.close(fig)


def analyse(values, folder_name, file_name, title, labels, short_labels=None, gene_total=None):
    """PCA of one transformed table (variables x samples): prints a summary, saves the CSVs and figures.

    labels       = variable -> name in the loadings figure
    short_labels = variable -> name on the biplot arrows (None = no biplot)
    gene_total   = the gene's CPM per sample, added to the metadata heatmap (isoform PCA only)"""
    regions = pd.Series({sample: region_of(sample) for sample in values.columns})
    conditions = pd.Series({sample: disease_of(sample) for sample in values.columns})
    if REMOVE_REGION_EFFECT:
        values = remove_group_effect(values, regions)
        title += ", region effect removed"
    result = run_pca(values, N_PCS, MEAN_CENTRE, UNIT_VARIANCE)
    n_variables, n_samples = len(result.loadings), len(result.scores)
    pcs = result.scores.columns

    # How much of each PC follows the sample information
    association = pd.DataFrame({"Region": eta_squared(result.scores, regions),
                                "Condition": eta_squared(result.scores, conditions)})
    if gene_total is not None:
        association["Gene total"] = r_squared(result.scores, np.log2(gene_total + 1))
    association = association.T

    print(f"\n=== {title} ===")
    print(f"{n_variables} variables x {n_samples} samples; {len(pcs)} PCs kept")
    summary = pd.concat([result.explained[pcs].rename("variance").to_frame().T, association])
    print(summary.iloc[:, :6].round(3).to_string())

    # ---- CSVs ----
    csv_folder = CSV_FOLDER / folder_name
    csv_folder.mkdir(parents=True, exist_ok=True)
    scores = result.scores.copy()
    scores.insert(0, "region", regions)
    scores.insert(1, "condition", conditions)
    scores.to_csv(csv_folder / f"{file_name}_scores.csv", index_label="sample")
    loadings = result.loadings.copy()
    loadings.insert(0, "label", [labels[name] for name in loadings.index])
    loadings.to_csv(csv_folder / f"{file_name}_loadings.csv", index_label="variable")
    variance = pd.DataFrame({"variance_explained": result.explained,
                             "cumulative": result.explained.cumsum()}).join(association.T)
    variance.to_csv(csv_folder / f"{file_name}_variance.csv", index_label="PC")

    # ---- Figures ----
    folder = FIGURE_FOLDER / folder_name
    title = f"{title}\n{n_variables} {'genes' if gene_total is None else 'isoforms'}, {n_samples} adult samples"
    save_figure(pca_plots.plot_scree(result, title), folder, f"{file_name}_scree")
    save_figure(pca_plots.plot_top_loadings(result, labels, TOP_LOADINGS, title), folder, f"{file_name}_loadings")
    chance = (f"By chance: region about {(regions.nunique() - 1) / (n_samples - 1):.2f}, "
              f"condition about {(conditions.nunique() - 1) / (n_samples - 1):.2f}")
    save_figure(pca_plots.plot_metadata_heatmap(association, title, chance), folder, f"{file_name}_metadata")
    if len(pcs) >= 2:
        save_figure(pca_plots.plot_scores(result, regions, conditions, title), folder, f"{file_name}_scores")
        if short_labels is not None:
            fig = pca_plots.plot_biplot(result, regions, conditions, short_labels, BIPLOT_ARROWS, title)
            save_figure(fig, folder, f"{file_name}_biplot")
    else:
        print("  Only one PC, so no scatter plots")
    return result, regions, conditions


def gene_pca(matrix, isoform_gene):
    gene_cpm = matrix.groupby(isoform_gene, sort=False).sum()
    filter_tag = "unfiltered"
    if FILTER_GENES:
        n_before = len(gene_cpm)
        gene_cpm = gene_cpm.loc[expressed_genes(gene_cpm, MIN_CPM, MIN_FRACTION_SAMPLES)]
        filter_tag = f"cpm{MIN_CPM:g}_frac{MIN_FRACTION_SAMPLES:.0%}"
        print(f"\nGene filter (CPM > {MIN_CPM} in >= {MIN_FRACTION_SAMPLES:.0%} of samples): "
              f"kept {len(gene_cpm)} of {n_before} genes")
    if len(gene_cpm) < 2:
        raise ValueError("Fewer than 2 genes pass the filter: lower MIN_CPM or MIN_FRACTION_SAMPLES")
    values = transform_expression(gene_cpm, GENE_TRANSFORM, CLR_PSEUDOCOUNT)
    analyse(values, "genes", f"genes_{settings_tag(GENE_TRANSFORM, filter_tag)}",
            f"Gene PCA ({GENE_TRANSFORM})", labels={gene: gene for gene in gene_cpm.index})


def isoform_pca(gene, matrix, isoform_gene, gtf_isoform_gene):
    """Absolute and relative isoform PCA of one gene."""
    all_isoforms = matrix[isoform_gene == gene]
    gene_total = all_isoforms.sum()

    # Samples without the gene have no isoform shares, so they are left out of both analyses
    expressed = gene_total > 0
    if not expressed.all():
        print(f"\n{gene}: left out {(~expressed).sum()} samples where the gene is not expressed")
        all_isoforms, gene_total = all_isoforms.loc[:, expressed], gene_total[expressed]

    isoforms, filter_tag = all_isoforms, "unfiltered"
    if FILTER_ISOFORMS:
        kept = filter_isoforms(all_isoforms, isoform_gene, [gene], MIN_SHARE_PCT).index
        isoforms, filter_tag = all_isoforms.loc[kept], f"share{MIN_SHARE_PCT:g}pct"
        print(f"\n{gene}: isoform filter (mean share >= {MIN_SHARE_PCT}%) kept {len(isoforms)} of "
              f"{len(all_isoforms)} isoforms, {(isoforms.sum() / gene_total).mean():.0%} of the gene's "
              f"expression; {(isoforms == 0).to_numpy().mean():.0%} of their values are 0")
    if len(isoforms) < 2:
        print(f"{gene}: SKIPPED, PCA needs at least 2 isoforms")
        return

    # Number the isoforms as in the other figures (all of the gene's isoforms, 1 = highest mean share)
    mean_share = mean_isoform_share(matrix[isoform_gene == gene], isoform_gene)
    ranked = rank_isoforms_by_share(gtf_isoform_gene.index[gtf_isoform_gene == gene], mean_share)
    short_labels = {isoform: f"#{number}" for number, isoform in enumerate(ranked, start=1)}
    labels = {isoform: f"{short} {isoform}" for isoform, short in short_labels.items()}

    absolute = transform_expression(isoforms, ISOFORM_ABSOLUTE_TRANSFORM, CLR_PSEUDOCOUNT)
    if ISOFORM_RELATIVE_TRANSFORM == "clr":
        # CLR of the CPM = CLR of the shares, because the gene total cancels out (see functions/pca/pca.py)
        relative = transform_expression(isoforms, "clr", CLR_PSEUDOCOUNT)
    else:
        relative = isoforms / gene_total * 100   # % of the gene's FULL total, not rescaled

    results = {}
    for kind, values, transform in (("absolute", absolute, ISOFORM_ABSOLUTE_TRANSFORM),
                                    ("relative", relative, ISOFORM_RELATIVE_TRANSFORM)):
        results[kind], regions, conditions = analyse(
            values, gene, f"{gene}_{kind}_{settings_tag(transform, filter_tag)}",
            f"{gene} isoform PCA, {kind} abundance ({transform})", labels, short_labels, gene_total)

    if all("PC2" in result.scores for result in results.values()):
        fig = pca_plots.plot_side_by_side(
            results["absolute"], results["relative"],
            f"Absolute abundance ({ISOFORM_ABSOLUTE_TRANSFORM})",
            f"Relative abundance ({ISOFORM_RELATIVE_TRANSFORM})", regions, conditions,
            f"{gene}: how much of each isoform (left) vs which isoforms are used (right)")
        tag = f"{ISOFORM_ABSOLUTE_TRANSFORM}_vs_{settings_tag(ISOFORM_RELATIVE_TRANSFORM, filter_tag)}"
        save_figure(fig, FIGURE_FOLDER / gene, f"{gene}_{tag}_absolute_vs_relative")


def main():
    check_settings()
    matrix = load_matrix(MATRIX_PATH)
    matrix = matrix[[name for name in matrix.columns if "_Fetal_" not in name]]   # 49 -> 45 samples
    gtf_isoform_gene = read_isoform_genes(GTF_PATH)
    isoform_gene = gtf_isoform_gene[matrix.index]
    if RUN_ISOFORM_PCA:
        unknown = [gene for gene in GENES if gene not in set(isoform_gene)]
        if unknown:
            raise ValueError(f"Not in the data (check spelling and capitals): {', '.join(unknown)}")

    if RUN_GENE_PCA:
        gene_pca(matrix, isoform_gene)
    if RUN_ISOFORM_PCA:
        for gene in GENES:
            isoform_pca(gene, matrix, isoform_gene, gtf_isoform_gene)

    print(f"\nSaved tables in {CSV_FOLDER} and figures in {FIGURE_FOLDER}")
    if SHOW_FIGURES:
        plt.show()   # opens all figure windows (script pauses until they are closed)


if __name__ == "__main__":
    main()
