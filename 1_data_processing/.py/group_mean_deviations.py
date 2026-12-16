"""
Group mean deviations: how far does each gene's group mean sit from its overall mean?

For every gene (gene CPM = sum of its isoforms' CPM, per sample, 45 adult samples):
  1. Grand mean   = mean gene CPM over ALL adult samples.
  2. Region means = mean gene CPM over the samples of each brain region (Caudate / DLPFC / Hippocampus).
     Region deviation = region mean - grand mean.
  3. Condition means = mean gene CPM over the samples of each condition (Control / MDD / Bipolar / Schizo),
     ignoring region. Condition deviation = condition mean - grand mean.
  Each grouping is done SEPARATELY (marginal means). The design is unbalanced, so a condition
  deviation can partly reflect which regions that condition's samples came from - the printed
  sample table shows how mixed the groups are.

Deviations are reported three ways:
  dev_<group>     = group mean - grand mean                  (CPM; dominated by highly expressed genes)
  log2fc_<group>  = log2((group mean + 1) / (grand mean + 1)) (scale-free: comparable across genes)
  eta2_<grouping> = between-group sum of squares / total sum of squares
                  = fraction of the gene's variance across samples explained by the grouping (0 to 1).
                    With no real effect it is about (groups - 1) / (samples - 1) by chance alone
                    (region: 2/44 = 0.045, condition: 3/44 = 0.068) - shown as dashed lines in the plots.

Outputs:
  1_data_processing/CSV/gene_cpm_group_deviations_adults.csv   one row per gene, all the numbers above
  1_data_processing/Figures/gene_deviation_log2fc_by_group.png   distribution of log2FC per group
  1_data_processing/Figures/gene_deviation_eta2_region_vs_condition.png   which genes follow region / condition
  1_data_processing/Figures/gene_deviation_heatmap_top_genes.png   log2FC of the most group-driven genes

Run with:  python 1_data_processing/.py/group_mean_deviations.py
"""

# --- Imports ---------------------------------------------------------------
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import load_matrix, read_isoform_genes, region_of, disease_of
from functions.filtering.expression_filters import expressed_genes


# --- Settings (change these, not the code below) ---------------------------
MATRIX_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv")
GTF_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf")
CSV_PATH = str(ROOT_FOLDER / "1_data_processing" / "CSV" / "gene_cpm_group_deviations_adults.csv")
FIGURE_FOLDER = ROOT_FOLDER / "1_data_processing" / "Figures"

FILTER_LOW_EXPRESSION = True   # same filter as gene_spearman.py: keep genes with
MIN_CPM = 1                    # CPM > MIN_CPM in at least
MIN_FRACTION_SAMPLES = 0.8     # this fraction of adult samples (-> 728 of 1057 genes)
PSEUDOCOUNT = 1                # added to means before log2 so genes near 0 CPM don't explode
TOP_GENES = 25                 # genes shown in the heatmap (per grouping, chosen by eta2)
N_PRINT = 10                   # genes listed in the printed "most affected" tables
SHOW_FIGURES = True            # False = save the figures without opening windows

# Fixed group order so colours / rows / columns are the same in every output
GROUPINGS = {
    "region": (region_of, ["Caudate", "DLPFC", "Hippocampus"]),
    "condition": (disease_of, ["Control", "MDD", "Bipolar", "Schizo"]),
}
BLUE = "#2a78d6"   # same point colour as the other figures in the project


def load_adult_gene_cpm():
    """Gene x sample CPM table for the 45 adult samples (optionally expression-filtered)."""
    df = load_matrix(MATRIX_PATH)
    df = df[[name for name in df.columns if "_Fetal_" not in name]]          # 49 -> 45 samples
    gene_cpm = df.groupby(read_isoform_genes(GTF_PATH)[df.index], sort=False).sum()
    if FILTER_LOW_EXPRESSION:
        n_before = len(gene_cpm)
        gene_cpm = gene_cpm.loc[expressed_genes(gene_cpm, MIN_CPM, MIN_FRACTION_SAMPLES)]
        print(f"Expression filter (CPM > {MIN_CPM} in >= {MIN_FRACTION_SAMPLES:.0%} of samples): "
              f"kept {len(gene_cpm)} of {n_before} genes")
    return gene_cpm


def group_deviations(gene_cpm, labels, order, grand_mean):
    """For one grouping (e.g. region): per-gene group means, deviations, log2FC and eta2.

    labels = the group of every sample (Series indexed by sample name)."""
    # Mean CPM of each gene within each group: rows = genes, columns = groups
    group_mean = gene_cpm.T.groupby(labels).mean().T[order]

    deviation = group_mean.sub(grand_mean, axis=0)                          # CPM difference
    log2fc = np.log2(group_mean.add(PSEUDOCOUNT).div(grand_mean + PSEUDOCOUNT, axis=0))

    # eta2 = sum over groups of n_group * deviation^2, divided by the total sum of squares
    group_size = labels.value_counts()[order]
    between_ss = (deviation ** 2).mul(group_size, axis=1).sum(axis=1)
    total_ss = ((gene_cpm.sub(grand_mean, axis=0)) ** 2).sum(axis=1)
    eta2 = between_ss / total_ss.replace(0, np.nan)

    return group_mean, deviation, log2fc, eta2


def plot_log2fc_distributions(log2fc_by_grouping, path):
    """One panel per grouping: box + points of every gene's log2FC for each group.
    A box shifted away from 0 = that group is generally higher / lower than average."""
    fig, axes = plt.subplots(1, len(log2fc_by_grouping), figsize=(11, 4.8), sharey=True,
                             gridspec_kw={"width_ratios": [len(v.columns) for v in log2fc_by_grouping.values()]})
    rng = np.random.default_rng(0)   # fixed jitter so the figure is identical every run
    for ax, (grouping, log2fc) in zip(axes, log2fc_by_grouping.items()):
        ax.axhline(0, color="grey", linestyle="--", linewidth=1, zorder=1)
        for i, group in enumerate(log2fc.columns):
            values = log2fc[group].dropna()
            ax.scatter(i + rng.uniform(-0.18, 0.18, len(values)), values, s=6, color=BLUE,
                       alpha=0.35, linewidth=0, zorder=2)
        ax.boxplot([log2fc[g].dropna() for g in log2fc.columns], positions=range(len(log2fc.columns)),
                   widths=0.5, showfliers=False, zorder=3,
                   medianprops={"color": "black", "linewidth": 1.5},
                   boxprops={"linewidth": 1}, whiskerprops={"linewidth": 1}, capprops={"linewidth": 1})
        ax.set_xticks(range(len(log2fc.columns)), log2fc.columns)
        ax.set_title(f"By {grouping}")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("log2( group mean CPM / overall mean CPM )")
    fig.suptitle(f"Gene deviations from the overall adult mean ({len(log2fc)} genes, one dot per gene)")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Saved figure: {path}")


def plot_eta2_scatter(eta2_region, eta2_condition, chance_region, chance_condition, path):
    """eta2 for region (x) against eta2 for condition (y), one dot per gene.
    Dots far right = gene follows brain region; dots high up = gene follows condition."""
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(eta2_region, eta2_condition, s=14, color=BLUE, alpha=0.6,
               edgecolor="white", linewidth=0.4, zorder=2)
    ax.axvline(chance_region, color="grey", linestyle="--", linewidth=1, zorder=1,
               label=f"Expected by chance (region {chance_region:.3f}, condition {chance_condition:.3f})")
    ax.axhline(chance_condition, color="grey", linestyle="--", linewidth=1, zorder=1)
    ax.plot([0, 1], [0, 1], color="#d0d0d0", linewidth=0.8, zorder=1)
    # Label the top 3 genes for each grouping; labels are stacked (12 pt apart) because the top
    # genes often sit right next to each other
    for eta2, direction in ((eta2_region, -1), (eta2_condition, 1)):
        for i, gene in enumerate(eta2.nlargest(3).index):
            ax.annotate(gene, (eta2_region[gene], eta2_condition[gene]),
                        xytext=(-6 if direction < 0 else 6, 8 + 12 * i), textcoords="offset points",
                        ha="right" if direction < 0 else "left", fontsize=8,
                        arrowprops={"arrowstyle": "-", "color": "grey", "linewidth": 0.5})
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("eta² by brain region (fraction of variance explained)")
    ax.set_ylabel("eta² by condition (fraction of variance explained)")
    ax.set_title(f"How much of each gene's variation follows region vs condition\n"
                 f"{len(eta2_region)} genes, 45 adult samples")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"Saved figure: {path}")


def plot_top_gene_heatmap(log2fc_by_grouping, eta2_by_grouping, path):
    """For each grouping, a heatmap of log2FC (rows = TOP_GENES genes with the highest eta2,
    columns = groups). Red = above the gene's overall mean, blue = below, white = no deviation."""
    # Each panel gets its OWN colour scale: region effects are several times larger than condition
    # effects, so a shared scale would make the condition panel look blank.
    # wspace leaves room for the second panel's gene names.
    fig, axes = plt.subplots(1, len(log2fc_by_grouping), figsize=(11, 0.28 * TOP_GENES + 1.8),
                             gridspec_kw={"wspace": 0.9})
    for ax, (grouping, log2fc) in zip(axes, log2fc_by_grouping.items()):
        top = log2fc.loc[eta2_by_grouping[grouping].nlargest(TOP_GENES).index]
        limit = top.abs().max().max()     # symmetric around 0 so white = no deviation
        image = ax.imshow(top.to_numpy(), cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(len(top.columns)), top.columns, rotation=30, ha="right")
        ax.set_yticks(range(len(top)), [f"{gene}  ({eta2_by_grouping[grouping][gene]:.2f})" for gene in top.index],
                      fontsize=7)
        ax.set_title(f"Top {TOP_GENES} genes by {grouping} eta²\n(eta² in brackets)", fontsize=10)
        fig.colorbar(image, ax=ax, label="log2( group mean / overall mean )", shrink=0.5, pad=0.03)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {path}")


def main():
    gene_cpm = load_adult_gene_cpm()
    samples = gene_cpm.columns
    n_samples = len(samples)

    # ---- Sample counts: how the groups overlap (unbalanced design check) ----
    regions = pd.Series([region_of(s) for s in samples], index=samples, name="region")
    conditions = pd.Series([disease_of(s) for s in samples], index=samples, name="condition")
    print(f"\n=== Adult samples ({n_samples}) by region x condition ===")
    print(pd.crosstab(regions, conditions, margins=True, margins_name="Total")
          [GROUPINGS["condition"][1] + ["Total"]].to_string())

    # ---- 1. Overall (grand) mean of every gene ----
    grand_mean = gene_cpm.mean(axis=1)
    table = pd.DataFrame({"grand_mean_cpm": grand_mean, "sd_cpm": gene_cpm.std(axis=1)})

    # ---- 2 + 3. Region and condition, each compared to the grand mean ----
    log2fc_by_grouping, eta2_by_grouping, chance = {}, {}, {}
    for grouping, (label_of, order) in GROUPINGS.items():
        labels = pd.Series([label_of(s) for s in samples], index=samples)
        group_mean, deviation, log2fc, eta2 = group_deviations(gene_cpm, labels, order, grand_mean)
        for group in order:
            table[f"mean_{group}"] = group_mean[group]
            table[f"dev_{group}"] = deviation[group]
            table[f"log2fc_{group}"] = log2fc[group]
        table[f"eta2_{grouping}"] = eta2
        log2fc_by_grouping[grouping], eta2_by_grouping[grouping] = log2fc, eta2
        chance[grouping] = (len(order) - 1) / (n_samples - 1)

        # Printed summary for this grouping
        print(f"\n=== Deviation from the overall mean, by {grouping} ===")
        summary = pd.DataFrame({
            "samples": labels.value_counts()[order],
            "median log2FC": log2fc.median(),
            "median |log2FC|": log2fc.abs().median(),
            "genes > 1.5x up": (log2fc > np.log2(1.5)).sum(),
            "genes > 1.5x down": (log2fc < -np.log2(1.5)).sum(),
        })
        print(summary.round(3).to_string())
        print(f"eta2 {grouping}: median {eta2.median():.3f} (chance ~ {chance[grouping]:.3f}); "
              f"genes with eta² > 0.5: {(eta2 > 0.5).sum()}")
        print(f"\nGenes most driven by {grouping} (highest eta2), log2FC per {grouping}:")
        top = eta2.nlargest(N_PRINT).index
        print(pd.concat([eta2[top].rename("eta2"), grand_mean[top].rename("grand_mean_cpm"),
                         log2fc.loc[top]], axis=1).round(2).to_string())

    # ---- Which grouping explains more of each gene's variation? ----
    more_region = (table["eta2_region"] > table["eta2_condition"]).sum()
    print(f"\nGenes where region explains more variance than condition: {more_region} of {len(table)}")

    # ---- Save ----
    table = table.sort_values("grand_mean_cpm", ascending=False)
    table.index.name = "gene"
    table.to_csv(CSV_PATH)
    print(f"Saved table: {CSV_PATH}")

    plot_log2fc_distributions(log2fc_by_grouping, FIGURE_FOLDER / "gene_deviation_log2fc_by_group.png")
    plot_eta2_scatter(eta2_by_grouping["region"], eta2_by_grouping["condition"],
                      chance["region"], chance["condition"],
                      FIGURE_FOLDER / "gene_deviation_eta2_region_vs_condition.png")
    plot_top_gene_heatmap(log2fc_by_grouping, eta2_by_grouping,
                          FIGURE_FOLDER / "gene_deviation_heatmap_top_genes.png")
    if SHOW_FIGURES:
        plt.show()   # opens all figure windows (script pauses until they are closed)


if __name__ == "__main__":
    main()
