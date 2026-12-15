"""
Principal component analysis (PCA) of one gene's isoforms.

    rows    = samples  (the 45 adults; the 4 fetal samples are dropped, as in the rest of the pipeline)
    columns = isoforms (those with a mean share of at least 1.5% of the gene, as in 3a)

Two versions, on the same isoforms, which answer different questions:
    cpm       log2(CPM + 1) of each isoform:  which isoforms' AMOUNTS vary together?
    fraction  each isoform's % of the gene's total CPM in that sample:  how does the MIX of
              isoforms change between samples?
Careful with fractions: they add up to 100%, so when one isoform's share rises others must fall,
even if their amounts haven't changed. Opposite loadings are therefore not proof that one isoform
replaces another - check the CPMs too.

The steps, done with eigenvectors so each one can be followed:
    1. Measure     cpm: log2(CPM + 1), so a few very highly expressed isoforms don't decide everything
                   fraction: 100 * isoform CPM / gene total CPM (all isoforms); no log needed
    2. Centre      subtract each isoform's mean                        -> X  (samples x isoforms)
    3. Covariance  C = X^T X / (n - 1)                                 -> C  (isoforms x isoforms)
    4. Eigen       solve C v = lambda v, sort by lambda (largest = PC1)
                     v (eigenvector)     = the PC's direction; its entries are the LOADINGS
                     lambda (eigenvalue) = the variance along that PC
    5. Project     X v = the SCORES, one per sample

With n samples there are at most n - 1 PCs with any variance (44 here), however many isoforms the
gene has, because centring uses up one degree of freedom.

The sign of a PC is arbitrary (v and -v are both solutions). Here it is set so that the isoform with
the largest loading is positive. Only relative signs mean anything: isoforms with opposite signs
on a PC move in opposite directions along it.

PCA describes which isoforms vary together. It does not show that an isoform causes anything.

Run (asks for a gene if you don't give one):
    python "Principle Component Analysis/.py/isoform_pca.py" MEF2C             # uses MEASURE below
    python "Principle Component Analysis/.py/isoform_pca.py" MEF2C fraction    # or cpm, or both

Outputs, in CSV/<gene>/<cpm or fraction>/ and Figures/<gene>/<cpm or fraction>/
(running the same gene and measure again overwrites them):
    input_matrix.csv        samples x isoforms, after steps 1-2 (this is X)
    covariance_matrix.csv   isoforms x isoforms (this is C)
    explained_variance.csv  eigenvalue, % and cumulative % for each PC
    loadings.csv            isoforms x PCs, with each isoform's number, mean CPM and mean share
    scores.csv              samples x PCs, with region, disease and the gene's total CPM
    1_scree.png             how much variance each PC explains
    2_scores.png            samples on PC1 and PC2, by region and by disease
    3_loadings.png          the isoforms with the largest loadings on PC1 and PC2
    4_covariance.png        the covariance matrix, for the isoforms that vary most
    5_scores_vs_total.png   does a PC just follow the gene's overall expression?

Isoform numbers (1 = highest mean share in adults) are the same as in the isoform visualisation.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import (
    disease_of, load_matrix, mean_isoform_share, rank_isoforms_by_share, read_isoform_genes,
    region_of,
)


# --- Settings (change these, not the code below) ---------------------------
MEASURE = "both"
# "cpm", "fraction" or "both". Used when you don't give one on the command line.
MIN_MEAN_SHARE = 1.5
# Keep isoforms with at least this mean % share (the same filter as 3a), for cpm and fraction.
# Rare isoforms are mostly noise, and the log makes that noise look large. 0 = every isoform.
SCALE_TO_UNIT_VARIANCE = False
# True = also divide each isoform by its standard deviation, so all isoforms count equally
# (C is then the correlation matrix). This gives rare, noisy isoforms as much weight as common ones.
N_SCREE = 15       # PCs shown in the scree plot
N_LOADINGS = 15    # isoforms shown per PC in the loadings plot
N_HEATMAP = 30     # isoforms shown in the covariance plot (the CSV always has all of them)

GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
MATRIX_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv"
OUTPUT_FOLDER = Path(__file__).resolve().parents[1]

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, GREY, GRID = "#191919", "#666666", "#e7e7e7"
# Each group has a colour AND a marker shape, so it can be read without colour
REGION_STYLES = {"DLPFC": (BLUE, "o"), "Hippocampus": (ORANGE, "s"), "Caudate": (AQUA, "^")}
DISEASE_STYLES = {"Control": (BLUE, "o"), "Bipolar": (ORANGE, "s"),
                  "MDD": (AQUA, "^"), "Schizo": (VIOLET, "D")}
MEASURE_NAMES = {"cpm": "log2(CPM + 1)", "fraction": "isoform share (%)"}
DIVERGING = LinearSegmentedColormap.from_list("blue_grey_red", ["#257de0", "#efefef", "#dc3c3d"])


# --- Data and PCA -----------------------------------------------------------

def load_gene(gene):
    """CPM of every isoform of `gene` (samples x isoforms), and each isoform's number."""
    matrix = load_matrix(str(MATRIX_PATH))
    matrix = matrix[[name for name in matrix.columns if "_Fetal_" not in name]]   # adults only
    isoform_gene = read_isoform_genes(str(GTF_PATH)).reindex(matrix.index)
    names = {name.upper(): name for name in isoform_gene.unique()}
    if gene.upper() not in names:
        similar = sorted(name for name in names.values() if gene.upper() in name.upper())[:10]
        sys.exit(f"'{gene}' is not in the data." + (f" Similar: {', '.join(similar)}" if similar else ""))
    gene = names[gene.upper()]

    rows = isoform_gene == gene
    cpm = matrix.loc[rows]
    share = mean_isoform_share(cpm, isoform_gene[rows])
    ranked = rank_isoforms_by_share(cpm.index, share)
    number = pd.Series(range(1, len(ranked) + 1), index=ranked)

    return gene, cpm.loc[ranked].T, number   # isoform 1 first


def measure_isoforms(all_cpm, measure):
    """Step 1: the table PCA is run on (samples x isoforms), after the isoform filter."""
    total = all_cpm.sum(axis=1)                       # ALL the gene's isoforms, before filtering
    expressed = total > 0                             # a share of nothing is undefined
    shares = 100 * all_cpm[expressed].div(total[expressed], axis=0)
    if measure == "cpm":
        values = np.log2(all_cpm + 1)
    else:
        values = shares
        if not expressed.all():
            print(f"fraction: {(~expressed).sum()} sample(s) with no expression of the gene left out")
    keep = shares.mean() >= MIN_MEAN_SHARE            # the same isoforms for both measures
    # An isoform that never changes has no variance, so it can't contribute (and can't be scaled)
    return values.loc[:, keep & (values.nunique() > 1)]


def run_pca(values):
    """Steps 2-5 from the top of this file."""
    x = values - values.mean()                                  # centre each isoform
    if SCALE_TO_UNIT_VARIANCE:
        x = x / x.std()                               # pandas std divides by n - 1
    n_samples, n_isoforms = x.shape
    covariance = x.T @ x / (n_samples - 1)

    # eigh = eigenvalues/eigenvectors of a symmetric matrix; it returns them smallest first
    eigenvalues, eigenvectors = np.linalg.eigh(covariance.to_numpy())
    n_pcs = min(n_samples - 1, n_isoforms)            # the rest have zero variance
    eigenvalues = eigenvalues[::-1][:n_pcs].clip(min=0)
    eigenvectors = eigenvectors[:, ::-1][:, :n_pcs]

    largest = np.abs(eigenvectors).argmax(axis=0)     # fix the arbitrary sign of each PC
    eigenvectors = eigenvectors * np.sign(eigenvectors[largest, np.arange(n_pcs)])

    pcs = [f"PC{i}" for i in range(1, n_pcs + 1)]
    loadings = pd.DataFrame(eigenvectors, index=x.columns, columns=pcs)
    scores = x @ loadings
    percent = 100 * eigenvalues / np.trace(covariance.to_numpy())   # trace = total variance
    variance = pd.DataFrame({"eigenvalue": eigenvalues, "percent": percent,
                             "cumulative_percent": percent.cumsum()}, index=pcs)
    return x, covariance, variance, loadings, scores


# --- Plots --------------------------------------------------------------------

def tidy(axes, grid="both"):
    axes.spines[["top", "right"]].set_visible(False)
    axes.spines[["left", "bottom"]].set_color("#c2c2c2")
    axes.tick_params(colors=GREY)
    axes.grid(axis=grid, color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)


def save(figure, path):
    figure.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(figure)


def axis_label(variance, pc):
    return f"{pc} score ({variance.loc[pc, 'percent']:.1f}% of variance)"


def plot_scree(gene, measure, variance, path):
    shown = variance.head(N_SCREE)
    figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    bars = left.bar(shown.index, shown["percent"], color=BLUE, width=0.7)
    left.bar_label(bars, fmt="%.1f", fontsize=8, color=INK, padding=2)
    left.set_ylabel("Variance explained (%)")
    left.set_title("Each PC")
    right.plot(variance["cumulative_percent"].to_numpy(), color=BLUE, linewidth=2)
    ticks = range(0, len(variance), max(1, len(variance) // 8))
    right.set_xticks(ticks, [variance.index[i] for i in ticks])
    right.set_ylim(0, 105)
    right.set_ylabel("Cumulative variance explained (%)")
    right.set_title(f"Running total, all {len(variance)} PCs")
    for axes in (left, right):
        tidy(axes, "y")
    left.tick_params(axis="x", rotation=45)
    figure.suptitle(f"{gene} ({measure}): variance explained by each principal component")
    save(figure, path)


def scatter_groups(axes, x, y, groups, styles):
    """One colour + marker per group."""
    for group, (colour, marker) in styles.items():
        chosen = (groups == group).to_numpy()
        axes.scatter(x[chosen], y[chosen], color=colour, marker=marker, s=60,
                     edgecolor="white", linewidth=0.8, label=f"{group} ({chosen.sum()})")
    axes.legend(fontsize=8)


def plot_scores(gene, measure, scores, info, variance, path):
    figure, panels = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for axes, column, styles in [(panels[0], "region", REGION_STYLES),
                                 (panels[1], "disease", DISEASE_STYLES)]:
        scatter_groups(axes, scores["PC1"], scores["PC2"], info[column], styles)
        axes.set_xlabel(axis_label(variance, "PC1"))
        axes.set_ylabel(axis_label(variance, "PC2"))
        axes.set_title(f"By {column}")
        tidy(axes)
    figure.suptitle(f"{gene} ({measure}): each point is one sample")
    save(figure, path)


def plot_loadings(gene, measure, loadings, labels, variance, path):
    figure, panels = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    for axes, pc in zip(panels, ["PC1", "PC2"]):
        top = loadings[pc].abs().nlargest(N_LOADINGS).index
        values = loadings.loc[top, pc].sort_values()
        axes.barh(labels[values.index], values, height=0.7,
                  color=[BLUE if value > 0 else ORANGE for value in values])
        axes.axvline(0, color=GREY, linewidth=0.8)
        axes.set_xlabel(f"{pc} loading")
        axes.set_title(f"{pc} ({variance.loc[pc, 'percent']:.1f}% of variance)")
        tidy(axes, "x")
    figure.suptitle(f"{gene} ({measure}): the {min(N_LOADINGS, len(loadings))} isoforms with the largest loadings "
                    f"(of {len(loadings)})\nsame side of 0 = vary together, opposite sides = vary oppositely")
    save(figure, path)


def plot_covariance(gene, measure, covariance, labels, path):
    variances = pd.Series(np.diag(covariance), index=covariance.index)
    top = variances.nlargest(N_HEATMAP).index
    shown = covariance.loc[top, top].to_numpy()
    limit = np.abs(shown).max()
    figure, axes = plt.subplots(figsize=(11, 9.5), layout="constrained")
    image = axes.imshow(shown, cmap=DIVERGING, vmin=-limit, vmax=limit)
    axes.set_xticks(range(len(top)), labels[top], rotation=90, fontsize=7)
    axes.set_yticks(range(len(top)), labels[top], fontsize=7)
    kind = "Correlation" if SCALE_TO_UNIT_VARIANCE else "Covariance"
    figure.colorbar(image, ax=axes, label=f"{kind} of {MEASURE_NAMES[measure]}", shrink=0.8)
    axes.set_title(f"{gene} ({measure}): {kind.lower()} matrix, {len(top)} most variable isoforms "
                   f"(of {len(covariance)})\ndiagonal = each isoform's own variance")
    save(figure, path)


def plot_scores_vs_total(gene, measure, scores, info, variance, path):
    log_total = np.log2(info["gene_total_cpm"] + 1)
    figure, panels = plt.subplots(1, 2, figsize=(13, 5.5), layout="constrained")
    for axes, pc in zip(panels, ["PC1", "PC2"]):
        rho = scores[pc].corr(info["gene_total_cpm"], method="spearman")
        scatter_groups(axes, log_total, scores[pc], info["region"], REGION_STYLES)
        axes.set_xlabel(f"Total {gene} expression, log2(CPM + 1)")
        axes.set_ylabel(axis_label(variance, pc))
        axes.set_title(f"{pc}: Spearman rho = {rho:.2f}")
        tidy(axes)
    figure.suptitle(f"{gene} ({measure}): does the PC follow the gene's overall expression?")
    save(figure, path)


# --- Main -----------------------------------------------------------------------

def analyse(gene, all_cpm, number, measure):
    """Run the PCA for one measure, save the tables and figures, and print a summary."""
    values = measure_isoforms(all_cpm, measure)
    if values.shape[1] < 2 or values.shape[0] < 3:
        print(f"\n{gene} ({measure}): {values.shape[1]} usable isoform(s) in {values.shape[0]} samples; "
              "PCA needs at least 2 isoforms and 3 samples. Skipped.")
        return
    x, covariance, variance, loadings, scores = run_pca(values)

    samples = values.index.to_series()
    total = all_cpm.sum(axis=1)                       # total of ALL isoforms
    info = pd.DataFrame({"region": samples.map(region_of), "disease": samples.map(disease_of),
                         "gene_total_cpm": total[values.index]})
    share = (100 * all_cpm.div(total.where(total > 0), axis=0)).mean()
    isoform_info = pd.DataFrame({"isoform_number": number, "mean_cpm": all_cpm.mean(),
                                 "mean_share_pct": share}).loc[values.columns]
    # "G54577.2758.nnc" -> "1. 2758.nnc"
    labels = pd.Series({i: f"{number[i]}. {i.split('.', 1)[1]}" for i in values.columns})

    csv_folder = OUTPUT_FOLDER / "CSV" / gene / measure
    figure_folder = OUTPUT_FOLDER / "Figures" / gene / measure
    csv_folder.mkdir(parents=True, exist_ok=True)
    figure_folder.mkdir(parents=True, exist_ok=True)

    x.to_csv(csv_folder / "input_matrix.csv", index_label="sample", float_format="%.6g")
    covariance.to_csv(csv_folder / "covariance_matrix.csv", index_label="isoform_id", float_format="%.6g")
    variance.to_csv(csv_folder / "explained_variance.csv", index_label="pc", float_format="%.6g")
    isoform_info.join(loadings).to_csv(csv_folder / "loadings.csv", index_label="isoform_id",
                                       float_format="%.6g")
    info.join(scores).to_csv(csv_folder / "scores.csv", index_label="sample", float_format="%.6g")

    plot_scree(gene, measure, variance, figure_folder / "1_scree.png")
    plot_scores(gene, measure, scores, info, variance, figure_folder / "2_scores.png")
    plot_loadings(gene, measure, loadings, labels, variance, figure_folder / "3_loadings.png")
    plot_covariance(gene, measure, covariance, labels, figure_folder / "4_covariance.png")
    plot_scores_vs_total(gene, measure, scores, info, variance, figure_folder / "5_scores_vs_total.png")

    print(f"\n=== {gene}, {measure}: {values.shape[0]} samples x {values.shape[1]} isoforms "
          f"({all_cpm.shape[1] - values.shape[1]} left out) ===")
    if MIN_MEAN_SHARE > 0:
        print(f"These isoforms make up {isoform_info['mean_share_pct'].sum():.0f}% of {gene} expression on average")
    print(variance.head(5).round(2).to_string())
    for pc in loadings.columns[:2]:
        rho = scores[pc].corr(info["gene_total_cpm"], method="spearman")
        print(f"\n{pc}: Spearman rho with total {gene} CPM = {rho:.2f}. Largest loadings:")
        for isoform in loadings[pc].abs().nlargest(5).index:
            row = isoform_info.loc[isoform]
            print(f"   {loadings.loc[isoform, pc]:+.2f}  {labels[isoform]}  "
                  f"(mean CPM {row['mean_cpm']:.1f}, mean share {row['mean_share_pct']:.1f}%)")
    print(f"\nTables:  {csv_folder}\nFigures: {figure_folder}")


def main():
    gene = sys.argv[1] if len(sys.argv) > 1 else input("Gene name (e.g. MEF2C): ").strip()
    measure = (sys.argv[2] if len(sys.argv) > 2 else MEASURE).lower()
    if not gene:
        sys.exit("No gene given.")
    if measure not in ("cpm", "fraction", "both"):
        sys.exit(f"'{measure}' is not a measure. Use cpm, fraction or both.")
    print("Loading data...")
    gene, all_cpm, number = load_gene(gene)
    for one in (["cpm", "fraction"] if measure == "both" else [measure]):
        analyse(gene, all_cpm, number, one)


if __name__ == "__main__":
    main()
