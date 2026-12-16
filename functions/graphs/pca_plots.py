"""Figures for 0_PCA/.py/PCA.py. Every function returns a matplotlib figure; the caller saves it."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

# Colour = region, marker shape = condition, in every figure. (Colour-blind-safe for 3 groups.)
REGION_COLOURS = {"Caudate": "#257de0", "DLPFC": "#f47230", "Hippocampus": "#00b894"}
CONDITION_MARKERS = {"Control": "o", "MDD": "s", "Bipolar": "^", "Schizo": "D"}
BLUE = "#257de0"
INK, GREY = "#191919", "#666666"


def _tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)


def _axis_label(result, pc):
    return f"{pc} ({result.explained[pc]:.1%} of variance)"


def _draw_scores(ax, result, pc_x, pc_y, regions, conditions):
    """One scatter panel: each point = one sample. Samples over 3 SD out on either axis are named."""
    scores = result.scores
    ax.axhline(0, color="#dddddd", linewidth=0.8, zorder=0)
    ax.axvline(0, color="#dddddd", linewidth=0.8, zorder=0)
    for sample in scores.index:
        ax.scatter(scores.at[sample, pc_x], scores.at[sample, pc_y], s=48,
                   color=REGION_COLOURS[regions[sample]], marker=CONDITION_MARKERS[conditions[sample]],
                   edgecolor="white", linewidth=0.8, zorder=2)
    pair = scores[[pc_x, pc_y]]
    far_out = (((pair - pair.mean()) / pair.std()).abs() > 3).any(axis=1)
    middle = np.mean(ax.get_xlim())
    for sample in scores.index[far_out]:
        left_half = scores.at[sample, pc_x] < middle   # write towards the middle of the panel
        ax.annotate(sample.split("_")[-1], (scores.at[sample, pc_x], scores.at[sample, pc_y]),
                    xytext=(7 if left_half else -7, 0), textcoords="offset points",
                    ha="left" if left_half else "right", va="center", fontsize=7, color=GREY)
    ax.set_xlabel(_axis_label(result, pc_x))
    ax.set_ylabel(_axis_label(result, pc_y))
    _tidy(ax)


def _sample_legend(fig):
    """Region and condition keys, to the right of the panels."""
    def key(label, **style):
        return Line2D([], [], linestyle="", markersize=7, label=label, **style)
    regions = [key(name, marker="o", color=colour) for name, colour in REGION_COLOURS.items()]
    conditions = [key(name, marker=marker, color=GREY) for name, marker in CONDITION_MARKERS.items()]
    fig.legend(handles=regions, title="Region", loc="lower left", bbox_to_anchor=(1.0, 0.52),
               frameon=False, alignment="left")
    fig.legend(handles=conditions, title="Condition", loc="upper left", bbox_to_anchor=(1.0, 0.48),
               frameon=False, alignment="left")


def plot_scree(result, title):
    """Bars = variance explained by each kept PC, line = running total."""
    percent = result.explained[result.scores.columns] * 100
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(1, len(percent) + 1)
    ax.bar(x, percent, color=BLUE, width=0.7, label="Each PC")
    ax.plot(x, percent.cumsum(), color=INK, marker="o", markersize=5, linewidth=1.5, label="Running total")
    ax.set_xticks(x, percent.index, rotation=45 if len(x) > 12 else 0)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Variance explained (%)")
    ax.set_title(title, fontsize=11)
    ax.legend(frameon=False, loc="center right")
    ax.grid(axis="y", color="#eeeeee")
    _tidy(ax)
    fig.tight_layout()
    return fig


def plot_scores(result, regions, conditions, title):
    """PC1 vs PC2 and, if they exist, PC3 vs PC4."""
    pairs = [pair for pair in (("PC1", "PC2"), ("PC3", "PC4")) if pair[1] in result.scores]
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.6 * len(pairs), 5), squeeze=False)
    for ax, (pc_x, pc_y) in zip(axes[0], pairs):
        _draw_scores(ax, result, pc_x, pc_y, regions, conditions)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _sample_legend(fig)
    return fig


def plot_top_loadings(result, labels, n_top, title):
    """For PC1 to PC4: the n_top genes / isoforms with the largest loadings, sign kept."""
    pcs = list(result.loadings.columns[:4])
    n_top = min(n_top, len(result.loadings))
    fig, axes = plt.subplots(1, len(pcs), figsize=(4.1 * len(pcs), 0.27 * n_top + 1.6), squeeze=False)
    for ax, pc in zip(axes[0], pcs):
        loading = result.loadings[pc]
        loading = loading[loading.abs().nlargest(n_top).index][::-1]   # largest at the top
        ax.barh(range(n_top), loading, color=BLUE, height=0.7)
        ax.set_yticks(range(n_top), [labels[name] for name in loading.index], fontsize=7)
        ax.axvline(0, color=GREY, linewidth=0.8)
        ax.set_xlabel("Loading")
        ax.set_title(_axis_label(result, pc), fontsize=9)
        _tidy(ax)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def plot_metadata_heatmap(association, title, note):
    """association = metadata x PCs table of fractions from 0 to 1."""
    n_rows, n_columns = association.shape
    fig, ax = plt.subplots(figsize=(0.75 * n_columns + 3.2, 0.6 * n_rows + 2))
    image = ax.imshow(association, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for row in range(n_rows):
        for column in range(n_columns):
            value = association.iat[row, column]
            ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if value > 0.55 else INK)
    ax.set_xticks(range(n_columns), association.columns)
    ax.set_yticks(range(n_rows), association.index)
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    ax.set_title(title, fontsize=11)
    ax.set_xlabel(note, fontsize=8, color=GREY)
    fig.colorbar(image, ax=ax, label="Fraction explained")
    fig.tight_layout()
    return fig


def plot_biplot(result, regions, conditions, short_labels, n_arrows, title):
    """PC1 vs PC2 samples, plus an arrow for each of the n_arrows isoforms with the longest loadings.
    A sample lying in an arrow's direction has more of that isoform than average. Arrows are all
    stretched by the same factor to fit the panel, so only their direction and RELATIVE length matter."""
    fig, ax = plt.subplots(figsize=(6.6, 6))
    _draw_scores(ax, result, "PC1", "PC2", regions, conditions)
    loading = result.loadings[["PC1", "PC2"]]
    length = np.hypot(loading["PC1"], loading["PC2"])
    longest = length.nlargest(n_arrows).index
    stretch = 0.9 * (result.scores[["PC1", "PC2"]].abs().max() / loading.loc[longest].abs().max()).min()
    for name in longest:
        x, y = loading.loc[name] * stretch
        ax.annotate("", (x, y), xytext=(0, 0), zorder=3,
                    arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1.1, "shrinkA": 0, "shrinkB": 0})
        ax.annotate(short_labels[name], (x, y), zorder=4, textcoords="offset points",
                    xytext=(9 * x / np.hypot(x, y), 9 * y / np.hypot(x, y)), ha="center", va="center",
                    fontsize=9, fontweight="bold", color=INK,
                    bbox={"boxstyle": "round,pad=0.1", "facecolor": "white", "edgecolor": "none", "alpha": 0.75})
    ax.set_title(title, fontsize=11)
    fig.tight_layout()
    _sample_legend(fig)
    return fig


def plot_side_by_side(left, right, left_title, right_title, regions, conditions, title):
    """PC1 vs PC2 of two PCAs of the same samples."""
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 5))
    for ax, result, panel_title in zip(axes, (left, right), (left_title, right_title)):
        _draw_scores(ax, result, "PC1", "PC2", regions, conditions)
        ax.set_title(panel_title, fontsize=10)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _sample_legend(fig)
    return fig
