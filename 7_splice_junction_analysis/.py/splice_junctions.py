"""
Splice junction analysis: which splice junctions separate the significant isoforms of an asymmetric
gene from the rest?

The idea, for one gene:
    rows    = the gene's tested isoforms (those that got a rho in 3b)
    columns = every splice junction found in those isoforms (J1, J2, ... in 5' -> 3' order)
    cell    = does this isoform use this junction?
    + a column saying whether the isoform was significant, and in which direction

                     J1  J2  J3  J4  J5   significant?
    1. 2758.nnc      ✓   ·   ·   ✓   ✓    yes(opp)
    3. 2878.nnc      ✓   ·   ·   ✓   ·    yes(opp)
    2. 2066_ENST...  ✓   ✓   ✓   ·   ✓    no

    J1 is in every isoform, so it tells you nothing. J4 is in all the significant isoforms and none
    of the others, so it is a candidate explanation. J2/J3 are the reverse: missing from every
    significant isoform.

What counts as a splice junction:
    the intron between two neighbouring exons of a transcript, written as its first and last
    intron base (chromosome, strand, start, end). Two isoforms share a junction only when both
    ends match exactly. Single-exon isoforms have no junctions.

Direction of a significant isoform ("opp" / "same"), as in checking_across_pairs.py:
    The raw sign of rho flips depending on whether the partner gene goes up or down with the
    asymmetric gene, so it is compared with the sign of the pair's gene-gene rho. This is NOT the
    sign of the isoform's rho itself:
        yes(opp)  = opposite: the isoform's share FALLS when its own gene's total rises (through the partner)
        yes(same) = same:     the isoform's share RISES when its own gene's total rises

Which isoforms count as significant:
    One pair  (gene + partner): significant in that pair's test, or not.
    One gene  (all its candidate pairs, i.e. pairs where it is the asymmetric gene): an isoform is
              "yes(opp)" if it is significant with the opposite sign in at least MIN_PERCENT_PAIRS %
              of the candidate pairs it was tested in, "yes(same)" likewise for the same sign,
              "mixed" if it passes the % only when both directions are added together, else "no".

Scores per junction (one per direction that has significant isoforms):
    score = (fraction of yes(opp) isoforms with the junction) − (fraction of "no" isoforms with it)
     +1  = in every yes(opp) isoform and in none of the "no" isoforms    (marks the significant ones)
     −1  = in none of the yes(opp) isoforms and in every "no" isoform    (missing from the significant ones)
      0  = no difference (e.g. a junction in every isoform)
    The same for yes(same). "mixed" isoforms are shown but not used in the scores.
    The scores are in the CSVs and the printed summary; the figure shows the table of dots, with
    junctions scoring ±1 highlighted.

Inputs (latest files, chosen the same way as checking_across_pairs.py):
    4_identifying_candidates/CSV/promising_candidate_pairs_<settings>.csv
    3b_isoform_gene_hypothesis_testing/CSV/isoform_gene_correlations_<settings>.csv
    Long_Read_Data/expressed_isoforms.gtf            (exon coordinates)
    Long_Read_Data/expressed_isoforms_matrix.tsv     (isoform numbers, 1 = highest mean share,
                                                      the same numbers as the isoform visualisation)

When run, it asks for one of:
    1 = every asymmetric gene  -> three CSVs + one figure per gene (Figures/all_genes/)
    2 = one gene               -> table printed + figure, using all its candidate pairs
    3 = one gene pair          -> table printed + figure, using that one pair only
You can also skip the menu:
    python 7_splice_junction_analysis/.py/splice_junctions.py MEF2C            # one gene
    python 7_splice_junction_analysis/.py/splice_junctions.py MEF2C CACNA1C    # gene, then partner
    python 7_splice_junction_analysis/.py/splice_junctions.py all              # every asymmetric gene

Outputs (7_splice_junction_analysis/CSV):
    junction_genes_<settings>.csv     - one row per asymmetric gene: group sizes, number of perfectly
                                        separating junctions, the best junction
    junction_scores_<settings>.csv    - one row per gene x junction: coordinates, counts, scores
    junction_isoforms_<settings>.csv  - one row per gene x tested isoform: significance counts,
                                        group, and the junctions it uses
    genes/<gene>[_<partner>]_junction_table.csv - the ✓ table for a gene you looked at (modes 2 and 3)
"""

import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import (
    load_matrix, mean_isoform_share, rank_isoforms_by_share, read_isoform_genes,
)


# --- Settings (change these, not the code below) ---------------------------
CANDIDATES_FILE = None
# None selects the latest promising_candidate_pairs_*.csv; the matching 3b table is found from its name.
MIN_PERCENT_PAIRS = 50
# Gene mode: an isoform counts as significant in a direction if it is significant in that direction
# in at least this % of the candidate pairs it was tested in.
SAVE_FIGURES_FOR_ALL = True
# Mode 1: also save a figure for every asymmetric gene (takes a minute or two).
N_PRINT = 10
# How many genes / junctions to print in the summaries.

CANDIDATES_FOLDER = ROOT_FOLDER / "4_identifying_candidates" / "CSV"
CORRELATIONS_FOLDER = ROOT_FOLDER / "3b_isoform_gene_hypothesis_testing" / "CSV"
GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
MATRIX_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv"
CSV_FOLDER = ROOT_FOLDER / "7_splice_junction_analysis" / "CSV"
FIGURES_FOLDER = ROOT_FOLDER / "7_splice_junction_analysis" / "Figures"

# Groups, in the order rows are shown. Colours: opposite / same are categorical slots 1 and 2 of
# the reference palette (blue, orange); mixed is slot 7 (violet); "no" is a neutral grey.
GROUPS = ["opposite", "same", "mixed", "no"]
GROUP_LABELS = {"opposite": "yes(opp)", "same": "yes(same)", "mixed": "yes(mixed)", "no": "no"}
GROUP_COLOURS = {"opposite": "#2a78d6", "same": "#eb6834", "mixed": "#6250d6", "no": "#a3a29c"}
PRESENT_COLOUR = "#2b2b2a"
ABSENT_COLOUR = "#cfcec9"
SEPARATOR_COLOUR = "#fbe7b3"   # background of junctions that separate perfectly (score ±1)


# --- Reading the inputs -----------------------------------------------------

def find_candidates_file():
    """Return the configured candidate-pairs CSV or the latest one."""
    if CANDIDATES_FILE is not None:
        path = Path(CANDIDATES_FILE)
        return path if path.is_absolute() else ROOT_FOLDER / path
    files = list(CANDIDATES_FOLDER.glob("promising_candidate_pairs_*.csv"))
    if not files:
        raise FileNotFoundError(f"No promising_candidate_pairs_*.csv in {CANDIDATES_FOLDER}. "
                                "Run promising_candidates.py first.")
    return max(files, key=lambda path: path.stat().st_mtime_ns)


def read_isoform_tests(correlations_path):
    """Every tested isoform share from the 3b table, from either side, one row per test:
    pair_id, gene (the isoform's own gene), partner, isoform_id, mean_share_pct, significant,
    rho, gene_gene_rho, and direction (same / opposite sign to the gene-gene rho)."""
    results = pd.read_csv(correlations_path, low_memory=False)

    # The gene-total row of each pair holds the gene-gene rho
    gene_rows = results.loc[(results["component_a_type"] == "gene_cpm")
                            & (results["component_b_type"] == "gene_cpm")]
    gene_gene_rho = gene_rows.set_index("pair_id")["spearman_rho"]

    tested = results.loc[results["spearman_rho"].notna()]
    sides = []
    for side, other in [("a", "b"), ("b", "a")]:
        rows = tested.loc[tested[f"component_{side}_type"] == "isoform_percent_share"]
        sides.append(pd.DataFrame({
            "pair_id": rows["pair_id"].values,
            "gene": rows[f"gene_{side}"].values,
            "partner": rows[f"gene_{other}"].values,
            "isoform_id": rows[f"isoform_{side}_id"].astype(str).values,
            "mean_share_pct": rows[f"mean_share_{side}_pct"].values,
            "significant": rows["mht_significant"].astype(bool).values,
            "rho": rows["spearman_rho"].values,
        }))
    tests = pd.concat(sides, ignore_index=True)
    tests["gene_gene_rho"] = tests["pair_id"].map(gene_gene_rho)
    tests["direction"] = "same"
    tests.loc[tests["rho"] * tests["gene_gene_rho"] < 0, "direction"] = "opposite"
    return tests


def read_isoform_numbers(genes):
    """Isoform number for every isoform of the given genes: all the gene's isoforms ranked by mean %
    share across the 45 adult samples, 1 = highest (the same numbers as isoform_visualisation.py
    and checking_across_pairs.py)."""
    matrix = load_matrix(str(MATRIX_PATH))
    matrix = matrix[[name for name in matrix.columns if "_Fetal_" not in name]]
    isoform_gene = read_isoform_genes(str(GTF_PATH))
    mean_share = mean_isoform_share(matrix, isoform_gene)
    numbers = {}
    for gene in genes:
        isoforms = list(isoform_gene.index[isoform_gene == gene])
        for number, isoform_id in enumerate(rank_isoforms_by_share(isoforms, mean_share), start=1):
            numbers[isoform_id] = number
    return numbers


def read_junctions(isoform_ids):
    """Splice junctions of each wanted isoform, from the GTF exon lines.
    Returns {isoform_id: set of (chrom, strand, intron_start, intron_end)}.
    The junction between exons (s1, e1) and (s2, e2) is the intron e1 + 1 ... s2 - 1."""
    wanted = set(isoform_ids)
    transcript_id = re.compile(r'transcript_id "([^"]+)"')
    exons = defaultdict(list)
    place = {}
    with open(GTF_PATH) as gtf:
        for line in gtf:
            columns = line.split("\t")
            if len(columns) < 9 or columns[2] != "exon":
                continue
            isoform = transcript_id.search(columns[8]).group(1)
            if isoform not in wanted:
                continue
            exons[isoform].append((int(columns[3]), int(columns[4])))
            place[isoform] = (columns[0], columns[6])   # chromosome, strand

    junctions = {}
    for isoform in wanted:
        chrom, strand = place.get(isoform, ("", ""))
        ordered = sorted(exons.get(isoform, []))
        junctions[isoform] = {(chrom, strand, end_1 + 1, start_2 - 1)
                              for (_, end_1), (start_2, _) in zip(ordered, ordered[1:])}
    return junctions


# --- The analysis for one gene ----------------------------------------------

def label_isoforms(tests):
    """One row per isoform: number of pairs tested, significant in each direction, and its group."""
    isoforms = tests.groupby("isoform_id").agg(
        mean_share_pct=("mean_share_pct", "first"),
        n_pairs_tested=("pair_id", "nunique"),
    )
    significant = tests.loc[tests["significant"]]
    for direction in ["opposite", "same"]:
        counts = significant.loc[significant["direction"] == direction].groupby("isoform_id").size()
        isoforms[f"n_significant_{direction}"] = counts.reindex(isoforms.index).fillna(0).astype(int)
        isoforms[f"percent_significant_{direction}"] = (
            100 * isoforms[f"n_significant_{direction}"] / isoforms["n_pairs_tested"])

    opposite = isoforms["percent_significant_opposite"]
    same = isoforms["percent_significant_same"]
    isoforms["group"] = "no"
    isoforms.loc[opposite + same >= MIN_PERCENT_PAIRS, "group"] = "mixed"
    isoforms.loc[(same >= MIN_PERCENT_PAIRS) & (same > opposite), "group"] = "same"
    isoforms.loc[(opposite >= MIN_PERCENT_PAIRS) & (opposite > same), "group"] = "opposite"
    return isoforms


def analyse_gene(gene, tests, numbers, junctions):
    """Build the isoform x junction table and score each junction, for one gene's tests.
    Returns (isoforms, junction_table, presence):
        isoforms        one row per tested isoform (ordered: group, then isoform number)
        junction_table  one row per junction J1, J2, ... (5' -> 3' order) with counts and scores
        presence        True/False table, isoforms x junctions"""
    isoforms = label_isoforms(tests)
    isoforms["isoform_number"] = [numbers.get(isoform, 0) for isoform in isoforms.index]
    isoforms["group_order"] = isoforms["group"].map(GROUPS.index)
    isoforms = isoforms.sort_values(["group_order", "isoform_number"]).drop(columns="group_order")

    # All junctions of the tested isoforms, numbered 5' -> 3' (on the - strand that is right to left)
    all_junctions = sorted(set().union(*(junctions[isoform] for isoform in isoforms.index)))
    if all_junctions and all_junctions[0][1] == "-":
        all_junctions = all_junctions[::-1]
    names = [f"J{i}" for i in range(1, len(all_junctions) + 1)]
    presence = pd.DataFrame(
        [[junction in junctions[isoform] for junction in all_junctions] for isoform in isoforms.index],
        index=isoforms.index, columns=names, dtype=bool,
    )

    # Counts and scores per junction
    table = pd.DataFrame({
        "junction": names,
        "chrom": [j[0] for j in all_junctions],
        "strand": [j[1] for j in all_junctions],
        "intron_start": [j[2] for j in all_junctions],
        "intron_end": [j[3] for j in all_junctions],
    }).set_index("junction")
    fractions = {}
    for group in GROUPS:
        members = presence.loc[isoforms["group"] == group]
        table[f"n_{group}_with"] = members.sum().astype(int)
        table[f"n_{group}"] = len(members)
        fractions[group] = members.mean() if len(members) else None
    table["n_isoforms_with"] = presence.sum().astype(int)
    table["n_isoforms"] = len(presence)

    descriptions = [[] for _ in names]
    for i, name in enumerate(names):
        if table.loc[name, "n_isoforms_with"] == len(presence):
            descriptions[i].append("in every isoform")
    for direction in ["opposite", "same"]:
        score_column = f"score_{direction}"
        if fractions[direction] is None or fractions["no"] is None:
            table[score_column] = float("nan")   # nothing to compare
            continue
        table[score_column] = fractions[direction] - fractions["no"]
        for i, name in enumerate(names):
            if table.loc[name, score_column] == 1:
                descriptions[i].append(f"in all {GROUP_LABELS[direction]}, none of 'no'")
            elif table.loc[name, score_column] == -1:
                descriptions[i].append(f"in no {GROUP_LABELS[direction]}, all of 'no'")
    table["best_abs_score"] = table[["score_opposite", "score_same"]].abs().max(axis=1)
    table["description"] = ["; ".join(parts) for parts in descriptions]
    return isoforms, table, presence


def row_label(isoform_id, row):
    """'1. G54577.2758.nnc  (13.8%)'"""
    return f"{row['isoform_number']}. {isoform_id}  ({row['mean_share_pct']:.1f}%)"


def significance_text(row, single_pair):
    """'yes(opp)' for one pair; 'yes(opp)  93% of 121' for a gene over its candidate pairs."""
    label = GROUP_LABELS[row["group"]]
    if single_pair:
        return label
    percent = {"opposite": row["percent_significant_opposite"], "same": row["percent_significant_same"],
               "mixed": row["percent_significant_opposite"] + row["percent_significant_same"],
               "no": row["percent_significant_opposite"] + row["percent_significant_same"]}[row["group"]]
    return f"{label}  {percent:.0f}% of {row['n_pairs_tested']}"


# --- Presenting one gene ----------------------------------------------------

def tick_table(isoforms, presence, single_pair):
    """The ✓ table: isoform rows, junction columns, then 'significant?'."""
    table = presence.apply(lambda column: column.map({True: "✓", False: "·"}))
    table.index = [row_label(isoform, row) for isoform, row in isoforms.iterrows()]
    table["significant?"] = [significance_text(row, single_pair) for _, row in isoforms.iterrows()]
    return table


def print_gene(title, isoforms, table, presence, single_pair):
    """Print the ✓ table and the best-separating junctions."""
    print(f"\n{title}")
    print("Junctions are numbered 5' -> 3'. ✓ = isoform uses the junction, · = it does not.")
    with pd.option_context("display.width", 250, "display.max_columns", 500, "display.max_colwidth", 60):
        print(tick_table(isoforms, presence, single_pair).to_string())

    counts = isoforms["group"].value_counts()
    print("\nGroups: " + ", ".join(f"{GROUP_LABELS[g]} = {counts.get(g, 0)}" for g in GROUPS))
    if table["best_abs_score"].isna().all():
        print("No scores: need at least one significant and one 'no' isoform to compare.")
        return
    for direction in ["opposite", "same"]:
        if counts.get(direction, 0) == 1:
            print(f"Caution: only one {GROUP_LABELS[direction]} isoform, so every junction unique to it "
                  "scores ±1. A perfect score means more when the group has several isoforms.")
    best = table.loc[table["best_abs_score"] > 0].sort_values("best_abs_score", ascending=False)
    print(f"\nJunctions that best separate the significant isoforms from the 'no' isoforms "
          f"(score +1 = in all significant and no 'no'; −1 = the reverse):")
    columns = ["chrom", "intron_start", "intron_end", "score_opposite", "score_same", "description"]
    with pd.option_context("display.width", 250, "display.max_colwidth", 80):
        print(best[columns].head(N_PRINT).round(2).to_string())


def plot_gene(title, isoforms, table, presence, single_pair, path, show):
    """Figure: the isoform x junction grid of dots, with the significance label of each row on the
    right. Junctions that separate perfectly (score ±1) are highlighted."""
    n_rows, n_columns = presence.shape
    labels = [row_label(isoform, row) for isoform, row in isoforms.iterrows()]
    right_texts = [significance_text(row, single_pair) for _, row in isoforms.iterrows()]

    # Sizes in inches: text gets fixed room, the grid gets 0.28 in per junction / 0.3 in per isoform
    left_in = 0.065 * max(len(label) for label in labels) + 0.3
    right_in = 0.07 * max(len(text) for text in right_texts) + 0.4
    grid_w, grid_h = max(0.28 * n_columns, 2.5), 0.3 * n_rows
    top_in, bottom_in = 1.0, 0.8
    width = left_in + grid_w + right_in
    height = top_in + grid_h + bottom_in

    fig = plt.figure(figsize=(width, height))
    fig.patch.set_facecolor("white")
    separators = [i for i, name in enumerate(presence.columns) if table.loc[name, "best_abs_score"] == 1]

    def add_axes(top_inches, height_inches):
        return fig.add_axes([left_in / width, 1 - (top_inches + height_inches) / height,
                             grid_w / width, height_inches / height])

    # Grid
    ax = add_axes(top_in, grid_h)
    for i in separators:
        ax.axvspan(i - 0.5, i + 0.5, color=SEPARATOR_COLOUR, zorder=0, linewidth=0)
    for row, group in enumerate(isoforms["group"]):
        ax.axhspan(row - 0.5, row + 0.5, color=GROUP_COLOURS[group], alpha=0.10, zorder=1, linewidth=0)
    rows, columns = (presence.values).nonzero()
    ax.scatter(columns, rows, s=42, color=PRESENT_COLOUR, zorder=3)
    absent_rows, absent_columns = (~presence.values).nonzero()
    ax.scatter(absent_columns, absent_rows, s=6, color=ABSENT_COLOUR, zorder=2)
    # A line between groups
    groups = list(isoforms["group"])
    for row in range(1, n_rows):
        if groups[row] != groups[row - 1]:
            ax.axhline(row - 0.5, color="#52514e", linewidth=0.8, zorder=4)

    ax.set_xlim(-0.5, n_columns - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xticks(range(n_columns))
    ax.set_xticklabels(presence.columns, fontsize=7, rotation=90)
    for i, tick in enumerate(ax.get_xticklabels()):
        if table.iloc[i]["description"].startswith("in every isoform"):
            tick.set_color("#a3a29c")   # junction in every isoform: tells you nothing
        if i in separators:
            tick.set_fontweight("bold")
    ax.tick_params(length=0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)

    # Significance label of each row, right of the grid, with a coloured square for the group
    for row, (text, group) in enumerate(zip(right_texts, groups)):
        ax.scatter(n_columns - 0.5 + 0.5, row, marker="s", s=40, color=GROUP_COLOURS[group],
                   clip_on=False, zorder=5)
        ax.text(n_columns - 0.5 + 1.0, row, text, va="center", fontsize=8, color="#0b0b0b")
    ax.text(n_columns - 0.5 + 0.3, -0.9, "significant?", fontsize=8, fontweight="bold", va="bottom")

    # Title and legend
    fig.text(left_in / width, 1 - 0.15 / height, title, fontsize=11, fontweight="bold", va="top")
    fig.text(left_in / width, 1 - 0.45 / height,
             "● = isoform uses the junction (J1, J2, ... 5' → 3'). Highlighted = in all of a significant "
             "group and none of 'no', or the reverse. opp / same = share moves opposite / same way as its gene's total",
             fontsize=8, color="#52514e", va="top")
    handles = [Patch(color=GROUP_COLOURS[g], label=GROUP_LABELS[g]) for g in GROUPS if g in groups]
    handles.append(Patch(color=SEPARATOR_COLOUR, label="separates perfectly (score ±1)"))
    handles.append(Line2D([], [], marker="o", linestyle="", color=PRESENT_COLOUR, label="junction used"))
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(left_in / width, 0.05 / height),
               ncol=len(handles), fontsize=8, frameon=False)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Saved figure: {path}")
    if show:
        plt.show()
    plt.close(fig)


def safe_name(text):
    """Gene names as file names (just in case one has a character Windows does not allow)."""
    return re.sub(r'[<>:"/\\|?*]', "_", text)


# --- Modes ------------------------------------------------------------------

def run_one(gene, gene_tests, numbers, junctions, title, file_stem, single_pair):
    """Mode 2 / 3: print, save the ✓ table, draw and show the figure."""
    isoforms, table, presence = analyse_gene(gene, gene_tests, numbers, junctions)
    print_gene(title, isoforms, table, presence, single_pair)
    out = CSV_FOLDER / "genes" / f"{file_stem}_junction_table.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tick_table(isoforms, presence, single_pair).to_csv(out, encoding="utf-8-sig")   # utf-8-sig: ✓ shows in Excel
    print(f"Saved table: {out}")
    plot_gene(title, isoforms, table, presence, single_pair,
              FIGURES_FOLDER / f"{file_stem}_junctions.png", show=True)


def run_all(candidate_tests, numbers, junctions, settings_tag):
    """Mode 1: every asymmetric gene -> three CSVs (and figures if SAVE_FIGURES_FOR_ALL)."""
    gene_rows, junction_rows, isoform_rows = [], [], []
    genes = candidate_tests.groupby("gene")["pair_id"].nunique().sort_values(ascending=False)
    for gene, n_pairs in genes.items():
        gene_tests = candidate_tests.loc[candidate_tests["gene"] == gene]
        isoforms, table, presence = analyse_gene(gene, gene_tests, numbers, junctions)

        isoforms = isoforms.copy()
        isoforms["junctions_used"] = [";".join(presence.columns[presence.loc[i]]) for i in isoforms.index]
        isoform_rows.append(isoforms.reset_index().assign(gene=gene))
        junction_rows.append(table.reset_index().assign(gene=gene))

        counts = isoforms["group"].value_counts()
        best = table["best_abs_score"].idxmax() if table["best_abs_score"].notna().any() else None
        gene_rows.append({
            "gene": gene, "n_candidate_pairs": n_pairs, "n_isoforms_tested": len(isoforms),
            **{f"n_{g}": counts.get(g, 0) for g in GROUPS},
            "n_junctions": len(table),
            "n_perfect_separators": int((table["best_abs_score"] == 1).sum()),
            "best_junction": best,
            "best_abs_score": table.loc[best, "best_abs_score"] if best else float("nan"),
            "best_description": table.loc[best, "description"] if best else "",
            "best_coordinates": (f"{table.loc[best, 'chrom']}:{table.loc[best, 'intron_start']}-"
                                 f"{table.loc[best, 'intron_end']}" if best else ""),
        })
        if SAVE_FIGURES_FOR_ALL and len(table):
            title = f"{gene}: splice junctions of its tested isoforms ({n_pairs} candidate pairs)"
            plot_gene(title, isoforms, table, presence, False,
                      FIGURES_FOLDER / "all_genes" / f"{safe_name(gene)}_junctions.png", show=False)

    summary = pd.DataFrame(gene_rows).sort_values(
        ["n_perfect_separators", "best_abs_score", "n_candidate_pairs"], ascending=False)
    first = ["gene"]
    junction_table = pd.concat(junction_rows, ignore_index=True)
    junction_table = junction_table[first + [c for c in junction_table.columns if c != "gene"]]
    isoform_table = pd.concat(isoform_rows, ignore_index=True)
    isoform_table = isoform_table[first + [c for c in isoform_table.columns if c != "gene"]]

    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, frame in [("genes", summary), ("scores", junction_table), ("isoforms", isoform_table)]:
        path = CSV_FOLDER / f"junction_{name}_{settings_tag}.csv"
        frame.to_csv(path, index=False)
        print(f"Saved: {path}")

    has_scores = summary["best_abs_score"].notna()
    print(f"\nAsymmetric genes: {len(summary)}")
    print(f"  with a significant and a 'no' group to compare: {has_scores.sum()}")
    print(f"  with at least one perfectly separating junction: {(summary['n_perfect_separators'] > 0).sum()}")
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(f"\nTop {N_PRINT} genes:")
        print(summary.head(N_PRINT).drop(columns="best_coordinates").to_string(index=False))


def choose():
    """Command-line arguments, or the menu. Returns ('all', None, None), ('gene', GENE, None)
    or ('pair', GENE, PARTNER)."""
    arguments = [a.upper() for a in sys.argv[1:]]
    if arguments == ["ALL"]:
        return "all", None, None
    if len(arguments) == 1:
        return "gene", arguments[0], None
    if len(arguments) == 2:
        return "pair", arguments[0], arguments[1]

    print("1 = every asymmetric gene (CSVs + a figure per gene)")
    print("2 = one gene, over all its candidate pairs")
    print("3 = one gene pair (the gene whose isoforms you want, then its partner)")
    choice = input("Enter 1, 2 or 3: ").strip()
    while choice not in ("1", "2", "3"):
        choice = input("Please type 1, 2 or 3: ").strip()
    if choice == "1":
        return "all", None, None
    if choice == "2":
        return "gene", input("Gene name (e.g. MEF2C): ").strip().upper(), None
    genes = input("Gene and partner separated by a space (e.g. MEF2C CACNA1C): ").upper().split()
    while len(genes) != 2:
        genes = input("Please type exactly two gene names: ").upper().split()
    return "pair", genes[0], genes[1]


def main():
    mode, gene, partner = choose()

    candidates_path = find_candidates_file()
    settings_tag = candidates_path.stem.removeprefix("promising_candidate_pairs_")
    correlations_path = CORRELATIONS_FOLDER / f"isoform_gene_correlations_{settings_tag}.csv"
    print(f"Reading candidates: {candidates_path}")
    print(f"Reading isoform tests: {correlations_path}")
    candidates = pd.read_csv(candidates_path)
    tests = read_isoform_tests(correlations_path)

    # The asymmetric side of every candidate pair
    asymmetric = candidates[["pair_id", "asymmetric_gene"]].rename(columns={"asymmetric_gene": "gene"})
    candidate_tests = tests.merge(asymmetric, on=["pair_id", "gene"])

    if mode == "all":
        wanted_tests = candidate_tests
    elif mode == "gene":
        wanted_tests = candidate_tests.loc[candidate_tests["gene"].str.upper() == gene]
        if wanted_tests.empty:
            print(f"{gene} is not the asymmetric gene in any candidate pair. "
                  f"Try option 3 with a partner, or one of: "
                  f"{', '.join(candidates['asymmetric_gene'].value_counts().index[:10])}")
            return
    else:
        wanted_tests = tests.loc[(tests["gene"].str.upper() == gene) & (tests["partner"].str.upper() == partner)]
        if wanted_tests.empty:
            print(f"No tested {gene} isoforms against {partner} in the 3b table "
                  "(the pair must be gene-gene significant, and the isoforms must pass the filters).")
            return

    print("Reading the GTF and expression matrix (isoform numbers and junctions)...")
    numbers = read_isoform_numbers(wanted_tests["gene"].unique())
    junctions = read_junctions(wanted_tests["isoform_id"].unique())

    if mode == "all":
        run_all(wanted_tests, numbers, junctions, settings_tag)
    elif mode == "gene":
        name = wanted_tests["gene"].iloc[0]
        n_pairs = wanted_tests["pair_id"].nunique()
        title = f"{name}: splice junctions of its tested isoforms ({n_pairs} candidate pairs)"
        run_one(name, wanted_tests, numbers, junctions, title, safe_name(name), single_pair=False)
    else:
        name, partner_name = wanted_tests["gene"].iloc[0], wanted_tests["partner"].iloc[0]
        rho = wanted_tests["gene_gene_rho"].iloc[0]
        title = f"{name} isoforms vs {partner_name} total: splice junctions (gene-gene rho {rho:.2f})"
        run_one(name, wanted_tests, numbers, junctions, title,
                f"{safe_name(name)}_{safe_name(partner_name)}", single_pair=True)


if __name__ == "__main__":
    main()
