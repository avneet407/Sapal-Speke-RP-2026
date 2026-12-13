"""
Is each isoform coding, and is its annotated CDS believable? An investigation tool (not a pipeline step).

The ORFs in the GTF / cds_output.fa came from Earlham with no documented method (one ORF forced onto
every transcript, no minimum length, no reference guidance), so some are meaningless - e.g. the 102-aa
MEF2C "isoforms" whose ORF lies entirely in MEF2C's 3' UTR. For every isoform this tool:
  1. compares the annotated ORF with the reference (GENCODE) protein-coding CDS of its gene, base by
     base and frame by frame -> ref_same_frame_pct, ref_overlap_pct, orf_class, in_ref_3utr / in_ref_5utr
  2. reads the transcript sequence from the genome -> utr5_len, utr3_len, n_upstream_atg, kozak_class,
     protein_len, orf_coverage; flags values more extreme than 95% of known (_ENST) isoforms
  3. searches the transcript for the ORF with the most bases in a reference frame ("suggested ORF"), and
     gives its NMDetective-B verdict (functions/nmd) - so a transcript annotated as non-coding, or with a
     meaningless ORF, can still be recognised as coding for (part of) the reference protein
  4. sums it up in cds_verdict, e.g. "coding: reference frame" or
     "likely non-coding: ORF in reference 3' UTR"
Rules and definitions: functions/cds/cds_evaluation.py. Tests: tests/test_cds_evaluation.py.
Works alongside Identify_NMD_targets.py (NMD of the annotated ORF); both are shown on the figures of
isoform_visualisation.py (per transcript, so not on the protein figures).

Needs (outside the repo; paths below, or set the environment variables CDS_REFERENCE_GTF / CDS_GENOME_FASTA):
  GENCODE v39 annotation (matches 97.6% of our versioned ENST IDs exactly)
      https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_39/gencode.v39.annotation.gtf.gz
  GRCh38 primary assembly genome (unzipped, ~3 GB)
      https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_39/GRCh38.primary_assembly.genome.fa.gz

Run with:
    python 1_data_processing/.py/Identify_CDS.py              # every isoform -> tables + figure (~5 min)
    python 1_data_processing/.py/Identify_CDS.py MEF2C EBF1   # just these genes, printed, nothing saved
Outputs (whole-dataset run), in 1_data_processing/CSV/ and Figures/:
    cds_evaluation_all_isoforms.tsv     one row per isoform (61,117); read by the two figure scripts
    cds_evaluation_summary.tsv          counts of orf_class x SQANTI category (all / analysis isoforms)
    cds_evaluation_calibration.tsv      5th / 95th percentiles of the known (_ENST) isoforms
    cds_evaluation_orf_class_by_category.png
CPAT (coding probability) is not included yet.
"""

import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.cds.cds_evaluation import build_reference_gene, cds_verdict, evaluate_isoform, read_reference_cds
from functions.data_loading.cds_evaluation import CDS_EVALUATION_PATH
from functions.sequence.genome import iter_chromosomes, transcript_sequence
from describe_data import isoform_category                       # SQANTI category from the isoform ID
from Identify_NMD_targets import add_analysis_filter, read_stop_codon_presence
from isoform_visualisation import read_gtf


# --- Settings (change these, not the code below) ---------------------------
GTF_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf")
CDS_FASTA_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "cds_output.fa")
GENOME_FOLDER = Path.home() / "genomes" / "GRCh38"
REFERENCE_GTF_PATH = os.environ.get("CDS_REFERENCE_GTF", str(GENOME_FOLDER / "gencode.v39.annotation.gtf.gz"))
GENOME_PATH = os.environ.get("CDS_GENOME_FASTA", str(GENOME_FOLDER / "GRCh38.primary_assembly.genome.fa"))
CSV_FOLDER = ROOT_FOLDER / "1_data_processing" / "CSV"
FIGURE_PATH = ROOT_FOLDER / "1_data_processing" / "Figures" / "cds_evaluation_orf_class_by_category.png"
SUMMARY_PATH = CSV_FOLDER / "cds_evaluation_summary.tsv"
CALIBRATION_PATH = CSV_FOLDER / "cds_evaluation_calibration.tsv"
CANDIDATE_GENES_CSV = ROOT_FOLDER / "4_identifying_candidates" / "CSV" / "promising_candidate_genes_cpm1_frac80%_share1.5pct_BY_FDR5.csv"
TF_EVIDENCE_CSV = ROOT_FOLDER / "6_overall_analysis" / "CSV" / "tf_evidence_isoforms.csv"

# Calibration on the known (_ENST) isoforms: flag values beyond these percentiles of theirs
CALIBRATION = {   # column: (percentile, direction flagged, flag column)
    "utr5_len": (95, "above", "long_utr5_flag"),
    "n_upstream_atg": (95, "above", "many_upstream_atg_flag"),
    "orf_coverage": (5, "below", "low_orf_coverage_flag"),
}
ORF_GROUPS = [   # orf_class split by location, in plotting order (best to worst)
    ("reference_frame", "Reference frame (>= 90%)", "#2a78d6"),
    ("partial_reference", "Partly reference frame (50-90%)", "#8fbbe9"),
    ("frame_divergent", "Mostly off reference frame", "#f0a35e"),
    ("novel_orf_5utr", "Novel ORF in reference 5' UTR", "#e8857a"),
    ("novel_orf_3utr", "Novel ORF in reference 3' UTR", "#b2302a"),
    ("novel_orf", "Novel ORF elsewhere", "#7a4a9c"),
    ("no_reference_lncRNA", "No reference CDS: lncRNA gene", "#d9d9d9"),
    ("no_reference", "No reference CDS: other gene", "#969696"),
]
COLUMNS = [
    "transcript_id", "gene_name", "gene_id", "structural_category", "isoform_number", "mean_share_pct",
    "in_analysis_filter", "ref_gene_id", "ref_match", "ref_gene_type", "has_cds", "cds_verdict", "orf_class",
    "ref_same_frame_pct", "ref_overlap_pct", "in_ref_3utr", "in_ref_5utr", "protein_len", "cds_len",
    "tx_len", "orf_coverage", "utr5_len", "utr3_len", "n_upstream_atg", "kozak_class", "start_codon",
    "long_utr5_flag", "many_upstream_atg_flag", "low_orf_coverage_flag", "cds_start_tx", "cds_end_tx",
    "cds_matches_genome", "suggested_orf_start_tx", "suggested_orf_end_tx", "suggested_protein_len",
    "suggested_same_frame_pct", "suggested_nmd_rule", "suggested_nmd_score",
]
INTEGER_COLUMNS = ["isoform_number", "protein_len", "cds_len", "tx_len", "utr5_len", "utr3_len",
                   "n_upstream_atg", "cds_start_tx", "cds_end_tx", "suggested_orf_start_tx",
                   "suggested_orf_end_tx", "suggested_protein_len"]


def read_cds_sequences(path, wanted):
    """{transcript_id: CDS sequence} from cds_output.fa, for the wanted transcripts only."""
    sequences, name = {}, None
    with open(path) as fasta:
        for line in fasta:
            if line.startswith(">"):
                name = line[1:].split()[0]
                if name in wanted:
                    sequences[name] = []
            elif name in sequences:
                sequences[name].append(line.strip())
    return {name: "".join(parts).upper() for name, parts in sequences.items()}


def match_reference(info, ref_genes, name_to_gene):
    """(unversioned reference gene_id, how it was matched) - gene_id first, then gene_name;
    the reference gene must be on the same strand."""
    gene_id = info.get("gene_id", "").split(".")[0]
    for candidate, how in ((gene_id, "gene_id"), (name_to_gene.get(info.get("gene_name", "")), "gene_name")):
        if candidate in ref_genes and ref_genes[candidate]["strand"] == info["strand"]:
            return candidate, how
    return None, "none"


def evaluate(genes=None, verbose=True):
    """Evaluate every isoform (or only those of `genes`, a set of gene names / Ensembl gene IDs).
    Returns one row per isoform (COLUMNS)."""
    say = print if verbose else (lambda *args, **kwargs: None)
    started = time.monotonic()
    say("Reading our GTF, CDS FASTA and the GENCODE reference...")
    transcripts = read_gtf(GTF_PATH)
    if genes:
        wanted = {g.upper().split(".")[0] for g in genes}
        transcripts = {t: info for t, info in transcripts.items()
                       if info["gene_name"].upper() in wanted or info["gene_id"].split(".")[0].upper() in wanted}
        if not transcripts:
            raise ValueError(f"No isoforms found for {sorted(genes)}")
    has_stop = read_stop_codon_presence(CDS_FASTA_PATH)
    earlham_cds = read_cds_sequences(CDS_FASTA_PATH, set(transcripts))
    ref_genes, name_to_gene, gene_types = read_reference_cds(REFERENCE_GTF_PATH)
    reference_cache = {}

    def reference_for(gene_id):
        if gene_id is not None and gene_id not in reference_cache:
            reference_cache[gene_id] = build_reference_gene(ref_genes[gene_id])
        return reference_cache.get(gene_id)

    rows = {}

    def evaluate_one(transcript_id, info, sequence):
        ref_gene_id, how = match_reference(info, ref_genes, name_to_gene)
        result = evaluate_isoform(info["exons"], info["cds"], info["strand"], reference_for(ref_gene_id),
                                  sequence, has_stop_codon=has_stop.get(transcript_id, False))
        if sequence is not None and info["cds"]:
            start, end = result["cds_start_tx"] - 1, result["cds_end_tx"]
            result["cds_matches_genome"] = sequence[start:end] == earlham_cds.get(transcript_id)
        gene_type = (gene_types.get(info["gene_id"].split(".")[0]) or gene_types.get(info["gene_name"])
                     or "not in GENCODE")
        rows[transcript_id] = {"transcript_id": transcript_id, "gene_name": info["gene_name"],
                               "gene_id": info["gene_id"], "ref_gene_id": ref_gene_id, "ref_match": how,
                               "ref_gene_type": gene_type, **result}

    by_chrom = defaultdict(list)
    for transcript_id, info in transcripts.items():
        by_chrom[info["chrom"]].append(transcript_id)
    say(f"Reading the genome ({GENOME_PATH}) one chromosome at a time...")
    for chrom, chrom_sequence in iter_chromosomes(GENOME_PATH, wanted=set(by_chrom)):
        for transcript_id in by_chrom.pop(chrom):
            info = transcripts[transcript_id]
            evaluate_one(transcript_id, info, transcript_sequence(chrom_sequence, info["exons"], info["strand"]))
        say(f"  {chrom}: done ({len(rows):,} isoforms, {time.monotonic() - started:.0f}s)")
    for chrom, transcript_ids in by_chrom.items():          # chromosomes absent from the genome FASTA
        say(f"  {chrom}: not in the genome FASTA - {len(transcript_ids)} isoforms without sequence columns")
        for transcript_id in transcript_ids:
            evaluate_one(transcript_id, transcripts[transcript_id], None)

    table = pd.DataFrame(list(rows.values()))
    table["structural_category"] = table["transcript_id"].map(isoform_category)
    table = add_analysis_filter(table, transcripts) if not genes else add_isoform_numbers(table, transcripts)
    table["cds_verdict"] = table.apply(cds_verdict, axis=1)
    for column in COLUMNS:
        if column not in table:
            table[column] = np.nan
    for column in INTEGER_COLUMNS:
        table[column] = table[column].astype("Int64")
    return table[COLUMNS]


def add_isoform_numbers(table, transcripts):
    """Gene mode: isoform numbers and the analysis filter come from the whole matrix as usual, but
    only for the isoforms in `table` (the same numbers as in the figures)."""
    all_transcripts = read_gtf(GTF_PATH)
    genes = set(table["gene_name"])
    subset = {t: info for t, info in all_transcripts.items() if info["gene_name"] in genes}
    full = add_analysis_filter(pd.DataFrame({"transcript_id": list(subset),
                                             "gene_name": [subset[t]["gene_name"] for t in subset]}),
                               all_transcripts)
    return table.merge(full.drop(columns="gene_name"), on="transcript_id", how="left")


def calibrate(table, thresholds=None):
    """Add the three outlier flags. thresholds: {column: value}; None = compute them from the known
    (_ENST) coding isoforms of `table` and return them as a table."""
    known = table[(table["structural_category"] == "known (_ENST)") & table["has_cds"]]
    rows = []
    if thresholds is None:
        thresholds = {}
        for column, (percentile, direction, flag) in CALIBRATION.items():
            values = known[column].dropna().astype(float)
            thresholds[column] = float(np.percentile(values, percentile))
            rows.append({"metric": column, "p5": float(np.percentile(values, 5)),
                         "p95": float(np.percentile(values, 95)), "flag": flag,
                         "flagged_when": f"{direction} p{percentile}", "n_known_isoforms": len(values)})
    for column, (percentile, direction, flag) in CALIBRATION.items():
        values = table[column].astype(float)
        table[flag] = (values > thresholds[column]) if direction == "above" else (values < thresholds[column])
        table.loc[values.isna(), flag] = False
    return pd.DataFrame(rows)


def orf_group(row):
    """orf_class with novel ORFs split by where they lie (ORF_GROUPS keys)."""
    if row["orf_class"] == "novel_orf" and row["in_ref_3utr"]:
        return "novel_orf_3utr"
    if row["orf_class"] == "novel_orf" and row["in_ref_5utr"]:
        return "novel_orf_5utr"
    if row["orf_class"] == "no_reference" and row["ref_gene_type"] == "lncRNA":
        return "no_reference_lncRNA"
    return row["orf_class"]


def summarise(table):
    """Print the headline numbers; return the long-format summary table."""
    coding = table[table["has_cds"]].copy()
    coding["orf_group"] = coding.apply(orf_group, axis=1)
    summary = []
    for subset, rows in (("all isoforms", coding), ("analysis isoforms", coding[coding["in_analysis_filter"] == True])):
        counts = pd.crosstab(rows["orf_group"], rows["structural_category"], margins=True, margins_name="Total")
        counts = counts.reindex([k for k, _, _ in ORF_GROUPS if k in counts.index] + ["Total"])
        print(f"\n=== Annotated ORFs of {subset} ({len(rows):,} coding): ORF class x SQANTI category ===")
        print(counts.to_string())
        long = counts.drop(index="Total", columns="Total").stack().rename("isoforms").reset_index()
        long.insert(0, "subset", subset)
        summary.append(long)

    print("\n=== Verdicts (all isoforms) ===")
    print(table["cds_verdict"].value_counts().to_string())
    noncoding_with_orf = table[~table["has_cds"] & table["suggested_protein_len"].notna()]
    print(f"\nNon-coding isoforms holding a reference-frame ORF (>= 30 codons in frame): {len(noncoding_with_orf):,} "
          f"(analysis isoforms: {int((noncoding_with_orf['in_analysis_filter'] == True).sum())})")
    checked = coding["cds_matches_genome"].dropna()
    print(f"Genome check: annotated CDS == genome sequence for {int(checked.sum()):,} of {len(checked):,} coding isoforms")

    # Candidate genes: promising candidates + TF-evidence genes, analysis isoforms only
    candidate_genes = set(pd.read_csv(CANDIDATE_GENES_CSV)["gene"]) | set(pd.read_csv(TF_EVIDENCE_CSV)["gene_name"])
    candidates = coding[coding["gene_name"].isin(candidate_genes) & (coding["in_analysis_filter"] == True)]
    print(f"\n=== Candidate genes ({len(candidate_genes)}): {len(candidates)} coding analysis isoforms ===")
    print(candidates["orf_group"].value_counts().reindex([k for k, _, _ in ORF_GROUPS]).fillna(0).astype(int).to_string())
    doubtful = candidates[candidates["orf_group"].isin(["novel_orf", "novel_orf_3utr", "novel_orf_5utr", "frame_divergent"])]
    if len(doubtful):
        print("\nCandidate-gene isoforms with a doubtful ORF:")
        print(doubtful.sort_values(["gene_name", "isoform_number"])[
            ["gene_name", "isoform_number", "transcript_id", "mean_share_pct", "protein_len", "orf_group",
             "ref_same_frame_pct", "utr5_len", "n_upstream_atg", "suggested_protein_len"]
        ].round(1).to_string(index=False))
    return pd.concat(summary, ignore_index=True)


def plot_orf_classes(table, path):
    """Stacked bars: share of each ORF class per SQANTI category, all vs analysis coding isoforms."""
    coding = table[table["has_cds"]].copy()
    coding["orf_group"] = coding.apply(orf_group, axis=1)
    categories = ["known (_ENST)", "ism", "nic", "nnc"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (title, rows) in zip(axes, (("All coding isoforms", coding),
                                        ("Analysis isoforms (mean share >= 1.5%)",
                                         coding[coding["in_analysis_filter"] == True]))):
        shares = pd.crosstab(rows["structural_category"], rows["orf_group"], normalize="index").reindex(categories) * 100
        totals = rows["structural_category"].value_counts().reindex(categories).fillna(0).astype(int)
        bottom = np.zeros(len(categories))
        for key, label, colour in ORF_GROUPS:
            values = shares[key].fillna(0).to_numpy() if key in shares else np.zeros(len(categories))
            ax.bar(range(len(categories)), values, bottom=bottom, color=colour, label=label,
                   edgecolor="white", linewidth=1, width=0.7)
            bottom += values
        ax.set_xticks(range(len(categories)), [f"{c}\n(n = {totals[c]:,})" for c in categories])
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("% of isoforms with an annotated ORF")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(0.86, 0.5), frameon=False, fontsize=9)
    fig.suptitle("How well each annotated ORF matches the reference (GENCODE v39) coding frame")
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved figure: {path}")


def main():
    genes = set(sys.argv[1:])
    table = evaluate(genes or None)

    if genes:      # investigation mode: print, save nothing
        if CALIBRATION_PATH.is_file():
            saved = pd.read_csv(CALIBRATION_PATH, sep="\t")
            calibrate(table, {row.metric: (row.p95 if CALIBRATION[row.metric][1] == "above" else row.p5)
                              for row in saved.itertuples()})
        pd.set_option("display.width", 250)
        for gene, rows in table.sort_values(["gene_name", "isoform_number"]).groupby("gene_name", sort=False):
            print(f"\n=== {gene} ({len(rows)} isoforms; analysis isoforms first) ===")
            rows = rows.sort_values(["in_analysis_filter", "isoform_number"], ascending=[False, True])
            print(rows[["isoform_number", "transcript_id", "mean_share_pct", "protein_len", "cds_verdict",
                        "ref_same_frame_pct", "utr5_len", "n_upstream_atg", "kozak_class",
                        "suggested_protein_len", "suggested_nmd_rule"]]
                  .round(1).head(25).to_string(index=False))
        return

    calibration = calibrate(table)
    print("\n=== Calibration on known (_ENST) coding isoforms ===")
    print(calibration.round(3).to_string(index=False))
    summary = summarise(table)
    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    table.to_csv(CDS_EVALUATION_PATH, sep="\t", index=False)
    summary.to_csv(SUMMARY_PATH, sep="\t", index=False)
    calibration.to_csv(CALIBRATION_PATH, sep="\t", index=False)
    for path in (CDS_EVALUATION_PATH, SUMMARY_PATH, CALIBRATION_PATH):
        print(f"Saved table: {path}")
    plot_orf_classes(table, FIGURE_PATH)


if __name__ == "__main__":
    main()
