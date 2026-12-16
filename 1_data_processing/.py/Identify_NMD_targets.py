"""
Flag isoforms whose own stop codon is likely to make them nonsense-mediated decay (NMD) targets.

Why: an isoform that lacks a domain (e.g. a MEF2C isoform without the MADS box) can either make a
truncated protein (possible dominant negative) or be "unproductive splicing" whose mRNA is decayed
before much protein is made. NMD tells these apart.

Method: NMDetective-B (Lindeboom et al. 2019, Nat Genet 51:1645; doi:10.1038/s41588-019-0517-5),
applied to each isoform's annotated stop codon (the end of its CDS). The rules, thresholds and
coordinate conventions are in functions/nmd/nmdetective_b.py; tests in tests/test_nmdetective_b.py.
In the order of the tree in Fig. 1c of the paper, the first rule that applies decides the leaf:
    1. stop codon in the last exon                               -> escape   (last_exon)       0.00
    2. stop codon < 150 nt from the start codon                  -> escape   (start_proximal)  0.12
    3. stop codon in an exon > 407 nt                            -> reduced  (long_exon)       0.41
    4. stop codon <= 50 nt upstream of the last exon junction    -> escape   (50nt_rule)       0.20
    5. otherwise                                                 -> NMD      (trigger)         0.65
NMDetective_B_score = the leaf's NMD efficacy from Fig. 1c (0 = no NMD, 1 = full NMD).
NMD_flag is the classic 50-nt rule alone (stop codon > 50 nt upstream of the last exon-exon junction);
long_3UTR_flag (3' UTR > 1 kb) is a weaker, secondary signal. Non-coding isoforms, single-exon
isoforms and CDSs without a stop codon are not assessed (nmd_na_reason says why).

Inputs:  Long_Read_Data/expressed_isoforms.gtf      exons + CDS (the CDS includes the stop codon)
         Long_Read_Data/cds_output.fa               to check the CDS really ends in a stop codon
         Long_Read_Data/expressed_isoforms_matrix.tsv   for the analysis filter and isoform numbers
         6_overall_analysis/CSV/tf_evidence_isoforms.csv / rbd_evidence_isoforms.csv  (domains)
Outputs (1_data_processing/CSV/):
         nmd_predictions_all_isoforms.tsv                         every isoform (61,117)
         nmd_predictions_cpm1_frac80%_share1.5pct.tsv             the isoforms used in the analysis:
             genes with CPM > 1 in >= 80% of adult samples, isoforms with mean share >= 1.5%
         nmd_candidate_genes_domains.tsv                          candidate TF / RBP genes + domains
The NMD verdicts are shown on the figures of 1_data_processing/.py/isoform_visualisation.py
once nmd_predictions_all_isoforms.tsv exists.

Run with:  python 1_data_processing/.py/Identify_NMD_targets.py
"""

import sys
from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import load_matrix, mean_isoform_share, rank_isoforms_by_share
from functions.data_loading.nmd_predictions import NMD_PREDICTIONS_PATH
from functions.filtering.expression_filters import expressed_genes, filter_isoforms
from functions.nmd.nmdetective_b import VERDICTS, predict_nmd, transcript_features
from describe_data import isoform_category          # SQANTI category from the isoform ID
from isoform_visualisation import read_gtf           # transcript -> exons, CDS, strand, gene


# --- Settings (change these, not the code below) ---------------------------
GTF_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf")
CDS_FASTA_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "cds_output.fa")
MATRIX_PATH = str(ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv")
TF_EVIDENCE_PATH = ROOT_FOLDER / "6_overall_analysis" / "CSV" / "tf_evidence_isoforms.csv"
RBD_EVIDENCE_PATH = ROOT_FOLDER / "6_overall_analysis" / "CSV" / "rbd_evidence_isoforms.csv"
CSV_FOLDER = ROOT_FOLDER / "1_data_processing" / "CSV"

# The analysis filter (same as 3a_isoform_gene_correlation/.py/isoform_gene_correlation.py)
MIN_CPM = 1
MIN_FRACTION_SAMPLES = 0.8
MIN_SHARE_PCT = 1.5

CANDIDATE_GENES = ["MEF2C", "FOXP1", "TCF4", "SOX5", "MITF", "EBF1", "RBM25"]
N_EXAMPLES = 3            # example isoforms printed per NMDetective-B leaf

STOP_CODONS = {"TAA", "TAG", "TGA"}
OUTPUT_COLUMNS = [        # the requested columns first, then extra detail
    "transcript_id", "gene_name", "structural_category", "has_cds", "n_exons", "stop_exon_index",
    "dist_stop_to_last_EJ", "cds_len", "utr3_len", "stop_exon_len", "NMDetective_B_rule",
    "NMDetective_B_score", "NMD_flag", "long_3UTR_flag", "nmd_na_reason",
    "NMD_verdict", "has_stop_codon", "dist_start_to_stop", "utr5_len", "tx_len", "strand", "gene_id",
    "cds_contiguous", "mean_share_pct", "isoform_number", "in_analysis_filter",
]
INTEGER_COLUMNS = ["n_exons", "stop_exon_index", "dist_stop_to_last_EJ", "cds_len", "utr3_len",
                   "stop_exon_len", "dist_start_to_stop", "utr5_len", "tx_len", "isoform_number"]


def read_stop_codon_presence(fasta_path):
    """transcript_id -> True if its CDS sequence ends in TAA / TAG / TGA."""
    sequences, name = {}, None
    with open(fasta_path) as fasta:
        for line in fasta:
            line = line.strip()
            if line.startswith(">"):
                name = line[1:].split()[0]
                sequences[name] = []
            elif name is not None:
                sequences[name].append(line)
    return {name: "".join(parts)[-3:].upper() in STOP_CODONS for name, parts in sequences.items()}


def predict_all(transcripts, has_stop):
    """One row per isoform: structural features + NMDetective-B prediction."""
    rows = []
    for transcript_id, info in transcripts.items():
        features = transcript_features(info["exons"], info["cds"], info["strand"])
        stop = has_stop.get(transcript_id, False) if features["has_cds"] else None
        rows.append({
            "transcript_id": transcript_id,
            "gene_name": info["gene_name"],
            "gene_id": info["gene_id"],
            "strand": info["strand"],
            "structural_category": isoform_category(transcript_id),
            "has_stop_codon": stop,
            **features,
            **predict_nmd(features, has_stop_codon=bool(stop)),
        })
    return pd.DataFrame(rows)


def add_analysis_filter(table, transcripts):
    """Adds mean_share_pct, isoform_number (1 = highest mean share of its gene, numbered exactly as
    in the isoform / protein figures) and in_analysis_filter (gene CPM > MIN_CPM in >=
    MIN_FRACTION_SAMPLES of adult samples AND isoform mean share >= MIN_SHARE_PCT)."""
    matrix = load_matrix(MATRIX_PATH)
    matrix = matrix[[name for name in matrix.columns if "_Fetal_" not in name]]
    isoform_gene = pd.Series({t: info["gene_name"] for t, info in transcripts.items()})
    gene_cpm = matrix.groupby(isoform_gene.reindex(matrix.index), sort=False).sum()
    kept_genes = expressed_genes(gene_cpm, MIN_CPM, MIN_FRACTION_SAMPLES)
    mean_share = mean_isoform_share(matrix, isoform_gene)

    # Isoform numbers: all of a gene's isoforms in GTF order, ranked by mean share (shared function)
    isoform_number = {}
    for _, isoforms in isoform_gene.groupby(isoform_gene, sort=False):
        ranked = rank_isoforms_by_share(list(isoforms.index), mean_share)
        isoform_number.update({t: n for n, t in enumerate(ranked, start=1)})

    table["mean_share_pct"] = table["transcript_id"].map(mean_share)
    table["isoform_number"] = table["transcript_id"].map(isoform_number)
    kept_isoforms = filter_isoforms(matrix, isoform_gene, kept_genes, MIN_SHARE_PCT).index
    table["in_analysis_filter"] = table["transcript_id"].isin(kept_isoforms)
    print(f"Analysis filter: {len(kept_genes)} genes (CPM > {MIN_CPM} in >= {MIN_FRACTION_SAMPLES:.0%} "
          f"of adult samples), {table['in_analysis_filter'].sum():,} isoforms with mean share >= "
          f"{MIN_SHARE_PCT}%")
    return table


def summary_by_category(table, title):
    """% of assessed isoforms flagged, per SQANTI category."""
    assessed = table[table["NMDetective_B_rule"].notna()]
    print(f"\n=== {title}: NMD by SQANTI category ===")
    print(f"{len(table):,} isoforms; {len(assessed):,} assessed (coding, multi-exon, CDS ends in a stop codon)")
    by_category = assessed.groupby("structural_category")
    summary = pd.DataFrame({
        "assessed": by_category.size(),
        "% NMD_flag (50-nt)": 100 * by_category["NMD_flag"].mean(),
        "mean B score": by_category["NMDetective_B_score"].mean(),
        "% B: trigger": 100 * by_category["NMDetective_B_rule"].apply(lambda r: (r == "trigger").mean()),
        "% B: long exon": 100 * by_category["NMDetective_B_rule"].apply(lambda r: (r == "long_exon").mean()),
        "% long 3'UTR": 100 * by_category["long_3UTR_flag"].mean(),
    })
    summary.loc["ALL"] = [len(assessed), 100 * assessed["NMD_flag"].mean(),
                          assessed["NMDetective_B_score"].mean(),
                          100 * (assessed["NMDetective_B_rule"] == "trigger").mean(),
                          100 * (assessed["NMDetective_B_rule"] == "long_exon").mean(),
                          100 * assessed["long_3UTR_flag"].mean()]
    print(summary.round(1).assign(**{"mean B score": summary["mean B score"].round(2)}).to_string())
    print("\nNMDetective-B leaves (assessed isoforms):")
    print(assessed["NMDetective_B_rule"].value_counts().to_string())
    print("Not assessed:")
    print(table["nmd_na_reason"].value_counts().to_string())
    return summary


def print_examples(table):
    """A few analysis-filter isoforms per leaf, known (Ensembl) transcripts first."""
    print(f"\n=== Examples per NMDetective-B leaf (analysis-filter isoforms, known transcripts first) ===")
    columns = ["transcript_id", "gene_name", "n_exons", "stop_exon_index", "dist_stop_to_last_EJ",
               "dist_start_to_stop", "stop_exon_len", "utr3_len", "NMD_flag"]
    filtered = table[table["in_analysis_filter"]].copy()
    filtered["known"] = filtered["structural_category"] == "known (_ENST)"
    for leaf in VERDICTS:
        rows = (filtered[filtered["NMDetective_B_rule"] == leaf]
                .sort_values(["known", "mean_share_pct"], ascending=False).head(N_EXAMPLES))
        print(f"\n{leaf}: {VERDICTS[leaf]}")
        print(rows[columns].to_string(index=False) if len(rows) else "  (none)")


def candidate_summary(table):
    """Analysis-filter isoforms of the candidate genes, joined to the TF / RBD domain tables."""
    tf = pd.read_csv(TF_EVIDENCE_PATH, dtype=str, keep_default_na=False)
    rbd = pd.read_csv(RBD_EVIDENCE_PATH, dtype=str, keep_default_na=False)
    domains = (tf[["transcript_id", "protein_length", "tf_domains"]]
               .merge(rbd[["transcript_id", "rbds"]], on="transcript_id", how="outer"))
    joined = table.merge(domains, on="transcript_id", how="left")

    candidates = joined[joined["gene_name"].isin(CANDIDATE_GENES) & joined["in_analysis_filter"]]
    candidates = candidates.sort_values(["gene_name", "isoform_number"])
    columns = ["gene_name", "isoform_number", "transcript_id", "mean_share_pct", "protein_length",
               "tf_domains", "rbds", "NMDetective_B_rule", "NMDetective_B_score", "NMD_flag",
               "long_3UTR_flag", "dist_stop_to_last_EJ"]
    print(f"\n=== Candidate genes: isoforms with mean share >= {MIN_SHARE_PCT}% ===")
    print("(tf_domains / rbds blank = scanned, no domain; NaN = protein not scanned by InterProScan)")
    for gene in CANDIDATE_GENES:
        rows = candidates[candidates["gene_name"] == gene]
        print(f"\n{gene}:" + ("" if len(rows) else "  not in the analysis filter / not in the GTF"))
        if len(rows):
            print(rows[columns[1:]].round({"mean_share_pct": 1}).to_string(index=False))

    # TF genes = genes where at least one scanned isoform has a TF DNA-binding domain.
    # Among their scanned, NMD-assessed isoforms: domain present / absent vs NMD-flagged / escape.
    scanned = joined[joined["tf_domains"].notna() & joined["NMDetective_B_rule"].notna()].copy()
    tf_genes = set(scanned.loc[scanned["tf_domains"] != "", "gene_name"])
    scanned = scanned[scanned["gene_name"].isin(tf_genes)]
    scanned["DNA-binding domain"] = scanned["tf_domains"].map(lambda d: "has domain" if d else "LACKS domain")
    scanned["NMD (50-nt rule)"] = scanned["NMD_flag"].map({True: "NMD-flagged", False: "NMD-escape"})
    print(f"\n=== TF genes ({len(tf_genes)}): scanned isoforms, DNA-binding domain vs NMD ===")
    print(pd.crosstab(scanned["DNA-binding domain"], scanned["NMD (50-nt rule)"], margins=True,
                      margins_name="Total").to_string())
    print("\nIsoforms that LACK the DNA-binding domain, by NMDetective-B leaf:")
    print(scanned.loc[scanned["DNA-binding domain"] == "LACKS domain", "NMDetective_B_rule"]
          .value_counts().to_string())
    return candidates[columns]


def main():
    print("Reading GTF and CDS FASTA...")
    transcripts = read_gtf(GTF_PATH)
    has_stop = read_stop_codon_presence(CDS_FASTA_PATH)

    table = predict_all(transcripts, has_stop)
    table = add_analysis_filter(table, transcripts)
    for column in INTEGER_COLUMNS:
        table[column] = table[column].astype("Int64")       # whole numbers, NA allowed
    table = table[OUTPUT_COLUMNS]

    # Checks on the coordinate conventions
    coding = table[table["has_cds"]]
    print(f"\nCoding isoforms: {len(coding):,}; CDS ending in a stop codon: {coding['has_stop_codon'].sum():,}; "
          f"CDS not one unbroken stretch of the mRNA: {(~coding['cds_contiguous'].astype(bool)).sum()}")
    assessed = table[table["NMDetective_B_rule"].notna()]
    # Expected: NMD_flag (50-nt rule alone) is True but rules (iii)/(iv) soften the B leaf
    disagree = assessed[(assessed["NMDetective_B_rule"] == "trigger") != assessed["NMD_flag"]]
    print(f"Flagged by the 50-nt rule but softened by NMDetective-B start-proximal / long-exon rules: "
          f"{len(disagree):,} ({disagree['NMDetective_B_rule'].value_counts().to_dict()})")

    summary_by_category(table, "All isoforms")
    summary_by_category(table[table["in_analysis_filter"]],
                        f"Analysis isoforms (mean share >= {MIN_SHARE_PCT}%)")
    print_examples(table)
    candidates = candidate_summary(table)

    # ---- Save ----
    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    filtered_path = CSV_FOLDER / (f"nmd_predictions_cpm{MIN_CPM:g}_frac{MIN_FRACTION_SAMPLES:.0%}"
                                  f"_share{MIN_SHARE_PCT:g}pct.tsv")
    candidates_path = CSV_FOLDER / "nmd_candidate_genes_domains.tsv"
    table.to_csv(NMD_PREDICTIONS_PATH, sep="\t", index=False)
    table[table["in_analysis_filter"]].to_csv(filtered_path, sep="\t", index=False)
    candidates.to_csv(candidates_path, sep="\t", index=False)
    for path in (NMD_PREDICTIONS_PATH, filtered_path, candidates_path):
        print(f"Saved table: {path}")


if __name__ == "__main__":
    main()
