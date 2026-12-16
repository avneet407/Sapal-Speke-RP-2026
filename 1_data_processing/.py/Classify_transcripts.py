"""
Sort every isoform into one coding / functional class with a fixed decision tree.

Questions, in order (the first "No" gives the final class; rules in functions/classification/
transcript_classes.py, tests in tests/test_transcript_classes.py):
    Q1  annotated CDS?                                  No  -> Non-coding
    Q2  complete CDS (ATG ... TAA/TAG/TGA)?             No  -> Non-coding (5' / 3' incomplete)
    Q3  NMD target (NMDetective-B leaf "trigger")?      Yes -> NMD Targeted
    Q4  CDS in the reference (GENCODE) frame?           < 50% in frame -> Low Overlap with Reference
                                                        no overlap     -> No Overlap with Reference
                                                        no reference   -> No Reference CDS
    Q5  protein carries the chosen feature(s)?          Coding Intact / Coding Non-Intact /
                                                        Coding (Feature Not Assessed) if never scanned
functional_status: Functional (Coding Intact), Not assessed (Coding (Feature Not Assessed)) or
Non-Functional (everything else).

Nothing is recomputed: NMD comes from Identify_NMD_targets.py, the reference-frame scores from
Identify_CDS.py, and the domains from the InterProScan export of 5a_protein_sequence (no new scans).
Proteins: each transcript's CDS (Long_Read_Data/cds_output.fa) is translated with the function used
to make the scanned proteins (5a_protein_sequence/identify_protein_seq.py). A transcript is linked to a
scanned protein by its ID (transcript_ids of interproscan_all_genes_proteins.csv) or, failing that, by
an identical translated sequence, so transcripts sharing a scanned protein inherit its result. A
protein counts as scanned only if its InterProScan status is FINISHED.

Inputs:  1_data_processing/CSV/nmd_predictions_all_isoforms.tsv       (Identify_NMD_targets.py)
         1_data_processing/CSV/cds_evaluation_all_isoforms.tsv        (Identify_CDS.py)
         Long_Read_Data/cds_output.fa
         5a_protein_sequence/CSV/interproscan_all_genes_{proteins,matches,signatures,entries}.csv
         6_overall_analysis/CSV/tf_evidence_isoforms.csv / rbd_evidence_isoforms.csv
Outputs (whole-dataset run):
         1_data_processing/CSV/transcript_classes_all_isoforms.tsv    one row per isoform (61,117)
         1_data_processing/CSV/transcript_classes_summary.tsv         counts per class / status /
                                                                      reason / SQANTI category
         1_data_processing/Figures/transcript_classes_funnel.png
         and a funnel printed to the console.

Run with:
    python 1_data_processing/.py/Classify_transcripts.py                          # everything
    python 1_data_processing/.py/Classify_transcripts.py --features dna_binding   # one feature at Q5
    python 1_data_processing/.py/Classify_transcripts.py MEF2C FOXP1              # print genes, save nothing
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder
sys.path.insert(0, str(ROOT_FOLDER / "5a_protein_sequence"))

from functions.cds.cds_evaluation import PARTIAL_REFERENCE_PCT, REFERENCE_FRAME_PCT
from functions.classification.transcript_classes import (
    CLASSES, END_TOLERANCE_NT, FINISHED, UNASSESSED, check_consistency, classify_table,
    cds_completeness, funnel, protein_features, select_features, sequence_hash, summarise,
    touches_ends,
)
from functions.data_loading.cds_evaluation import CDS_EVALUATION_PATH
from functions.data_loading.nmd_predictions import NMD_PREDICTIONS_PATH
from Identify_CDS import read_cds_sequences
from identify_protein_seq import _translate_dna_to_protein    # how the scanned proteins were made


# --- Settings (change these, not the code below) ---------------------------
CDS_FASTA_PATH = ROOT_FOLDER / "Long_Read_Data" / "cds_output.fa"
INTERPRO_PREFIX = ROOT_FOLDER / "5a_protein_sequence" / "CSV" / "interproscan_all_genes"
EVIDENCE_PATHS = {   # evidence column -> table with one row per scanned transcript
    "tf_domains": ROOT_FOLDER / "6_overall_analysis" / "CSV" / "tf_evidence_isoforms.csv",
    "rbds": ROOT_FOLDER / "6_overall_analysis" / "CSV" / "rbd_evidence_isoforms.csv",
}
CSV_FOLDER = ROOT_FOLDER / "1_data_processing" / "CSV"
OUTPUT_PATH = CSV_FOLDER / "transcript_classes_all_isoforms.tsv"
SUMMARY_PATH = CSV_FOLDER / "transcript_classes_summary.tsv"
FIGURE_PATH = ROOT_FOLDER / "1_data_processing" / "Figures" / "transcript_classes_funnel.png"

# Q3: NMDetective-B leaves counted as "NMD Targeted". long_exon (NMD reduced to 0.41) is left out
# on purpose: it continues to Q4, with "reduced NMD" in its nmd_mechanism text.
NMD_TARGET_LEAVES = {"trigger"}

# Q4: % of CDS bases in a reference reading frame (defaults = functions/cds/cds_evaluation.py)
REFERENCE_FRAME_PCT_MIN = REFERENCE_FRAME_PCT      # >= 90  -> "Full"
PARTIAL_REFERENCE_PCT_MIN = PARTIAL_REFERENCE_PCT  # 50-90  -> "Partial"; below -> Low Overlap

# Q5: features of the encoded protein. Each feature is satisfied by ANY of:
#   "evidence"    a column of the step-6 evidence tables (EVIDENCE_PATHS), counted when non-empty
#   "interpro"    InterPro accessions;  "signatures": member-database accessions (Pfam, SMART, ...)
#   "keywords"    case-insensitive text in the signature / InterPro entry name or description
# Only "Domain"-type InterPro entries are listed: "Homologous_superfamily" entries (IPR036xxx...) are
# structure-level predictions that also cover partial folds, and conserved sites add nothing to the
# domain itself. Domains absent from the current scan are listed so the definition survives new genes.
FEATURES = {
    "dna_binding": {
        # tf_domains = the curated TF-specific DNA-binding domains of 6_overall_analysis/.py/investigate_TFs.py
        "evidence": "tf_domains",
        "interpro": {
            "IPR002100": "MADS-box",  "IPR033896": "MADS MEF2-like N-terminal",
            "IPR001766": "Forkhead",  "IPR047412": "FOXP1/P2 forkhead",
            "IPR009071": "HMG box (also in non-TF chromatin proteins, still DNA-binding)",
            "IPR011598": "bHLH",      "IPR004827": "bZIP",
            "IPR001356": "Homeodomain", "IPR008422": "KN homeodomain",
            "IPR013087": "C2H2 zinc finger (most bind DNA; a few bind RNA or protein)",
            "IPR000418": "Ets",       "IPR003350": "CUT",   "IPR032355": "SATB CUT1-like",
            "IPR032200": "COE (EBF) DNA-binding", "IPR001628": "Nuclear receptor zinc finger",
            "IPR001699": "T-box",     "IPR000327": "POU",   "IPR001523": "Paired box",
            "IPR000679": "GATA zinc finger", "IPR013524": "Runt", "IPR011539": "Rel homology",
            "IPR001346": "IRF DNA-binding", "IPR000818": "TEA", "IPR003150": "RFX DNA-binding",
        },
        # Pfam models of the same domains (already integrated into the entries above; listed so the
        # definition does not depend on InterPro integration): SRF-type MADS, Forkhead, HMG box,
        # HMG_box_2, HLH, Homeodomain, zf-C2H2
        "signatures": {"PF00319", "PF00250", "PF00505", "PF09011", "PF00010", "PF00046", "PF00096"},
        "keywords": [],   # none: "DNA-binding" in names also hits regulatory, non-binding regions
    },
    "rna_binding": {
        # rbds = the canonical RNA-binding domains of 6_overall_analysis/.py/investigate_RBDs.py
        "evidence": "rbds",
        "interpro": {
            "IPR000504": "RRM", "IPR004087": "KH", "IPR004088": "KH type 1", "IPR014720": "dsRBD",
            "IPR001313": "Pumilio repeat", "IPR006630": "La", "IPR007275": "YTH", "IPR001163": "Sm",
            "IPR002059": "Cold-shock", "IPR001876": "RanBP2 zinc finger", "IPR001878": "CCHC zinc knuckle",
            "IPR000571": "CCCH zinc finger", "IPR012996": "CHHC zinc finger",
        },
        # Pfam RRM_1, RRM_5, RRM_6, KH_1, dsrm
        "signatures": {"PF00076", "PF13893", "PF14259", "PF00013", "PF00035"},
        # protein-specific RRM / KH entries (e.g. "CELF1/2, RNA recognition motif 1", "Nova-1/2, type I
        # K Homology domain 3") are too many to list one by one
        "keywords": ["RNA recognition motif", "K Homology domain"],
    },
}
FEATURE_MATCH = "any"                       # "any" / "all": how several features combine at Q5
UNASSESSED_FUNCTIONAL_STATUS = UNASSESSED   # "Not assessed"; or "Non-Functional"

STRUCTURAL_CATEGORIES = ["known (_ENST)", "ism", "nic", "nnc"]
CLASS_COLOURS = dict(zip(CLASSES, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17",
                                   "#6a4ce2", "#ec4647"]))     # categorical slots 1-8, fixed order
NMD_COLUMNS = ["transcript_id", "gene_name", "structural_category", "has_cds", "has_stop_codon", "n_exons",
               "NMDetective_B_rule", "NMDetective_B_score", "nmd_na_reason", "dist_stop_to_last_EJ",
               "dist_start_to_stop", "stop_exon_index", "stop_exon_len", "utr3_len", "long_3UTR_flag",
               "in_analysis_filter", "isoform_number", "mean_share_pct"]
CDS_COLUMNS = ["transcript_id", "start_codon", "orf_class", "ref_same_frame_pct", "ref_overlap_pct",
               "in_ref_3utr", "in_ref_5utr", "ref_gene_type", "protein_len", "cds_start_tx", "cds_end_tx",
               "tx_len"]
OUTPUT_COLUMNS = [
    "transcript_id", "gene_name", "structural_category", "isoform_number", "mean_share_pct",
    "in_analysis_filter", "transcript_class", "functional_status", "failed_at_question", "class_reason",
    "nmd_mechanism", "long_3UTR_flag", "reference_overlap", "features_found", "protein_id",
    "protein_link", "protein_sequence_hash", "NMDetective_B_rule", "NMDetective_B_score", "orf_class",
    "ref_same_frame_pct", "protein_len",
]
PRODUCERS = {   # input -> what makes it
    NMD_PREDICTIONS_PATH: "python 1_data_processing/.py/Identify_NMD_targets.py",
    CDS_EVALUATION_PATH: "python 1_data_processing/.py/Identify_CDS.py",
    CDS_FASTA_PATH: "the Earlham long-read data (Long_Read_Data/, see DATA.md)",
    **{Path(f"{INTERPRO_PREFIX}_{t}.csv"): "the export of 5a_protein_sequence/submitting_to_InterPro.py"
       for t in ("proteins", "matches", "signatures", "entries")},
    EVIDENCE_PATHS["tf_domains"]: "python 6_overall_analysis/.py/investigate_TFs.py",
    EVIDENCE_PATHS["rbds"]: "python 6_overall_analysis/.py/investigate_RBDs.py",
}


def check_inputs():
    missing = [f"  {path.relative_to(ROOT_FOLDER)}  <- made by {maker}"
               for path, maker in PRODUCERS.items() if not Path(path).is_file()]
    if missing:
        sys.exit("Missing input(s):\n" + "\n".join(missing))


def load_transcripts(genes=None):
    """NMD + CDS-evaluation columns, one row per isoform (optionally only some genes)."""
    nmd = pd.read_csv(NMD_PREDICTIONS_PATH, sep="\t", usecols=NMD_COLUMNS, low_memory=False)
    cds = pd.read_csv(CDS_EVALUATION_PATH, sep="\t", usecols=CDS_COLUMNS, low_memory=False)
    if genes:
        wanted = {g.upper() for g in genes}
        nmd = nmd[nmd["gene_name"].str.upper().isin(wanted)]
        if nmd.empty:
            sys.exit(f"No isoforms found for {sorted(genes)}")
    table = nmd.merge(cds, on="transcript_id", how="left", validate="one_to_one")
    assert table["start_codon"].notna().sum() >= table["has_cds"].sum() * 0.99, \
        "cds_evaluation_all_isoforms.tsv does not cover the coding isoforms - rerun Identify_CDS.py"
    return table


def add_proteins(table):
    """cds_sequence, protein_sequence (translated, no terminal '*') and protein_sequence_hash."""
    sequences = read_cds_sequences(CDS_FASTA_PATH, set(table["transcript_id"]))
    table["cds_sequence"] = table["transcript_id"].map(sequences)
    coding_without_sequence = table["has_cds"] & table["cds_sequence"].isna()
    assert not coding_without_sequence.any(), f"{coding_without_sequence.sum()} coding isoforms missing from cds_output.fa"

    def translate(sequence):
        try:
            return _translate_dna_to_protein(sequence) if isinstance(sequence, str) else None
        except ValueError:
            return None
    table["protein_sequence"] = table["cds_sequence"].map(translate)
    untranslated = table["has_cds"] & table["protein_sequence"].isna()
    print(f"Translated {table['protein_sequence'].notna().sum():,} CDSs "
          f"({untranslated.sum()} coding isoforms could not be translated)")
    table["protein_sequence_hash"] = table["protein_sequence"].map(sequence_hash)
    return table


def check_completeness(table):
    """Q2 numbers: cross-checks with start_codon / has_stop_codon, and the incomplete CDSs that do
    not touch a transcript end (expected 0)."""
    coding = table[table["has_cds"]]
    flags = [cds_completeness(r["cds_sequence"], r["start_codon"], r["has_stop_codon"])
             for r in coding.to_dict("records")]
    has_start = pd.Series([f[0] for f in flags], index=coding.index)
    has_stop = pd.Series([f[1] for f in flags], index=coding.index)
    disagree = pd.Series([",".join(f[2]) for f in flags], index=coding.index)
    print(f"\n=== Q2 checks ({len(coding):,} coding isoforms) ===")
    print(f"No ATG start: {(~has_start).sum():,};  no stop codon: {(~has_stop).sum():,};  "
          f"both: {(~has_start & ~has_stop).sum():,}")
    print(f"Disagreeing with start_codon (Identify_CDS.py): {disagree.str.contains('start').sum()};  "
          f"with has_stop_codon (Identify_NMD_targets.py): {disagree.str.contains('stop').sum()}")
    ends = coding.apply(touches_ends, axis=1, result_type="expand")
    utr5, utr3 = coding["cds_start_tx"] - 1, coding["tx_len"] - coding["cds_end_tx"]
    for side, incomplete, gap, touching in (("5'", ~has_start, utr5, ends[0]), ("3'", ~has_stop, utr3, ends[1])):
        print(f"{side} incomplete: {incomplete.sum():,}; UTR of 0 nt: {(incomplete & (gap == 0)).sum():,}, "
              f"1-{END_TOLERANCE_NT} nt (a partial codon): {(incomplete & (gap > 0) & touching).sum():,}, "
              f"NOT touching the transcript end: {(incomplete & ~touching).sum()}")
    not_touching = ((~has_start & ~ends[0]) | (~has_stop & ~ends[1])).sum()
    assert not_touching == 0, f"{not_touching} incomplete CDSs do not touch a transcript end"
    assert (disagree == "").all(), "the CDS sequence disagrees with start_codon / has_stop_codon"


def load_scans(feature_definitions):
    """(proteins, hits by protein_id, evidence by protein_id) from the InterProScan export and the
    step-6 evidence tables."""
    read = lambda path: pd.read_csv(path, dtype=str, keep_default_na=False)
    proteins = read(f"{INTERPRO_PREFIX}_proteins.csv")
    matches = read(f"{INTERPRO_PREFIX}_matches.csv")
    signatures = read(f"{INTERPRO_PREFIX}_signatures.csv")[
        ["signature_accession", "signature_name", "signature_description", "interpro_accession"]]
    entries = read(f"{INTERPRO_PREFIX}_entries.csv")[["interpro_accession", "interpro_name", "interpro_description"]]
    hits = (matches.merge(signatures, on="signature_accession", how="left")
            .merge(entries, on="interpro_accession", how="left"))
    hits["start"], hits["end"] = hits["start"].astype(int), hits["end"].astype(int)
    hits_by_protein = {pid: group for pid, group in hits.groupby("protein_id")}

    evidence = {}
    for column in {d["evidence"] for d in feature_definitions.values() if d.get("evidence")}:
        table = read(EVIDENCE_PATHS[column])
        per_protein = table.groupby("protein_id")[column].agg(lambda v: next((x for x in v if x), ""))
        for pid, value in per_protein.items():
            evidence.setdefault(pid, {})[column] = value
    return proteins, hits_by_protein, evidence


def link_proteins(table, proteins, hits_by_protein, evidence, feature_definitions):
    """protein_id, protein_link (id / sequence / none), protein_scanned, scan_note, protein_features."""
    links = proteins.assign(transcript_id=proteins["transcript_ids"].str.split(";")).explode("transcript_id")
    by_transcript = links.set_index("transcript_id")[["protein_id", "status"]]
    finished = proteins[proteins["status"] == FINISHED]
    by_sequence = dict(zip(finished["protein_sequence"], finished["protein_id"]))
    status = dict(zip(proteins["protein_id"], proteins["status"]))
    sequence_of = dict(zip(proteins["protein_id"], proteins["protein_sequence"]))

    print(f"\n=== InterProScan export: {len(proteins)} proteins ({proteins['status'].value_counts().to_dict()}), "
          f"{proteins['gene_name'].nunique()} genes, linked to {len(by_transcript)} transcripts through "
          f"transcript_ids; tf / rbd evidence tables use the same transcript_id -> protein_id links ===")
    ids, link, scanned, notes = [], [], [], []
    mismatched = 0
    for row in table[["transcript_id", "protein_sequence"]].itertuples(index=False):
        pid, how = None, "none"
        if row.transcript_id in by_transcript.index:
            pid, how = by_transcript.at[row.transcript_id, "protein_id"], "id"
            mismatched += row.protein_sequence != sequence_of[pid]
        if (pid is None or status[pid] != FINISHED) and row.protein_sequence in by_sequence:
            pid, how = by_sequence[row.protein_sequence], "sequence"
        ok = pid is not None and status[pid] == FINISHED
        ids.append(pid)
        link.append(how)
        scanned.append(ok)
        notes.append(None if ok else f"protein scan {status[pid]}" if pid else "protein not scanned by InterProScan")
    table["protein_id"], table["protein_link"] = ids, link
    table["protein_scanned"], table["scan_note"] = scanned, notes
    table["protein_features"] = [
        protein_features(hits_by_protein.get(pid), evidence.get(pid, {}), feature_definitions) if ok else {}
        for pid, ok in zip(table["protein_id"], table["protein_scanned"])]
    print(f"Linked by transcript ID: {(table['protein_link'] == 'id').sum():,} "
          f"(translated sequence differs from the scanned one: {mismatched}); "
          f"by identical sequence only: {(table['protein_link'] == 'sequence').sum():,}; "
          f"FINISHED scans: {table['protein_scanned'].sum():,} transcripts")
    gene_of = dict(zip(proteins["protein_id"], proteins["gene_name"].str.upper()))
    by_sequence_rows = table[table["protein_link"] == "sequence"]
    other_gene = by_sequence_rows["protein_id"].map(gene_of) != by_sequence_rows["gene_name"].str.upper()
    print(f"  sequence matches to a protein submitted for a DIFFERENT gene (identical protein, so its "
          f"domains apply): {other_gene.sum()} ({sorted(set(by_sequence_rows.loc[other_gene, 'gene_name']))[:10]})")
    return table


def print_funnel(table, subsets):
    for subset, mask in subsets.items():
        steps = funnel(table[mask])
        print(f"\n=== Funnel: {subset} ({mask.sum():,} transcripts) ===")
        for step in steps.itertuples():
            leaving = ", ".join(f"{label} {n:,}" for label, n in
                                sorted(step.leaving_as.items(), key=lambda kv: CLASSES.index(kv[0])))
            print(f"{step.question}: {step.entering:>6,} enter | {step.leaving:>6,} leave"
                  + (f" ({leaving})" if leaving else "") + f" | {step.continuing:>6,} continue")
        reached = table[mask & table["nmd_mechanism"].notna()]
        print(f"   Q3 continuing includes long_exon {(reached['NMDetective_B_rule'] == 'long_exon').sum():,} and "
              f"single-exon {reached['nmd_mechanism'].str.startswith('single-exon').sum():,}; "
              f"Q4 continuing: {table.loc[mask, 'reference_overlap'].value_counts().to_dict()}")


def print_table(summary):
    pd.set_option("display.width", 250)
    for breakdown in ("transcript_class", "functional_status"):
        rows = summary[summary["breakdown"].isin([breakdown, "total"])]
        wide = rows.pivot_table(index="group", columns="subset",
                                values=["n_transcripts", "pct_transcripts", "n_genes", "n_unique_proteins"],
                                sort=False)
        wide = wide.reindex(columns=["n_transcripts", "pct_transcripts", "n_genes", "n_unique_proteins"], level=0)
        print(f"\n=== Summary per {breakdown} ===")
        counts = [c for c in wide.columns if c[0] != "pct_transcripts"]
        wide[counts] = wide[counts].astype(int)
        print(wide.round(1).to_string())


def plot_funnel(table, subsets, path):
    """One 100% stacked bar per subset, classes in tree order, a fixed colour per class."""
    fig, ax = plt.subplots(figsize=(11, 3.6))
    names = list(subsets)
    for y, name in enumerate(names):
        rows = table[subsets[name]]
        shares = rows["transcript_class"].value_counts(normalize=True).reindex(CLASSES).fillna(0) * 100
        left = 0.0
        for cls, share in shares.items():
            ax.barh(y, share, left=left, color=CLASS_COLOURS[cls], edgecolor="white", linewidth=2, height=0.6,
                    label=cls if y == 0 else None)
            if share >= 4:
                red, green, blue = (int(CLASS_COLOURS[cls][i:i + 2], 16) for i in (1, 3, 5))
                ink = "#1a1a1a" if 0.299 * red + 0.587 * green + 0.114 * blue > 150 else "white"
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=8, color=ink)
            left += share
    ax.set_yticks(range(len(names)), [f"{n}\n(n = {subsets[n].sum():,})" for n in names])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of transcripts")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=4, frameon=False, fontsize=8.5)
    ax.set_title("Transcript classes from the decision tree (Q1 CDS > Q2 complete > Q3 NMD > Q4 reference frame "
                 "> Q5 feature)", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {path}")


def classify(genes=None, feature_names=None):
    check_inputs()
    selected = select_features(FEATURES, feature_names)
    table = load_transcripts(genes)
    n_input = len(table)
    table = add_proteins(table)
    if not genes:
        check_completeness(table)
    proteins, hits_by_protein, evidence = load_scans(selected)
    table = link_proteins(table, proteins, hits_by_protein, evidence, selected)
    classes = classify_table(table, list(selected), feature_match=FEATURE_MATCH,
                             nmd_target_leaves=NMD_TARGET_LEAVES,
                             reference_frame_pct=REFERENCE_FRAME_PCT_MIN,
                             partial_reference_pct=PARTIAL_REFERENCE_PCT_MIN,
                             unassessed_status=UNASSESSED_FUNCTIONAL_STATUS)
    table = pd.concat([table, classes], axis=1)
    table["in_analysis_filter"] = table["in_analysis_filter"].astype(bool)
    check_consistency(table, n_input)
    for column in ("isoform_number", "protein_len"):
        table[column] = table[column].astype("Int64")
    return table[OUTPUT_COLUMNS]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("genes", nargs="*", help="print these genes' isoforms and save nothing")
    parser.add_argument("--features", nargs="+", choices=sorted(FEATURES),
                        help=f"features tested at Q5 (default: all of {sorted(FEATURES)}, combined with "
                             f"FEATURE_MATCH = {FEATURE_MATCH!r})")
    args = parser.parse_args()
    print(f"Q5 features: {args.features or list(FEATURES)} (FEATURE_MATCH = {FEATURE_MATCH!r})")
    table = classify(args.genes or None, args.features)

    if args.genes:      # investigation mode: print, save nothing
        pd.set_option("display.width", 250)
        pd.set_option("display.max_colwidth", 140)
        for gene, rows in table.sort_values(["gene_name", "isoform_number"]).groupby("gene_name", sort=False):
            print(f"\n=== {gene} ({len(rows)} isoforms, {rows['in_analysis_filter'].sum()} in the analysis) ===")
            for row in rows.itertuples():
                print(f"\n{row.isoform_number:>3}. {row.transcript_id}  share {row.mean_share_pct:.1f}%"
                      f"{'  [analysis]' if row.in_analysis_filter else ''}  ->  {row.transcript_class}"
                      f" ({row.functional_status})")
                print(f"     reason:    {row.class_reason}")
                for label, value in (("NMD", row.nmd_mechanism), ("reference", row.reference_overlap),
                                     ("protein", row.protein_id), ("features", row.features_found)):
                    if isinstance(value, str) and value:
                        print(f"     {label + ':':<10} {value}")
        return

    subsets = {"all isoforms": pd.Series(True, index=table.index),
               "analysis isoforms": table["in_analysis_filter"]}
    print_funnel(table, subsets)
    summary = summarise(table, subsets)
    print_table(summary)
    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_PATH, sep="\t", index=False)
    summary.to_csv(SUMMARY_PATH, sep="\t", index=False)
    for path in (OUTPUT_PATH, SUMMARY_PATH):
        print(f"Saved table: {path}")
    plot_funnel(table, subsets, FIGURE_PATH)


if __name__ == "__main__":
    main()
