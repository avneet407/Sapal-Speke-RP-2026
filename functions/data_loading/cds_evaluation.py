"""Reading the CDS evaluation made by 1_data_processing/.py/Identify_CDS.py, for the figures."""

from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]
CDS_EVALUATION_PATH = ROOT_FOLDER / "1_data_processing" / "CSV" / "cds_evaluation_all_isoforms.tsv"


def load_cds_evaluation(path=CDS_EVALUATION_PATH):
    """The all-isoform CDS evaluation indexed by transcript_id, or None (with a note) if it has not
    been made yet - figures are then drawn without CDS labels."""
    path = Path(path)
    if not path.is_file():
        print(f"Note: {path.name} not found - no CDS checks on the figure. Make it with\n"
              "    python 1_data_processing/.py/Identify_CDS.py")
        return None
    return pd.read_csv(path, sep="\t", index_col="transcript_id", low_memory=False)


def _is_true(value):
    return value is True or str(value).strip().lower() == "true"


def cds_label(table, transcript_id):
    """Short CDS check for one isoform, e.g. "ref frame 100%", "ORF in ref 3' UTR: likely non-coding",
    "+ ref-frame ORF 462 aa possible" ("" if there is no table / nothing to say)."""
    if table is None or transcript_id not in table.index:
        return ""
    row = table.loc[transcript_id]
    suggested = row["suggested_protein_len"]
    suggestion = f"ref-frame ORF {int(suggested)} aa possible" if pd.notna(suggested) else ""
    if not _is_true(row["has_cds"]):
        return suggestion
    orf_class, same = row["orf_class"], row["ref_same_frame_pct"]
    if orf_class == "reference_frame":
        label = f"ref frame {same:.0f}%"
    elif orf_class == "partial_reference":
        label = f"partly ref frame {same:.0f}%"
    elif orf_class == "frame_divergent":
        label = f"off ref frame ({same:.0f}% in frame)"
    elif orf_class == "novel_orf" and _is_true(row["in_ref_3utr"]):
        label = "ORF in ref 3' UTR: likely non-coding"
    elif orf_class == "novel_orf" and _is_true(row["in_ref_5utr"]):
        label = "ORF in ref 5' UTR (uORF-like)"
    elif orf_class == "novel_orf":
        label = "novel ORF, no ref overlap"
    elif row.get("ref_gene_type") == "lncRNA":
        label = "ORF in lncRNA gene: likely non-coding"
    elif "pseudogene" in str(row.get("ref_gene_type", "")):
        label = "ORF in pseudogene: likely non-coding"
    else:
        label = "no reference CDS"
    return f"{label}; {suggestion}" if suggestion else label
