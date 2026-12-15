"""The 50-nt rule for predicting nonsense-mediated decay (NMD) - Nagy & Maquat 1998, the same
rule SQANTI3 uses for its predicted_NMD column.

A transcript is NMD-predicted if its stop codon lies more than 50 nt upstream of the last
exon-exon junction, measured along the spliced transcript (exon bases only).
"""

import pandas as pd

NMD_DISTANCE = 50


def read_gtf(path, features=("exon", "CDS")):
    """GTF -> table with transcript_id, feature, start, end, strand (only the given features).
    Works for .gtf and .gtf.gz."""
    gtf = pd.read_csv(path, sep="\t", header=None, comment="#",
                      usecols=[2, 3, 4, 6, 8], names=["feature", "start", "end", "strand", "attributes"])
    gtf = gtf[gtf["feature"].isin(features)].copy()
    gtf["transcript_id"] = gtf["attributes"].str.extract(r'transcript_id "([^"]+)"', expand=False)
    return gtf.drop(columns="attributes")


def distance_stop_to_last_junction(exons, cds, strand):
    """Distance (nt, along the spliced transcript) from the last base of the stop codon to the
    last exon-exon junction.

    exons, cds: lists of (start, end) genomic coordinates (1-based, inclusive).
    The stop codon must be inside the CDS (true for the PacBio GTF; for GENCODE add the
    stop_codon lines to the CDS).

    Returns (distance, stop_exon_number, n_exons). distance is None when the stop codon is in the
    last exon (no junction after it), which includes all single-exon transcripts.
    """
    # 1. exons in transcript order: + strand left to right, - strand right to left
    exons = sorted(exons, reverse=(strand == "-"))
    n_exons = len(exons)

    # 2. last base of the stop codon = the 3' end of the CDS
    stop = max(end for _, end in cds) if strand == "+" else min(start for start, _ in cds)

    # 3. which exon holds it
    stop_exon = next(i for i, (start, end) in enumerate(exons) if start <= stop <= end)
    if stop_exon == n_exons - 1:
        return None, stop_exon + 1, n_exons

    # 4. bases left in that exon after the stop + full length of the exons between it and the last exon
    start, end = exons[stop_exon]
    distance = (end - stop) if strand == "+" else (stop - start)
    distance += sum(e - s + 1 for s, e in exons[stop_exon + 1:n_exons - 1])
    return distance, stop_exon + 1, n_exons


def label_transcripts(gtf, has_stop=None):
    """One row per transcript in `gtf` (output of read_gtf, CDS must include the stop codon).

    has_stop: optional set of transcript IDs whose CDS really ends in a stop codon; coding
    transcripts not in it get 'unknown_no_stop'. None = assume every CDS has a stop.

    nmd_status: non_coding / NMD / not_NMD / unknown_no_stop
    """
    rows = []
    for transcript_id, rows_t in gtf.groupby("transcript_id", sort=False):
        strand = rows_t["strand"].iat[0]
        exons = list(zip(rows_t.loc[rows_t["feature"] == "exon", "start"],
                         rows_t.loc[rows_t["feature"] == "exon", "end"]))
        cds = list(zip(rows_t.loc[rows_t["feature"] == "CDS", "start"],
                       rows_t.loc[rows_t["feature"] == "CDS", "end"]))
        row = {"isoform_id": transcript_id, "strand": strand, "n_exons": len(exons),
               "coding": bool(cds), "stop_exon": pd.NA, "dist_stop_to_last_junction": pd.NA}
        if not cds:
            row["nmd_status"] = "non_coding"
        else:
            distance, stop_exon, _ = distance_stop_to_last_junction(exons, cds, strand)
            row["stop_exon"] = stop_exon
            row["dist_stop_to_last_junction"] = distance if distance is not None else pd.NA
            if has_stop is not None and transcript_id not in has_stop:
                row["nmd_status"] = "unknown_no_stop"
            elif distance is not None and distance > NMD_DISTANCE:
                row["nmd_status"] = "NMD"
            else:
                row["nmd_status"] = "not_NMD"
        rows.append(row)
    return pd.DataFrame(rows)
