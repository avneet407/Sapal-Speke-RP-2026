"""Sort every isoform into one coding / functional class with a fixed decision tree.

The tree asks five questions in this order; the first "No" gives the final class:

  Q1  Does the transcript have an annotated CDS?                         (has_cds)
        No  -> "Non-coding"                       reason "no annotated CDS"
  Q2  Is the CDS complete: ATG start AND TAA / TAG / TGA stop?           (read from the CDS sequence)
        No  -> "Non-coding"                       reason 5' incomplete / 3' incomplete / both
  Q3  Is the transcript a likely NMD target?                             (NMDetective-B leaf)
        Yes -> "NMD Targeted"                     leaf in NMD_TARGET_LEAVES (default: trigger only)
        long_exon (reduced NMD) and single-exon transcripts (no junction, not assessable) go on to Q4.
  Q4  Does the CDS line up with the reference (GENCODE) reading frame?   (orf_class, ref_same_frame_pct)
        >= REFERENCE_FRAME_PCT in frame      -> reference_overlap "Full",    go on
        >= PARTIAL_REFERENCE_PCT in frame    -> reference_overlap "Partial", go on
        less, but overlaps a reference CDS   -> "Low Overlap with Reference"
        no overlap with any reference CDS    -> "No Overlap with Reference"  (ORF in reference 3' UTR /
                                                5' UTR / elsewhere)
        gene has no protein-coding reference -> "No Reference CDS"            (lncRNA / pseudogene / other)
  Q5  Does the encoded protein carry the chosen feature(s)?               (InterProScan domain hits)
        scanned, feature present -> "Coding Intact"
        scanned, feature absent  -> "Coding Non-Intact"
        no FINISHED scan of this protein -> "Coding (Feature Not Assessed)"
      The test is absolute: the protein must itself carry a matching domain hit; it is not compared
      with the gene's reference protein. Several features combine with "any" or "all".

functional_status: "Functional" for Coding Intact; UNASSESSED_FUNCTIONAL_STATUS (default "Not assessed")
for Coding (Feature Not Assessed); "Non-Functional" for every other class.

Nothing is recomputed here: NMD comes from functions/nmd/nmdetective_b.py (via
nmd_predictions_all_isoforms.tsv) and the reference-frame scores from functions/cds/cds_evaluation.py
(via cds_evaluation_all_isoforms.tsv). This module only reads their columns and applies the tree.
The thresholds default to the constants of those two modules.

Completeness (Q2) and transcript ends: the Earlham ORF caller lets an ORF that is open at a transcript
end start (or stop) inside the first (or last) PARTIAL codon, so an incomplete CDS can begin 1-2 nt
after the transcript start or end 1-2 nt before its end. "Touches the transcript end" therefore means
fewer than END_TOLERANCE_NT + 1 = 3 nt (less than one codon) of UTR on that side.

Script: 1_data_processing/.py/Classify_transcripts.py. Tests: tests/test_transcript_classes.py.
"""

import hashlib
import math
import re

import pandas as pd

from functions.cds.cds_evaluation import PARTIAL_REFERENCE_PCT, REFERENCE_FRAME_PCT, STOP_CODONS
from functions.nmd.nmdetective_b import (
    LAST_EJ_WINDOW_NT, LEAF_SCORES, LONG_EXON_NT, START_PROXIMAL_NT,
)

# --- Labels -----------------------------------------------------------------------------------
NON_CODING = "Non-coding"
NMD_TARGETED = "NMD Targeted"
LOW_OVERLAP = "Low Overlap with Reference"
NO_OVERLAP = "No Overlap with Reference"
NO_REFERENCE = "No Reference CDS"
NON_INTACT = "Coding Non-Intact"
INTACT = "Coding Intact"
NOT_ASSESSED = "Coding (Feature Not Assessed)"
CLASSES = [NON_CODING, NMD_TARGETED, LOW_OVERLAP, NO_OVERLAP, NO_REFERENCE, NON_INTACT, INTACT,
           NOT_ASSESSED]                       # tree order; used for tables and figure colours

FUNCTIONAL, NON_FUNCTIONAL, UNASSESSED = "Functional", "Non-Functional", "Not assessed"

START_CODON = "ATG"
END_TOLERANCE_NT = 2               # an incomplete CDS within <= 2 nt (a partial codon) of the end touches it
DEFAULT_NMD_TARGET_LEAVES = frozenset({"trigger"})
REASON_NO_CDS = "no annotated CDS"
REASON_5PRIME = "5' incomplete (no ATG start; CDS begins at transcript start)"
REASON_3PRIME = "3' incomplete (no stop codon; CDS runs to transcript end)"
FINISHED = "FINISHED"
_REGION = re.compile(r" (\d+)-(\d+)$")     # "RRM 13-136" -> 13, 136


# --- Small helpers ----------------------------------------------------------------------------
def _missing(value):
    """True for None / NaN / pd.NA."""
    if value is None or value is pd.NA:
        return True
    return isinstance(value, float) and math.isnan(value)


def _is_true(value):
    """True / "True" (as read back from a TSV) -> True; anything else (incl. NaN) -> False."""
    return value is True or (not _missing(value) and str(value).strip().lower() == "true")


def _nt(value):
    """Whole number with thousands separators: 1204 -> "1,204"."""
    return f"{int(value):,}"


def sequence_hash(protein):
    """SHA-256 of a protein sequence (same convention as sequence_hash in
    5a_protein_sequence/submitting_to_InterPro.py), or None."""
    if not isinstance(protein, str) or not protein:
        return None
    return hashlib.sha256(protein.encode("ascii")).hexdigest()


def functional_status(transcript_class, unassessed_status=UNASSESSED):
    if transcript_class == INTACT:
        return FUNCTIONAL
    if transcript_class == NOT_ASSESSED:
        return unassessed_status
    return NON_FUNCTIONAL


# --- Q2: CDS completeness -----------------------------------------------------------------------
def cds_completeness(cds_sequence, start_codon=None, has_stop_codon=None):
    """(has_start, has_stop, disagreements) for one CDS sequence.
    has_start: begins with ATG; has_stop: ends with TAA / TAG / TGA.
    start_codon (Identify_CDS.py, from the genome) and has_stop_codon (Identify_NMD_targets.py) are
    cross-checks: disagreements lists which of "start" / "stop" disagree with the sequence."""
    sequence = (cds_sequence or "").upper()
    has_start = sequence[:3] == START_CODON
    has_stop = sequence[-3:] in STOP_CODONS
    disagreements = []
    if not _missing(start_codon) and (str(start_codon).upper() == START_CODON) != has_start:
        disagreements.append("start")
    if not _missing(has_stop_codon) and _is_true(has_stop_codon) != has_stop:
        disagreements.append("stop")
    return has_start, has_stop, disagreements


def incomplete_reason(has_start, has_stop):
    """Q2 class_reason, or None if the CDS is complete."""
    reasons = ([] if has_start else [REASON_5PRIME]) + ([] if has_stop else [REASON_3PRIME])
    return "; ".join(reasons) or None


def touches_ends(row, tolerance=END_TOLERANCE_NT):
    """(5' end touched, 3' end touched): CDS starts within `tolerance` nt of the transcript start /
    ends within `tolerance` nt of its end (needs cds_start_tx, cds_end_tx, tx_len, 1-based)."""
    utr5 = row["cds_start_tx"] - 1
    utr3 = row["tx_len"] - row["cds_end_tx"]
    return utr5 <= tolerance, utr3 <= tolerance


# --- Q3: NMD ------------------------------------------------------------------------------------
def nmd_mechanism(row, target_leaves=DEFAULT_NMD_TARGET_LEAVES):
    """A readable sentence for the NMDetective-B leaf of one transcript (columns of
    nmd_predictions_all_isoforms.tsv). Leaves that are not NMD targets but still lower expression
    (long_exon) and non-assessable transcripts say that they continue to Q4."""
    leaf = row.get("NMDetective_B_rule")
    if _missing(leaf):
        reason = str(row.get("nmd_na_reason") or "")
        if "single-exon" in reason or row.get("n_exons") == 1:
            text = "single-exon transcript: no exon-exon junction, NMD not assessable"
        else:
            text = f"NMD not assessable ({reason or 'no NMDetective-B leaf'})"
        return text + "; continues to Q4"
    score = row.get("NMDetective_B_score")
    score = LEAF_SCORES.get(leaf) if _missing(score) else score
    if leaf == "trigger":
        text = (f"stop codon {_nt(row['dist_stop_to_last_EJ'])} nt upstream of the last exon-exon junction "
                f"(>{LAST_EJ_WINDOW_NT} nt), in exon {int(row['stop_exon_index'])} of {int(row['n_exons'])} "
                f"({_nt(row['stop_exon_len'])} nt, <={LONG_EXON_NT} nt), {_nt(row['dist_start_to_stop'])} nt "
                f"after the start codon (>={START_PROXIMAL_NT} nt) -> NMDetective-B trigger, score {score:.2f}")
    elif leaf == "last_exon":
        text = f"stop codon in the last exon -> escapes NMD (score {score:.2f})"
    elif leaf == "start_proximal":
        text = (f"stop codon {_nt(row['dist_start_to_stop'])} nt after the start codon "
                f"(<{START_PROXIMAL_NT} nt, start-proximal) -> escapes NMD (score {score:.2f})")
    elif leaf == "long_exon":
        text = (f"stop codon in a {_nt(row['stop_exon_len'])}-nt exon (>{LONG_EXON_NT} nt) "
                f"-> reduced NMD (score {score:.2f})")
    elif leaf == "50nt_rule":
        text = (f"stop codon {_nt(row['dist_stop_to_last_EJ'])} nt upstream of the last exon-exon junction "
                f"(<={LAST_EJ_WINDOW_NT} nt) -> escapes NMD (score {score:.2f})")
    else:
        text = f"NMDetective-B leaf {leaf} (score {score:.2f})"
    if leaf in target_leaves:
        return text
    if leaf == "long_exon":
        return text + "; not counted as an NMD target, continues to Q4"
    return text


# --- Q4: reference frame ------------------------------------------------------------------------
def reference_frame_class(row, reference_frame_pct=REFERENCE_FRAME_PCT,
                          partial_reference_pct=PARTIAL_REFERENCE_PCT):
    """(reference_overlap, failing class, class_reason) from the cds_evaluation columns.
    reference_overlap is "Full" / "Partial" when the transcript continues to Q5 (class None)."""
    orf_class = row.get("orf_class")
    if orf_class == "no_reference":
        gene_type = str(row.get("ref_gene_type") or "")
        subtype = ("lncRNA" if gene_type == "lncRNA" else
                   "pseudogene" if "pseudogene" in gene_type else "other")
        return None, NO_REFERENCE, subtype
    overlap = row.get("ref_overlap_pct")
    if orf_class == "novel_orf" or (not _missing(overlap) and overlap == 0):
        where = ("ORF in reference 3' UTR" if _is_true(row.get("in_ref_3utr")) else
                 "ORF in reference 5' UTR" if _is_true(row.get("in_ref_5utr")) else "elsewhere")
        return None, NO_OVERLAP, where
    same = row.get("ref_same_frame_pct")
    if _missing(same):
        raise ValueError(f"{row.get('transcript_id')}: orf_class {orf_class!r} without ref_same_frame_pct")
    if same >= reference_frame_pct:
        return "Full", None, None
    if same >= partial_reference_pct:
        return "Partial", None, None
    return None, LOW_OVERLAP, f"mostly off the reference frame (<{partial_reference_pct:g}% in frame)"


# --- Q5: protein features -----------------------------------------------------------------------
def feature_hits(hits, definition):
    """Domain hits of ONE protein that satisfy a feature definition, as "label start-end (accession)",
    overlapping hits of the same accession merged."""
    return [text for _, _, text in _feature_regions(hits, definition)]


def _feature_regions(hits, definition):
    """feature_hits as (start, end, text), sorted by start.
    hits: DataFrame of InterProScan matches with columns signature_accession, interpro_accession,
          start, end and (optional) the name columns signature_name, signature_description,
          interpro_name, interpro_description.
    definition: dict with any of "interpro" (accessions), "signatures" (member-database accessions),
          "keywords" (case-insensitive name / description text)."""
    if hits is None or len(hits) == 0:
        return []
    interpro = set(definition.get("interpro", ()))
    signatures = set(definition.get("signatures", ()))
    keywords = [k.lower() for k in definition.get("keywords", ())]
    name_columns = [c for c in ("signature_name", "signature_description", "interpro_name",
                                "interpro_description") if c in hits]
    regions = {}
    for hit in hits.to_dict("records"):
        ipr = "" if _missing(hit.get("interpro_accession")) else str(hit["interpro_accession"])
        signature = str(hit["signature_accession"])
        text = " ".join(str(hit[c]) for c in name_columns if not _missing(hit[c])).lower()
        if not (ipr in interpro or signature in signatures or any(k in text for k in keywords)):
            continue
        key = ipr or signature
        label = next((str(hit[c]) for c in ("interpro_description", "signature_description",
                                            "signature_name") if c in hit and not _missing(hit[c])
                      and str(hit[c])), key)
        regions.setdefault((key, label), []).append((int(hit["start"]), int(hit["end"])))
    found = []
    for (key, label), spans in regions.items():
        merged = []
        for start, end in sorted(spans):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        found.extend((start, end, f"{label} {start}-{end} ({key})") for start, end in merged)
    return sorted(found)


def protein_features(hits, evidence, features):
    """{feature name: [matched domains]} for ONE scanned protein, only for features it carries.
    evidence: {evidence column (e.g. "tf_domains"): its value for this protein}.
    features: {name: definition}; a definition may also name an "evidence" column, which counts
    when non-empty (its regions are already "name start-end").
    Each stretch of the protein is reported once: the evidence regions first, then any domain hit
    that does not overlap a region already listed (several databases call the same domain)."""
    present = {}
    for name, definition in features.items():
        candidates = []
        column = definition.get("evidence")
        value = evidence.get(column) if column else None
        if not _missing(value) and str(value).strip():
            for region in filter(None, str(value).split(";")):
                position = _REGION.search(region)
                start, end = (int(position.group(1)), int(position.group(2))) if position else (0, 0)
                candidates.append((start, end, f"{region} [{column}]"))
        candidates.extend(_feature_regions(hits, definition))
        kept = []
        for start, end, text in candidates:
            if not any(start <= k_end and k_start <= end for k_start, k_end, _ in kept if k_end):
                kept.append((start, end, text))
        if kept:
            present[name] = [text for _, _, text in sorted(kept)]
    return present


def format_features(present):
    """{feature: [domains]} -> "dna_binding: MADS-box 2-57 (IPR002100), ...; rna_binding: ..."."""
    return "; ".join(f"{name}: {', '.join(domains)}" for name, domains in present.items())


# --- The tree -----------------------------------------------------------------------------------
def classify_transcript(row, selected_features, feature_match="any",
                        nmd_target_leaves=DEFAULT_NMD_TARGET_LEAVES,
                        reference_frame_pct=REFERENCE_FRAME_PCT,
                        partial_reference_pct=PARTIAL_REFERENCE_PCT,
                        unassessed_status=UNASSESSED):
    """Apply the tree to one transcript.

    row: mapping with the columns of nmd_predictions_all_isoforms.tsv and cds_evaluation_all_isoforms.tsv,
         plus cds_sequence (str or None), protein_scanned (bool), scan_note (why not scanned) and
         protein_features ({feature: [domains]} for the features the protein carries).
    selected_features: the feature names tested at Q5.
    Returns a dict: transcript_class, functional_status, failed_at_question (1-5, None if no "No"),
    class_reason, nmd_mechanism, reference_overlap, features_found."""
    if feature_match not in ("any", "all"):
        raise ValueError(f"feature_match must be 'any' or 'all', not {feature_match!r}")
    out = {"nmd_mechanism": None, "reference_overlap": None, "features_found": None}

    def result(transcript_class, question, reason):
        return {**out, "transcript_class": transcript_class, "failed_at_question": question,
                "class_reason": reason,
                "functional_status": functional_status(transcript_class, unassessed_status)}

    # Q1
    if not _is_true(row.get("has_cds")):
        return result(NON_CODING, 1, REASON_NO_CDS)
    # Q2
    has_start, has_stop, _ = cds_completeness(row.get("cds_sequence"))
    reason = incomplete_reason(has_start, has_stop)
    if reason:
        return result(NON_CODING, 2, reason)
    # Q3
    out["nmd_mechanism"] = nmd_mechanism(row, nmd_target_leaves)
    leaf = row.get("NMDetective_B_rule")
    if not _missing(leaf) and leaf in nmd_target_leaves:
        return result(NMD_TARGETED, 3, f"NMDetective-B {leaf}")
    # Q4
    overlap, failed_class, reason = reference_frame_class(row, reference_frame_pct, partial_reference_pct)
    if failed_class:
        return result(failed_class, 4, reason)
    out["reference_overlap"] = overlap
    # Q5
    if not _is_true(row.get("protein_scanned")):
        return result(NOT_ASSESSED, None, row.get("scan_note") or "protein not scanned by InterProScan")
    present = {f: d for f, d in (row.get("protein_features") or {}).items() if f in selected_features}
    out["features_found"] = format_features(present) or None
    combine = any if feature_match == "any" else all
    if combine(f in present for f in selected_features):
        return result(INTACT, None, "has " + (" + " if feature_match == "all" else " / ").join(
            f for f in selected_features if f in present))
    missing = [f for f in selected_features if f not in present]
    return result(NON_INTACT, 5, "lacks " + " + ".join(missing) + (
        f" (has {', '.join(present)})" if present else ""))


def classify_table(table, selected_features, **settings):
    """classify_transcript on every row of a DataFrame; returns the new columns (same index)."""
    rows = [classify_transcript(row, selected_features, **settings) for row in table.to_dict("records")]
    out = pd.DataFrame(rows, index=table.index)
    out["failed_at_question"] = out["failed_at_question"].astype("Int64")
    return out


# --- Summaries ----------------------------------------------------------------------------------
def _counts(rows, by, total):
    grouped = rows.groupby(by, sort=False, dropna=False)
    return pd.DataFrame({
        "n_transcripts": grouped.size(),
        "pct_transcripts": 100 * grouped.size() / total if total else 0.0,
        "n_genes": grouped["gene_name"].nunique(),
        "n_unique_proteins": grouped["protein_sequence_hash"].nunique(),
    })


def summarise(table, subsets):
    """Long table, per subset: counts per transcript_class and per functional_status, and each class
    broken down by class_reason and by structural_category. subsets: {name: boolean mask}.
    pct_transcripts = % of the subset; pct_of_class = % of that class (breakdowns only)."""
    parts = []
    for subset, mask in subsets.items():
        rows = table[mask]
        total = len(rows)
        class_totals = rows["transcript_class"].value_counts()
        for breakdown, by in (("transcript_class", ["transcript_class"]),
                              ("functional_status", ["functional_status"]),
                              ("class_reason", ["transcript_class", "class_reason"]),
                              ("structural_category", ["transcript_class", "structural_category"])):
            counts = _counts(rows, by, total).reset_index()
            if breakdown == "transcript_class":
                counts["group"] = counts["transcript_class"]
            elif breakdown == "functional_status":
                counts = counts.rename(columns={"functional_status": "group"}).assign(transcript_class="")
            else:
                counts = counts.rename(columns={by[1]: "group"})
                counts["pct_of_class"] = 100 * counts["n_transcripts"] / counts["transcript_class"].map(class_totals)
            parts.append(counts.assign(subset=subset, breakdown=breakdown))
        parts.append(_counts(rows.assign(group="all"), ["group"], total).reset_index()
                     .assign(subset=subset, breakdown="total", transcript_class=""))
    summary = pd.concat(parts, ignore_index=True)
    summary["_order"] = summary["transcript_class"].map({c: i for i, c in enumerate(CLASSES)}).fillna(-1)
    breakdowns = {"total": 0, "transcript_class": 1, "functional_status": 2, "class_reason": 3,
                  "structural_category": 4}
    summary["_breakdown"] = summary["breakdown"].map(breakdowns)
    summary = summary.sort_values(["subset", "_breakdown", "_order", "n_transcripts"],
                                  ascending=[True, True, True, False], kind="stable")
    columns = ["subset", "breakdown", "transcript_class", "group", "n_transcripts", "pct_transcripts",
               "pct_of_class", "n_genes", "n_unique_proteins"]
    return summary.reindex(columns=columns).reset_index(drop=True)


def funnel(table):
    """Per question: how many transcripts enter, leave (with their labels) and continue."""
    rows, entering = [], len(table)
    reached = table
    for question in (1, 2, 3, 4):
        leaving = reached[reached["failed_at_question"] == question]
        rows.append({"question": f"Q{question}", "entering": entering, "leaving": len(leaving),
                     "leaving_as": dict(leaving["transcript_class"].value_counts()),
                     "continuing": entering - len(leaving)})
        reached = reached[reached["failed_at_question"].isna() | (reached["failed_at_question"] > question)]
        entering = len(reached)
    rows.append({"question": "Q5", "entering": entering, "leaving": entering,
                 "leaving_as": dict(reached["transcript_class"].value_counts()), "continuing": 0})
    return pd.DataFrame(rows)


def check_consistency(table, n_input):
    """Every row has exactly one known class, and the class counts add up to the input rows."""
    assert len(table) == n_input, (len(table), n_input)
    assert table["transcript_class"].isin(CLASSES).all(), set(table["transcript_class"]) - set(CLASSES)
    assert table["transcript_class"].value_counts().sum() == n_input
    assert table["transcript_id"].is_unique


# --- Feature definitions from the command line -------------------------------------------------
def select_features(features, names):
    """{name: definition} for the chosen names (all of `features` if names is empty)."""
    names = list(names or features)
    unknown = [n for n in names if n not in features]
    if unknown:
        raise ValueError(f"Unknown feature(s) {unknown}; choose from {sorted(features)}")
    return {n: features[n] for n in names}

