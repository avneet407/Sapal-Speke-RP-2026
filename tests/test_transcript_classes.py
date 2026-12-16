"""
Unit tests for functions/classification/transcript_classes.py on small hand-built rows (no data files).

One test per branch of the decision tree (Q1 no CDS ... Q5 feature present / absent / not scanned),
the FEATURE_MATCH "any" / "all" switch, the UNASSESSED_FUNCTIONAL_STATUS switch, the matching of
InterProScan hits to a feature, and a consistency check over a table of all the cases.

Run with:   python tests/test_transcript_classes.py        (no pytest needed)
     or:    python -m pytest tests/                         (if pytest is installed)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_FOLDER))

from functions.classification.transcript_classes import (
    CLASSES, INTACT, LOW_OVERLAP, NMD_TARGETED, NO_OVERLAP, NO_REFERENCE, NON_CODING, NON_INTACT,
    NOT_ASSESSED, check_consistency, classify_table, classify_transcript, feature_hits, funnel,
    protein_features, touches_ends,
)

COMPLETE_CDS = "ATG" + "GCT" * 60 + "TAA"
DNA = ["dna_binding"]


def row(**changes):
    """A coding, complete, NMD-escaping, reference-frame transcript whose protein was scanned and
    carries a DNA-binding domain; each test changes what it needs."""
    base = {
        "transcript_id": "T1", "gene_name": "GENE", "has_cds": True, "cds_sequence": COMPLETE_CDS,
        "start_codon": "ATG", "has_stop_codon": True, "n_exons": 12,
        "NMDetective_B_rule": "last_exon", "NMDetective_B_score": 0.0, "nmd_na_reason": None,
        "dist_stop_to_last_EJ": -100, "dist_start_to_stop": 1800, "stop_exon_index": 12, "stop_exon_len": 900,
        "orf_class": "reference_frame", "ref_same_frame_pct": 100.0, "ref_overlap_pct": 100.0,
        "in_ref_3utr": False, "in_ref_5utr": False, "ref_gene_type": "protein_coding",
        "protein_scanned": True, "scan_note": None,
        "protein_features": {"dna_binding": ["MADS-box 2-57 (IPR002100)"]},
    }
    base.update(changes)
    return base


def test_no_cds():
    result = classify_transcript(row(has_cds=False, cds_sequence=None), DNA)
    assert (result["transcript_class"], result["failed_at_question"]) == (NON_CODING, 1)
    assert result["class_reason"] == "no annotated CDS" and result["functional_status"] == "Non-Functional"
    assert result["nmd_mechanism"] is None


def test_incomplete_cds():
    five = classify_transcript(row(cds_sequence="GCT" * 60 + "TAA"), DNA)
    three = classify_transcript(row(cds_sequence="ATG" + "GCT" * 60), DNA)
    both = classify_transcript(row(cds_sequence="GCT" * 61), DNA)
    for result in (five, three, both):
        assert (result["transcript_class"], result["failed_at_question"]) == (NON_CODING, 2), result
    assert five["class_reason"].startswith("5' incomplete (no ATG start") and "3'" not in five["class_reason"]
    assert three["class_reason"].startswith("3' incomplete (no stop codon")
    assert "5' incomplete" in both["class_reason"] and "3' incomplete" in both["class_reason"]
    # "touches the end": less than one codon (<= 2 nt) of UTR
    assert touches_ends({"cds_start_tx": 3, "cds_end_tx": 98, "tx_len": 100}) == (True, True)
    assert touches_ends({"cds_start_tx": 4, "cds_end_tx": 97, "tx_len": 100}) == (False, False)


def test_trigger_is_nmd_targeted():
    r = row(NMDetective_B_rule="trigger", NMDetective_B_score=0.65, dist_stop_to_last_EJ=312,
            stop_exon_index=7, stop_exon_len=226, dist_start_to_stop=845)
    result = classify_transcript(r, DNA)
    assert (result["transcript_class"], result["failed_at_question"]) == (NMD_TARGETED, 3)
    assert result["nmd_mechanism"] == (
        "stop codon 312 nt upstream of the last exon-exon junction (>50 nt), in exon 7 of 12 "
        "(226 nt, <=407 nt), 845 nt after the start codon (>=150 nt) -> NMDetective-B trigger, score 0.65")
    escape = classify_transcript(row(), DNA)
    assert escape["nmd_mechanism"] == "stop codon in the last exon -> escapes NMD (score 0.00)"


def test_long_exon_continues():
    result = classify_transcript(row(NMDetective_B_rule="long_exon", NMDetective_B_score=0.41,
                                     stop_exon_index=5, stop_exon_len=1204), DNA)
    assert result["transcript_class"] == INTACT, result
    assert result["nmd_mechanism"].startswith("stop codon in a 1,204-nt exon (>407 nt) -> reduced NMD (score 0.41)")
    assert "continues to Q4" in result["nmd_mechanism"]
    # ...unless long_exon is made an NMD target in the settings
    stricter = classify_transcript(row(NMDetective_B_rule="long_exon", NMDetective_B_score=0.41,
                                       stop_exon_len=1204), DNA, nmd_target_leaves={"trigger", "long_exon"})
    assert stricter["transcript_class"] == NMD_TARGETED


def test_single_exon_continues():
    result = classify_transcript(row(n_exons=1, NMDetective_B_rule=None, NMDetective_B_score=float("nan"),
                                     nmd_na_reason="single-exon transcript (no exon-exon junction)",
                                     dist_stop_to_last_EJ=None), DNA)
    assert result["transcript_class"] == INTACT
    assert result["nmd_mechanism"] == ("single-exon transcript: no exon-exon junction, NMD not assessable; "
                                       "continues to Q4")


def test_reference_frame_branches():
    divergent = classify_transcript(row(orf_class="frame_divergent", ref_same_frame_pct=20.0,
                                        ref_overlap_pct=80.0), DNA)
    assert (divergent["transcript_class"], divergent["failed_at_question"]) == (LOW_OVERLAP, 4)
    novel = classify_transcript(row(orf_class="novel_orf", ref_same_frame_pct=0.0, ref_overlap_pct=0.0,
                                    in_ref_3utr=True), DNA)
    assert (novel["transcript_class"], novel["class_reason"]) == (NO_OVERLAP, "ORF in reference 3' UTR")
    elsewhere = classify_transcript(row(orf_class="novel_orf", ref_same_frame_pct=0.0, ref_overlap_pct=0.0), DNA)
    assert elsewhere["class_reason"] == "elsewhere"
    lnc = classify_transcript(row(orf_class="no_reference", ref_same_frame_pct=float("nan"),
                                  ref_overlap_pct=float("nan"), ref_gene_type="lncRNA"), DNA)
    assert (lnc["transcript_class"], lnc["class_reason"]) == (NO_REFERENCE, "lncRNA")
    assert lnc["reference_overlap"] is None and lnc["nmd_mechanism"] is not None
    # Full / Partial continue; the thresholds come from the settings
    partial = classify_transcript(row(orf_class="partial_reference", ref_same_frame_pct=70.0), DNA)
    assert (partial["transcript_class"], partial["reference_overlap"]) == (INTACT, "Partial")
    assert classify_transcript(row(), DNA)["reference_overlap"] == "Full"
    moved = classify_transcript(row(orf_class="partial_reference", ref_same_frame_pct=70.0), DNA,
                                partial_reference_pct=75)
    assert moved["transcript_class"] == LOW_OVERLAP


def test_scanned_with_feature_is_intact():
    result = classify_transcript(row(), DNA)
    assert (result["transcript_class"], result["functional_status"]) == (INTACT, "Functional")
    assert result["failed_at_question"] is None
    assert result["features_found"] == "dna_binding: MADS-box 2-57 (IPR002100)"


def test_scanned_without_feature_is_non_intact():
    result = classify_transcript(row(protein_features={}), DNA)
    assert (result["transcript_class"], result["failed_at_question"]) == (NON_INTACT, 5)
    assert result["functional_status"] == "Non-Functional" and result["class_reason"] == "lacks dna_binding"
    # a feature that was not selected does not count
    other = classify_transcript(row(protein_features={"rna_binding": ["RRM 10-80 (IPR000504)"]}), DNA)
    assert other["transcript_class"] == NON_INTACT


def test_unscanned_is_not_assessed():
    result = classify_transcript(row(protein_scanned=False, protein_features={},
                                     scan_note="protein not scanned by InterProScan"), DNA)
    assert result["transcript_class"] == NOT_ASSESSED and result["failed_at_question"] is None
    assert result["functional_status"] == "Not assessed"
    assert result["reference_overlap"] == "Full"


def test_feature_match_any_vs_all():
    both = ["dna_binding", "rna_binding"]
    only_dna = row()
    assert classify_transcript(only_dna, both, feature_match="any")["transcript_class"] == INTACT
    strict = classify_transcript(only_dna, both, feature_match="all")
    assert strict["transcript_class"] == NON_INTACT and strict["class_reason"] == "lacks rna_binding (has dna_binding)"
    with_both = row(protein_features={"dna_binding": ["x"], "rna_binding": ["y"]})
    assert classify_transcript(with_both, both, feature_match="all")["transcript_class"] == INTACT


def test_unassessed_functional_status_switch():
    unscanned = row(protein_scanned=False, protein_features={})
    result = classify_transcript(unscanned, DNA, unassessed_status="Non-Functional")
    assert (result["transcript_class"], result["functional_status"]) == (NOT_ASSESSED, "Non-Functional")


def test_feature_matching_from_hits():
    hits = pd.DataFrame([
        # Pfam + SMART calls of the same MADS box: merged into one region
        {"signature_accession": "PF00319", "interpro_accession": "IPR002100", "start": 3, "end": 57,
         "signature_description": "SRF-type transcription factor", "interpro_description": "Transcription factor, MADS-box"},
        {"signature_accession": "SM00432", "interpro_accession": "IPR002100", "start": 1, "end": 60,
         "signature_description": "MADS", "interpro_description": "Transcription factor, MADS-box"},
        # a family-specific RRM found only by keyword; an unrelated disordered region
        {"signature_accession": "cd12631", "interpro_accession": "IPR034196", "start": 100, "end": 180,
         "signature_description": "", "interpro_description": "CELF1/2, RNA recognition motif 1"},
        {"signature_accession": "mobidb-lite", "interpro_accession": "", "start": 200, "end": 250,
         "signature_description": "consensus disorder prediction", "interpro_description": None},
    ])
    dna = {"interpro": {"IPR002100"}, "signatures": set(), "keywords": []}
    rna = {"interpro": {"IPR000504"}, "keywords": ["RNA recognition motif"]}
    assert feature_hits(hits, dna) == ["Transcription factor, MADS-box 1-60 (IPR002100)"]
    assert feature_hits(hits, {"signatures": {"PF00319"}}) == ["Transcription factor, MADS-box 3-57 (IPR002100)"]
    assert feature_hits(hits, rna) == ["CELF1/2, RNA recognition motif 1 100-180 (IPR034196)"]
    present = protein_features(hits, {"tf_domains": ""}, {"dna_binding": {**dna, "evidence": "tf_domains"},
                                                          "zinc": {"interpro": {"IPR013087"}}})
    assert list(present) == ["dna_binding"]
    # the evidence column alone is enough
    evidence_only = protein_features(None, {"tf_domains": "COE DNA-binding 18-247"},
                                     {"dna_binding": {"evidence": "tf_domains"}})
    assert evidence_only == {"dna_binding": ["COE DNA-binding 18-247 [tf_domains]"]}
    # each stretch is listed once: the evidence region wins over the overlapping hit
    both = protein_features(hits, {"rbds": "RRM 95-185"}, {"rna_binding": {**rna, "evidence": "rbds"}})
    assert both == {"rna_binding": ["RRM 95-185 [rbds]"]}


def test_consistency_every_row_one_class():
    cases = [row(has_cds=False, cds_sequence=None), row(cds_sequence="GCT" * 61),
             row(NMDetective_B_rule="trigger", dist_stop_to_last_EJ=300, stop_exon_index=3, stop_exon_len=100),
             row(orf_class="frame_divergent", ref_same_frame_pct=10.0, ref_overlap_pct=50.0),
             row(orf_class="novel_orf", ref_overlap_pct=0.0, ref_same_frame_pct=0.0),
             row(orf_class="no_reference", ref_gene_type="unprocessed_pseudogene"),
             row(protein_features={}), row(), row(protein_scanned=False)]
    table = pd.DataFrame(cases)
    table["transcript_id"] = [f"T{i}" for i in range(len(table))]
    table["structural_category"] = "nnc"
    table["protein_sequence_hash"] = None
    out = pd.concat([table, classify_table(table, DNA)], axis=1)
    check_consistency(out, len(cases))
    assert list(out["transcript_class"]) == [NON_CODING] + CLASSES
    assert out.loc[5, "class_reason"] == "pseudogene"
    steps = funnel(out)
    assert list(steps["entering"]) == [9, 8, 7, 6, 3]
    assert sum(steps["leaving"]) == len(cases)


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"All {len(tests)} tests passed.")
