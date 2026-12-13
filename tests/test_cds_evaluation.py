"""
Tests for functions/cds/cds_evaluation.py.

1. Toy transcripts (no data needed): the frame comparison on the plus strand and on its mirror image
   on the minus strand, GENCODE phase handling, the 3' / 5' UTR flags, ORF finding and Kozak context.
2. Real MEF2C isoforms (needs Long_Read_Data/, the GENCODE GTF and the genome FASTA; skipped if any is
   missing). Paths are those used by 1_data_processing/.py/Identify_CDS.py.

Run with:   python tests/test_cds_evaluation.py        (no pytest needed)
"""

import sys
from pathlib import Path

ROOT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_FOLDER))

from functions.cds.cds_evaluation import (
    build_reference_gene, evaluate_isoform, find_orfs, kozak_class,
)

LENGTH = 10_000


def flip(intervals):
    """Same feature drawn on the minus strand: position p -> LENGTH + 1 - p."""
    return [(LENGTH + 1 - end, LENGTH + 1 - start) for start, end in intervals]


def reference(rows, strand):
    """rows: [(start, end, phase)] of one reference transcript (CDS + stop codon)."""
    if strand == "-":
        rows = [(LENGTH + 1 - e, LENGTH + 1 - s, p) for s, e, p in rows]
    return build_reference_gene({"strand": strand, "transcripts": {"REF": rows}})


# Reference CDS: mRNA exons 91-130 | 201-260 | 301-400; coding 101-130 + 201-230 (60 nt, 20 codons)
REF_ROWS = [(101, 130, 0), (201, 230, 0)]
EXONS = [(91, 130), (201, 260), (301, 400)]


def check(exons, cds, strand, rows=REF_ROWS):
    if strand == "-":
        exons, cds = flip(exons), flip(cds)
    return evaluate_isoform(exons, cds, strand, reference(rows, strand))


def test_same_frame_both_strands():
    for strand in "+-":
        same = check(EXONS, [(101, 130), (201, 230)], strand)
        assert same["ref_same_frame_pct"] == 100 and same["orf_class"] == "reference_frame", same
        # shifted by one base: 59 of 60 bases overlap the reference (base 231 is past its end),
        # none of them in its frame
        shifted = check(EXONS, [(102, 130), (201, 231)], strand)
        assert round(shifted["ref_overlap_pct"], 2) == 98.33 and shifted["ref_same_frame_pct"] == 0, shifted
        assert shifted["orf_class"] == "frame_divergent"
        # half in frame: the reference CDS + 60 nt of 3' UTR in the same reading frame
        half = check(EXONS, [(101, 130), (201, 260), (301, 330)], strand)
        assert round(half["ref_same_frame_pct"]) == 50 and half["orf_class"] == "partial_reference", half


def test_phase_of_first_cds_row():
    """A reference CDS starting mid-codon (phase 1 = skip 1 base): its first base is codon position 3,
    so an ORF starting one base later is in the same frame."""
    rows = [(100, 130, 1), (201, 230, 0)]
    for strand in "+-":
        result = check(EXONS, [(101, 130), (201, 230)], strand, rows)
        assert result["ref_same_frame_pct"] == 100, (strand, result)


def test_utr_flags():
    for strand in "+-":
        downstream = check(EXONS, [(331, 390)], strand)          # after the reference stop codon
        assert downstream["orf_class"] == "novel_orf" and downstream["in_ref_3utr"], downstream
        assert not downstream["in_ref_5utr"]
        upstream = check([(1, 130), (201, 260)], [(11, 70)], strand)   # before the reference start
        assert upstream["orf_class"] == "novel_orf" and upstream["in_ref_5utr"], upstream
        assert not upstream["in_ref_3utr"]


def test_no_reference():
    result = evaluate_isoform(EXONS, [(101, 130), (201, 230)], "+", None)
    assert result["orf_class"] == "no_reference" and not result["in_ref_3utr"]


def test_find_orfs_and_kozak():
    #          0         1         2         3
    #          0123456789012345678901234567890123
    sequence = "CCGCCATGGCTGCTTAAGGATGATGTGACC"
    orfs = find_orfs(sequence)
    assert (5, 17) in orfs            # ATG at 5, TAA at 14 -> ORF 5..17 (stop included)
    assert (19, 28) in orfs           # ATG at 19 (frame 1), TGA at 25; the ATG at 22 is not taken
    assert kozak_class(sequence, 5) == "strong"      # G at -3 (pos 2), G at +4 (pos 8)
    assert kozak_class("TTTCCATGATT", 5) == "weak"
    assert kozak_class("ATGAAA", 0) == "n/a"


def test_suggested_orf():
    """A transcript annotated as non-coding whose sequence holds the reference ORF gets it suggested."""
    sequence = "CC" + "ATG" + "GCT" * 40 + "TAA" + "CCCC"            # ORF at mRNA 3-128 (1-based)
    exons = [(1001, 1000 + len(sequence))]
    ref = build_reference_gene({"strand": "+", "transcripts": {"R": [(1003, 1125, 0), (1126, 1128, 0)]}})
    result = evaluate_isoform(exons, [], "+", ref, sequence)
    assert (result["suggested_orf_start_tx"], result["suggested_orf_end_tx"]) == (3, 128), result
    assert result["suggested_same_frame_pct"] == 100 and result["suggested_protein_len"] == 41


# --- Real data: MEF2C --------------------------------------------------------------------------
def test_mef2c_real_data():
    sys.path.insert(0, str(ROOT_FOLDER / "1_data_processing" / ".py"))
    import Identify_CDS as tool
    missing = [p for p in (tool.GTF_PATH, tool.REFERENCE_GTF_PATH, tool.GENOME_PATH) if not Path(p).is_file()]
    if missing:
        print(f"  skipped (missing {missing})")
        return
    table = tool.evaluate(genes={"MEF2C"}, verbose=False).set_index("transcript_id")
    for transcript in ("G54577.2758.nnc", "G54577.2878.nnc", "G54577.2542.nnc"):
        row = table.loc[transcript]
        assert row["orf_class"] == "novel_orf" and row["in_ref_3utr"], (transcript, row)
        assert row["utr5_len"] > 2000 and row["n_upstream_atg"] >= 45, (transcript, row)
    canonical = table.loc["G54577.2066_ENST00000504921.7"]
    assert canonical["orf_class"] == "reference_frame" and canonical["ref_same_frame_pct"] == 100
    assert not canonical["in_ref_3utr"]
    assert table.loc["G54577.2689.nic", "orf_class"] == "reference_frame"
    print(f"  G54577.2689.nic same frame: {table.loc['G54577.2689.nic', 'ref_same_frame_pct']:.1f}%")


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"All {len(tests)} tests passed.")
