"""
Unit tests for functions/nmd/nmdetective_b.py on hand-made toy transcripts.

Every NMDetective-B leaf is tested on a plus-strand transcript and on its mirror image on the minus
strand (same mRNA, genomic coordinates flipped), which must give identical features. One minus-strand
case is also worked out by hand, to check which end of the CDS holds the stop codon.

Run with:   python tests/test_nmdetective_b.py        (no pytest needed)
     or:    python -m pytest tests/                    (if pytest is installed)
"""

import math
import sys
from pathlib import Path

ROOT_FOLDER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_FOLDER))

from functions.nmd.nmdetective_b import predict_nmd, transcript_features


def mirror(exons, cds, length=10_000):
    """The same transcript drawn on the minus strand: position p -> length + 1 - p."""
    flip = lambda intervals: [(length + 1 - end, length + 1 - start) for start, end in intervals]
    return flip(exons), flip(cds)


# Toy transcripts (plus strand), one per leaf. Coordinates are 1-based, ends included.
# Comments give the transcript (mRNA) positions worked out by hand.
CASES = {
    # exons 100 + 100 nt; CDS mRNA 51-130, stop codon at 128 -> exon 2 = last exon
    "last_exon": ([(1, 100), (201, 300)], [(51, 100), (201, 230)]),
    # exons 100 + 100 + 100; CDS mRNA 11-180, stop at 178 in exon 2 (penultimate);
    # last junction after mRNA position 200 -> distance 200 - 178 + 1 = 23 nt (<= 50)
    "50nt_rule": ([(1, 100), (201, 300), (401, 500)], [(11, 100), (201, 280)]),
    # CDS mRNA 11-110, stop at 108 in exon 2, 93 nt before the last junction (> 50),
    # but only 108 - 11 = 97 nt after the start codon (< 150)
    "start_proximal": ([(1, 100), (201, 300), (401, 500)], [(11, 100), (201, 210)]),
    # exon 2 is 600 nt; CDS mRNA 11-400, stop at 398: 303 nt before the junction,
    # 387 nt after the start, in a 600 nt exon (> 407)
    "long_exon": ([(1, 100), (201, 800), (901, 1000)], [(11, 100), (201, 500)]),
    # four exons (300, 200, 200, 100); CDS mRNA 101-450, stop at 448 in exon 2 (200 nt):
    # 700 - 448 + 1 = 253 nt before the last junction, 347 nt after the start
    "trigger": ([(1, 300), (401, 600), (701, 900), (1001, 1100)], [(101, 300), (401, 550)]),
}
EXPECTED_FLAG = {"last_exon": False, "50nt_rule": False, "start_proximal": True,
                 "long_exon": True, "trigger": True}   # 50-nt rule alone


def test_each_leaf_plus_and_minus_strand():
    for leaf, (exons, cds) in CASES.items():
        plus = transcript_features(exons, cds, "+")
        minus = transcript_features(*mirror(exons, cds), "-")
        assert plus == minus, f"{leaf}: plus and minus strand features differ\n{plus}\n{minus}"
        for features in (plus, minus):
            prediction = predict_nmd(features)
            assert prediction["NMDetective_B_rule"] == leaf, (leaf, prediction)
            assert prediction["NMD_flag"] == EXPECTED_FLAG[leaf], (leaf, prediction)
            assert prediction["nmd_na_reason"] is None


def test_hand_worked_values():
    f = transcript_features(*CASES["50nt_rule"], "+")
    assert (f["cds_start_tx"], f["stop_tx"], f["stop_exon_index"]) == (11, 178, 2)
    assert (f["dist_stop_to_last_EJ"], f["cds_len"], f["utr3_len"], f["stop_exon_len"]) == (23, 170, 120, 100)
    assert f["cds_contiguous"] and f["stop_in_penultimate_exon"]
    f = transcript_features(*CASES["trigger"], "+")
    assert (f["stop_tx"], f["dist_stop_to_last_EJ"], f["dist_start_to_stop"]) == (448, 253, 347)
    f = transcript_features(*CASES["last_exon"], "+")
    assert f["dist_stop_to_last_EJ"] == 100 - 128 + 1      # negative: stop is past the junction


def test_minus_strand_by_hand():
    """Minus strand: exon 1 is the HIGHER genomic exon, the start codon is at the highest CDS
    coordinate and the stop codon at the lowest. Exons 201-300 (exon 1) and 1-100 (exon 2);
    CDS 201-260 and 81-100: start codon at 260 = mRNA position 300 - 260 + 1 = 41;
    CDS ends at 81 = mRNA position 100 + (100 - 81 + 1) = 120, so the stop codon starts at 118."""
    f = transcript_features([(1, 100), (201, 300)], [(201, 260), (81, 100)], "-")
    assert (f["cds_start_tx"], f["stop_tx"], f["cds_len"]) == (41, 118, 80)
    assert (f["utr5_len"], f["utr3_len"], f["stop_exon_index"]) == (40, 80, 2)
    assert f["cds_contiguous"]
    assert predict_nmd(f)["NMDetective_B_rule"] == "last_exon"


def test_50nt_boundary():
    """Stop codon starting exactly 50 nt before the last junction escapes; 51 nt is flagged."""
    exons = [(1, 300), (401, 600), (701, 800)]          # last junction after mRNA position 500
    # stop at mRNA 451 -> distance 50; stop at 450 -> distance 51. CDS starts at mRNA 1.
    for stop_tx, distance, flag in ((451, 50, False), (450, 51, True)):
        cds_end_genomic = 400 + (stop_tx + 2 - 300)       # mRNA position -> genomic, exon 2
        for strand, (ex, cd) in (("+", (exons, [(1, 300), (401, cds_end_genomic)])),
                                 ("-", mirror(exons, [(1, 300), (401, cds_end_genomic)]))):
            f = transcript_features(ex, cd, strand)
            assert f["dist_stop_to_last_EJ"] == distance, (strand, f)
            prediction = predict_nmd(f)
            assert prediction["NMD_flag"] == flag
            assert prediction["NMDetective_B_rule"] == ("50nt_rule" if not flag else "trigger")


def test_short_penultimate_exon():
    """Stop codon in exon 2, but exon 3 (the penultimate exon) is only 20 nt long, so the stop is
    30 nt before the last junction: escapes by the 50-nt rule (the distance version of rule ii)."""
    exons = [(1, 300), (401, 600), (701, 720), (801, 900)]   # 300, 200, 20, 100 nt
    # last junction after mRNA 520; stop at mRNA 491 -> distance 30; CDS mRNA 1-493
    cds = [(1, 300), (401, 593)]
    for strand, (ex, cd) in (("+", (exons, cds)), ("-", mirror(exons, cds))):
        f = transcript_features(ex, cd, strand)
        assert (f["stop_exon_index"], f["dist_stop_to_last_EJ"]) == (2, 30)
        assert not f["stop_in_penultimate_exon"]
        prediction = predict_nmd(f)
        assert prediction["NMDetective_B_rule"] == "50nt_rule" and not prediction["NMD_flag"]


def test_tree_order_and_scores():
    """Fig. 1c tests the 50-nt rule LAST: a stop codon within 50 nt of the last junction is
    'long_exon' if its exon is > 407 nt, and 'start_proximal' if it is < 150 nt from the start."""
    # exon 2 is 600 nt; stop at mRNA 680 -> 21 nt before the last junction (after 700), 670 after start
    long_exon_close = ([(1, 100), (201, 800), (901, 1000)], [(11, 100), (201, 782)])
    # stop at mRNA 178 -> 23 nt before the junction, but only 178 - 71 = 107 nt after the start
    start_close = ([(1, 100), (201, 300), (401, 500)], [(71, 100), (201, 280)])
    for (exons, cds), leaf, score in ((long_exon_close, "long_exon", 0.41),
                                      (start_close, "start_proximal", 0.12)):
        for strand, (ex, cd) in (("+", (exons, cds)), ("-", mirror(exons, cds))):
            f = transcript_features(ex, cd, strand)
            assert 0 < f["dist_stop_to_last_EJ"] <= 50, f
            prediction = predict_nmd(f)
            assert prediction["NMDetective_B_rule"] == leaf, (leaf, f)
            assert prediction["NMDetective_B_score"] == score
            assert not prediction["NMD_flag"]          # the 50-nt rule alone still says escape
    expected = {"last_exon": 0.00, "start_proximal": 0.12, "long_exon": 0.41,
                "50nt_rule": 0.20, "trigger": 0.65}
    for leaf, (exons, cds) in CASES.items():
        assert predict_nmd(transcript_features(exons, cds, "+"))["NMDetective_B_score"] == expected[leaf]


def test_not_assessed():
    noncoding = predict_nmd(transcript_features([(1, 100), (201, 300)], [], "+"))
    single = predict_nmd(transcript_features([(1, 500)], [(11, 400)], "+"))
    no_stop = predict_nmd(transcript_features(*CASES["trigger"], "+"), has_stop_codon=False)
    for prediction, reason in ((noncoding, "non-coding"), (single, "single-exon"), (no_stop, "stop codon")):
        assert prediction["NMDetective_B_rule"] is None and prediction["NMD_flag"] is False
        assert reason in prediction["nmd_na_reason"]
        assert math.isnan(prediction["NMDetective_B_score"])


def test_long_3utr_flag():
    # CDS ends at mRNA 130 of a 1,300 nt transcript -> 3' UTR 1,170 nt (> 1 kb)
    f = transcript_features([(1, 100), (201, 1400)], [(51, 100), (201, 230)], "+")
    assert f["utr3_len"] == 1170 and predict_nmd(f)["long_3UTR_flag"]
    assert not predict_nmd(transcript_features(*CASES["last_exon"], "+"))["long_3UTR_flag"]


if __name__ == "__main__":
    tests = [value for name, value in dict(globals()).items() if name.startswith("test_")]
    for test in tests:
        test()
        print(f"passed  {test.__name__}")
    print(f"All {len(tests)} tests passed.")
