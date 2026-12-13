"""NMDetective-B: rule-based prediction of whether a stop codon triggers nonsense-mediated decay (NMD).

Source: Lindeboom RGH, Vermeulen M, Lehner B, Supek F (2019) "The impact of nonsense-mediated mRNA
decay on genetic disease, gene editing and cancer immunotherapy". Nat Genet 51:1645-1651.
doi:10.1038/s41588-019-0517-5. Author manuscript: https://pmc.ncbi.nlm.nih.gov/articles/PMC6858879/

The tree is Figure 1c of the paper (https://pmc.ncbi.nlm.nih.gov/articles/PMC6858879/figure/F1/).
Its nodes are tested in this order, and the first test that applies decides the leaf. The leaf score is
the mean NMD efficacy of the training PTCs in that leaf (0 = no NMD, 1 = full NMD; n = training PTCs):
    [1] InLastExon      TRUE                -> last_exon       NMD = 0.00  (n = 466)
    [2] DistanceToStart < 150 nt            -> start_proximal  NMD = 0.12  (n = 249)
    [3] ExonLength      > 407 nt            -> long_exon       NMD = 0.41  (n = 322)
    [4] 50ntToLastEJ    TRUE (<= 50 nt)     -> 50nt_rule       NMD = 0.20  (n = 70)
                        FALSE               -> trigger         NMD = 0.65  (n = 1,733)
NOTE the order: the Results text lists the rules as (i) last exon, (ii) last 50 nt of the penultimate
exon, (iii) < 150 nt from the start, (iv) long exon > 407 nt, but the tree in Fig. 1c tests the 50-nt
rule LAST. The figure is followed here. So a stop codon that is both within 50 nt of the last junction
and in a > 407 nt exon is "long_exon", and one that is also < 150 nt from the start is "start_proximal".
The 50-nt node is a DISTANCE to the last exon-exon junction ("50ntToLastEJ"), so it also catches a stop
codon in an earlier exon when the penultimate exon is shorter than 50 nt.

Here the "PTC" is the isoform's OWN stop codon (the end of its annotated CDS), not a variant.

NMDetective-A (the random forest) is not implemented: the release (figshare doi:10.6084/m9.figshare.7803398)
holds precomputed scores for variants in UCSC knownGene transcripts only, not a model that can score new
transcript structures, and it also needs features (e.g. RNA half-life) that novel isoforms lack.

Coordinates: everything below works in TRANSCRIPT coordinates, 1-based, counted 5' -> 3' along the
spliced mRNA (on the minus strand, the exon with the highest genomic position is exon 1). The GTF CDS
includes the stop codon (checked: CDS length = cds_output.fa length, and the FASTA ends in TAA/TAG/TGA),
so the stop codon is the LAST 3 nt of the CDS. The stop codon's position is its first nucleotide.
"""

import math

# --- Thresholds (from the paper; see module docstring) ----------------------
START_PROXIMAL_NT = 150     # [2] PTC less than 150 nt from the start codon -> start-proximal
LONG_EXON_NT = 407          # [3] PTC in an exon longer than 407 nt -> long exon
LAST_EJ_WINDOW_NT = 50      # [4] PTC 1-50 nt upstream of the last exon-exon junction -> 50-nt rule
LONG_3UTR_NT = 1000         # secondary flag only (not part of NMDetective-B): 3' UTR > 1 kb

# NMD efficacy score of each leaf ("NMD =" in Fig. 1c of Lindeboom et al. 2019,
# https://pmc.ncbi.nlm.nih.gov/articles/PMC6858879/figure/F1/)
LEAF_SCORES = {
    "last_exon": 0.00,
    "start_proximal": 0.12,
    "long_exon": 0.41,
    "50nt_rule": 0.20,
    "trigger": 0.65,
}

# What each leaf means, used for the NMD_verdict column and figure labels
VERDICTS = {
    "last_exon": "NMD-escape (stop in last exon)",
    "start_proximal": "NMD-escape (start-proximal, <150 nt from start)",
    "long_exon": "NMD-reduced (stop in long exon >407 nt)",
    "50nt_rule": "NMD-escape (stop <=50 nt before last junction)",
    "trigger": "NMD-triggering",
}
NOT_ASSESSED = "not assessed"


def transcript_features(exons, cds, strand):
    """Structural features of one transcript, for the NMD rules.

    exons, cds: lists of (start, end) genomic coordinates, 1-based, both ends included (any order).
    strand: "+" or "-".
    Returns a dict; CDS-related values are None when there is no CDS:
        n_exons, tx_len
        has_cds, cds_len (includes the stop codon), utr5_len, utr3_len
        cds_start_tx, stop_tx     transcript positions of the start codon's and stop codon's first nt
        stop_exon_index           exon (1 = 5'-most) holding the stop codon's first nt
        stop_exon_len             length of that exon (nt)
        dist_stop_to_last_EJ      nt from the stop codon's first nt to the last exon-exon junction:
                                  1 = stop starts on the last base of the penultimate exon; > 0 =
                                  upstream of the junction; <= 0 = stop in the last exon.
                                  None for single-exon transcripts (no junction).
        dist_start_to_stop        nt from the start codon's first nt to the stop codon's first nt
        stop_in_penultimate_exon  True / False
        cds_contiguous            True if the CDS covers one unbroken stretch of the spliced mRNA
    """
    # Exons in transcript order: 5' -> 3' (minus strand = descending genomic coordinates)
    ordered = sorted(exons, reverse=(strand == "-"))
    lengths = [end - start + 1 for start, end in ordered]
    offsets = [0]                                  # nt of mRNA before each exon
    for length in lengths[:-1]:
        offsets.append(offsets[-1] + length)
    n_exons = len(ordered)
    tx_len = sum(lengths)

    def to_tx(position):
        """Genomic position -> 1-based transcript position."""
        for (start, end), offset in zip(ordered, offsets):
            if start <= position <= end:
                return offset + (position - start if strand == "+" else end - position) + 1
        raise ValueError(f"position {position} is not inside any exon")

    def exon_of(tx_position):
        """1-based index of the exon holding a transcript position."""
        for index in range(n_exons - 1, -1, -1):
            if tx_position > offsets[index]:
                return index + 1
        raise ValueError(f"transcript position {tx_position} is outside the transcript")

    features = {"n_exons": n_exons, "tx_len": tx_len, "has_cds": bool(cds)}
    empty = dict.fromkeys(["cds_len", "utr5_len", "utr3_len", "cds_start_tx", "stop_tx",
                           "stop_exon_index", "stop_exon_len", "dist_stop_to_last_EJ",
                           "dist_start_to_stop", "stop_in_penultimate_exon", "cds_contiguous"])
    if not cds:
        return {**features, **empty}

    # 5'-most and 3'-most CDS bases in genomic coordinates
    if strand == "+":
        cds_first, cds_last = min(s for s, _ in cds), max(e for _, e in cds)
    else:
        cds_first, cds_last = max(e for _, e in cds), min(s for s, _ in cds)
    cds_start_tx, cds_end_tx = to_tx(cds_first), to_tx(cds_last)
    cds_len = sum(end - start + 1 for start, end in cds)
    stop_tx = cds_end_tx - 2                       # first nt of the stop codon (last 3 nt of the CDS)
    stop_exon_index = exon_of(stop_tx)

    features.update(
        cds_len=cds_len,
        utr5_len=cds_start_tx - 1,
        utr3_len=tx_len - cds_end_tx,
        cds_start_tx=cds_start_tx,
        stop_tx=stop_tx,
        stop_exon_index=stop_exon_index,
        stop_exon_len=lengths[stop_exon_index - 1],
        # offsets[-1] = transcript position of the last base before the last junction
        dist_stop_to_last_EJ=(offsets[-1] - stop_tx + 1) if n_exons > 1 else None,
        dist_start_to_stop=stop_tx - cds_start_tx,
        stop_in_penultimate_exon=(n_exons > 1 and stop_exon_index == n_exons - 1),
        cds_contiguous=(cds_end_tx - cds_start_tx + 1 == cds_len),
    )
    return features


def nmd_not_assessed_reason(features, has_stop_codon=True):
    """Why NMDetective-B cannot be applied to this transcript, or None if it can."""
    if not features["has_cds"]:
        return "non-coding (no CDS)"
    if features["n_exons"] == 1:
        return "single-exon transcript (no exon-exon junction)"
    if not has_stop_codon:
        return "CDS does not end in a stop codon (ORF open at 3' end)"
    return None


def nmdetective_b_leaf(features):
    """The NMDetective-B leaf for an assessable transcript (see the module docstring)."""
    if features["stop_exon_index"] == features["n_exons"]:
        return "last_exon"                                                     # [1]
    if features["dist_start_to_stop"] < START_PROXIMAL_NT:
        return "start_proximal"                                                # [2]
    if features["stop_exon_len"] > LONG_EXON_NT:
        return "long_exon"                                                     # [3]
    if features["dist_stop_to_last_EJ"] <= LAST_EJ_WINDOW_NT:                 # not in the last exon,
        return "50nt_rule"                                                     # so > 0   [4]
    return "trigger"


def predict_nmd(features, has_stop_codon=True):
    """NMD prediction for one transcript: a dict with
        NMDetective_B_rule   leaf name, or None if not assessed
        NMDetective_B_score  leaf score from LEAF_SCORES (NaN if not assessed)
        NMD_verdict          readable verdict (VERDICTS), or "not assessed"
        NMD_flag             classic 50-nt rule alone: stop codon more than 50 nt upstream of the
                             last exon-exon junction (False if not assessed)
        long_3UTR_flag       3' UTR longer than LONG_3UTR_NT (weaker, secondary NMD signal)
        nmd_na_reason        why it was not assessed (None if it was)"""
    reason = nmd_not_assessed_reason(features, has_stop_codon)
    long_utr = bool(features["has_cds"] and features["utr3_len"] > LONG_3UTR_NT)
    if reason is not None:
        return {"NMDetective_B_rule": None, "NMDetective_B_score": math.nan,
                "NMD_verdict": NOT_ASSESSED, "NMD_flag": False,
                "long_3UTR_flag": long_utr, "nmd_na_reason": reason}
    leaf = nmdetective_b_leaf(features)
    score = LEAF_SCORES[leaf]
    return {"NMDetective_B_rule": leaf,
            "NMDetective_B_score": math.nan if score is None else score,
            "NMD_verdict": VERDICTS[leaf],
            "NMD_flag": features["dist_stop_to_last_EJ"] > LAST_EJ_WINDOW_NT,
            "long_3UTR_flag": long_utr, "nmd_na_reason": None}
