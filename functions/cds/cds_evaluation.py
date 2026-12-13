"""How believable is an isoform's ORF? Compare it with the reference (GENCODE) CDS of its gene.

The ORFs in cds_output.fa / the GTF came from Earlham with no documented method: one ORF per transcript,
no minimum length, no reference guidance. Some are meaningless, e.g. the 102-aa MEF2C "isoforms" whose
whole ORF lies in MEF2C's 3' UTR. This module scores each ORF against the reference coding frame:

  ref_overlap_pct     % of the ORF's bases that are coding in ANY reference protein-coding transcript
  ref_same_frame_pct  % of the ORF's bases that are coding in a reference transcript IN THE SAME FRAME
                      (frame = position within the codon, counted along the CDS 5' -> 3')
  orf_class           reference_frame    same-frame >= 90%
                      partial_reference  same-frame 50-90%
                      frame_divergent    same-frame < 50% but the ORF overlaps reference CDS
                                         (includes 0% same-frame when it only overlaps in another frame)
                      novel_orf          no overlap with any reference CDS
                      no_reference       the gene has no reference protein-coding transcript
                                         (almost always a lncRNA or pseudogene in GENCODE: see
                                         ref_gene_type, used by the verdict)
  in_ref_3utr         novel ORF lying entirely downstream (in transcript direction) of every reference
                      stop codon of the gene;  in_ref_5utr: entirely upstream of every reference start

With the transcript sequence it also gives 5'/3' UTR lengths, upstream ATGs, Kozak context and ORF
coverage, and searches the transcript for the ATG-to-stop ORF with the MOST bases in a reference frame
("suggested ORF"). It is reported when it has at least 30 more codons in a reference frame than the
annotated ORF: the transcript may then code for (part of) the reference protein after all - this also
applies to transcripts annotated as non-coding.

Reference CDS: GENCODE "CDS" + "stop_codon" rows of transcript_type "protein_coding" transcripts
(GENCODE's CDS rows exclude the stop codon; the frame of the first CDS row comes from its phase column).
Coordinates: genomic 1-based, ends included; transcript positions 0-based internally (arrays), 1-based
in the outputs, counted 5' -> 3' along the spliced mRNA (minus strand = descending genomic positions).
"""

import gzip
import re
from collections import defaultdict

import numpy as np

from functions.nmd.nmdetective_b import predict_nmd, transcript_features

REFERENCE_FRAME_PCT = 90
PARTIAL_REFERENCE_PCT = 50
MIN_SUGGESTED_GAIN_NT = 90           # a suggested ORF needs >= 30 MORE codons in a reference frame
REFERENCE_TRANSCRIPT_TYPES = {"protein_coding"}
STOP_CODONS = ("TAA", "TAG", "TGA")
_COMPLEMENT = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def reverse_complement(sequence):
    return sequence.translate(_COMPLEMENT)[::-1]


# --- Reference --------------------------------------------------------------------------------
def read_reference_cds(gtf_path):
    """GENCODE GTF (.gtf or .gtf.gz) -> (genes, name_to_gene, gene_types).

    genes: {unversioned gene_id: {"gene_name", "chrom", "strand",
                                  "transcripts": {transcript_id: [(start, end, phase), ...]}}}
           with each transcript's CDS rows plus its stop_codon rows (phase 0).
    name_to_gene: {gene_name: unversioned gene_id} (for isoforms without a usable gene_id).
    gene_types: {unversioned gene_id or gene_name: GENCODE gene_type} for EVERY gene (lncRNA, ...)."""
    attribute = re.compile(r'(\w+) "([^"]*)"')
    genes, gene_types = {}, {}
    opener = gzip.open if str(gtf_path).endswith(".gz") else open
    with opener(gtf_path, "rt") as gtf:
        for line in gtf:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if fields[2] == "gene":
                attributes = dict(attribute.findall(fields[8]))
                gene_types[attributes["gene_id"].split(".")[0]] = attributes.get("gene_type", "")
                gene_types.setdefault(attributes.get("gene_name", ""), attributes.get("gene_type", ""))
                continue
            if fields[2] not in ("CDS", "stop_codon"):
                continue
            attributes = dict(attribute.findall(fields[8]))
            if attributes.get("transcript_type") not in REFERENCE_TRANSCRIPT_TYPES:
                continue
            gene_id = attributes["gene_id"].split(".")[0]
            gene = genes.setdefault(gene_id, {"gene_name": attributes.get("gene_name", ""),
                                              "chrom": fields[0], "strand": fields[6],
                                              "transcripts": defaultdict(list)})
            phase = int(fields[7]) if fields[7] in "012" else 0
            gene["transcripts"][attributes["transcript_id"]].append((int(fields[3]), int(fields[4]), phase))
    name_to_gene = {}
    for gene_id, gene in genes.items():
        name_to_gene.setdefault(gene["gene_name"], gene_id)
    return genes, name_to_gene, gene_types


def coding_frames(segments, strand, first_frame=0):
    """(genomic positions, frames) of a CDS, frame 0/1/2 = position within the codon, counted
    5' -> 3' from first_frame. segments: [(start, end), ...] in any order."""
    ordered = sorted(segments, reverse=(strand == "-"))
    positions = np.concatenate([np.arange(start, end + 1) if strand == "+" else np.arange(end, start - 1, -1)
                                for start, end in ordered])
    frames = (np.arange(len(positions)) + first_frame) % 3
    return positions, frames


def build_reference_gene(gene):
    """Frame lookup for one reference gene: sorted genomic positions, a bit mask per position
    (bit f set = coding in frame f in at least one reference transcript), and the genomic positions
    of every reference start codon (first base) and stop codon (last base)."""
    strand = gene["strand"]
    all_positions, all_masks, starts, stops = [], [], [], []
    for rows in gene["transcripts"].values():
        five_prime = max(rows, key=lambda r: r[1]) if strand == "-" else min(rows, key=lambda r: r[0])
        first_frame = (3 - five_prime[2]) % 3           # phase = bases to skip to reach a new codon
        positions, frames = coding_frames([(s, e) for s, e, _ in rows], strand, first_frame)
        all_positions.append(positions)
        all_masks.append((1 << frames).astype(np.uint8))
        starts.append(positions[0])
        stops.append(positions[-1])
    positions = np.concatenate(all_positions)
    masks = np.concatenate(all_masks)
    order = np.argsort(positions, kind="stable")
    positions, masks = positions[order], masks[order]
    unique, first_index = np.unique(positions, return_index=True)
    merged = np.bitwise_or.reduceat(masks, first_index)
    return {"strand": strand, "positions": unique, "masks": merged,
            "starts": np.array(starts), "stops": np.array(stops)}


# --- One isoform ------------------------------------------------------------------------------
def transcript_positions(exons, strand):
    """Genomic position of every base of the spliced transcript, 5' -> 3'."""
    return coding_frames(exons, strand)[0]


def _frame_prefix_sums(genomic_positions, reference):
    """inframe[c][i] = number of transcript bases before i that are reference-coding in the frame an
    ORF would give them if it started at a position p with p % 3 == c; anyframe[i] = same, any frame."""
    n = len(genomic_positions)
    mask = np.zeros(n, dtype=np.uint8)
    if reference is not None and len(reference["positions"]):
        index = np.clip(np.searchsorted(reference["positions"], genomic_positions), 0,
                        len(reference["positions"]) - 1)
        hit = reference["positions"][index] == genomic_positions
        mask[hit] = reference["masks"][index[hit]]
    i = np.arange(n)
    inframe = [np.concatenate([[0], np.cumsum((mask >> ((i - c) % 3)) & 1)]) for c in range(3)]
    anyframe = np.concatenate([[0], np.cumsum(mask > 0)])
    return inframe, anyframe


def _same_frame(inframe, start, end):
    """Bases of ORF [start, end) (0-based transcript positions) in a reference frame."""
    return int(inframe[start % 3][end] - inframe[start % 3][start])


def find_orfs(sequence):
    """Every stop-terminated ORF with its FIRST in-frame ATG after the previous in-frame stop
    (the longest ORF ending at each stop), as (start, end) 0-based, end exclusive, stop included."""
    atgs = [m.start() for m in re.finditer("(?=ATG)", sequence)]
    stops = [m.start() for m in re.finditer("(?=TAA|TAG|TGA)", sequence)]
    orfs = []
    for frame in range(3):
        frame_atgs = [p for p in atgs if p % 3 == frame]
        frame_stops = [p for p in stops if p % 3 == frame]
        a, previous_stop = 0, -1
        for stop in frame_stops:
            while a < len(frame_atgs) and frame_atgs[a] <= previous_stop:
                a += 1
            if a < len(frame_atgs) and frame_atgs[a] < stop:
                orfs.append((frame_atgs[a], stop + 3))
            previous_stop = stop
    return orfs


def kozak_class(sequence, start):
    """strong = A/G at -3 and G at +4 (A of ATG = +1); adequate = one of the two; weak = neither."""
    if start < 3 or start + 3 >= len(sequence):
        return "n/a"
    hits = (sequence[start - 3] in "AG") + (sequence[start + 3] == "G")
    return ("weak", "adequate", "strong")[hits]


def _genomic_segments(genomic_positions, start, end):
    """Transcript range [start, end) -> genomic (start, end) segments, one per exon piece."""
    pieces = np.sort(genomic_positions[start:end])
    breaks = np.where(np.diff(pieces) != 1)[0]
    lefts = np.concatenate([[0], breaks + 1])
    rights = np.concatenate([breaks, [len(pieces) - 1]])
    return [(int(pieces[l]), int(pieces[r])) for l, r in zip(lefts, rights)]


def evaluate_isoform(exons, cds, strand, reference=None, sequence=None, has_stop_codon=True):
    """All CDS-evaluation columns for one isoform (see the module docstring). reference: the output
    of build_reference_gene for its gene (None = no reference). sequence: spliced transcript, 5' -> 3'
    (None = skip the sequence-based columns and the suggested ORF)."""
    genomic = transcript_positions(exons, strand)
    n = len(genomic)
    inframe, anyframe = _frame_prefix_sums(genomic, reference)
    out = {"has_cds": bool(cds), "tx_len": n}

    if cds:
        tx_index = {int(g): i for i, g in enumerate(genomic)}
        cds_bases = coding_frames(cds, strand)[0]
        start, end = tx_index[int(cds_bases[0])], tx_index[int(cds_bases[-1])] + 1
        length = end - start
        same, overlap = _same_frame(inframe, start, end), int(anyframe[end] - anyframe[start])
        out.update(cds_start_tx=start + 1, cds_end_tx=end, cds_len=length,
                   protein_len=length // 3 - (1 if has_stop_codon else 0),
                   utr5_len=start, utr3_len=n - end, orf_coverage=length / n)
        if reference is None:
            out.update(ref_overlap_pct=np.nan, ref_same_frame_pct=np.nan, orf_class="no_reference",
                       in_ref_3utr=False, in_ref_5utr=False)
        else:
            out["ref_overlap_pct"] = 100 * overlap / length
            out["ref_same_frame_pct"] = 100 * same / length
            out["orf_class"] = ("reference_frame" if out["ref_same_frame_pct"] >= REFERENCE_FRAME_PCT
                                else "partial_reference" if out["ref_same_frame_pct"] >= PARTIAL_REFERENCE_PCT
                                else "frame_divergent" if overlap > 0 else "novel_orf")
            low, high = int(cds_bases.min()), int(cds_bases.max())
            downstream = (low > reference["stops"].max()) if strand == "+" else (high < reference["stops"].min())
            upstream = (high < reference["starts"].min()) if strand == "+" else (low > reference["starts"].max())
            out["in_ref_3utr"] = bool(overlap == 0 and downstream)
            out["in_ref_5utr"] = bool(overlap == 0 and upstream)
        if sequence is not None:
            out["n_upstream_atg"] = len(re.findall("(?=ATG)", sequence[:start]))   # ATGs wholly in the 5' UTR
            out["kozak_class"] = kozak_class(sequence, start)
            out["start_codon"] = sequence[start:start + 3]
        earlham_same = same
    else:
        earlham_same = 0

    # Suggested ORF: the ATG..stop ORF with the most bases in a reference frame
    if sequence is not None and reference is not None and anyframe[-1] > 0:
        best = max(((s, e, _same_frame(inframe, s, e)) for s, e in find_orfs(sequence)),
                   key=lambda orf: (orf[2], orf[1] - orf[0]), default=None)
        if best and best[2] >= earlham_same + MIN_SUGGESTED_GAIN_NT:
            s, e, same_bases = best
            segments = _genomic_segments(genomic, s, e)
            nmd = predict_nmd(transcript_features(exons, segments, strand))
            out.update(suggested_orf_start_tx=s + 1, suggested_orf_end_tx=e,
                       suggested_protein_len=(e - s) // 3 - 1,
                       suggested_same_frame_pct=100 * same_bases / (e - s),
                       suggested_nmd_rule=nmd["NMDetective_B_rule"],
                       suggested_nmd_score=nmd["NMDetective_B_score"])
    return out


VERDICTS = {   # (orf_class, location) -> verdict
    "reference_frame": "coding: reference frame",
    "partial_reference": "coding: partly reference frame",
    "frame_divergent": "doubtful: mostly off the reference frame",
    "novel_orf_3utr": "likely non-coding: ORF in reference 3' UTR",
    "novel_orf_5utr": "uORF-like: ORF in reference 5' UTR",
    "novel_orf": "novel ORF outside the reference CDS",
    "no_reference": "no reference CDS for this gene",
    "no_reference_lncRNA": "likely non-coding: ORF in a lncRNA gene",
    "no_reference_pseudogene": "likely non-coding: ORF in a pseudogene",
}


def cds_verdict(row):
    """One-line answer to "is this mRNA coding, and is its annotated CDS believable?"."""
    suggested = row.get("suggested_protein_len")
    has_suggestion = suggested is not None and suggested == suggested     # not NaN
    if not row["has_cds"]:
        return ("non-coding as annotated, but a reference-frame ORF exists" if has_suggestion
                else "non-coding")
    key = row["orf_class"]
    if key == "novel_orf" and row.get("in_ref_3utr"):
        key = "novel_orf_3utr"
    elif key == "novel_orf" and row.get("in_ref_5utr"):
        key = "novel_orf_5utr"
    elif key == "no_reference" and row.get("ref_gene_type") == "lncRNA":
        key = "no_reference_lncRNA"
    elif key == "no_reference" and "pseudogene" in str(row.get("ref_gene_type", "")):
        key = "no_reference_pseudogene"
    verdict = VERDICTS[key]
    return verdict + ("; a better reference-frame ORF exists" if has_suggestion else "")
