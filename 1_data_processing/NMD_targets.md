# NMD target prediction (NMDetective-B)

Script: `1_data_processing/.py/Identify_NMD_targets.py` · rules: `functions/nmd/nmdetective_b.py` ·
tests: `tests/test_nmdetective_b.py` (`python tests/test_nmdetective_b.py`)

## Method

Each isoform's **own stop codon** (the last 3 nt of its GTF CDS) is scored with the rule-based
NMDetective-B decision tree from Lindeboom, Vermeulen, Lehner & Supek (2019), *The impact of
nonsense-mediated mRNA decay on genetic disease, gene editing and cancer immunotherapy*,
Nat Genet 51:1645–1651, [doi:10.1038/s41588-019-0517-5](https://doi.org/10.1038/s41588-019-0517-5)
([author manuscript](https://pmc.ncbi.nlm.nih.gov/articles/PMC6858879/)). The rules, their order and the
scores come from the tree in **Fig. 1c**. The tests are applied in order, and the first that applies
decides the leaf. A leaf's score is its mean NMD efficacy in the paper's training data, where 0 means no
NMD and 1 means full NMD.

| Node | Test | Leaf | Score | Verdict | n (training) |
|---|---|---|---|---|---|
| 1 | stop codon in the last exon | `last_exon` | 0.00 | escape | 466 |
| 2 | stop codon < 150 nt after the start codon | `start_proximal` | 0.12 | escape | 249 |
| 3 | stop codon in an exon > 407 nt | `long_exon` | 0.41 | reduced NMD | 322 |
| 4 | stop codon ≤ 50 nt upstream of the last exon–exon junction | `50nt_rule` | 0.20 | escape | 70 |
| – | none of the above | `trigger` | 0.65 | NMD | 1,733 |

Conventions and choices:
- **Rule order.** The paper's Results text lists the rules in a different order (last exon, 50-nt,
  start-proximal, long exon). The tree in Fig. 1c tests the 50-nt rule **last**, and the code follows the
  figure. So a stop codon within 50 nt of the last junction counts as `long_exon` if its exon is longer
  than 407 nt, and as `start_proximal` if it is < 150 nt from the start codon.
- **Node 4 is a distance to the last junction**, named "50ntToLastEJ" in the figure. It therefore also
  catches a stop codon in an earlier exon when the penultimate exon is shorter than 50 nt; the
  "last 50 nt of the penultimate exon" wording would miss these. One example is NRGN's canonical
  transcript.
- **Coordinates.** Positions are counted along the spliced mRNA, 5'→3', so minus-strand exons are taken
  in descending genomic order. The GTF CDS includes the stop codon: for every coding isoform the CDS
  length equals its `cds_output.fa` length. There are no separate `stop_codon` features. A stop codon's
  position is its first nucleotide.
- **Distance to the last junction.** `dist_stop_to_last_EJ` is the number of nt from the stop codon to
  the last exon–exon junction. It is 1 when the stop codon starts on the last base of the penultimate
  exon, and ≤ 0 when the stop codon is in the last exon.
- **`NMD_flag`** is the classic 50-nt rule on its own: the stop codon is more than 50 nt upstream of the
  last junction. It is stricter than NMDetective-B. Of the isoforms it flags, 11,928 are softened by the
  tree to `long_exon` or `start_proximal`.
- **`long_3UTR_flag`** marks a 3' UTR longer than 1 kb. It is a weaker, secondary NMD signal and is not
  part of NMDetective-B.
- **Isoforms not assessed.** Non-coding isoforms, single-exon isoforms, and CDSs that do not end in a stop
  codon are not scored. The `nmd_na_reason` column says which applies.
- **NMDetective-A (random forest) is not used.** Its only release
  ([figshare](https://doi.org/10.6084/m9.figshare.7803398)) is a set of precomputed scores for variants
  in UCSC knownGene transcripts. It is not a model that can score new transcript structures, and it needs
  features that novel isoforms do not have, such as RNA half-life.
- **Structural category** comes from the isoform ID suffix (known `_ENST`, `.ism`, `.nic`, `.nnc`). There
  is no SQANTI classification file in the repo, so intron-retention isoforms cannot be picked out
  separately.

## Headline numbers

Of 61,117 isoforms, 44,523 are assessed. The rest are 15,638 non-coding, 723 whose CDS has no stop
codon, and 233 single-exon isoforms.

The analysis isoforms are genes with CPM > 1 in ≥ 80% of adult samples and isoforms with mean share
≥ 1.5%: 5,857 isoforms, of which 3,627 are assessed.

| Category | All: assessed | All: % NMD_flag | All: mean B score | All: % trigger | Analysis: assessed | Analysis: % NMD_flag | Analysis: mean B score | Analysis: % trigger |
|---|---|---|---|---|---|---|---|---|
| known (`_ENST`) | 2,786 | 15.7 | 0.09 | 6.4 | 1,084 | 12.6 | 0.07 | 3.3 |
| `.ism` | 785 | 9.3 | 0.06 | 3.7 | 143 | 10.5 | 0.05 | 1.4 |
| `.nic` | 5,858 | 31.5 | 0.17 | 11.5 | 686 | 33.7 | 0.17 | 11.1 |
| `.nnc` | 35,061 | 46.9 | 0.24 | 17.2 | 1,699 | 42.8 | 0.21 | 11.9 |
| all | 44,523 | 42.3 | 0.22 | 15.5 | 3,627 | 30.9 | 0.15 | 8.7 |

- **Category check.** Known transcripts have low NMD scores, and novel ones (`.nic` / `.nnc`) score two to
  three times higher, as expected if many novel junctions are unproductive splicing.
- **Leaves for the analysis isoforms:** last exon 2,336, long exon 755, trigger 317, 50-nt rule 149,
  start-proximal 70.
- **TF genes with a DNA-binding domain in at least one isoform (15 genes, InterProScan-scanned
  isoforms).** Of the 19 isoforms that lack the domain, 11 escape NMD (last exon, score 0.00), so they
  are candidate truncated proteins. The other 8 fail the 50-nt rule but sit in the long-exon leaf
  (score 0.41, reduced NMD). None of the 19 reaches "trigger".
- **MEF2C.** Isoforms 1, 8 and 12 (102 aa, no MADS box) score 0.00 because their stop codon is in the
  last exon. But their whole ORF lies in MEF2C's 3' UTR: they share no coding sequence with MEF2C, and
  the ORF follows a 2.2–2.8 kb 5' UTR with 45–60 upstream ATGs. They are most likely **non-coding**, not
  truncated MEF2C (see `Identify_CDS.py`, verdict "likely non-coding: ORF in reference 3' UTR"). The
  NMD score describes only the annotated ORF. Isoforms 4 and 10 keep the MADS box but fall in the
  long-exon leaf (0.41).
- **RBM25.** Isoforms 3, 5 and 6 are NMD-triggering (0.65), and isoform 2 (25% share) is long-exon (0.41).

## Outputs

`1_data_processing/CSV/`:
- `nmd_predictions_all_isoforms.tsv`: every isoform. The figures read this file.
- `nmd_predictions_cpm1_frac80%_share1.5pct.tsv`: the analysis isoforms only.
- `nmd_candidate_genes_domains.tsv`: the candidate genes, joined to TF and RBD domain evidence.

The verdict and score are shown under each isoform label in `isoform_visualisation.py` (they are
per transcript, so they are not shown on the per-protein figures of `protein_visualisation.py`).
