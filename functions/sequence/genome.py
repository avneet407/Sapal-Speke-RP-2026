"""Reading a local genome FASTA one chromosome at a time, and assembling spliced transcripts from it.

The GRCh38 FASTA is ~3 GB, so it is never held in memory whole: iter_chromosomes streams it and
yields one chromosome (largest: chr1, ~250 MB) at a time.
"""

from functions.cds.cds_evaluation import reverse_complement


def iter_chromosomes(fasta_path, wanted=None):
    """Yield (name, upper-case sequence) per FASTA record; name = header text up to the first space.
    wanted: set of names to keep (others are skipped without storing); stops once all are found."""
    remaining = None if wanted is None else set(wanted)
    name, parts = None, []
    with open(fasta_path) as fasta:
        for line in fasta:
            if line.startswith(">"):
                if name is not None and parts:
                    yield name, "".join(parts).upper()
                    if remaining is not None:
                        remaining.discard(name)
                        if not remaining:
                            return
                name, parts = line[1:].split()[0], []
                keep = remaining is None or name in remaining
            elif keep:
                parts.append(line.rstrip())
    if name is not None and parts:
        yield name, "".join(parts).upper()


def transcript_sequence(chromosome, exons, strand):
    """Spliced transcript, 5' -> 3'. exons: [(start, end), ...] 1-based, ends included."""
    sequence = "".join(chromosome[start - 1:end] for start, end in sorted(exons))
    return reverse_complement(sequence) if strand == "-" else sequence
