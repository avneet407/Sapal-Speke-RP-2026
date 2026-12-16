"""The project's two expression filters, in one place so every script applies the same rule.

  1. Gene filter:    CPM > min_cpm in at least min_fraction_samples of the samples.
  2. Isoform filter: mean % share of its own gene >= min_share_pct.

Give them the samples you are analysing (normally the 45 adults). The thresholds stay in each
script's own settings block."""

from functions.data_loading.expression_data import mean_isoform_share


def expressed_genes(gene_cpm, min_cpm, min_fraction_samples):
    """Names of the genes that pass the gene filter, in the order of `gene_cpm` (genes x samples)."""
    # (gene_cpm > min_cpm) is True/False per sample; .mean(axis=1) = fraction of samples that are True
    fraction_expressed = (gene_cpm > min_cpm).mean(axis=1)
    return gene_cpm.index[fraction_expressed >= min_fraction_samples]


def filter_isoforms(matrix, isoform_gene, kept_genes, min_share_pct):
    """Mean % share of every isoform that belongs to one of `kept_genes` and passes the isoform
    filter. The index is the kept isoform IDs, in the order of `matrix` (isoforms x samples).

    `matrix` must hold ALL isoforms, because each share is out of the gene's full total."""
    isoform_gene = isoform_gene.reindex(matrix.index)
    mean_share = mean_isoform_share(matrix, isoform_gene)
    return mean_share[isoform_gene.isin(kept_genes) & (mean_share >= min_share_pct)]
