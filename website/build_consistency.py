"""Build isoform_consistency.json: one row per tested isoform of each asymmetric gene,
with its consistency across candidate pairs and its protein's Pfam domains (InterPro run, 5a).
"domains_missing_vs_gene" = Pfam domains found in any other tested isoform of the gene but not this one."""
import json, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]   # the Sapal-Speke-RP-2026 folder
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "data" / "isoform_consistency.json"
out.parent.mkdir(parents=True, exist_ok=True)
tag = "cpm1_frac80%_share1.5pct_BY_FDR5"
key = pd.read_csv(root / "4_identifying_candidates/CSV" / f"isoform_consistency_key_{tag}.csv")
ipr = root / "5a_protein_sequence/CSV"
prot = pd.read_csv(ipr / "interproscan_all_genes_proteins.csv")
match = pd.read_csv(ipr / "interproscan_all_genes_matches.csv", low_memory=False)
sigs = pd.read_csv(ipr / "interproscan_all_genes_signatures.csv")
entries = pd.read_csv(ipr / "interproscan_all_genes_entries.csv")

# transcript -> protein
tx_prot = {}
for _, r in prot.iterrows():
    for t in str(r.transcript_ids).split(";"):
        tx_prot[t] = (r.protein_id, int(r.length), str(r.status))

# protein -> Pfam domains (name, DNA-binding?)
dna_ipr = set(entries.loc[entries.go_terms.fillna("").str.contains("GO:0003677"), "interpro_accession"])
pf = sigs[sigs.database == "Pfam"].set_index("signature_accession")
pfam_hits = match[match.database == "Pfam"]
prot_domains = {}
for pid, g in pfam_hits.groupby("protein_id"):
    doms = []
    for acc in dict.fromkeys(g.sort_values("start").signature_accession):
        name = pf.signature_name.get(acc) if acc in pf.index else None
        name = name if isinstance(name, str) else acc
        dna = acc in pf.index and pf.interpro_accession.get(acc) in dna_ipr
        doms.append((name, bool(dna)))
    prot_domains[pid] = doms

# significant isoforms: does the isoform's CPM correlate with its own gene's total CPM?
# Spearman across the 45 adult samples; BY FDR 5% over all significant isoforms tested here.
sys.path.insert(0, str(root))
from scipy.stats import spearmanr
from functions.data_loading.expression_data import load_matrix, read_isoform_genes
from functions.hypothesis_testing.fdr import benjamini_yekutieli_adjust
matrix = load_matrix(root / "Long_Read_Data/expressed_isoforms_matrix.tsv")
matrix = matrix[[c for c in matrix.columns if "_Adult_" in c]]
isoform_gene = read_isoform_genes(root / "Long_Read_Data/expressed_isoforms.gtf").reindex(matrix.index)
gene_total = matrix.groupby(isoform_gene, sort=False).sum()
sig_iso = key[key.n_pairs_significant > 0]
gene_cor = {}
for _, r in sig_iso.iterrows():
    rho, p = spearmanr(matrix.loc[r.isoform_id], gene_total.loc[r.gene])
    gene_cor[r.isoform_id] = (rho, p)
gc_ids = list(gene_cor)
gc_adj = benjamini_yekutieli_adjust([gene_cor[i][1] for i in gc_ids])
gene_cor = {i: (gene_cor[i][0], a) for i, a in zip(gc_ids, gc_adj)}
print("isoform vs own gene:", len(matrix.columns), "adult samples,", len(gene_cor), "significant isoforms,",
      sum(a < 0.05 for _, a in gene_cor.values()), "BY-significant")

rows = []
for gene, g in key.groupby("gene", sort=False):
    gene_doms = set()
    for t in g.isoform_id:
        if t in tx_prot:
            gene_doms |= {d for d, _ in prot_domains.get(tx_prot[t][0], [])}
    gene_dna = any(dna for t in g.isoform_id if t in tx_prot
                   for _, dna in prot_domains.get(tx_prot[t][0], []))
    for _, r in g.iterrows():
        p = tx_prot.get(r.isoform_id)
        doms = prot_domains.get(p[0], []) if p else []
        names = [d for d, _ in doms]
        scanned = bool(p) and p[2] == "FINISHED"
        missing = sorted(gene_doms - set(names)) if scanned else []
        rows.append({
            "gene": gene,
            "n_candidate_pairs": int(r.n_candidate_pairs),
            "isoform_number": int(r.isoform_number),
            "isoform_id": r.isoform_id,
            "mean_cpm": round(float(r.mean_cpm), 1),
            "mean_share_pct": round(float(r.mean_share_pct), 1),
            "n_pairs_tested": int(r.n_pairs_tested),
            "n_sig": int(r.n_pairs_significant),
            "n_same": int(r.n_pairs_significant_same),
            "n_opposite": int(r.n_pairs_significant_opposite),
            "pct_same": round(float(r.percent_significant_same), 1),
            "pct_opposite": round(float(r.percent_significant_opposite), 1),
            "protein_aa": p[1] if p else None,
            "domains": ("; ".join(names) if scanned else f"InterPro scan {p[2].lower()}") if p else "no ORF in InterPro run",
            "interpro_status": p[2] if p else "no ORF",
            "domains_missing_vs_gene": "; ".join(missing),
            "gene_cor_rho": round(float(gene_cor[r.isoform_id][0]), 3) if r.isoform_id in gene_cor else None,
            "gene_cor_adj_p": float(gene_cor[r.isoform_id][1]) if r.isoform_id in gene_cor else None,
            "gene_cor_sig": ("yes" if gene_cor[r.isoform_id][1] < 0.05 else "no") if r.isoform_id in gene_cor else "",
        })

code = Path(__file__).read_text(encoding="utf-8")
meta = [
    {"label": "build_consistency.py", "value": code, "type": "code", "lang": "python"},
    {"label": "Input", "value": f"4_identifying_candidates/CSV/isoform_consistency_key_{tag}.csv; 5a_protein_sequence/CSV/interproscan_all_genes_*.csv; Long_Read_Data/expressed_isoforms_matrix.tsv + .gtf (45 adults)"},
]
out.write_text(json.dumps({"rows": rows, "meta": meta}), encoding="utf-8")
print(len(rows), "rows", key.gene.nunique(), "genes")
df = pd.DataFrame(rows)
print("mixed cells", ((df.n_same > 0) & (df.n_opposite > 0)).sum(), "max iso", df.isoform_number.max())
df["has_domain"] = df.domains.ne("") & df.protein_aa.notna() & df.interpro_status.eq("FINISHED")
st = df.groupby("gene").apply(lambda x: "yes" if x.has_domain.any() else ("pending" if x.interpro_status.isin(["QUEUED","SUBMISSION_UNKNOWN","FAILED"]).any() else "no"))
print(st.value_counts()); print("pending:", sorted(st[st=="pending"].index)); print("no:", sorted(st[st=="no"].index))
lost = df[(df.domains_missing_vs_gene != "") & (df.n_sig > 0)]
print(lost[["gene","n_candidate_pairs","isoform_number","protein_aa","pct_same","pct_opposite","domains_missing_vs_gene"]].to_string())
