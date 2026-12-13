"""Build isoform_structures.json: one row per tested isoform of each asymmetric gene, with its exons and
CDS (from the PacBio GTF) and the Pfam hits on its protein (from the stage 5a InterPro run), for drawing
isoform structures and protein domain diagrams.
exons / cds: "start-end,start-end,..." genomic coordinates (1-based, inclusive).
pfam: "name|accession|start|end|hmm_coverage_pct;..." protein coordinates (amino acids)."""
import json, re, sys
from pathlib import Path
import pandas as pd

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]   # the Sapal-Speke-RP-2026 folder
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "data" / "isoform_structures.json"
out.parent.mkdir(parents=True, exist_ok=True)
tag = "cpm1_frac80%_share1.5pct_BY_FDR5"
key = pd.read_csv(root / "4_identifying_candidates/CSV" / f"isoform_consistency_key_{tag}.csv")
wanted = set(key.isoform_id)

exons, cds, chrom, strand = {}, {}, {}, {}
tid = re.compile(r'transcript_id "([^"]+)"')
with open(root / "Long_Read_Data/expressed_isoforms.gtf", encoding="utf-8") as fh:
    for line in fh:
        f = line.rstrip("\n").split("\t")
        if len(f) < 9 or f[2] not in ("exon", "CDS"):
            continue
        m = tid.search(f[8])
        if not m or m.group(1) not in wanted:
            continue
        t = m.group(1)
        chrom[t], strand[t] = f[0], f[6]
        (exons if f[2] == "exon" else cds).setdefault(t, []).append((int(f[3]), int(f[4])))

ipr = root / "5a_protein_sequence/CSV"
prot = pd.read_csv(ipr / "interproscan_all_genes_proteins.csv")
match = pd.read_csv(ipr / "interproscan_all_genes_matches.csv", low_memory=False)
sigs = pd.read_csv(ipr / "interproscan_all_genes_signatures.csv")
names = sigs[sigs.database == "Pfam"].set_index("signature_accession").signature_name
tx_prot = {}
for _, r in prot.iterrows():
    for t in str(r.transcript_ids).split(";"):
        tx_prot[t] = (r.protein_id, int(r.length), str(r.status))
pfam = {}
for pid, g in match[match.database == "Pfam"].groupby("protein_id"):
    hits = []
    for _, h in g.sort_values("start").iterrows():
        name = names.get(h.signature_accession)
        name = name if isinstance(name, str) else h.signature_accession
        cov = ""
        if pd.notna(h.hmm_length) and h.hmm_length > 0 and pd.notna(h.hmm_start):
            cov = round(100 * (h.hmm_end - h.hmm_start + 1) / h.hmm_length)
        hits.append(f"{name}|{h.signature_accession}|{int(h.start)}|{int(h.end)}|{cov}")
    pfam[pid] = ";".join(hits)

fmt = lambda iv: ",".join(f"{s}-{e}" for s, e in sorted(iv))
rows = []
for _, r in key.iterrows():
    t = r.isoform_id
    p = tx_prot.get(t)
    rows.append({
        "gene": r.gene,
        "isoform_number": int(r.isoform_number),
        "isoform_id": t,
        "chrom": chrom.get(t, ""),
        "strand": strand.get(t, ""),
        "exons": fmt(exons.get(t, [])),
        "cds": fmt(cds.get(t, [])),
        "protein_aa": p[1] if p else None,
        "interpro_status": p[2] if p else "no ORF",
        "pfam": pfam.get(p[0], "") if p and p[2] == "FINISHED" else "",
    })

code = Path(__file__).read_text(encoding="utf-8")
meta = [
    {"label": "build_structures.py", "value": code, "type": "code", "lang": "python"},
    {"label": "Input", "value": f"Long_Read_Data/expressed_isoforms.gtf; 4_identifying_candidates/CSV/isoform_consistency_key_{tag}.csv; 5a_protein_sequence/CSV/interproscan_all_genes_*.csv"},
]
out.write_text(json.dumps({"rows": rows, "meta": meta}), encoding="utf-8")
df = pd.DataFrame(rows)
print(len(df), "isoforms;", (df.exons == "").sum(), "without exons;", (df.cds == "").sum(), "without CDS")
print(df[df.gene == "MEF2C"][["isoform_number", "strand", "protein_aa", "pfam"]].head(4).to_string())
print(out.stat().st_size // 1024, "KB")
