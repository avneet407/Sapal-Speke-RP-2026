"""
Find RNA-binding protein (RBP) evidence in the step-5 InterProScan results, per isoform and per gene,
and compare it with the transcription-factor (DNA-binding) evidence from investigate_TFs.py.

Works exactly like investigate_TFs.py, on the same genes and the same exported tables
(5a_protein_sequence/CSV/interproscan_all_genes_*.csv). Each InterProScan hit is put in every evidence
category below that it satisfies; its best (lowest-numbered) category sets its confidence, and a
protein's, isoform's or gene's confidence is that of its single most confident hit.

  rank  category              confidence  what it means
  1     GO_RNA_BINDING        High        the hit's InterPro entry is annotated (InterPro2GO) with an RNA-
                                          binding molecular function (RNA, mRNA, 3'-UTR, pre-mRNA binding, ...)
  2     CANONICAL_RBD         High        the hit is a canonical RNA-binding domain (curated list below: RRM,
                                          KH, RanBP2 / CCCH / CCHC zinc fingers, dsRBD, PUF, ...), including
                                          member-database RRM / KH models not yet integrated into InterPro
  3     RBP_FAMILY            Medium      the hit places the protein in a named RBP family (InterPro Family
                                          entry, PANTHER / PIRSF / CATH-FunFam / NCBIFAM family) or is a
                                          domain specific to RBP / splicing-factor families (PWI, G-patch, ...)
  4     RNA_BINDING_FOLD      Medium      a structural superfamily that contains RNA-binding domains but also
                                          other proteins (RNA-binding domain superfamily, RanBP2 zinc finger
                                          superfamily, ...)
  5     GO_RNA_PROCESS        Low         the InterPro entry has nucleic-acid binding or RNA processing /
                                          splicing / translation-regulation GO terms, but not RNA binding
  6     TEXT_MATCH            Low         only the signature / entry name mentions an RNA term

Outputs (6_overall_analysis/CSV):
  rbd_evidence_hits.csv      one row per InterProScan hit that falls in any category, with its position
  rbd_evidence_isoforms.csv  one row per scanned isoform (transcript), with its best category
  rbd_evidence_genes.csv     one row per gene, comparing its isoforms
  tf_vs_rbd_genes.csv        one row per gene: TF confidence (tf_evidence_genes.csv) beside RBD confidence
and a LaTeX table comparing the two (6_overall_analysis/LaTeX/rbd_vs_tf_tables.tex).
It then rewrites the per-gene isoform-pair matrices (investigate_TFs.write_pair_matrices), adding the
RNA-binding rows and RNA-binding genes.
Run investigate_TFs.py first so tf_evidence_genes.csv is up to date.

Usage:
    python 6_overall_analysis/.py/investigate_RBDs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from investigate_TFs import (  # noqa: E402  (same folder; shares settings and helpers)
    FAMILY_DATABASES,
    NO_EVIDENCE,
    OUTPUT_FOLDER,
    ROOT_FOLDER,
    _join_unique,
    _text,
    isoform_numbers,
    load_interpro_tables,
    write_pair_matrices,
)

LATEX_PATH = ROOT_FOLDER / "6_overall_analysis" / "LaTeX" / "rbd_vs_tf_tables.tex"
TF_GENES_CSV = OUTPUT_FOLDER / "tf_evidence_genes.csv"

CATEGORIES = {  # rank: (name, confidence)
    1: ("GO_RNA_BINDING", "High"),
    2: ("CANONICAL_RBD", "High"),
    3: ("RBP_FAMILY", "Medium"),
    4: ("RNA_BINDING_FOLD", "Medium"),
    5: ("GO_RNA_PROCESS", "Low"),
    6: ("TEXT_MATCH", "Low"),
}
CONFIDENCE_ORDER = ["High", "Medium", "Low", NO_EVIDENCE]

# Category 1: RNA-binding molecular functions
GO_RNA_BINDING = {
    "GO:0003723",  # RNA binding
    "GO:0003729",  # mRNA binding
    "GO:0003730",  # mRNA 3'-UTR binding
    "GO:0048027",  # mRNA 5'-UTR binding
    "GO:0036002",  # pre-mRNA binding
    "GO:0003727",  # single-stranded RNA binding
    "GO:0003725",  # double-stranded RNA binding
    "GO:0008266",  # poly(U) RNA binding
    "GO:0008143",  # poly(A) binding
    "GO:0035198",  # miRNA binding
    "GO:0019843",  # rRNA binding
    "GO:0000049",  # tRNA binding
    "GO:0017069",  # snRNA binding
    "GO:0030515",  # snoRNA binding
}
# Category 5: nucleic-acid binding (DNA or RNA) and RNA processes, without an RNA-binding function
GO_RNA_PROCESS = {
    "GO:0003676",  # nucleic acid binding
    "GO:0006396", "GO:0006397", "GO:0008380", "GO:0000398", "GO:0000380",  # RNA processing / splicing
    "GO:0000381", "GO:0043484",  # regulation of splicing
    "GO:0006401",  # RNA catabolism
    "GO:0006417", "GO:0045182",  # translation regulation
    "GO:1990904",  # ribonucleoprotein complex
}

# Category 2: canonical RNA-binding domains, by InterPro accession. Domains absent from the current gene
# set are listed too so the script still works as genes are added.
CANONICAL_RBDS = {
    "IPR000504": "RRM", "IPR034196": "RRM", "IPR029538": "RRM", "IPR021790": "RRM",
    "IPR055204": "RRM", "IPR012677": "RRM",
    "IPR004087": "KH", "IPR004088": "KH", "IPR055256": "KH",
    "IPR001876": "RanBP2 zinc finger", "IPR001878": "CCHC zinc knuckle", "IPR000571": "CCCH zinc finger",
    "IPR012996": "CHHC zinc finger (RNPHF)",
    "IPR014720": "dsRBD", "IPR001313": "Pumilio (PUF) repeat", "IPR006630": "La", "IPR007275": "YTH",
    "IPR001163": "Sm", "IPR002059": "Cold-shock", "IPR003029": "S1", "IPR003100": "PAZ",
    "IPR003165": "Piwi", "IPR002942": "S4 RNA-binding", "IPR001900": "RNB",
}
# Member-database models not (yet) integrated into InterPro, recognised by name (mostly CDD / Pfam
# RRM and KH models, e.g. "RNA recognition motif 2 (RRM2) found in ...")
CANONICAL_RBD_PATTERN = re.compile(
    r"RNA recognition motif|\bRRM\d?\b|K homology|\bKH\b|KH domain|Type-1 KH", re.IGNORECASE
)
# Category 3: domains specific to RBP / splicing-factor families that are not themselves canonical RBDs
RBP_FAMILY_DOMAINS = {
    "IPR002483": "PWI (splicing factors)", "IPR000467": "G-patch", "IPR041591": "OCRE",
    "IPR032570": "SF1 helix-hairpin", "IPR032377": "STAR dimerisation", "IPR032367": "Quaking NLS",
    "IPR024666": "hnRNP M NLS", "IPR021662": "hnRNP A1/A2 C-terminal", "IPR022034": "FMR1 C-terminal core",
    "IPR041560": "FMR1 Tudor", "IPR034526": "PSF NOPS", "IPR035778": "hnRNP U SPRY",
    "IPR004859": "XRN 5'-3' exonuclease",
    "PF32031": "RBM25 middle domain", "cd16168": "OCRE", "cd12884": "hnRNP U SPRY",
    "cd20472": "FXR1 Agenet", "cd20475": "FXR1 Agenet",
}
# Category 4: superfamilies containing RNA-binding domains but not only them
RNA_BINDING_FOLDS = {
    "IPR035979": "RNA-binding domain superfamily (RRM-like)", "IPR036612": "KH superfamily",
    "IPR036443": "RanBP2 zinc finger superfamily", "IPR036483": "PWI superfamily",
    "IPR047086": "SF1 helix-hairpin superfamily",
    "G3DSA:3.30.1370.10": "KH superfamily", "G3DSA:4.10.1060.10": "RanBP2 zinc finger superfamily",
    "G3DSA:1.20.1390.10": "PWI superfamily",
}

# Categories 3 and 6: name patterns. Family-type models whose name matches RBP_FAMILY_PATTERN count as
# category 3; any other model whose name matches RNA_TEXT_PATTERN is category 6.
RNA_TEXT_PATTERN = re.compile(
    r"\bRNA\b|mRNA|ribonucle|splic|poly\(?A\)?|polyadenylation|exoribonuclease|\bRBM\d|\bRBD\b",
    re.IGNORECASE,
)
RBP_FAMILY_PATTERN = re.compile(
    RNA_TEXT_PATTERN.pattern + r"|hnRNP|ELAV|CUGBP|\bCELF|fox-1|RBFOX|ataxin.?2.binding|quaking"
    r"|\bNova\b|KH domain|fragile X|serine/arginine|\bSR(?:SF|RP)|\bBBP\b|\bESRP|Hud_Sxl|ZRANB2"
    r"|zinc finger Ran-binding",
    re.IGNORECASE,
)
# Not RNA binding despite the name: RNA polymerase (transcription), ribonuclease inhibitor (LRR),
# non-LTR retrotransposon endonuclease, and CATH-FunFam names such as "... splice variant"
NOT_RBP_PATTERN = re.compile(
    r"RNA polymerase|ribonuclease inhibitor|DNA-templated|non-LTR retrotransposon|splice variant", re.IGNORECASE
)
RBP_FAMILY_DATABASES = FAMILY_DATABASES | {"NCBIFAM"}


def classify_signatures(signatures: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Give every (database, signature) its RBP evidence categories and the reason for each."""
    signatures = signatures.merge(entries, on="interpro_accession", how="left")
    rows = []
    for signature in signatures.itertuples(index=False):
        accession, entry = signature.signature_accession, signature.interpro_accession
        go_ids = set(re.findall(r"GO:\d{7}", str(signature.go_terms)))
        name = _text(signature.signature_name, signature.signature_description,
                     signature.interpro_name, signature.interpro_description)
        excluded = bool(NOT_RBP_PATTERN.search(name))
        reasons: dict[int, str] = {}
        if go_ids & GO_RNA_BINDING:
            reasons[1] = f"{entry} GO: {', '.join(sorted(go_ids & GO_RNA_BINDING))}"
        for rank, curated in ((2, CANONICAL_RBDS), (3, RBP_FAMILY_DOMAINS), (4, RNA_BINDING_FOLDS)):
            key = entry if entry in curated else accession
            if key in curated:
                reasons[rank] = curated[key]
        is_family_model = (
            signature.database in RBP_FAMILY_DATABASES or signature.interpro_type == "Family"
        )
        if not excluded:
            if 2 not in reasons and not is_family_model and CANONICAL_RBD_PATTERN.search(name):
                match = CANONICAL_RBD_PATTERN.search(name).group(0).upper()
                reasons[2] = "KH" if "K" in match and "RRM" not in match else "RRM"
            if is_family_model and RBP_FAMILY_PATTERN.search(name):
                reasons.setdefault(3, f"family: {name}")
            elif RNA_TEXT_PATTERN.search(name):
                reasons[6] = f"name mentions '{RNA_TEXT_PATTERN.search(name).group(0)}'"
        if go_ids & GO_RNA_PROCESS and 1 not in reasons:
            reasons[5] = f"{entry} GO: {', '.join(sorted(go_ids & GO_RNA_PROCESS))}"
        if reasons:
            best = min(reasons)
            rows.append({
                "database": signature.database,
                "signature_accession": accession,
                "signature_label": signature.signature_description or signature.signature_name,
                "interpro_accession": entry,
                "interpro_name": signature.interpro_name,
                "best_rank": best,
                "best_category": CATEGORIES[best][0],
                "confidence": CATEGORIES[best][1],
                "all_categories": ";".join(CATEGORIES[rank][0] for rank in sorted(reasons)),
                "reason": reasons[best],
                "rbd": reasons.get(2, ""),
            })
    return pd.DataFrame(rows)


def rbd_regions(group: pd.DataFrame) -> str:
    """Canonical RBDs in one protein as "name start-end", merging overlapping calls of the same
    domain type by different databases into one region."""
    regions: list[list] = []
    for name, calls in group[group["rbd"] != ""].sort_values("start").groupby("rbd", sort=False):
        merged: list[list] = []
        for call in calls.itertuples():
            if merged and call.start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], call.end)
            else:
                merged.append([call.start, call.end, name])
        regions.extend(merged)
    return ";".join(f"{name} {start}-{end}" for start, end, name in sorted(regions))


def _summarise(group: pd.DataFrame) -> pd.Series:
    if group.empty:
        return pd.Series({"rbd_confidence": NO_EVIDENCE, "best_category": "", "categories_found": "",
                          "rbds": "", "n_rbds": 0, "n_rbp_hits": 0})
    best = int(group["best_rank"].min())
    regions = rbd_regions(group)
    return pd.Series({
        "rbd_confidence": CATEGORIES[best][1],
        "best_category": CATEGORIES[best][0],
        "categories_found": _join_unique(
            CATEGORIES[rank][0] for rank in sorted(group["best_rank"].unique())
        ),
        "rbds": regions,
        "n_rbds": len(regions.split(";")) if regions else 0,
        "n_rbp_hits": len(group),
    })


def _domain_counts(rbds) -> str:
    """"RRM 1-80;RRM 100-180;KH 300-360" -> "2x RRM, 1x KH" (largest count per type over isoforms)."""
    best: dict[str, int] = {}
    for layout in rbds:
        counts: dict[str, int] = {}
        for domain in filter(None, layout.split(";")):
            name = re.sub(r" \d+-\d+$", "", domain)
            counts[name] = counts.get(name, 0) + 1
        for name, count in counts.items():
            best[name] = max(best.get(name, 0), count)
    return ", ".join(f"{count}x {name}" for name, count in best.items())


def gene_table(isoforms: pd.DataFrame) -> pd.DataFrame:
    rank_of = {name: rank for rank, (name, _) in CATEGORIES.items()}
    genes = []
    for gene_name, group in isoforms.groupby("gene_name", sort=True):
        scanned = group[group["scan_status"] == "FINISHED"]
        ranks = scanned["best_category"].map(rank_of)
        best = int(ranks.min()) if ranks.notna().any() else None
        with_rbd = scanned[scanned["rbds"] != ""]
        genes.append({
            "gene_name": gene_name,
            "n_isoforms_scanned": len(scanned),
            "n_distinct_proteins": scanned["protein_id"].nunique(),
            "rbd_confidence": CATEGORIES[best][1] if best else NO_EVIDENCE,
            "best_category": CATEGORIES[best][0] if best else "",
            "categories_found": _join_unique(
                CATEGORIES[rank][0] for rank in sorted(ranks.dropna().unique())
            ),
            "isoforms_at_best_category": _join_unique(
                scanned.loc[ranks == best, "isoform_number"]
            ) if best else "",
            "isoforms_with_rbd": _join_unique(with_rbd["isoform_number"]),
            "isoforms_without_rbd": _join_unique(
                scanned.loc[scanned["rbds"] == "", "isoform_number"]
            ),
            "rbd_types": _domain_counts(with_rbd["rbds"]),
            "rbd_count_range": (
                f"{scanned['n_rbds'].min()}-{scanned['n_rbds'].max()}" if len(with_rbd) else ""
            ),
            "rbd_layouts": " | ".join(
                f"{layout or 'none'}: {_join_unique(layout_isoforms['isoform_number'])}"
                for layout, layout_isoforms in scanned.groupby("rbds", sort=False)
            ) if len(with_rbd) else "",
        })
    genes = pd.DataFrame(genes)
    genes["_order"] = genes["best_category"].map(rank_of).fillna(len(CATEGORIES) + 1)
    return genes.sort_values(["_order", "gene_name"]).drop(columns="_order")


def _latex_escape(text: str) -> str:
    return re.sub(r"([&%#_$])", r"\\\1", str(text))


def write_latex(genes: pd.DataFrame, comparison: pd.DataFrame, hits: pd.DataFrame) -> None:
    """Three tables: category counts (RBD vs TF), confidence cross-tabulation, and the RBP genes."""
    tf = pd.read_csv(TF_GENES_CSV)
    tf_categories = tf["best_category"].fillna("").value_counts()
    tf_category_order = [
        "GO_TF_ACTIVITY", "TF_DNA_BINDING_DOMAIN", "TF_FAMILY", "DNA_BINDING_FOLD",
        "GO_DNA_BINDING", "TEXT_MATCH",
    ]
    lines = [
        "% Generated by 6_overall_analysis/.py/investigate_RBDs.py - re-run it to update",
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Genes by their most confident evidence of RNA binding (left) and of DNA binding /"
        r" transcription-factor activity (right, Table~\ref{tab:tf-categories}). Each gene is counted"
        r" once, in the category of its single most confident InterProScan hit over all its scanned"
        r" isoforms.}",
        r"\label{tab:rbd-tf-categories}",
        r"\begin{tabular}{clr@{\hspace{2em}}lr}", r"\toprule",
        r"Rank & RNA-binding category & Genes & DNA-binding / TF category & Genes \\", r"\midrule",
    ]
    for rank, (category, confidence) in CATEGORIES.items():
        tf_category = tf_category_order[rank - 1]
        lines.append(
            f"{rank} & {_latex_escape(category)} ({confidence}) & "
            f"{(genes['best_category'] == category).sum()} & {_latex_escape(tf_category)} & "
            f"{tf_categories.get(tf_category, 0)} \\\\"
        )
    lines += [
        r"\midrule",
        f" & No evidence & {(genes['rbd_confidence'] == NO_EVIDENCE).sum()} & No evidence & "
        f"{(tf['tf_confidence'] == NO_EVIDENCE).sum()} \\\\",
        f" & Total genes & {len(genes)} & Total genes & {len(tf)} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]

    crosstab = pd.crosstab(
        pd.Categorical(comparison["rbd_confidence"], CONFIDENCE_ORDER),
        pd.Categorical(comparison["tf_confidence"], CONFIDENCE_ORDER),
        dropna=False,
    )
    lines += [
        r"\begin{table}[htbp]", r"\centering", r"\small",
        r"\caption{Cross-tabulation of each gene's RNA-binding confidence (rows) against its"
        r" DNA-binding / TF confidence (columns).}",
        r"\label{tab:rbd-tf-crosstab}",
        r"\begin{tabular}{l" + "r" * len(CONFIDENCE_ORDER) + "r}", r"\toprule",
        r" & \multicolumn{" + str(len(CONFIDENCE_ORDER)) + r"}{c}{TF confidence} & \\",
        r"\cmidrule(lr){2-" + str(len(CONFIDENCE_ORDER) + 1) + "}",
        "RBD confidence & " + " & ".join(CONFIDENCE_ORDER) + r" & Total \\", r"\midrule",
    ]
    for level in CONFIDENCE_ORDER:
        row = crosstab.loc[level]
        lines.append(f"{level} & " + " & ".join(str(v) for v in row) + f" & {row.sum()} \\\\")
    lines += [
        r"\midrule",
        "Total & " + " & ".join(str(v) for v in crosstab.sum()) + f" & {crosstab.values.sum()} \\\\",
        r"\bottomrule", r"\end{tabular}", r"\end{table}", "",
    ]

    rbp = comparison[comparison["rbd_confidence"].isin(["High", "Medium"])]
    lines += [
        r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\caption{Genes with High or Medium RNA-binding evidence. RBDs: canonical RNA-binding domains"
        r" (largest number in any one isoform). Isoforms are numbered by mean share (1 = highest);"
        r" ``without RBD'' lists scanned isoforms whose protein has no canonical RBD.}",
        r"\label{tab:rbd-genes}",
        r"\begin{tabular}{llp{3.3cm}p{3.2cm}p{2.2cm}lc}", r"\toprule",
        r"Gene & Best category & RBDs & With RBD & Without RBD & TF conf. & Isoforms \\", r"\midrule",
    ]
    for row in rbp.itertuples():
        lines.append(" & ".join(_latex_escape(value) for value in (
            row.gene_name, row.best_category, row.rbd_types or "--",
            row.isoforms_with_rbd.replace(";", ", ") or "--",
            row.isoforms_without_rbd.replace(";", ", ") or "--",
            row.tf_confidence, row.n_isoforms_scanned,
        )) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]

    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved LaTeX tables to {LATEX_PATH.relative_to(ROOT_FOLDER)}")


def main() -> int:
    tables = load_interpro_tables()
    evidence = classify_signatures(tables["signatures"], tables["entries"])
    proteins = tables["proteins"]

    hits = tables["matches"].merge(evidence, on=["database", "signature_accession"], how="inner")
    hits = hits[[
        "protein_id", "start", "end", "database", "signature_accession", "signature_label",
        "interpro_accession", "interpro_name", "evalue", "score", "best_rank", "best_category",
        "confidence", "all_categories", "reason", "rbd",
    ]]
    per_protein = {
        protein_id: _summarise(hits[hits["protein_id"] == protein_id])
        for protein_id in proteins["protein_id"]
    }

    # One row per transcript: transcripts with identical protein sequences share a protein row
    isoforms = proteins.assign(transcript_id=proteins["transcript_ids"].str.split(";"))
    isoforms = isoforms.explode("transcript_id")
    numbers, gtf_gene_names = isoform_numbers(isoforms["transcript_id"].tolist())
    isoforms["gene_name"] = isoforms["transcript_id"].map(gtf_gene_names).fillna(isoforms["gene_name"])
    isoforms["isoform_number"] = isoforms["transcript_id"].map(numbers).astype("Int64")
    isoforms = isoforms.join(pd.DataFrame.from_dict(per_protein, orient="index"), on="protein_id")
    isoforms.loc[isoforms["status"] != "FINISHED", "rbd_confidence"] = "Not scanned"
    isoforms["same_protein_as"] = isoforms.groupby("protein_id")["isoform_number"].transform(
        lambda numbers: ";".join(str(number) for number in sorted(numbers.dropna()))
    )
    isoforms = isoforms.rename(columns={"length": "protein_length", "status": "scan_status"})[[
        "gene_name", "isoform_number", "transcript_id", "protein_id", "protein_length",
        "scan_status", "rbd_confidence", "best_category", "categories_found", "rbds", "n_rbds",
        "n_rbp_hits", "same_protein_as",
    ]].sort_values(["gene_name", "isoform_number"])
    hits.insert(0, "gene_name", hits["protein_id"].map(
        isoforms.drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
    ))
    hits = hits.sort_values(["gene_name", "protein_id", "best_rank", "start"])

    genes = gene_table(isoforms)

    if not TF_GENES_CSV.is_file():
        print(f"{TF_GENES_CSV.relative_to(ROOT_FOLDER)} not found - run investigate_TFs.py first")
        return 1
    tf = pd.read_csv(TF_GENES_CSV, keep_default_na=False)
    comparison = genes.merge(
        tf[["gene_name", "tf_confidence", "best_category", "tf_domain_types"]].rename(
            columns={"best_category": "tf_best_category"}
        ),
        on="gene_name", how="outer",
    )
    comparison[["rbd_confidence", "tf_confidence"]] = comparison[
        ["rbd_confidence", "tf_confidence"]
    ].fillna(NO_EVIDENCE)
    comparison = comparison[[
        "gene_name", "n_isoforms_scanned", "rbd_confidence", "best_category", "rbd_types",
        "isoforms_with_rbd", "isoforms_without_rbd", "tf_confidence", "tf_best_category",
        "tf_domain_types",
    ]].fillna("")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, frame in (("rbd_evidence_hits", hits), ("rbd_evidence_isoforms", isoforms),
                        ("rbd_evidence_genes", genes), ("tf_vs_rbd_genes", comparison)):
        path = OUTPUT_FOLDER / f"{name}.csv"
        frame.to_csv(path, index=False)
        print(f"Saved {len(frame)} rows to {path.relative_to(ROOT_FOLDER)}")
    write_latex(genes, comparison, hits)

    print("\nGenes by most confident RNA-binding evidence:")
    for rank, (category, confidence) in CATEGORIES.items():
        names = genes.loc[genes["best_category"] == category, "gene_name"].tolist()
        print(f"  {rank}. {category} ({confidence}): {len(names)}  {', '.join(names)}")
    print(f"  No RNA-binding evidence: {(genes['rbd_confidence'] == NO_EVIDENCE).sum()} genes")
    print("\nRBD confidence (rows) vs TF confidence (columns):")
    print(pd.crosstab(
        pd.Categorical(comparison["rbd_confidence"], CONFIDENCE_ORDER),
        pd.Categorical(comparison["tf_confidence"], CONFIDENCE_ORDER),
        dropna=False, margins=True,
    ).to_string())
    print()
    write_pair_matrices()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
