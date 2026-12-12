"""
Find transcription-factor (TF) evidence in the step-5 InterProScan results, per isoform and per gene.

Reads the four linked tables exported by 5a_protein_sequence/submitting_to_InterPro.py
(5a_protein_sequence/CSV/interproscan_all_genes_{proteins,matches,signatures,entries}.csv).
Each InterProScan hit (one signature matched at one position of a protein) is put in every
evidence category below that it satisfies. Its best (lowest-numbered) category sets its confidence,
and a protein's, isoform's or gene's confidence is that of its single most confident hit.

  rank  category                 confidence  what it means
  1     GO_TF_ACTIVITY           High        the hit's InterPro entry is annotated (InterPro2GO) with
                                             DNA-binding transcription factor activity (GO:0003700 or a child)
  2     TF_DNA_BINDING_DOMAIN    High        the hit is a DNA-binding domain found only in TFs (curated
                                             list below: homeodomain, bHLH, Ets, forkhead, MADS, ...)
  3     TF_FAMILY                Medium      the hit places the protein in a named TF family (InterPro Family
                                             entry, PANTHER / PIRSF / CATH-FunFam family) or is a non-DNA-
                                             binding domain specific to a TF family (e.g. MiT/TFE N-terminus)
  4     DNA_BINDING_FOLD         Medium      a DNA-binding fold that also occurs outside TFs (C2H2 zinc finger,
                                             HMG box, winged helix, ...) or a structural superfamily
  5     GO_DNA_BINDING           Low         the InterPro entry has DNA-binding or transcription-regulation
                                             GO terms, but not TF activity
  6     TEXT_MATCH               Low         only the signature / entry name mentions a TF term

Outputs (6_overall_analysis/CSV):
  tf_evidence_hits.csv      one row per InterProScan hit that falls in any category, with its position
  tf_evidence_isoforms.csv  one row per scanned isoform (transcript), with its best category
  tf_evidence_genes.csv     one row per gene, comparing its isoforms

Isoforms are numbered exactly as in the other figures and tables (all of the gene's isoforms ranked by
mean % share across the 45 adult samples, 1 = highest share), not by the rank stored at submission.

Usage:
    python 6_overall_analysis/.py/investigate_TFs.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]
for import_folder in (ROOT_FOLDER, ROOT_FOLDER / "1_data_processing" / ".py"):
    if str(import_folder) not in sys.path:
        sys.path.insert(0, str(import_folder))

from functions.data_loading.expression_data import rank_isoforms_by_share
from functions.graphs.isoform_structure import find_isoforms
from isoform_visualisation import read_abundance, read_gtf

# --- Settings (change these, not the code below) ---------------------------
INTERPRO_CSV_PREFIX = ROOT_FOLDER / "5a_protein_sequence" / "CSV" / "interproscan_all_genes"
OUTPUT_FOLDER = ROOT_FOLDER / "6_overall_analysis" / "CSV"

CATEGORIES = {  # rank: (name, confidence)
    1: ("GO_TF_ACTIVITY", "High"),
    2: ("TF_DNA_BINDING_DOMAIN", "High"),
    3: ("TF_FAMILY", "Medium"),
    4: ("DNA_BINDING_FOLD", "Medium"),
    5: ("GO_DNA_BINDING", "Low"),
    6: ("TEXT_MATCH", "Low"),
}

NO_EVIDENCE = "No evidence"  # not "None", which pandas reads back as a missing value

# Category 1: DNA-binding transcription factor activity and its RNA polymerase II children
GO_TF_ACTIVITY = {"GO:0003700", "GO:0000981", "GO:0001228", "GO:0001227"}
# Category 5: DNA binding / transcription regulation without TF activity
GO_DNA_BINDING = {
    "GO:0003677", "GO:0043565", "GO:0000976", "GO:0000977", "GO:0000978", "GO:0001067",
    "GO:0006355", "GO:0006357", "GO:0045892", "GO:0045893", "GO:0045944", "GO:0000122",
}

# Category 2: DNA-binding domains (and their conserved sites) that occur only in TFs, by InterPro
# accession, plus member-database models not yet integrated into InterPro. Families absent from
# the current gene set are listed too so the script still works as genes are added.
TF_DNA_BINDING_DOMAINS = {
    "IPR001356": "Homeodomain", "IPR008422": "Homeodomain (KN)", "IPR031701": "SIX SD domain",
    "IPR011598": "bHLH", "IPR004827": "bZIP", "IPR000418": "Ets", "IPR001766": "Forkhead",
    "IPR030456": "Forkhead", "IPR047412": "Forkhead", "IPR002100": "MADS-box",
    "IPR033896": "MADS-box", "IPR003350": "CUT", "IPR032355": "CUT (SATB CUTL)",
    "IPR032200": "COE DNA-binding", "IPR018350": "COE DNA-binding", "IPR001346": "IRF DNA-binding",
    "IPR019817": "IRF DNA-binding", "IPR024061": "NDT80 DNA-binding", "IPR003958": "NF-Y histone fold",
    "IPR003956": "NF-Y histone fold", "IPR001628": "Nuclear receptor zinc finger", "IPR001699": "T-box",
    "IPR000327": "POU", "IPR001523": "Paired box", "IPR000679": "GATA zinc finger",
    "IPR011615": "p53 DNA-binding", "IPR013524": "Runt", "IPR011539": "Rel homology",
    "IPR000818": "TEA", "IPR003150": "RFX DNA-binding", "IPR013801": "STAT DNA-binding",
    # member-database models (no InterPro entry yet) for TF-specific DNA-binding domains
    "cd11427": "bHLH", "cd18923": "bHLH", "cd18926": "bHLH", "cd18945": "bHLH", "cd19722": "bHLH",
    "cd21996": "HMG box (TCF/LEF)", "cd22030": "HMG box (SOX)", "cd22042": "HMG box (SOX)",
    "cd22907": "NF-Y histone fold",
}
# Category 3: TF-family-specific domains that are not themselves DNA-binding
TF_FAMILY_DOMAINS = {
    "IPR021802": "MiT/TFE C-terminal", "IPR031867": "MiT/TFE N-terminal", "IPR022084": "Elf N-terminal",
    "IPR022575": "NeuroD", "IPR032201": "COE helix-loop-helix", "IPR038006": "COE IPT",
    "IPR032392": "SATB ULD", "IPR032354": "FOXP leucine zipper", "PF32927": "SOX-D",
    "PF32930": "SOX-D coiled coil", "PF45350": "TCF4 N-terminal", "PF54580": "FOXP N-terminal zinc finger",
}
# Category 4: DNA-binding folds that also occur in non-TFs, and structural superfamilies
DNA_BINDING_FOLDS = {
    "IPR013087": "C2H2 zinc finger", "IPR036236": "C2H2 zinc finger", "G3DSA:3.30.160.60": "C2H2 zinc finger",
    "IPR009071": "HMG box", "IPR036910": "HMG box", "IPR009057": "Homeodomain-like",
    "G3DSA:1.10.10.60": "Homeodomain-like", "IPR036388": "Winged helix", "IPR036390": "Winged helix",
    "IPR036638": "Helix-loop-helix", "IPR008967": "p53-like", "IPR036879": "MADS-box",
    "IPR010982": "Lambda repressor-like", "IPR038173": "COE DNA-binding", "IPR038216": "SATB CUTL",
    "IPR037141": "NDT80 DNA-binding", "IPR003034": "SAP motif", "IPR001005": "SANT/Myb",
    "IPR017930": "Myb",
}

# Categories 3 and 6: name patterns. Family-type models (InterPro Family entries, PANTHER, PIRSF,
# CATH-FunFam) whose name matches TF_FAMILY_PATTERN count as category 3; any other model whose name
# matches TF_TEXT_PATTERN is category 6. "Zinc finger" alone is deliberately not a TF term: most
# zinc fingers here (RanBP2, CCHC, RNPHF, ...) bind RNA or protein.
TF_TEXT_PATTERN = re.compile(
    r"transcription factor|transcriptional (?:regulator|activator|repressor)|transcription regulator"
    r"|homeobox|homeodomain|fork ?head|helix-loop-helix|bHLH|leucine zipper|bZIP|DNA-binding",
    re.IGNORECASE,
)
TF_FAMILY_PATTERN = re.compile(
    TF_TEXT_PATTERN.pattern + r"|\bETS\b|MADS|\bSATB|\bSOX|interferon regulatory factor"
    r"|upstream stimulatory factor|\bCOE\b|E-box",
    re.IGNORECASE,
)
NOT_TF_PATTERN = re.compile(r"apoptosis-stimulating of p53|corepressor|coactivator", re.IGNORECASE)
FAMILY_DATABASES = {"PANTHER", "PIRSF", "CATH-FunFam"}


def load_interpro_tables(prefix: Path = INTERPRO_CSV_PREFIX) -> dict[str, pd.DataFrame]:
    return {
        table: pd.read_csv(f"{prefix}_{table}.csv")
        for table in ("proteins", "matches", "signatures", "entries")
    }


def _text(*values) -> str:
    return " ".join(str(value).replace("_", " ") for value in values if pd.notna(value))


def classify_signatures(signatures: pd.DataFrame, entries: pd.DataFrame) -> pd.DataFrame:
    """Give every (database, signature) its TF evidence categories and the reason for each."""
    signatures = signatures.merge(entries, on="interpro_accession", how="left")
    rows = []
    for signature in signatures.itertuples(index=False):
        accession, entry = signature.signature_accession, signature.interpro_accession
        go_ids = set(re.findall(r"GO:\d{7}", str(signature.go_terms)))
        name = _text(signature.signature_name, signature.signature_description,
                     signature.interpro_name, signature.interpro_description)
        reasons: dict[int, str] = {}
        if go_ids & GO_TF_ACTIVITY:
            reasons[1] = f"{entry} GO: {', '.join(sorted(go_ids & GO_TF_ACTIVITY))}"
        for rank, curated in ((2, TF_DNA_BINDING_DOMAINS), (3, TF_FAMILY_DOMAINS), (4, DNA_BINDING_FOLDS)):
            key = entry if entry in curated else accession
            if key in curated:
                reasons[rank] = curated[key]
        is_family_model = (
            signature.database in FAMILY_DATABASES or signature.interpro_type == "Family"
        )
        if not NOT_TF_PATTERN.search(name):
            if is_family_model and TF_FAMILY_PATTERN.search(name):
                reasons.setdefault(3, f"family: {name}")
            elif TF_TEXT_PATTERN.search(name):
                reasons[6] = f"name mentions '{TF_TEXT_PATTERN.search(name).group(0)}'"
        if go_ids & GO_DNA_BINDING and 1 not in reasons:
            reasons[5] = f"{entry} GO: {', '.join(sorted(go_ids & GO_DNA_BINDING))}"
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
                "tf_domain": reasons.get(2, ""),
            })
    return pd.DataFrame(rows)


def isoform_numbers(transcript_ids: list[str]) -> tuple[dict[str, int], dict[str, str]]:
    """Number every transcript within its gene by mean % share, as in the other figures."""
    transcripts = read_gtf()
    _, mean_share = read_abundance(transcripts)
    numbers, gene_names = {}, {}
    for gene in sorted({transcripts[t]["gene_name"] for t in transcript_ids if t in transcripts}):
        for number, transcript_id in enumerate(
            rank_isoforms_by_share(find_isoforms(gene, transcripts), mean_share), start=1
        ):
            numbers[transcript_id] = number
            gene_names[transcript_id] = gene
    return numbers, gene_names


def _join_unique(values) -> str:
    return ";".join(dict.fromkeys(str(value) for value in values if pd.notna(value) and value != ""))


def tf_domain_regions(group: pd.DataFrame) -> str:
    """TF DNA-binding domains in one protein as "name start-end", merging overlapping calls
    of the same domain by different databases into one region."""
    regions = []
    domains = group[group["tf_domain"] != ""].sort_values("start")
    for name, calls in domains.groupby("tf_domain", sort=False):
        for call in calls.itertuples():
            if regions and regions[-1][2] == name and call.start <= regions[-1][1]:
                regions[-1][1] = max(regions[-1][1], call.end)
            else:
                regions.append([call.start, call.end, name])
    return ";".join(f"{name} {start}-{end}" for start, end, name in sorted(regions))


def _summarise(group: pd.DataFrame) -> pd.Series:
    """Best category, all categories and TF domain positions for one protein's hits."""
    if group.empty:
        return pd.Series({"tf_confidence": NO_EVIDENCE, "best_category": "", "categories_found": "",
                          "tf_domains": "", "n_tf_hits": 0})
    best = int(group["best_rank"].min())
    return pd.Series({
        "tf_confidence": CATEGORIES[best][1],
        "best_category": CATEGORIES[best][0],
        "categories_found": _join_unique(
            CATEGORIES[rank][0] for rank in sorted(group["best_rank"].unique())
        ),
        "tf_domains": tf_domain_regions(group),
        "n_tf_hits": len(group),
    })


def main() -> int:
    tables = load_interpro_tables()
    evidence = classify_signatures(tables["signatures"], tables["entries"])
    proteins = tables["proteins"]

    hits = tables["matches"].merge(evidence, on=["database", "signature_accession"], how="inner")
    hits = hits.merge(proteins[["protein_id", "gene_name"]], on="protein_id")
    hits = hits[[
        "gene_name", "protein_id", "start", "end", "database", "signature_accession",
        "signature_label", "interpro_accession", "interpro_name", "evalue", "score",
        "best_rank", "best_category", "confidence", "all_categories", "reason", "tf_domain",
    ]].sort_values(["gene_name", "protein_id", "best_rank", "start"])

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
    summary = pd.DataFrame.from_dict(per_protein, orient="index")
    isoforms = isoforms.join(summary, on="protein_id")
    not_scanned = isoforms["status"] != "FINISHED"
    isoforms.loc[not_scanned, "tf_confidence"] = "Not scanned"
    isoforms["same_protein_as"] = isoforms.groupby("protein_id")["isoform_number"].transform(
        lambda numbers: ";".join(str(number) for number in sorted(numbers.dropna()))
    )
    isoforms = isoforms.rename(columns={"length": "protein_length", "status": "scan_status"})[[
        "gene_name", "isoform_number", "transcript_id", "protein_id", "protein_length",
        "scan_status", "tf_confidence", "best_category", "categories_found", "tf_domains",
        "n_tf_hits", "same_protein_as",
    ]].sort_values(["gene_name", "isoform_number"])
    hits["gene_name"] = hits["protein_id"].map(
        isoforms.drop_duplicates("protein_id").set_index("protein_id")["gene_name"]
    )

    genes = []
    for gene_name, group in isoforms.groupby("gene_name", sort=True):
        scanned = group[group["scan_status"] == "FINISHED"]
        ranks = scanned["best_category"].map(
            {name: rank for rank, (name, _) in CATEGORIES.items()}
        )
        best = int(ranks.min()) if ranks.notna().any() else None
        with_domain = scanned[scanned["tf_domains"] != ""]
        genes.append({
            "gene_name": gene_name,
            "n_isoforms_scanned": len(scanned),
            "n_distinct_proteins": scanned["protein_id"].nunique(),
            "tf_confidence": CATEGORIES[best][1] if best else NO_EVIDENCE,
            "best_category": CATEGORIES[best][0] if best else "",
            "categories_found": _join_unique(
                CATEGORIES[rank][0] for rank in sorted(ranks.dropna().unique())
            ),
            "isoforms_at_best_category": _join_unique(
                scanned.loc[ranks == best, "isoform_number"]
            ) if best else "",
            "isoforms_with_tf_domain": _join_unique(with_domain["isoform_number"]),
            "isoforms_without_tf_domain": _join_unique(
                scanned.loc[scanned["tf_domains"] == "", "isoform_number"]
            ),
            "tf_domain_types": _join_unique(
                re.sub(r" \d+-\d+$", "", domain)
                for domains in with_domain["tf_domains"] for domain in domains.split(";")
            ),
            # which isoforms share each distinct TF domain layout, e.g. "bHLH 520-573: 1;2 | ..."
            "tf_domain_layouts": " | ".join(
                f"{layout or 'none'}: {_join_unique(layout_isoforms['isoform_number'])}"
                for layout, layout_isoforms in scanned.groupby("tf_domains", sort=False)
            ) if len(with_domain) else "",
        })
    genes = pd.DataFrame(genes)
    genes["_order"] = genes["best_category"].map(
        {name: rank for rank, (name, _) in CATEGORIES.items()}
    ).fillna(len(CATEGORIES) + 1)
    genes = genes.sort_values(["_order", "gene_name"]).drop(columns="_order")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, frame in (("hits", hits), ("isoforms", isoforms), ("genes", genes)):
        path = OUTPUT_FOLDER / f"tf_evidence_{name}.csv"
        frame.to_csv(path, index=False)
        print(f"Saved {len(frame)} rows to {path.relative_to(ROOT_FOLDER)}")

    print("\nGenes by most confident TF evidence:")
    for (rank, (category, confidence)) in CATEGORIES.items():
        names = genes.loc[genes["best_category"] == category, "gene_name"].tolist()
        print(f"  {rank}. {category} ({confidence}): {len(names)}  {', '.join(names)}")
    print(f"  No TF evidence: {(genes['tf_confidence'] == NO_EVIDENCE).sum()} genes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
