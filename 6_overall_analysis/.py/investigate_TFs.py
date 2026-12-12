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
  ../Figures/isoform_pair_matrices/<GENE>.png
                            one colour-coded matrix figure per gene with TF or RNA-binding evidence
                            that is the asymmetric gene of at least one step-4 candidate pair
                            (see write_pair_matrices)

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
STEP4_CSV = ROOT_FOLDER / "4_identifying_candidates" / "CSV"
STEP4_SETTINGS = "cpm1_frac80%_share1.5pct_BY_FDR5"
MATRIX_FOLDER = ROOT_FOLDER / "6_overall_analysis" / "Figures" / "isoform_pair_matrices"
MATRIX_SUBFOLDERS = {"tf": "DNA_binding", "rbd": "RNA_binding"}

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


def _domain_names(domains: str) -> str:
    """"bHLH 520-573;Homeodomain 10-60" -> "bHLH, Homeodomain" (positions dropped)."""
    names = [re.sub(r" \d+-\d+$", "", domain) for domain in domains.split(";") if domain]
    counts = {name: names.count(name) for name in dict.fromkeys(names)}
    return ", ".join(f"{count}x {name}" if count > 1 else name for name, count in counts.items())


def _pair_matrix_data(gene: str, key: pd.DataFrame, pairs: pd.DataFrame,
                      structure: dict[str, pd.DataFrame]) -> dict:
    """Everything one gene's matrix shows: per isoform (column) what it encodes, and per candidate
    pair (row) whether the isoform is significant with the same (S) / opposite (O) sign."""
    tested = key[key["gene"] == gene].sort_values("isoform_number")
    columns = [str(number) for number in tested["isoform_number"]]
    transcript_of = dict(zip(columns, tested["isoform_id"]))

    # Protein: identical proteins share a letter (A = protein of the lowest-numbered isoform)
    scanned = next(iter(structure.values()))   # any evidence table: all list the scanned isoforms
    protein, letter_of = {}, {}
    for column, transcript in transcript_of.items():
        if transcript not in scanned.index:
            protein[column] = "non-coding"
            continue
        group = scanned.at[transcript, "same_protein_as"]
        letter_of.setdefault(group, chr(ord("A") + len(letter_of)))
        protein[column] = f"Protein {letter_of[group]}"

    info = {}
    for prefix, confidence, domains in (("tf", "tf_confidence", "tf_domains"),
                                        ("rbd", "rbd_confidence", "rbds")):
        if prefix in structure:
            table = structure[prefix]
            info[prefix] = {
                column: (table.at[transcript, confidence], _domain_names(table.at[transcript, domains]))
                if transcript in table.index else ("-", "")
                for column, transcript in transcript_of.items()
            }

    gene_pairs = pairs[pairs["asymmetric_gene"] == gene].sort_values("gene_gene_rho", ascending=False)
    number_of = {transcript: column for column, transcript in transcript_of.items()}
    partner_rows = []
    for pair in gene_pairs.itertuples():
        cells = {}
        for transcript, rho in zip(str(pair.significant_isoforms).split(";"),
                                   str(pair.significant_rhos).split(";")):
            if transcript in number_of:
                rho = float(rho)
                cells[number_of[transcript]] = ("S" if (rho > 0) == (pair.gene_gene_rho > 0) else "O", rho)
        partner_rows.append((pair.silent_gene, pair.gene_gene_rho, cells))
    n_pairs = len(partner_rows)
    percent = {
        sign: {column: 100 * sum(cells.get(column, ("",))[0] == sign for _, _, cells in partner_rows)
               / n_pairs for column in columns}
        for sign in ("S", "O")
    }
    return {
        "columns": columns, "transcript_of": transcript_of,
        "share": dict(zip(columns, tested["mean_share_pct"])),
        "protein": protein, "info": info, "partners": partner_rows, "percent": percent,
    }


# Matrix figure colours. Confidence: TF in blues, RNA binding in greens (as in the protein figures
# with --colour tf / rbd). Significant cells: Same sign orange, Opposite sign purple, darker = larger |rho|.
CONFIDENCE_COLOURS = {
    "tf": {"High": "#2171b5", "Medium": "#6baed6", "Low": "#c6dbef"},
    "rbd": {"High": "#238b45", "Medium": "#74c476", "Low": "#c7e9c0"},
}
DOMAIN_COLOURS = {"tf": "#deebf7", "rbd": "#e5f5e0"}
SIGN_COLOURS = {"S": "#e66101", "O": "#5e3c99"}
SIGN_CMAPS = {"S": "Oranges", "O": "Purples"}
NONCODING_COLOUR = "#bdbdbd"
NOT_SIGNIFICANT_COLOUR = "#f0f0f0"


def _draw_pair_matrix(gene: str, data: dict, path: Path) -> None:
    """Draw one gene's matrix as a grid of labelled, colour-coded cells (sizes in inches)."""
    import textwrap

    import matplotlib
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch, Rectangle

    columns, partners = data["columns"], data["partners"]
    cell_w, label_w = 0.95, 2.3
    font = 6.5

    # (row label, height, {column: (text, face colour)}) in drawing order, then section breaks
    rows: list[tuple[str, float, dict]] = []
    breaks: list[int] = []

    def wrap_lines(text: str, width: int = 16) -> str:
        return "\n".join(textwrap.wrap(text, width)) if text else ""

    ids = {column: transcript.replace("_", "_\n", 1) for column, transcript in data["transcript_of"].items()}
    rows.append(("Isoform ID", 0.34, {column: (ids[column], "white") for column in columns}))
    rows.append(("Protein (same letter =\nidentical protein)", 0.32, {
        column: (data["protein"][column], "white") for column in columns
    }))
    for prefix, label in (("tf", "TF"), ("rbd", "RNA-binding")):
        if prefix not in data["info"]:
            continue
        info = data["info"][prefix]
        rows.append((f"{label} confidence", 0.26, {
            column: (confidence, CONFIDENCE_COLOURS[prefix].get(
                confidence, NONCODING_COLOUR if confidence == "-" else "white"))
            for column, (confidence, _) in info.items()
        }))
        wrapped = {column: wrap_lines(domains) for column, (_, domains) in info.items()}
        lines = max([text.count("\n") + 1 for text in wrapped.values() if text] or [1])
        rows.append((f"{label} domains", 0.12 + 0.12 * lines, {
            column: (wrapped[column] or ("-" if info[column][0] == "-" else "none"),
                     DOMAIN_COLOURS[prefix] if wrapped[column] else
                     (NONCODING_COLOUR if info[column][0] == "-" else "white"))
            for column in columns
        }))
    breaks.append(len(rows))

    for partner, gene_rho, cells in partners:
        row = {}
        for column in columns:
            if column in cells:
                sign, rho = cells[column]
                colour = matplotlib.colors.to_rgba(SIGN_COLOURS[sign], 0.25 + 0.75 * min(abs(rho), 1))
                row[column] = (f"{sign} {rho:+.2f}", colour)
            else:
                row[column] = ("", NOT_SIGNIFICANT_COLOUR)
        rows.append((f"{partner} (gene rho {gene_rho:+.2f})", 0.22, row))
    breaks.append(len(rows))

    for sign, label in (("S", "% pairs significant,\nsame sign"), ("O", "% pairs significant,\nopposite sign")):
        cmap = matplotlib.colormaps[SIGN_CMAPS[sign]]
        rows.append((label, 0.32, {
            column: (f"{value:.0f}%", cmap(0.05 + 0.85 * value / 100) if value else "white")
            for column, value in data["percent"][sign].items()
        }))

    grid_h = sum(height for _, height, _ in rows)
    top, bottom = 1.0, 0.6
    key_w = 2.0
    fig_w = label_w + cell_w * len(columns) + key_w + 0.3
    fig_h = top + grid_h + bottom
    fig = Figure(figsize=(fig_w, fig_h))
    FigureCanvasAgg(fig)
    ax = fig.add_axes([label_w / fig_w, bottom / fig_h, cell_w * len(columns) / fig_w, grid_h / fig_h])
    ax.set_xlim(0, len(columns))
    ax.set_ylim(grid_h, 0)
    ax.axis("off")

    y = 0.0
    row_tops = []
    for label, height, cells in rows:
        row_tops.append(y)
        ax.text(-0.08, y + height / 2, label, ha="right", va="center", fontsize=font)
        for index, column in enumerate(columns):
            text, colour = cells[column]
            ax.add_patch(Rectangle((index, y), 1, height, facecolor=colour, edgecolor="white", linewidth=0.8))
            # White text on dark cells: luminance of the colour as it appears over white
            red, green, blue, alpha = matplotlib.colors.to_rgba(colour)
            red, green, blue = (alpha * value + 1 - alpha for value in (red, green, blue))
            dark = 0.299 * red + 0.587 * green + 0.114 * blue < 0.55
            ax.text(index + 0.5, y + height / 2, text, ha="center", va="center",
                    fontsize=font - (1.5 if label == "Isoform ID" else 0),
                    color="white" if dark else "black")
        y += height
    for index in breaks:   # thick lines between the structure, partner and summary sections
        line_y = row_tops[index] if index < len(row_tops) else grid_h
        ax.plot([-label_w / cell_w, len(columns)], [line_y, line_y], color="black", linewidth=1.2,
                clip_on=False)

    for index, column in enumerate(columns):
        ax.text(index + 0.5, -0.06, f"Isoform {column}\n{data['share'][column]:.1f}% share",
                ha="center", va="bottom", fontsize=font, fontweight="bold")
    fig.suptitle(
        f"{gene}: isoforms (columns) vs the {len(partners)} candidate pair partner gene"
        f"{'s' if len(partners) != 1 else ''} where {gene} is the asymmetric gene",
        y=1 - 0.2 / fig_h, fontsize=10,
    )

    handles = [
        Patch(facecolor=SIGN_COLOURS["S"], label="S: significant, same sign as gene-gene rho"),
        Patch(facecolor=SIGN_COLOURS["O"], label="O: significant, opposite sign"),
        Patch(facecolor=NOT_SIGNIFICANT_COLOUR, label="tested, not significant"),
        Patch(facecolor=NONCODING_COLOUR, label="non-coding (no protein)"),
    ]
    for prefix, label in (("tf", "TF"), ("rbd", "RNA-binding")):
        if prefix in data["info"]:
            handles += [Patch(facecolor=colour, label=f"{label} {level}")
                        for level, colour in CONFIDENCE_COLOURS[prefix].items()]
    fig.legend(handles=handles, loc="upper left", fontsize=font, frameon=False,
               bbox_to_anchor=((label_w + cell_w * len(columns) + 0.25) / fig_w, 1 - top / fig_h))
    fig.text(label_w / fig_w, 0.15 / fig_h,
             "Cells: S / O and the isoform's rho with the partner gene's total (darker = larger |rho|). "
             "Partners sorted by gene-gene rho. Isoforms numbered by mean share (1 = highest).",
             fontsize=font, va="bottom")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")


def write_pair_matrices() -> None:
    """One PNG matrix per gene that is the asymmetric gene of at least one step-4 candidate pair,
    drawn separately for the two analyses:
      6_overall_analysis/Figures/isoform_pair_matrices/DNA_binding/<GENE>.png  genes with TF evidence,
                                                                        with the TF rows
      6_overall_analysis/Figures/isoform_pair_matrices/RNA_binding/<GENE>.png  genes with RNA-binding
                                                                        evidence, with the RNA-binding rows
    (a gene with both kinds of evidence, e.g. RBM5, appears in both).

    Columns = the gene's tested isoforms (numbered by mean share, as everywhere else).
    Top rows = what each isoform encodes: protein (identical proteins share a letter; non-coding),
               TF confidence and DNA-binding domains, or RNA-binding confidence and domains.
    Middle   = one row per silent partner gene of a candidate pair, sorted by gene-gene rho. A cell
               is "S rho" / "O rho" when the isoform's share is significantly correlated with the
               partner's total with the Same / Opposite sign to the gene-gene rho; blank grey =
               tested but not significant.
    Bottom   = % of the gene's pairs where the isoform is significant with the same sign, and with
               the opposite sign.

    Reads the TF and (if present) RNA-binding isoform tables from disk, so it is run at the end of
    both investigate_TFs.py and investigate_RBDs.py and is up to date after whichever ran last."""
    pairs = pd.read_csv(STEP4_CSV / f"promising_candidate_pairs_{STEP4_SETTINGS}.csv")
    key = pd.read_csv(STEP4_CSV / f"isoform_consistency_key_{STEP4_SETTINGS}.csv")
    structure = {}
    gene_sets = {}
    for prefix, confidence, domains in (("tf", "tf_confidence", "tf_domains"),
                                        ("rbd", "rbd_confidence", "rbds")):
        isoform_path = OUTPUT_FOLDER / f"{prefix}_evidence_isoforms.csv"
        if not isoform_path.is_file():
            continue
        isoforms = pd.read_csv(isoform_path, keep_default_na=False)
        structure[prefix] = isoforms.set_index("transcript_id")[
            [confidence, domains, "same_protein_as", "isoform_number"]
        ]
        genes = pd.read_csv(OUTPUT_FOLDER / f"{prefix}_evidence_genes.csv", keep_default_na=False)
        gene_sets[prefix] = set(genes.loc[genes[confidence] != NO_EVIDENCE, "gene_name"])
    for prefix, genes in gene_sets.items():
        folder = MATRIX_FOLDER / MATRIX_SUBFOLDERS[prefix]
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.png"):   # genes may drop out between runs
            old.unlink()
        summary = []
        for gene in sorted(genes & set(pairs["asymmetric_gene"])):
            data = _pair_matrix_data(gene, key, pairs, {prefix: structure[prefix]})
            _draw_pair_matrix(gene, data, folder / f"{gene}.png")
            summary.append(f"{gene} ({len(data['partners'])})")
        print(f"Saved {len(summary)} isoform-pair matrix figures to {folder.relative_to(ROOT_FOLDER)} "
              f"(gene (number of candidate pairs)): {', '.join(summary)}")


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
    print(f"  No TF evidence: {(genes['tf_confidence'] == NO_EVIDENCE).sum()} genes\n")
    write_pair_matrices()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
