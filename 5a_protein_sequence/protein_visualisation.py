"""
Visualise completed InterProScan proteins and annotations along amino-acid coordinates.

Everything is read from the exported InterProScan CSVs in 5a_protein_sequence/CSV
(not the job database): the proteins table gives the FINISHED scans to draw, so
proteins with no annotation hits are still shown, and the matches, signatures and
entries tables give the annotations. Scans finished after the last export are not
shown until you re-export with:
    python 5a_protein_sequence/submitting_to_InterPro.py export

Isoform numbers are worked out here, at plotting time, exactly as in
1_data_processing/.py/isoform_visualisation.py: all of the gene's isoforms ranked by
mean % share of the gene across the 45 adult samples, 1 = highest share. The
isoform_rank stored in the job database (set when the protein was submitted, and
by mean CPM for older submissions) is NOT used, so old and new scans are numbered
the same way as the isoform structure figure and the isoform_consistency tables.

Genes are separated by commas, each optionally followed by the isoform numbers to
draw. A gene with no numbers shows every scanned isoform with mean share >= 1.5%
(the step 3b filter); numbered isoforms are shown whatever their share. One figure
is drawn per gene; with several genes the figures are only saved, not opened. Each
request asks for an optional sub-folder of Figures to save into (blank = Figures).

Usage:
    python 5a_protein_sequence/protein_visualisation.py IRF3
    python 5a_protein_sequence/protein_visualisation.py "EBF1, ELF1, FOXP1, IRF3"
    python 5a_protein_sequence/protein_visualisation.py "EBF1 1, ELF1 1, FOXP1 1 3"
    python 5a_protein_sequence/protein_visualisation.py
The last form prompts for the same text, e.g.  EBF1 1, ELF1 1, FOXP1 1, IRF3 1

Annotation colours (--colour, or asked each request if not given):
    type  type of match: family, domain, homologous superfamily, ... (default)
    tf    TF evidence category 1-6 from 6_overall_analysis/.py/investigate_TFs.py
    rbd   RNA-binding evidence category 1-6 from 6_overall_analysis/.py/investigate_RBDs.py
The 1-6 categories rank how strongly a hit suggests TF activity / RNA binding (1 = most
confident); they are not a confidence in the annotation itself, so every annotation that
is not TF / RNA-binding evidence (disorder, coils, other domains) is grey.
    python 5a_protein_sequence/protein_visualisation.py "MEF2C, SOX5" --colour tf
"""

from __future__ import annotations

import argparse
import functools
import re
import sys
import textwrap
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath


def _find_project_root(script_path: Path) -> Path:
    for candidate in script_path.resolve().parents:
        if (
            (candidate / "Long_Read_Data").is_dir()
            and (candidate / "functions" / "graphs" / "isoform_structure.py").is_file()
        ):
            return candidate
    raise RuntimeError(f"Could not locate project root from {script_path}")


ROOT_FOLDER = _find_project_root(Path(__file__))
for import_folder in (
    ROOT_FOLDER,
    ROOT_FOLDER / "1_data_processing" / ".py",
    ROOT_FOLDER / "5a_protein_sequence",
    ROOT_FOLDER / "6_overall_analysis" / ".py",   # investigate_TFs / investigate_RBDs (--colour)
):
    if str(import_folder) not in sys.path:
        sys.path.insert(0, str(import_folder))

from functions.graphs.isoform_structure import (
    CDS_COLOUR,
    FIGURE_WIDTH_INCHES,
    ROW_HEIGHT_INCHES,
)
from functions.data_loading.expression_data import rank_isoforms_by_share
from isoform_visualisation import find_isoforms, read_abundance, read_gtf
from submitting_to_InterPro import EXPORT_TABLES, read_condensed_export

GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
CSV_FOLDER = ROOT_FOLDER / "5a_protein_sequence" / "CSV"
FIGURES_FOLDER = ROOT_FOLDER / "5a_protein_sequence" / "Figures"

MIN_SHARE_PCT = 1.5   # isoforms shown when a gene is given without isoform numbers
SAVE_FIGURE = True
PROTEIN_BAR_HEIGHT = 0.22
DOMAIN_BAR_HEIGHT = 0.12
DOMAIN_LANE_STEP = 0.45
DOMAIN_LABEL_FONT_SIZE = 5
DOMAIN_LABEL_GAP = 0.08
PROTEIN_ROW_GAP = 0.28
UTR_MARKER_FRACTION = 0.015
PROTEIN_COLOUR = CDS_COLOUR  # red, matching the CDS in the isoform structure plots
# Annotations are coloured by the type of match: the InterPro entry type when the
# signature is integrated, otherwise the signature's own type, with "Region" matches
# split by the method that made them (see _match_type). Fixed colours, none red, so
# they mean the same in every figure and nothing looks like the red protein bar.
MATCH_TYPE_COLOURS = {
    "Family": "#ff7f0e",
    "Domain": "#1f77b4",
    "Homologous superfamily": "#2ca02c",
    "Repeat": "#9467bd",
    "Site": "#8c564b",
    "Disordered region": "#c7c7c7",
    "Coiled coil": "#bcbd22",
    "Signal peptide / transmembrane": "#17becf",
}
OTHER_MATCH_COLOUR = "#777777"   # any type not listed above
SITE_TYPES = {"Conserved_site", "Binding_site", "Active_site", "PTM"}
# --colour tf / rbd: one shade per evidence category, darkest = 1 (most confident)
EVIDENCE_COLOURS = {
    "tf": ["#08306b", "#2171b5", "#4292c6", "#6baed6", "#9ecae1", "#c6dbef"],    # blues
    "rbd": ["#00441b", "#238b45", "#41ab5d", "#74c476", "#a1d99b", "#c7e9c0"],   # greens
}
NO_EVIDENCE_COLOUR = "#d9d9d9"
COLOUR_CHOICES = ("type", "tf", "rbd")
LEGEND_FONT_SIZE = 6


def _safe_gene_token(gene_name: str) -> str:
    token = re.sub(r"[^A-Za-z0-9._-]+", "_", gene_name).strip("._-")
    return token or "gene"


def parse_request(text: str) -> list[tuple[str, set[int] | None]]:
    """"EBF1 1, ELF1, FOXP1 1 3" -> [("EBF1", {1}), ("ELF1", None), ("FOXP1", {1, 3})]."""
    request = []
    for part in text.split(","):
        tokens = part.split()
        if not tokens:
            continue
        gene, numbers = tokens[0], tokens[1:]
        if not all(number.isdigit() for number in numbers):
            raise ValueError(
                f"Could not read {part.strip()!r}: give a gene followed by isoform numbers"
            )
        request.append((gene, {int(number) for number in numbers} or None))
    return request


def _find_annotation_csv(
    gene_name: str,
    entered_gene: str,
    explicit_path: Path | None,
) -> Path | None:
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Annotation CSV not found: {explicit_path}")
        return explicit_path

    candidates = []
    for candidate_gene in (gene_name, entered_gene):
        candidate = CSV_FOLDER / (
            f"interproscan_{_safe_gene_token(candidate_gene)}_matches.csv"
        )
        if candidate not in candidates:
            candidates.append(candidate)
    candidates.append(CSV_FOLDER / "interproscan_all_genes_matches.csv")

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    return None


def _load_exported_proteins(csv_path: Path, gene_name: str) -> pd.DataFrame:
    """One row per transcript of each FINISHED protein of the gene in the export.

    ``csv_path`` may be any of the four exported tables; the proteins table is
    found next to it by name.
    """
    prefix = csv_path.name
    for table in EXPORT_TABLES:
        prefix = prefix.removesuffix(f"_{table}.csv")
    proteins = pd.read_csv(
        csv_path.with_name(f"{prefix}_proteins.csv"), dtype=str, keep_default_na=False
    )
    proteins = proteins[
        (proteins["status"] == "FINISHED")
        & (proteins["gene_name"].str.casefold() == gene_name.casefold())
    ].copy()
    proteins["transcript_id"] = proteins["transcript_ids"].str.split(";")
    proteins["isoform_rank"] = proteins["isoform_ranks"].str.split(";")
    proteins = proteins.explode(["transcript_id", "isoform_rank"])
    proteins["isoform_rank"] = proteins["isoform_rank"].astype(int)
    return proteins[["transcript_id", "isoform_rank", "protein_sequence"]].sort_values(
        ["isoform_rank", "transcript_id"]
    )


def _normalise_protein(sequence: Any) -> str:
    if pd.isna(sequence):
        return ""
    return "".join(str(sequence).split()).upper()


def _optional_int(value: Any) -> int | None:
    if pd.isna(value):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _text(value: Any) -> str:
    return "" if pd.isna(value) else str(value).strip()


def _match_type(row: Any) -> str:
    """Type of a match, for colouring: InterPro entry type if integrated, else the
    signature type; the generic "Region" type is resolved from the method."""
    match_type = _text(row.get("interpro_type")) or _text(row.get("signature_type"))
    database = _text(row.get("database"))
    if match_type in SITE_TYPES or database == "PIRSR":   # PIRSR: site rules
        return "Site"
    if match_type == "Disordered" or database == "MobiDB-lite":
        return "Disordered region"
    if match_type == "Coiled_coil" or database == "COILS":
        return "Coiled coil"
    if database == "Phobius":
        return "Signal peptide / transmembrane"
    if database == "CATH-FunFam":   # functional families within CATH superfamilies
        return "Family"
    return match_type.replace("_", " ") or "Other"


@functools.lru_cache(maxsize=None)
def _evidence_categories(csv_path: Path, colour_by: str) -> tuple[dict, dict]:
    """(database, signature accession) -> best TF / RNA-binding evidence rank, and the
    rank -> (category, confidence) table, classified exactly as in investigate_TFs.py /
    investigate_RBDs.py from the same export's signatures and entries tables."""
    if colour_by == "tf":
        import investigate_TFs as evidence_module
    else:
        import investigate_RBDs as evidence_module
    prefix = csv_path.name
    for table in EXPORT_TABLES:
        prefix = prefix.removesuffix(f"_{table}.csv")
    tables = {
        table: pd.read_csv(csv_path.with_name(f"{prefix}_{table}.csv"))
        for table in ("signatures", "entries")
    }
    evidence = evidence_module.classify_signatures(tables["signatures"], tables["entries"])
    ranks = {
        (row.database, row.signature_accession): int(row.best_rank)
        for row in evidence.itertuples()
    }
    return ranks, evidence_module.CATEGORIES


def _colour_scheme(
    features: list[dict[str, Any]], colour_by: str, csv_path: Path
) -> tuple[str, dict[Any, tuple[str, str]]]:
    """Set feature["colour_key"] on every feature; return the legend title and, in legend
    order, colour_key -> (legend label, colour)."""
    if colour_by == "type":
        for feature in features:
            feature["colour_key"] = feature["match_type"]
        entries = {name: (name, colour) for name, colour in MATCH_TYPE_COLOURS.items()}
        entries.update({
            feature["match_type"]: (feature["match_type"], OTHER_MATCH_COLOUR)
            for feature in features if feature["match_type"] not in entries
        })
        return "Type of match", entries

    ranks, categories = _evidence_categories(csv_path, colour_by)
    for feature in features:
        feature["colour_key"] = ranks.get(
            (feature["database"], feature["signature_accession"]), 0
        )
    label = "TF" if colour_by == "tf" else "RNA-binding"
    entries = {
        rank: (f"{rank}. {name} ({confidence})", EVIDENCE_COLOURS[colour_by][rank - 1])
        for rank, (name, confidence) in categories.items()
    }
    entries[0] = (f"No {label} evidence", NO_EVIDENCE_COLOUR)
    return f"{label} evidence (1 = most confident)", entries


def _feature_rows_by_protein(
    annotations: pd.DataFrame,
) -> dict[str, list[dict[str, Any]]]:
    features_by_protein: dict[str, list[dict[str, Any]]] = {}
    seen_by_protein: dict[str, set[tuple[Any, ...]]] = {}

    for _, row in annotations.iterrows():
        protein = _normalise_protein(row.get("protein_sequence"))
        start = _optional_int(row.get("start"))
        end = _optional_int(row.get("end"))
        if not protein or start is None or end is None or start < 1 or end < start:
            continue

        accession = row.get("interpro_accession")
        if pd.isna(accession) or not str(accession).strip():
            accession = row.get("signature_accession")
        accession_text = "" if pd.isna(accession) else str(accession).strip()

        description = row.get("interpro_description")
        if pd.isna(description) or not str(description).strip():
            description = row.get("signature_description")
        description_text = "" if pd.isna(description) else str(description).strip()

        feature = {
            "start": start,
            "end": end,
            "accession": accession_text or "InterPro match",
            "description": description_text,
            "match_type": _match_type(row),
            "database": _text(row.get("database")),
            "signature_accession": _text(row.get("signature_accession")),
        }
        key = (start, end, feature["accession"], description_text, feature["match_type"])
        seen = seen_by_protein.setdefault(protein, set())
        if key in seen:
            continue
        seen.add(key)
        features_by_protein.setdefault(protein, []).append(feature)

    for features in features_by_protein.values():
        features.sort(key=lambda feature: (feature["start"], feature["end"], feature["accession"]))
    return features_by_protein


def _build_protein_groups(
    scan_mappings: pd.DataFrame,
    transcripts: dict[str, dict[str, Any]],
    features_by_protein: dict[str, list[dict[str, Any]]],
    isoform_numbers: dict[str, int],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """isoform_numbers: transcript ID -> isoform number (mean-share rank, as in the isoform
    visualisation). Used instead of the isoform_rank stored in the job database."""
    proteins: dict[str, dict[str, Any]] = {}
    rank_by_transcript: dict[str, int] = {}
    missing_structures = []
    missing_numbers = []

    for row in scan_mappings.itertuples(index=False):
        transcript_id = str(row.transcript_id)
        if transcript_id not in transcripts or not transcripts[transcript_id]["cds"]:
            missing_structures.append(transcript_id)
            continue
        if transcript_id not in isoform_numbers:
            missing_numbers.append(transcript_id)
            continue

        protein = _normalise_protein(row.protein_sequence)
        if not protein:
            raise ValueError(
                f"Finished InterProScan mapping for {transcript_id!r} has no protein sequence"
            )
        rank = isoform_numbers[transcript_id]
        rank_by_transcript[transcript_id] = rank
        group = proteins.setdefault(
            protein,
            {
                "sequence": protein,
                "transcripts": [],
                "first_rank": rank,
                "features": features_by_protein.get(protein, []),
            },
        )
        if transcript_id not in group["transcripts"]:
            group["transcripts"].append(transcript_id)
        group["first_rank"] = min(group["first_rank"], rank)

    if missing_structures:
        examples = ", ".join(dict.fromkeys(missing_structures[:5]))
        print(
            f"Note: {len(missing_structures)} completed scan mapping(s) have no "
            f"coding structure in the current GTF and will be omitted; examples: {examples}"
        )
    if missing_numbers:
        examples = ", ".join(dict.fromkeys(missing_numbers[:5]))
        print(
            f"Note: {len(missing_numbers)} completed scan mapping(s) are not isoforms of "
            f"this gene in the current GTF and will be omitted; examples: {examples}"
        )

    groups = list(proteins.values())
    for group in groups:
        group["transcripts"].sort(
            key=lambda transcript_id: (
                rank_by_transcript[transcript_id],
                transcript_id,
            )
        )
    groups.sort(key=lambda group: group["first_rank"])
    return groups, rank_by_transcript


def _terminal_utr_lengths(info: dict[str, Any]) -> tuple[int, int]:
    """Return UTR lengths only within the exons containing the first/last CDS bases."""
    strand = info["strand"]
    cds = sorted(info["cds"], reverse=strand == "-")
    if not cds:
        return 0, 0

    exons = sorted(info["exons"], reverse=strand == "-")
    first_cds_start, first_cds_end = cds[0]
    last_cds_start, last_cds_end = cds[-1]
    five_prime_length = 0
    three_prime_length = 0

    for exon_start, exon_end in exons:
        if exon_start <= first_cds_start <= exon_end and exon_start <= first_cds_end <= exon_end:
            if strand == "-":
                five_prime_length = exon_end - first_cds_end
            else:
                five_prime_length = first_cds_start - exon_start
            break

    for exon_start, exon_end in exons:
        if exon_start <= last_cds_start <= exon_end and exon_start <= last_cds_end <= exon_end:
            if strand == "-":
                three_prime_length = last_cds_start - exon_start
            else:
                three_prime_length = exon_end - last_cds_end
            break

    return max(five_prime_length, 0), max(three_prime_length, 0)


def _annotation_label(feature: dict[str, Any]) -> str:
    return " ".join(feature["description"].split()) or feature["accession"]


def _assign_annotation_lanes(
    features: list[dict[str, Any]],
    amino_acids_per_inch: float,
) -> tuple[list[dict[str, Any]], int]:
    """Assign the minimum number of lanes needed for intervals and their labels."""
    positioned = []
    for feature in features:
        label = _annotation_label(feature)
        label_width = (
            TextPath((0, 0), label, size=DOMAIN_LABEL_FONT_SIZE)
            .get_extents()
            .width
            / 72
            * amino_acids_per_inch
        )
        start = feature["start"] - 1
        end = feature["end"]
        midpoint = (start + end) / 2
        positioned.append(
            {
                **feature,
                "label": label,
                "lane_start": min(start, midpoint - label_width / 2),
                "lane_end": max(end, midpoint + label_width / 2),
            }
        )

    positioned.sort(key=lambda feature: (feature["lane_start"], feature["lane_end"]))
    lane_ends: list[float] = []
    for feature in positioned:
        for lane, lane_end in enumerate(lane_ends):
            if lane_end < feature["lane_start"]:
                feature["lane"] = lane
                lane_ends[lane] = feature["lane_end"]
                break
        else:
            feature["lane"] = len(lane_ends)
            lane_ends.append(feature["lane_end"])
    return positioned, len(lane_ends)


def _draw_protein_plot(
    gene_name: str,
    gene_id: str,
    groups: list[dict[str, Any]],
    transcripts: dict[str, dict[str, Any]],
    rank_by_transcript: dict[str, int],
    show: bool = True,
    file_suffix: str = "",
    output_folder: Path = FIGURES_FOLDER,
    legend_title: str = "Type of match",
    colour_entries: dict[Any, tuple[str, str]] | None = None,
):
    """colour_entries: feature["colour_key"] -> (legend label, colour), in legend order."""
    coding_groups = [group for group in groups if not group.get("noncoding")]
    n_coding = sum(len(group["transcripts"]) for group in coding_groups)
    n_noncoding = sum(len(group["transcripts"]) for group in groups if group.get("noncoding"))
    labels = []
    for group in groups:
        members = ", ".join(
            f"{rank_by_transcript[transcript_id]} ({transcript_id})"
            for transcript_id in group["transcripts"]
        )
        labels.append(textwrap.fill(f"Isoforms: {members}", width=48))
    label_font_size = 6
    longest_line = max(
        (
            line
            for label in labels
            for line in label.splitlines()
        ),
        key=lambda line: TextPath((0, 0), line, size=label_font_size).get_extents().width,
    )
    left_inches = (
        TextPath((0, 0), longest_line, size=label_font_size).get_extents().width / 72
        + 0.45
    )

    max_protein_length = max(len(group["sequence"]) for group in coding_groups)
    utr_marker_width = max(1.0, max_protein_length * UTR_MARKER_FRACTION)
    # Match types in this figure, in the fixed legend order; the legend sits in its own
    # column to the right of the plot, so it never covers a protein or annotation
    used = {feature["colour_key"] for group in groups for feature in group["features"]}
    match_types = [key for key in colour_entries if key in used]
    legend_inches = (
        max(
            (
                TextPath((0, 0), name or "Unknown", size=LEGEND_FONT_SIZE).get_extents().width
                for name in [*(colour_entries[key][0] for key in match_types), legend_title]
            ),
            default=0.0,
        ) / 72 + 0.45
        if match_types else 0.0
    )
    plot_width_inches = max(FIGURE_WIDTH_INCHES - left_inches - 0.6 - legend_inches, 1.0)
    max_label_width = max(
        (
            TextPath(
                (0, 0),
                _annotation_label(feature),
                size=DOMAIN_LABEL_FONT_SIZE,
            ).get_extents().width
            for group in groups
            for feature in group["features"]
        ),
        default=0.0,
    )
    initial_units_per_inch = (
        max_protein_length + 2 * utr_marker_width
    ) / plot_width_inches
    plot_padding = max(
        2.0,
        max_label_width / 72 * initial_units_per_inch / 2 + 1,
    )
    x_min = -utr_marker_width - plot_padding
    x_max = max_protein_length + utr_marker_width + plot_padding
    amino_acids_per_inch = (x_max - x_min) / plot_width_inches

    total_y_units = 0.0
    for group in groups:
        group["features"], group["lane_count"] = _assign_annotation_lanes(
            group["features"], amino_acids_per_inch
        )
        group["protein_y"] = (
            total_y_units
            + group["lane_count"] * DOMAIN_LANE_STEP
            + DOMAIN_LABEL_GAP
            + PROTEIN_BAR_HEIGHT / 2
        )
        total_y_units = (
            group["protein_y"]
            + PROTEIN_BAR_HEIGHT / 2
            + PROTEIN_ROW_GAP
        )

    figure_height = max(
        3.2,
        1.4 + ROW_HEIGHT_INCHES * total_y_units,
        1.4 + 0.13 * (len(match_types) + 1),   # room for the match-type legend
    )
    figsize = (FIGURE_WIDTH_INCHES, figure_height)
    if show:
        fig = plt.figure(figsize=figsize)
    else:
        # Not shown: a plain Agg figure, so no window (Tk) is ever created for it
        fig = Figure(figsize=figsize)
        FigureCanvasAgg(fig)
    ax = fig.add_axes(
        [
            left_inches / FIGURE_WIDTH_INCHES,
            0.55 / figure_height,
            plot_width_inches / FIGURE_WIDTH_INCHES,
            (figure_height - 1.2) / figure_height,
        ]
    )
    half_bar_height = PROTEIN_BAR_HEIGHT / 2

    for group in groups:
        protein_y = group["protein_y"]
        if group.get("noncoding"):
            # All of the selected non-coding isoforms share one row, with text in place of a protein
            ax.text(0, protein_y, "non-coding", ha="left", va="center", fontsize=7,
                    style="italic", color="#555555")
            continue
        protein_length = len(group["sequence"])
        representative = group["transcripts"][0]
        five_prime_utr, three_prime_utr = _terminal_utr_lengths(
            transcripts[representative]
        )
        ax.add_patch(
            Rectangle(
                (0, protein_y - half_bar_height),
                protein_length,
                PROTEIN_BAR_HEIGHT,
                facecolor=PROTEIN_COLOUR,
                edgecolor="#333333",
                linewidth=0.5,
                zorder=2,
            )
        )
        if five_prime_utr:
            ax.add_patch(
                Rectangle(
                    (-utr_marker_width, protein_y - half_bar_height),
                    utr_marker_width,
                    PROTEIN_BAR_HEIGHT,
                    facecolor="#d3d3d3",
                    edgecolor="#555555",
                    hatch="///",
                    linewidth=0.4,
                    zorder=2,
                )
            )
        if three_prime_utr:
            ax.add_patch(
                Rectangle(
                    (protein_length, protein_y - half_bar_height),
                    utr_marker_width,
                    PROTEIN_BAR_HEIGHT,
                    facecolor="#d3d3d3",
                    edgecolor="#555555",
                    hatch="///",
                    linewidth=0.4,
                    zorder=2,
                )
            )
        for feature in group["features"]:
            color = colour_entries[feature["colour_key"]][1]
            domain_y = (
                protein_y
                - half_bar_height
                - DOMAIN_LABEL_GAP
                - (feature["lane"] + 0.5) * DOMAIN_LANE_STEP
            )
            domain_start = feature["start"] - 1
            domain_end = feature["end"]
            ax.add_patch(
                Rectangle(
                    (domain_start, domain_y - DOMAIN_BAR_HEIGHT / 2),
                    domain_end - domain_start,
                    DOMAIN_BAR_HEIGHT,
                    facecolor=color,
                    edgecolor="#222222",
                    linewidth=0.4,
                    zorder=3,
                )
            )
            ax.text(
                (domain_start + domain_end) / 2,
                domain_y - DOMAIN_BAR_HEIGHT / 2 - 0.01,
                feature["label"],
                ha="center",
                va="bottom",
                fontsize=DOMAIN_LABEL_FONT_SIZE,
                clip_on=False,
                zorder=4,
            )

    max_length = max_protein_length
    tick_positions = sorted({round(max_length * fraction / 4) for fraction in range(5)})
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([f"{position:,}" for position in tick_positions], fontsize=7)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(total_y_units + 0.1, -0.1)
    ax.set_yticks([group["protein_y"] for group in groups])
    ax.set_yticklabels(labels, fontsize=label_font_size)
    ax.set_xlabel("Amino-acid position (CDS to scale)")
    ax.grid(axis="x", color="#e5e5e5", linestyle=":", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0)

    title = fig.suptitle(
        f"{gene_name} ({gene_id}) - {n_coding} scanned coding isoforms, "
        f"{len(coding_groups)} unique proteins"
        + (f", {n_noncoding} non-coding isoform{'s' if n_noncoding > 1 else ''}" if n_noncoding else "")
        + "\nFINISHED scans only; zero-hit sequences are included",
        va="top",
        fontsize=11,
    )
    title.set_y(0.98)

    legend_handles = [
        Patch(facecolor=PROTEIN_COLOUR, edgecolor="#333333", label="Protein sequence"),
        Patch(
            facecolor="#d3d3d3",
            edgecolor="#555555",
            hatch="///",
            label="5' UTR fragment (left marker)",
        ),
        Patch(
            facecolor="#d3d3d3",
            edgecolor="#555555",
            hatch="///",
            label="3' UTR fragment (right marker)",
        ),
        Patch(
            facecolor="#777777",
            edgecolor="#222222",
            label="Annotation (label above;\ncolour = "
            + ("type of match" if legend_title == "Type of match" else legend_title.split(" (")[0])
            + ")",
        ),
    ]
    structure_legend = fig.legend(
        handles=legend_handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.99),
        fontsize=LEGEND_FONT_SIZE,
        frameon=False,
    )
    if match_types:
        # Top right, beside the plot (in the column reserved by legend_inches) and below
        # the key above, so it covers neither the proteins nor the other key
        axes_box = ax.get_position()
        structure_box = structure_legend.get_window_extent(
            fig.canvas.get_renderer()
        ).transformed(fig.transFigure.inverted())
        legend_top = min(axes_box.y1, structure_box.y0 - 0.05 / figure_height)
        fig.legend(
            handles=[
                Patch(
                    facecolor=colour_entries[key][1],
                    edgecolor="#222222",
                    linewidth=0.4,
                    label=colour_entries[key][0],
                )
                for key in match_types
            ],
            title=legend_title,
            title_fontsize=LEGEND_FONT_SIZE + 0.5,
            loc="upper left",
            bbox_to_anchor=(axes_box.x1 + 0.15 / FIGURE_WIDTH_INCHES, legend_top),
            fontsize=LEGEND_FONT_SIZE,
            frameon=False,
            alignment="left",
        )

    if SAVE_FIGURE:
        output_folder.mkdir(parents=True, exist_ok=True)
        output = output_folder / f"{_safe_gene_token(gene_name)}{file_suffix}_proteins.png"
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(f"Saved figure: {output}")
    if show:
        plt.show()
    return fig


def plot_gene(
    gene: str,
    transcripts: dict[str, dict[str, Any]],
    isoforms: set[int] | None = None,
    annotation_csv: Path | None = None,
    *,
    mean_share: pd.Series | None = None,
    show: bool = True,
    output_folder: Path = FIGURES_FOLDER,
    colour_by: str = "type",
):
    """isoforms: isoform numbers to draw; None = every isoform with mean share >= MIN_SHARE_PCT."""
    matching_transcripts = find_isoforms(gene, transcripts)
    if not matching_transcripts:
        print(f"No isoforms found for '{gene}' - check the gene name / ID")
        return None

    # Number ALL of the gene's isoforms by mean % share, exactly as the isoform visualisation
    # does (same GTF order, same shared ranking function), so the numbers match that figure
    if mean_share is None:
        _, mean_share = read_abundance(transcripts)
    if mean_share is None:
        raise FileNotFoundError("Expression matrix not found - cannot number isoforms by share")
    isoform_numbers = {
        transcript_id: number
        for number, transcript_id in enumerate(
            rank_isoforms_by_share(matching_transcripts, mean_share), start=1
        )
    }

    if isoforms is None:
        wanted = {t for t in matching_transcripts if mean_share.get(t, 0) >= MIN_SHARE_PCT}
    else:
        unknown = sorted(isoforms - set(isoform_numbers.values()))
        if unknown:
            print(f"Note: {gene} has {len(isoform_numbers)} isoforms; ignoring {unknown}")
        wanted = {t for t, number in isoform_numbers.items() if number in isoforms}

    gene_name = transcripts[matching_transcripts[0]]["gene_name"] or gene
    gene_id = transcripts[matching_transcripts[0]]["gene_id"]
    noncoding = sorted(
        (t for t in wanted if not transcripts[t]["cds"]), key=isoform_numbers.get
    )
    if len(noncoding) == len(wanted):
        print(f"{gene_name}: No coding transcripts among the selected isoforms - nothing drawn.")
        return None
    no_interpro = (
        f"{gene_name}: No InterPro data for its {len(wanted) - len(noncoding)} selected coding "
        "isoform(s) (not submitted, not finished, or not yet exported) - nothing drawn."
    )
    csv_path = _find_annotation_csv(gene_name, gene, annotation_csv)
    if csv_path is None:
        print(no_interpro)
        print(
            f"  (no exported InterProScan CSVs in {CSV_FOLDER}; export them with "
            "python 5a_protein_sequence/submitting_to_InterPro.py export)"
        )
        return None
    scan_mappings = _load_exported_proteins(csv_path, gene_name)
    if scan_mappings.empty:
        print(no_interpro)
        return None

    annotations = read_condensed_export(csv_path)
    required_columns = {"transcript_id", "protein_sequence", "start", "end"}
    missing_columns = required_columns - set(annotations.columns)
    if missing_columns:
        raise ValueError(
            f"Annotation data is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    mapped_transcripts = set(scan_mappings["transcript_id"].astype(str))
    annotations = annotations[
        annotations["transcript_id"].astype(str).isin(mapped_transcripts)
    ]
    features_by_protein = _feature_rows_by_protein(annotations)

    scan_mappings = scan_mappings[
        scan_mappings["transcript_id"].astype(str).isin(set(transcripts))
    ]
    selected = scan_mappings["transcript_id"].astype(str).isin(wanted)
    if isoforms is not None:
        found = {isoform_numbers[t] for t in scan_mappings.loc[selected, "transcript_id"]}
        not_scanned = sorted(
            (isoforms & set(isoform_numbers.values()))
            - found
            - {isoform_numbers[t] for t in noncoding}
        )
        if not_scanned:
            print(
                f"Note: {gene_name} coding isoform(s) {not_scanned} have no FINISHED scan "
                "(not submitted, or not yet exported)"
            )
    scan_mappings = scan_mappings[selected]
    groups, rank_by_transcript = _build_protein_groups(
        scan_mappings,
        transcripts,
        features_by_protein,
        isoform_numbers,
    )
    if not groups:
        print(no_interpro)
        return None
    if noncoding:
        groups.append({
            "sequence": "",
            "transcripts": noncoding,
            "first_rank": isoform_numbers[noncoding[0]],
            "features": [],
            "noncoding": True,
        })
        rank_by_transcript.update({t: isoform_numbers[t] for t in noncoding})
        groups.sort(key=lambda group: group["first_rank"])

    legend_title, colour_entries = _colour_scheme(
        [feature for group in groups for feature in group["features"]], colour_by, csv_path
    )
    file_suffix = (
        "" if isoforms is None else "_isoforms_" + "_".join(map(str, sorted(isoforms)))
    ) + ("" if colour_by == "type" else f"_{colour_by}_evidence")
    return _draw_protein_plot(
        gene_name, gene_id, groups, transcripts, rank_by_transcript,
        show=show, file_suffix=file_suffix, output_folder=output_folder,
        legend_title=legend_title, colour_entries=colour_entries,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Visualise unique proteins and InterPro annotations for genes."
    )
    parser.add_argument(
        "request",
        nargs="*",
        help=(
            "Comma-separated genes, each optionally followed by isoform numbers, "
            'e.g. "EBF1 1, ELF1, FOXP1 1 3". No numbers = isoforms with share >= 1.5%%.'
        ),
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help=(
            "Any one of an export's four CSVs (proteins/matches/signatures/entries); "
            "default: the gene's own export, else interproscan_all_genes_*.csv in CSV/."
        ),
    )
    parser.add_argument(
        "--colour",
        choices=COLOUR_CHOICES,
        help="Colour annotations by type of match, TF evidence 1-6 or RNA-binding evidence "
        "1-6 (default: asked for each request).",
    )
    args = parser.parse_args(argv)

    print("Reading GTF and expression matrix...")
    transcripts = read_gtf(GTF_PATH)
    _, mean_share = read_abundance(transcripts)   # read once, used to number isoforms

    def plot_request(text: str) -> None:
        try:
            request = parse_request(text)
        except ValueError as error:
            print(error)
            return
        if not request:
            return
        sub_folder = input(
            f"Sub-folder of {FIGURES_FOLDER.name}/ to save in (blank = {FIGURES_FOLDER.name}/): "
        ).strip().strip("/\\")
        output_folder = FIGURES_FOLDER / sub_folder if sub_folder else FIGURES_FOLDER
        if sub_folder and not output_folder.is_dir():
            print(f"Creating {output_folder}")
        colour_by = args.colour
        while colour_by is None:
            answer = input(
                "Colour annotations by type / tf / rbd evidence (blank = type): "
            ).strip().casefold() or "type"
            colour_by = answer if answer in COLOUR_CHOICES else None
        # Only a single gene opens a figure window; several are just saved
        show = len(request) == 1
        for gene, isoforms in request:
            plot_gene(
                gene, transcripts, isoforms, args.csv,
                mean_share=mean_share, show=show, output_folder=output_folder,
                colour_by=colour_by,
            )

    if args.request:
        plot_request(" ".join(args.request))
        return 0

    while True:
        text = input("Genes, e.g. 'EBF1 1, ELF1, FOXP1 1 3' (blank to quit): ").strip()
        if not text:
            break
        plot_request(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
