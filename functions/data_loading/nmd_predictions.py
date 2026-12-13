"""Reading the NMD predictions made by 1_data_processing/.py/Identify_NMD_targets.py, for the figures."""

import math
from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]
NMD_PREDICTIONS_PATH = ROOT_FOLDER / "1_data_processing" / "CSV" / "nmd_predictions_all_isoforms.tsv"

# Short verdicts for figure labels, one per NMDetective-B leaf
SHORT_VERDICTS = {
    "last_exon": "NMD-escape: last exon",
    "50nt_rule": "NMD-escape: 50-nt rule",
    "start_proximal": "NMD-escape: start-proximal",
    "long_exon": "NMD-reduced: long exon",
    "trigger": "NMD-triggering",
}


def load_nmd_predictions(path=NMD_PREDICTIONS_PATH):
    """The all-isoform NMD table indexed by transcript_id, or None (with a note) if it has not
    been made yet - figures are then drawn without NMD labels."""
    path = Path(path)
    if not path.is_file():
        print(f"Note: {path.name} not found - no NMD verdicts on the figure. Make it with\n"
              "    python 1_data_processing/.py/Identify_NMD_targets.py")
        return None
    return pd.read_csv(path, sep="\t", index_col="transcript_id")


def nmd_label(nmd, transcript_id):
    """Short NMD verdict + score for one isoform, e.g. "NMD-triggering, score 0.65"
    ("" if there is no table or the isoform is not in it). The score is left out while the
    NMDetective-B leaf scores are not filled in (NaN)."""
    if nmd is None or transcript_id not in nmd.index:
        return ""
    row = nmd.loc[transcript_id]
    rule = row["NMDetective_B_rule"]
    if not isinstance(rule, str):                       # NaN = not assessed
        return f"NMD n/a: {str(row['nmd_na_reason']).split(' (')[0]}"
    label = SHORT_VERDICTS.get(rule, rule)
    score = row["NMDetective_B_score"]
    if not (isinstance(score, float) and math.isnan(score)):
        label += f", score {score:.2f}"
    return label
