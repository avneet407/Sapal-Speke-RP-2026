"""
List the silent partners of an asymmetric gene: the genes our method predicts it regulates.

Reads the candidate pairs table from promising_candidates.py. In each candidate pair, the
asymmetric gene has some isoform shares that track the partner gene's total, and the silent
gene has none that track the asymmetric gene's total. The method reads this as
asymmetric gene -> silent gene (a prediction, not proof of regulation).

When run, it asks for a gene name (any capitalisation) and prints its silent partners,
strongest first (smallest isoform adjusted p-value). If the gene is never the asymmetric gene,
it says so, and lists the pairs where it is the silent gene instead. Blank name to quit.

Run with:
    python 4_identifying_candidates/.py/silent_partners.py
"""

from pathlib import Path

import pandas as pd

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder


# --- Settings ---------------------------------------------------------------
INPUT_FILE = None
# None selects the latest candidate pairs table from promising_candidates.py.

CSV_FOLDER = ROOT_FOLDER / "4_identifying_candidates" / "CSV"
SHOW_COLUMNS = {
    "gene_gene_rho": "gene rho",
    "asymmetric_isoforms_significant": "sig isoforms",
    "asymmetric_isoforms_tested": "tested",
    "min_isoform_adjusted_p": "min adj p",
}


def find_input_file():
    """Return an explicitly configured input or the latest candidate pairs table."""
    if INPUT_FILE is not None:
        path = Path(INPUT_FILE)
        if not path.is_absolute():
            path = ROOT_FOLDER / path
        if not path.is_file():
            raise FileNotFoundError(f"Configured candidate pairs CSV does not exist: {path}")
        return path

    candidates = list(CSV_FOLDER.glob("promising_candidate_pairs_*.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"No candidate pairs table found in {CSV_FOLDER}. Run promising_candidates.py first."
        )
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def print_partners(pairs, gene):
    """Print the silent partners of gene, or where it appears as a silent gene instead."""
    as_asymmetric = pairs.loc[pairs["asymmetric_gene"].str.casefold() == gene.casefold()]
    if not as_asymmetric.empty:
        name = as_asymmetric["asymmetric_gene"].iloc[0]
        table = (
            as_asymmetric.sort_values("min_isoform_adjusted_p", kind="stable")
            .set_index("silent_gene")[list(SHOW_COLUMNS)]
            .rename(columns=SHOW_COLUMNS)
            .rename_axis(f"silent partners of {name}")
        )
        print(f"\n{name} is the asymmetric gene in {len(table)} candidate pairs "
              f"(predicted: {name} -> each gene below):")
        print(table.to_string(formatters={"gene rho": "{:.2f}".format, "min adj p": "{:.2g}".format}))
        return

    as_silent = pairs.loc[pairs["silent_gene"].str.casefold() == gene.casefold(), "asymmetric_gene"]
    if not as_silent.empty:
        print(f"\n{gene.upper()} is never the asymmetric gene. It is the silent gene in "
              f"{len(as_silent)} pairs, i.e. predicted to be regulated by: {', '.join(sorted(as_silent))}")
    else:
        print(f"\n{gene!r} is not in any candidate pair.")


def main():
    input_path = find_input_file()
    pairs = pd.read_csv(input_path)
    print(f"Reading: {input_path}")
    print(f"{pairs['asymmetric_gene'].nunique()} asymmetric genes in {len(pairs):,} candidate pairs.")

    while True:
        gene = input("\nAsymmetric gene name (blank to quit): ").strip()
        if not gene:
            break
        print_partners(pairs, gene)


if __name__ == "__main__":
    main()
