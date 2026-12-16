"""
Infer an isoform-level gene regulatory network (GRN) with GENIE3.

GENIE3 (Huynh-Thu et al. 2010, PLoS ONE 5:e12776) treats network inference as one regression
problem per target: each target's expression is predicted from the expression of all candidate
regulators with a random forest, and the importance of each regulator in that forest is the score
of the edge regulator -> target. Edges from all targets are then ranked together.

Here the nodes are isoforms, not genes:
  - targets    = every isoform that passes the same filters as step 3a (gene CPM > MIN_CPM in at
                 least MIN_FRACTION_SAMPLES of the adult samples, isoform mean share >= MIN_SHARE)
  - regulators = isoforms with High/Medium transcription-factor (DNA-binding) or RNA-binding evidence
                 from step 6 (6_overall_analysis/.py/investigate_TFs.py and investigate_RBDs.py),
                 or every kept isoform if REGULATORS = "all"
  - isoforms of the target's own gene are never used as its regulators: they share the gene's
    transcription, so they would predict the target trivially.

Expression is log2(CPM + 1) in the 45 adult samples. If REMOVE_REGION_EFFECT is True, each
isoform's mean is subtracted within each brain region first, so edges are not just "both isoforms
are higher in caudate". Each target is scaled to unit variance, as in the original GENIE3, so the
importances of different targets can be compared and ranked together.

The edge scores are importances, not p-values: use them to rank edges, not to call any one of them
significant. With 45 samples the ranking of weak edges is noisy; change RANDOM_SEED and re-run to
see which top edges are stable.

Outputs (8_isoform_grn/CSV, tagged with the settings):
  isoform_grn_edges_<tag>.csv        top TOP_EDGES regulator-isoform -> target-isoform edges, ranked
  isoform_grn_gene_edges_<tag>.csv   the same edges summed up to regulator-gene -> target-gene pairs
  isoform_grn_regulators_<tag>.csv   one row per regulator isoform: total importance, out-degree

Needs scikit-learn (pip install scikit-learn).

Run with:
    python 8_isoform_grn/.py/isoform_grn_genie3.py
"""

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

ROOT_FOLDER = Path(__file__).resolve().parents[2]   # the Sapal-Speke-RP-2026 folder
sys.path.insert(0, str(ROOT_FOLDER))                # so "from functions..." works from any folder

from functions.data_loading.expression_data import load_matrix, read_isoform_genes, region_of


# --- Settings (change these, not the code below) ---------------------------
MIN_CPM = 1                  # gene filter, same as step 3a
MIN_FRACTION_SAMPLES = 0.8   # gene filter, same as step 3a
MIN_SHARE = 0.015            # isoform filter (fraction of its gene), same as step 3a

REGULATORS = "tf_rbp"        # "tf", "rbp", "tf_rbp" (either) or "all" (every kept isoform)
REGULATOR_CONFIDENCE = ("High", "Medium")
REMOVE_REGION_EFFECT = True  # centre each isoform within each brain region before fitting

TREE_METHOD = "RF"           # "RF" (random forest, GENIE3 default) or "ET" (extra trees)
MAX_FEATURES = "sqrt"        # regulators tried at each split; "sqrt" is the GENIE3 default
N_TREES = 1000
RANDOM_SEED = 0
N_JOBS = -1                  # CPU cores to use; -1 = all
TOP_EDGES = 100_000          # edges written out (all targets x regulators is millions)

MATRIX_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms_matrix.tsv"
GTF_PATH = ROOT_FOLDER / "Long_Read_Data" / "expressed_isoforms.gtf"
EVIDENCE_FOLDER = ROOT_FOLDER / "6_overall_analysis" / "CSV"
CSV_FOLDER = ROOT_FOLDER / "8_isoform_grn" / "CSV"


def filtered_isoform_expression():
    """Adult isoform CPM for the isoforms that pass the step-3a gene and share filters,
    and the isoform -> gene-name Series for them."""
    expression = load_matrix(MATRIX_PATH)
    expression = expression[[sample for sample in expression.columns if "_Fetal_" not in sample]]

    isoform_gene = read_isoform_genes(GTF_PATH)[expression.index]
    gene_cpm = expression.groupby(isoform_gene, sort=False).sum()
    kept_genes = gene_cpm.index[(gene_cpm > MIN_CPM).mean(axis=1) >= MIN_FRACTION_SAMPLES]

    kept = expression.loc[isoform_gene.isin(kept_genes)]
    own_gene_cpm = gene_cpm.loc[isoform_gene[kept.index]].set_axis(kept.index)
    mean_share = kept.div(own_gene_cpm.where(own_gene_cpm > 0)).mean(axis=1)
    kept = kept.loc[mean_share >= MIN_SHARE]
    return kept, isoform_gene[kept.index]


def regulator_isoforms(candidates):
    """Isoforms (from `candidates`) allowed to act as regulators, with the kind of evidence."""
    if REGULATORS == "all":
        return pd.Series("any", index=candidates)

    kinds = {}
    sources = {"tf": ("tf_evidence_isoforms.csv", "tf_confidence"),
               "rbp": ("rbd_evidence_isoforms.csv", "rbd_confidence")}
    wanted = {"tf": ["tf"], "rbp": ["rbp"], "tf_rbp": ["tf", "rbp"]}.get(REGULATORS)
    if wanted is None:
        raise ValueError('REGULATORS must be "tf", "rbp", "tf_rbp" or "all".')
    for kind in wanted:
        file_name, confidence_column = sources[kind]
        path = EVIDENCE_FOLDER / file_name
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: run 6_overall_analysis/.py/investigate_TFs.py "
                                    "and investigate_RBDs.py first, or set REGULATORS = \"all\".")
        evidence = pd.read_csv(path)
        for isoform in evidence.loc[evidence[confidence_column].isin(REGULATOR_CONFIDENCE), "transcript_id"]:
            already_tf = isoform in kinds   # TF evidence is read first, so a repeat means TF and RBP
            kinds[isoform] = "TF+RBP" if already_tf else kind.upper()

    kinds = pd.Series(kinds, dtype=str)
    return kinds[kinds.index.isin(candidates)]


def prepare_matrix(cpm):
    """log2(CPM + 1), optionally centred within region; samples x isoforms."""
    values = np.log2(cpm.T + 1)
    if REMOVE_REGION_EFFECT:
        regions = values.index.map(region_of)
        values = values - values.groupby(regions).transform("mean")
    return values


def fit_one_target(target_values, regulator_values, regulator_columns, seed):
    """GENIE3 for one target: unnormalised mean impurity decrease of each allowed regulator.
    Returns an array the length of `regulator_columns` (as indices into regulator_values)."""
    model_class = RandomForestRegressor if TREE_METHOD == "RF" else ExtraTreesRegressor
    model = model_class(n_estimators=N_TREES, max_features=MAX_FEATURES, random_state=seed, n_jobs=1)
    model.fit(regulator_values[:, regulator_columns], target_values)
    # sklearn's feature_importances_ is normalised to sum to 1 per target; GENIE3 keeps the raw
    # (variance-scaled) importances so a target that the regulators explain well contributes more.
    importances = np.mean(
        [tree.tree_.compute_feature_importances(normalize=False) for tree in model.estimators_], axis=0
    )
    return importances


def main():
    if TREE_METHOD not in ("RF", "ET"):
        raise ValueError('TREE_METHOD must be "RF" or "ET".')

    cpm, isoform_gene = filtered_isoform_expression()
    regulator_kind = regulator_isoforms(cpm.index)
    values = prepare_matrix(cpm)

    # Drop isoforms that do not vary (nothing to predict, or useless as a regulator)
    values = values.loc[:, values.std(axis=0) > 0]
    regulator_kind = regulator_kind[regulator_kind.index.isin(values.columns)]
    if regulator_kind.empty:
        raise ValueError("No regulator isoforms remain after filtering.")

    targets = values.columns
    regulators = regulator_kind.index
    target_matrix = ((values - values.mean()) / values.std()).to_numpy()   # unit variance per target
    regulator_matrix = values[regulators].to_numpy()
    regulator_genes = isoform_gene[regulators].to_numpy()
    print(f"{len(values)} adult samples, {len(targets):,} target isoforms "
          f"({isoform_gene[targets].nunique()} genes), {len(regulators):,} regulator isoforms "
          f"({isoform_gene[regulators].nunique()} genes); {N_TREES} trees per target.", flush=True)

    # Regulators allowed for each target: all except isoforms of the target's own gene
    allowed = [np.flatnonzero(regulator_genes != isoform_gene[target]) for target in targets]

    started = time.monotonic()
    importances = Parallel(n_jobs=N_JOBS, verbose=5)(
        delayed(fit_one_target)(target_matrix[:, i], regulator_matrix, allowed[i], RANDOM_SEED + i)
        for i in range(len(targets))
    )
    print(f"Fitted {len(targets):,} forests in {time.monotonic() - started:.0f}s.", flush=True)

    # Collect every (regulator, target) score, then keep the top TOP_EDGES
    target_index = np.concatenate([np.full(len(cols), i) for i, cols in enumerate(allowed)])
    regulator_index = np.concatenate(allowed)
    scores = np.concatenate(importances)
    order = np.argsort(-scores, kind="stable")[:TOP_EDGES]

    regulator_ids, target_ids = regulators[regulator_index[order]], targets[target_index[order]]
    edges = pd.DataFrame({
        "rank": np.arange(1, len(order) + 1),
        "regulator_isoform": regulator_ids,
        "regulator_gene": isoform_gene[regulator_ids].to_numpy(),
        "regulator_evidence": regulator_kind[regulator_ids].to_numpy(),
        "target_isoform": target_ids,
        "target_gene": isoform_gene[target_ids].to_numpy(),
        "importance": scores[order],
    })

    gene_edges = (edges.groupby(["regulator_gene", "target_gene"], sort=False)
                  .agg(total_importance=("importance", "sum"), max_importance=("importance", "max"),
                       n_isoform_edges=("importance", "size"), best_rank=("rank", "min"))
                  .reset_index().sort_values("total_importance", ascending=False))

    all_scores = pd.DataFrame({"regulator_isoform": regulators[regulator_index], "importance": scores})
    regulator_summary = (all_scores.groupby("regulator_isoform")["importance"].sum()
                         .rename("total_importance").to_frame())
    regulator_summary["edges_in_top"] = edges["regulator_isoform"].value_counts()
    regulator_summary = (regulator_summary.fillna({"edges_in_top": 0}).astype({"edges_in_top": int})
                         .assign(regulator_gene=isoform_gene[regulator_summary.index].to_numpy(),
                                 regulator_evidence=regulator_kind[regulator_summary.index].to_numpy())
                         .sort_values("total_importance", ascending=False).reset_index())

    tag = (f"cpm{MIN_CPM:g}_frac{MIN_FRACTION_SAMPLES:.0%}_share{MIN_SHARE * 100:g}pct_{REGULATORS}"
           f"_{TREE_METHOD}{N_TREES}{'_regioncentred' if REMOVE_REGION_EFFECT else ''}_seed{RANDOM_SEED}")
    CSV_FOLDER.mkdir(parents=True, exist_ok=True)
    for name, table in [("edges", edges), ("gene_edges", gene_edges), ("regulators", regulator_summary)]:
        path = CSV_FOLDER / f"isoform_grn_{name}_{tag}.csv"
        table.to_csv(path, index=False)
        print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
