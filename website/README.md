# Isoform consistency website

Interactive page for the 133 asymmetric genes (Version A filters: CPM > 1 in ≥ 80% adults, isoform share ≥ 1.5%, BY FDR 5%).

## Files

- `build_consistency.py`: one row per tested isoform. Includes significance counts (same/opposite), protein length and Pfam domains from the stage 5a InterPro run. Writes `data/isoform_consistency.json`.
- `build_structures.py`: one row per tested isoform. Includes exons and CDS (from `Long_Read_Data/expressed_isoforms.gtf`) and Pfam hits with positions and coverage. Writes `data/isoform_structures.json`.
- `index.html`: the page code (heatmap, DBD test, domain test, transcript and protein diagrams, detail table).

## Rebuilding the data

Run from anywhere. By default the scripts read from the repo root:

```
python website/build_consistency.py
python website/build_structures.py
```

## Note on index.html

`index.html` runs inside a Claude "Data" dashboard artifact. It uses that page's `dash` and `d3` runtime and loads the two JSON files as datasets called `consistency` and `structures`. Opening it directly in a browser will not work. This copy is kept so the code is version-controlled.
