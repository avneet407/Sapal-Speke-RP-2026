# Isoform consistency website

## Opening it

Double-click `isoform_website.html` (or open it in any browser). It is one self-contained file
(page, data, charting library), so it works offline, with no server and no Python. You can also email it.

Interactive page for the 133 asymmetric genes (Version A filters: CPM > 1 in ≥ 80% adults, isoform share ≥ 1.5%, BY FDR 5%).

## Files

- `build_consistency.py`: one row per tested isoform. Includes significance counts (same/opposite), protein length and Pfam domains from the stage 5a InterPro run. Writes `data/isoform_consistency.json`.
- `build_structures.py`: one row per tested isoform. Includes exons and CDS (from `Long_Read_Data/expressed_isoforms.gtf`) and Pfam hits with positions and coverage. Writes `data/isoform_structures.json`.
- `build_standalone.py`: bundles `index.html`, the two data files, `vendor/d3.v7.9.0.min.js` and `standalone/` (a stand-in for the Claude dashboard runtime, plus colours and fonts) into `isoform_website.html`.
- `index.html`: the page code (heatmap, DBD test, domain test, transcript and protein diagrams, detail table).

## Rebuilding the data

Run from anywhere. By default the scripts read from the repo root:

```
python website/build_consistency.py
python website/build_structures.py
python website/build_standalone.py
```

The last step must be re-run whenever the data or `index.html` changes, or `isoform_website.html` will be out of date.

## Note on index.html

`index.html` runs inside a Claude "Data" dashboard artifact. It uses that page's `dash` and `d3` runtime and loads the two JSON files as datasets called `consistency` and `structures`. Opening `index.html` directly in a browser will not work; open `isoform_website.html` instead.
