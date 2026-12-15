"""Bundle the website into one self-contained file, isoform_website.html, that opens in any browser
(double-click it; no server, no internet needed). It contains index.html, the two data files,
the d3 library and a small stand-in for the Claude dashboard runtime.

Run after build_consistency.py and build_structures.py:
    python website/build_standalone.py
"""
import re
from pathlib import Path

here = Path(__file__).resolve().parent
page = (here / "index.html").read_text(encoding="utf-8")
page = re.sub(r'^<meta name="dash-[^>]*>\s*', "", page, flags=re.M)   # dashboard-only settings

data = {name: (here / "data" / f"isoform_{name}.json").read_text(encoding="utf-8") for name in ["consistency", "structures"]}
data_js = "window.IC_DATA = {" + ",".join(f'"{k}": {v}' for k, v in data.items()) + "};"
data_js = data_js.replace("</", "<\\/")   # a "</script>" inside the data would end the script tag early

d3 = (here / "vendor" / "d3.v7.9.0.min.js").read_text(encoding="utf-8")
shim = (here / "standalone" / "dash_shim.js").read_text(encoding="utf-8")
theme = (here / "standalone" / "theme.css").read_text(encoding="utf-8")

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Isoform consistency across asymmetric genes</title>
<style>
{theme}
</style>
<script>
{d3}
</script>
<script>
{data_js}
</script>
<script>
{shim}
</script>
</head>
<body>
<main class="page">
{page}
</main>
</body>
</html>
"""

out = here / "isoform_website.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
