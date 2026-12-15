"""Tag notebook 07's config cell with the papermill "parameters" tag (run once).

    uv run python scripts/tag_parameters.py
"""
import json
from pathlib import Path

NB = Path("notebooks/simulation/07_workload_simulation.ipynb")
MARKER = "N_REQUESTS"                                            # the config cell defines this

nb = json.loads(NB.read_text(encoding="utf-8"))
cell = next(c for c in nb["cells"] if c["cell_type"] == "code" and MARKER in "".join(c["source"]))
tags = cell.setdefault("metadata", {}).setdefault("tags", [])
if "parameters" not in tags:
    tags.append("parameters")
    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Tagged the config cell in {NB}")
else:
    print("Already tagged")
