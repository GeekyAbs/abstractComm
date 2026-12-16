"""Build hetero_three_pairs.ipynb from three_pairs_src.py:  python3 build.py
The notebook is a build output: edit the .py source, then rebuild."""
import ast, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "three_pairs_src.py")
OUT = os.path.join(HERE, "hetero_three_pairs.ipynb")

src = open(SRC).read()
cells, code = [], []
for chunk in re.split(r"^# %%", src, flags=re.M)[1:]:
    header, _, body = chunk.partition("\n")
    body = body.strip("\n")
    if not body.strip():
        continue
    if "[markdown]" in header:
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": re.sub(r"^# ?", "", body, flags=re.M).splitlines(True)})
    else:
        code.append(body)
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": body.splitlines(True)})

ast.parse("\n\n".join(code))          # every code cell must parse
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.12"}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(OUT, "w"), indent=1)
print(f"{OUT}: {len(cells)} cells, syntax OK")
