"""Build the Kaggle notebooks from these sources: python3 src/build.py  (run from v2/).
The notebooks are build outputs: edit the .py files here, then rebuild. `# INCLUDE x.py` pastes a shared file."""
import ast, json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)
NOTEBOOKS = [("nb0_baselines.py", "abscomm2_0_baselines.ipynb"), ("nb1_continuous.py", "abscomm2_1_continuous.ipynb"), ("nb2_discrete.py", "abscomm2_2_discrete.ipynb")]

def expand(name):
    return re.sub(r"^# INCLUDE (\S+)$", lambda m: expand(m.group(1)), open(os.path.join(HERE, name)).read(), flags=re.M)

def build(src):
    cells, code = [], []
    for chunk in re.split(r"^# %%", expand(src), flags=re.M)[1:]:
        header, _, body = chunk.partition("\n")
        body = body.strip("\n")
        if not body.strip():
            continue
        if "[markdown]" in header:
            cells.append({"cell_type": "markdown", "metadata": {}, "source": re.sub(r"^# ?", "", body, flags=re.M).splitlines(True)})
        else:
            code.append("\n".join(l for l in body.splitlines() if not l.startswith("!")))
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.splitlines(True)})
    ast.parse("\n\n".join(code))   # syntax check of every code cell
    return {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}, "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True}},
            "nbformat": 4, "nbformat_minor": 5}

if __name__ == "__main__":
    for src, out in NOTEBOOKS:
        nb = build(src)
        json.dump(nb, open(os.path.join(OUT, out), "w"), indent=1)
        print(out, len(nb["cells"]), "cells, syntax OK")
