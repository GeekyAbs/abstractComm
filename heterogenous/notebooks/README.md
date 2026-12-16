# HeteroComm notebook

`hetero_three_pairs.ipynb` trains the shared latent channel on three model pairs
(Qwen2.5-1.5B → Llama-3.2-1B, Llama-3.2-3B → Qwen3-4B, then Llama-3.1-8B → Qwen2.5-7B), one pair per
section, freeing GPU memory between pairs.

- **Source of truth:** `three_pairs_src.py` (every cell documented, `# %%` markers).
- **Rebuild:** `python3 build.py` — also syntax-checks every code cell.
- **Run:** open the `.ipynb` in the Vyse workspace, log in to Hugging Face once for gated Llama
  weights (`notebook_login()`), then run top to bottom.
- **Outputs:** `mine/2026-12-16-hetero-three-pairs/{results,ckpt}/` (falls back to `./runs/` outside
  the workspace). One JSON + one training figure per pair, plus `all_results.json`.
- **Quick vs full:** `QUICK = True` at the top is a smoke run; set it to `False` for the full run.
- **8B pair:** `autoconfig` selects 4-bit NF4 loading. If `bitsandbytes` is missing, run
  `!lab-add bitsandbytes` in the workspace; otherwise the notebook falls back to bf16 with `bs=1`.
- **Between pairs:** the `free_memory()` cell is required. It deletes the models, runs
  `gc.collect()` and clears the CUDA cache so the next pair fits in the same kernel.
