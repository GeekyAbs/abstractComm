# %% [markdown]
# # AbstractComm v2, 1/2: continuous bottleneck (does B listen?)
#
# A reads its paragraph and writes **K continuous vectors**. B reads them in place of a note. This is Abstract-CoT's
# bottleneck SFT step: information first learns to flow through a few positions while the gradient is still easy,
# and only then gets discretised (notebook 2).
# - A starts with a fresh LoRA, plus K query slots and a projector.
# - B continues from notebook 0's reader, at a lower LR.
# - Loss: answer CE only. No anti-collapse terms: with the answer format already learned, B lowers its loss only by reading the message.
#
# **Watch the progress line:**
# - `F1_real` should pull away from `F1_shuf` within the first 300 steps.
# - `sep` (how different two questions' messages are, from 0 to 1) must not fall towards 0.
#
# **Input:** *Add Input → Notebook Output → notebook 0* (`ckpt_reader`). **Output:** `ckpt_cont/`. Runtime is about 1 h on 2×T4.
# For the efficiency curve, run it again with `K` = 4 and 2. Each run is one point.

# %%
# INCLUDE head.py

# %%
PHASE = "cont"
CKPT_IN = resolve_ckpt("ckpt_reader")
CKPT_OUT = f"{WORK}/ckpt_{PHASE}"
CFG.update(json.load(open(f"{CKPT_IN}/config.json")))
CFG["K"] = 8                      # message slots
LOAD = dict(a=None, b=f"{CKPT_IN}/reader", chan=None)
BS, EFF_BATCH = 4, 16
LR_A, LR_B, LR_CHAN = 2e-4, 5e-5, 1e-3
EVAL_EVERY, N_QUICK = 100, 100

# INCLUDE body.py

# %%
TRAIN = take("train", "cont")
split_stats(TRAIN, "train (continuous)")

def cont_micro(r, b):
    ce, _, e, _ = r(b)
    return ce, {"ce": ce.item(), "batch_sep": msg_stats(e.detach())["sep"]}

set_trainable(a=True, b=True, chan=True)
train_loop(TRAIN, len(TRAIN["question"]) // EFF_BATCH, cont_micro, "stage1_continuous", (LR_A, LR_B, LR_CHAN), quick_eval)   # 1 epoch: no repeats to memorise
CFG["n_train_cont"] = len(TRAIN["question"])
save_ckpt(CKPT_OUT)               # save before the long eval, in case it crashes

# %% [markdown]
# ## Analysis and gate 1

# %%
dev_res, _, dev_preds = evaluate(DEV)
REPORTS[PHASE] = {"dev": dev_res, "K": CFG["K"]}
table({"no message (trained B)": BASE["trained"]["none"], "NL note (trained B)": BASE["trained"]["nl_full"],
       f"NL terse{CFG['K']} (trained B)": BASE["trained"].get(f"nl_terse{CFG['K']}", {}), **dev_res})
print("message separation:", round(dev_res["message"]["sep"], 3), "\n")
efficiency(dev_res["real"]["F1"], f"continuous K={CFG['K']}")
print()
gate([("gate", "B reads the message: F1(real) − F1(shuffled)", dev_res["real"]["F1"] - dev_res["shuffled"]["F1"], ">= 5"),
      ("gate", "the message beats no message: F1(real) − F1(none)", dev_res["real"]["F1"] - dev_res["none"]["F1"], "> 0"),
      ("target", "continuous upper bound vs NL note, trained reader (%)", 100 * dev_res["real"]["F1"] / BASE["trained"]["nl_full"]["F1"], ">= 95")])
plot_training(f"{CKPT_OUT}/training.png")
show_samples(DEV, None, dev_preds)
save_ckpt(CKPT_OUT)

# %% [markdown]
# ## If a gate fails
# | symptom | likely cause | tweak |
# |---|---|---|
# | `F1_real` = `F1_shuf` after 300 steps | B ignores the message slots | `LR_B` → 1e-4 (B adapts faster); check `sep` isn't ≈ 0 |
# | `sep` falls towards 0 | A sends the same vectors for every question | `LR_CHAN` → 3e-4; this shouldn't happen with fresh questions, so check `TRAIN_SHARE` |
# | real − shuffled passes but real < no message | the message is informative but noisy | train longer: widen `TRAIN_SHARE["cont"]` or run a second epoch |
# | far below the NL note | K too small for the facts needed | try K = 16 to see the ceiling, then go back down |
#
# The continuous result is an **upper bound** for notebook 2. If continuous K slots can't beat the no-message floor,
# discrete codes won't either.

# %%
# INCLUDE tail.py
