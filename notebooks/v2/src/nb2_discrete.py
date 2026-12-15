# %% [markdown]
# # AbstractComm v2, 2/2: discrete abstract tokens (k-means → VQ) and the efficiency report
#
# This turns notebook 1's continuous message into **K tokens from a reserved vocabulary of M codes**, the analogue of
# Abstract-CoT's abstract vocabulary.
# 1. Collect A's message vectors on 4000 training questions and run k-means with M clusters. The centres become the codebook.
#    Every code starts out as a message B already understands, so there's no cold start and no collapse to one code.
# 2. Evaluate quantised **before** any fine-tuning. That shows the raw cost of discretising.
# 3. Fine-tune with a straight-through VQ loss: `CE + ‖sg(e) − c‖² + 0.25‖e − sg(c)‖²`. Every 100 steps, codes that
#    are hardly used get moved onto recent message vectors.
# 4. Report: F1 against the NL baselines at equal length, tokens / bits / latency, and the codebook's usage statistics.
#
# **Input:** notebook 1's output (`ckpt_cont`). **Output:** `ckpt_vq/`. Runtime is about 45 min on 2×T4.

# %%
# INCLUDE head.py

# %%
from sklearn.cluster import MiniBatchKMeans

PHASE = "vq"
CKPT_IN = resolve_ckpt("ckpt_cont")
CKPT_OUT = f"{WORK}/ckpt_{PHASE}"
CFG.update(json.load(open(f"{CKPT_IN}/config.json")))
CFG["M"] = 64                     # abstract vocabulary size (Abstract-CoT uses 64)
LOAD = dict(a=f"{CKPT_IN}/researcher", b=f"{CKPT_IN}/reader", chan=f"{CKPT_IN}/channel.pt")
N_KMEANS = 4000
BS, EFF_BATCH = 4, 16
LR_A, LR_B, LR_CHAN = 5e-5, 2e-5, 1e-4
LAMBDA_VQ = 1.0
RESET_EVERY = 100
NOISE_EVAL = (0.1, 0.25)
EVAL_EVERY, N_QUICK = 100, 100

# INCLUDE body.py

# %% [markdown]
# ## 1. Codebook from k-means, and the cost of quantising before any fine-tuning

# %%
TRAIN = take("train", "vq")
e = get_vectors({k: v[:N_KMEANS] for k, v in TRAIN.items()}).flatten(0, 1).cpu().numpy()
km = MiniBatchKMeans(CFG["M"], batch_size=4096, n_init=3, random_state=SEED).fit(e)
with torch.no_grad():
    system.codebook.copy_(torch.from_numpy(km.cluster_centers_).to(DEVICE))
sync_replicas()
for r in REPLICAS:
    r.mode = "vq"
del e

before, _, _ = evaluate(DEV, conds=("real", "shuffled"))
cont = REPORTS["cont"]["dev"]
print(f"continuous (notebook 1): real {cont['real']['F1']:.1f} / shuffled {cont['shuffled']['F1']:.1f}")
print(f"quantised, no fine-tuning: real {before['real']['F1']:.1f} / shuffled {before['shuffled']['F1']:.1f} | "
      f"codebook used {100 * before['message']['utilization']:.0f}% | distinct messages {before['message']['distinct_messages']}/{len(DEV['question'])}")

# %% [markdown]
# ## 2. VQ fine-tuning
# Progress line: `used` = share of codes in use on the quick dev set, `msgs` = distinct messages out of 100, `dead_reset` = codes moved at the last reset.

# %%
def vq_micro(r, b):
    ce, vq, e, ids = r(b)
    with torch.no_grad():
        r.usage += torch.bincount(ids.flatten(), minlength=CFG["M"])
        r.recent = torch.cat([r.recent, e.detach().flatten(0, 1)])[-1024:]
    return ce + LAMBDA_VQ * vq, {"ce": ce.item(), "vq": vq.item()}

@torch.no_grad()
def reset_dead(step):
    """Codes used less than 1/(4M) of the time since the last reset are moved onto random recent message vectors."""
    if step % RESET_EVERY:
        return
    usage = sum(r.usage.to(DEVICE) for r in REPLICAS)
    pool = torch.cat([r.recent.to(DEVICE) for r in REPLICAS])
    dead = (usage < usage.sum() / (4 * CFG["M"])).nonzero().flatten()
    if len(dead) and len(pool):
        system.codebook[dead] = pool[torch.randint(len(pool), (len(dead),), device=DEVICE)]
        sync_replicas()
    LOG[-1]["dead_reset"] = len(dead)
    for r in REPLICAS:
        r.usage.zero_()

set_trainable(a=True, b=True, chan=True)
train_loop(TRAIN, len(TRAIN["question"]) // EFF_BATCH, vq_micro, "stage2_vq", (LR_A, LR_B, LR_CHAN), quick_eval, on_step=reset_dead)
CFG["n_train_vq"] = len(TRAIN["question"])
save_ckpt(CKPT_OUT)

# %% [markdown]
# ## 3. Final analysis: the abstract channel against NL messages

# %%
dev_res, dev_ids, dev_preds = evaluate(DEV, noise=NOISE_EVAL)
REPORTS[PHASE] = {"dev": dev_res, "before_finetune": before, "K": CFG["K"], "M": CFG["M"]}
K = CFG["K"]
table({"no message (trained B)": BASE["trained"]["none"], **{f"NL {k} (trained B)": BASE["trained"][f"nl_{k}"] for k in BASE["notes"]},
       f"continuous K={K}": cont["real"], **{f"vq: {c}": v for c, v in dev_res.items()}})
print("\ncodebook:", {k: v for k, v in dev_res["message"].items() if k != "usage"}, "\n")
eff = efficiency(dev_res["real"]["F1"], f"abstract K={K}, M={CFG['M']}")
lat = {bs: latency(DEV, bs) for bs in (1, 16)}
REPORTS[PHASE]["latency_ms"] = lat
print("\nend-to-end latency, ms per example on one T4 (A writes, B answers):")
for bs, t in lat.items():
    print(f"  batch {bs:2d}: abstract {t['abstract_ms']:7.1f} | NL note {t['nl_ms']:7.1f} | speed-up {t['nl_ms'] / t['abstract_ms']:.1f}×")
print()
nl, terse = BASE["trained"]["nl_full"], BASE["trained"].get(f"nl_terse{K}")
gate([("gate", "B reads the message: F1(real) − F1(shuffled)", dev_res["real"]["F1"] - dev_res["shuffled"]["F1"], ">= 5"),
      ("gate", "codebook utilization (%)", 100 * dev_res["message"]["utilization"], ">= 50"),
      ("gate", "cost of discretising: F1(vq) / F1(continuous) (%)", 100 * dev_res["real"]["F1"] / cont["real"]["F1"], ">= 90"),
      ("target", "H1: F1 retention vs NL note, trained reader (%)", 100 * dev_res["real"]["F1"] / nl["F1"], ">= 95"),
      ("target", "compression: NL note tokens / K", BASE["notes"]["full"]["tokens"] / K, ">= 4"),
      ("target", "robustness: F1(noise 0.25) / F1(clean) (%)", 100 * dev_res["noise=0.25"]["F1"] / dev_res["real"]["F1"], ">= 85"),
      *([("target", f"beats terse NL at the same length: F1(vq) − F1(terse{K})", dev_res["real"]["F1"] - terse["F1"], "> 0")] if terse else [])])

# %%
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#8a8a85", "#2f9e5b"
fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
nl_pts = sorted((s["tokens"], BASE["trained"][f"nl_{k}"]["F1"]) for k, s in BASE["notes"].items())
axes[0].plot(*zip(*nl_pts), color=GRAY, lw=2, marker="o", ms=6, label="NL note (terse 4/8/16, full)")
axes[0].scatter([K], [cont["real"]["F1"]], color=GREEN, s=60, zorder=3, label=f"continuous K={K} (upper bound)")
axes[0].scatter([K], [dev_res["real"]["F1"]], color=BLUE, s=60, zorder=3, label=f"abstract tokens K={K}, M={CFG['M']}")
axes[0].axhline(BASE["trained"]["none"]["F1"], color=ORANGE, lw=1.5, ls="--", label="no message")
axes[0].set(title="F1 vs message length (same trained reader)", xlabel="message tokens", ylabel="dev F1")
axes[0].legend(frameon=False)
counts = np.sort(np.array(dev_res["message"]["usage"]))[::-1]
counts = counts[counts > 0]
axes[1].loglog(np.arange(1, len(counts) + 1), counts, color=BLUE, lw=2, marker="o", ms=4)
z = dev_res["message"]
axes[1].set(title=f"Code rank-frequency (power-law R²={z.get('zipf_r2_powerlaw', float('nan')):.2f}, "
                  f"exp R²={z.get('zipf_r2_exponential', float('nan')):.2f})", xlabel="code rank", ylabel="uses on dev")
for ax in axes:
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{CKPT_OUT}/efficiency.png", dpi=150)
plt.show()
plot_training(f"{CKPT_OUT}/training.png")
show_samples(DEV, dev_ids, dev_preds)
save_ckpt(CKPT_OUT)

# %% [markdown]
# ## If a gate fails
# | symptom | likely cause | tweak |
# |---|---|---|
# | big drop right after k-means, before fine-tuning | M too small for what the continuous channel carried | `M` → 256 (Abstract-CoT tested up to 512) |
# | utilization falls during fine-tuning | codes dying faster than resets revive them | `RESET_EVERY` → 50, `LR_CHAN` → 3e-5 |
# | real − shuffled shrinks during fine-tuning | B stops listening once the input is coarser | `LR_B` → 0 (freeze B), and check the `vq` loss isn't dominating `ce` |
# | below terse NL at the same length | the code isn't beating plain words yet | that's what Stage 3 (GRPO on the code policy) is for. Run it only once the gates pass |
#
# **Efficiency curve:** rerun notebooks 1 and 2 with `K` = 4 and 2. Each run's `reports.json` holds one point.

# %%
# INCLUDE tail.py
