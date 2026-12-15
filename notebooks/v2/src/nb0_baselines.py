# %% [markdown]
# # AbstractComm v2, 0/2: split-context baselines and the listener (reader SFT), on MuSiQue
#
# **Why MuSiQue.** On HotpotQA the trained reader scored 70.5 F1 with *no* message and 74.6 with A's note: the
# questions can mostly be answered from one paragraph (a known HotpotQA shortcut), so there was almost nothing for a
# message to carry. MuSiQue (Trivedi et al. 2022) was built against that shortcut: a single-paragraph model drops from
# 64.8 F1 on HotpotQA to 32.0 on MuSiQue. We use its 2-hop questions and its per-hop paragraph labels to split each
# question exactly between A and B.
#
# **This notebook checks that B really needs A before anything is trained on the channel:**
# 1. Closed-book hop-1 test: drop questions whose first hop the model already knows (B could skip A on those).
# 2. Prompted baselines: B alone, A alone, full context, NL notes (full and terse).
# 3. Reader SFT: teach B to read notes, with no-note and full-context rows so the floor and ceiling are both trained.
# 4. Gate 0: is there room for a message, does a note fill it, and can A not answer alone?
#
# **Kaggle:** accelerator **GPU T4 x2**, Internet ON, **Save & Run All (Commit)**. Runtime is about 1 h: the same
# 500-question dev set as before and a smaller reader training share.

# %%
# INCLUDE head.py

# %%
PHASE = "reader"
CKPT_IN = None
CKPT_OUT = f"{WORK}/ckpt_{PHASE}"
LOAD = dict(a=None, b=None, chan=None)
TERSE_BUDGETS = (4, 8, 16)        # token budgets for the terse NL baseline: the competitor at equal message length
BS, EFF_BATCH = 4, 16             # micro-batch per GPU; examples per optimizer step
LR_B = 1e-4
KNOWN_F1 = 0.5                    # closed-book hop-1 answer at least this close to the bridge counts as "known"
EVAL_EVERY, N_QUICK = 100, 100

# INCLUDE body.py

# %% [markdown]
# ## 1. Can B skip A? The closed-book hop-1 test
# The base model gets only the hop-1 sub-question (`What is the "performer" of Green?`), with no paragraph. If its answer
# matches the bridge (F1 ≥ `KNOWN_F1`), B could resolve hop 1 from memory and would never need A's message, so the
# question is dropped from dev and from every training share. Section 2 still scores B on the dropped dev questions,
# so the effect of the test is visible.

# %%
first = lambda ps: [p.split("\n")[0] for p in ps]
pool_rows = POOL["train"] + POOL["validation"]
hop1_qs = sorted({r["hop1_q"] for r in pool_rows})
hop1_pred = dict(zip(hop1_qs, first(chat(SYS_ANS, [hop1_question(q) for q in hop1_qs], 16, bs=32))))
KNOWN = {r["id"] for r in pool_rows if f1(hop1_pred[r["hop1_q"]], r["bridge"]) >= KNOWN_F1}
for split, rs in POOL.items():
    print(f"{split}: hop 1 known closed-book for {100 * np.mean([r['id'] in KNOWN for r in rs]):.1f}% of {len(rs)} questions")
known_dev = [r for r in POOL["validation"] if r["id"] in KNOWN][:N_DEV]
for r in known_dev[:5]:
    print(f"  dropped: {hop1_question(r['hop1_q'])!r} → {hop1_pred[r['hop1_q']]!r} (bridge: {r['bridge']!r})")
DEV_KNOWN = {k: [r[k] for r in known_dev] for k in known_dev[0]} if known_dev else None
print("train questions per stage:", {s: len(take("train", s)["question"]) for s in TRAIN_SHARE}, "\n")
set_dev()

# %% [markdown]
# ## 2. Prompted baselines (base model, no training)
# - **B alone**: B's paragraphs, no message. This is the floor.
# - **A alone**: A's paragraph only. A must *not* be able to answer, or the best message is the answer in plain words (v1's problem).
# - **full context**: A's paragraph + B's paragraphs in one prompt. This is the ceiling.
# - **NL two-agent**: A writes a note from its paragraph; B answers from its paragraphs + the note.
# - **terse NL**: the same, but the note is capped at 4 / 8 / 16 tokens. This is what abstract tokens have to beat at equal length.

# %%
def ans_prompts(d, ctx, notes=None):
    notes = notes or [None] * len(d["question"])
    return [f"Question: {q}\nParagraphs:\n{c}" + ("" if n is None else f"\nNote from a colleague who read a different paragraph: {n}")
            for q, c, n in zip(d["question"], d[ctx], notes)]

def prompted_score(d, ctx, notes=None):
    return score(first(chat(SYS_ANS, ans_prompts(d, ctx, notes), CFG["max_ans_len"])), d)

prompted = {"b_alone": prompted_score(DEV, "b_ctx"), "a_alone": prompted_score(DEV, "a_ctx"), "full_context": prompted_score(DEV, "full_ctx")}
DEV_NOTES = {"full": chat(SYS_NOTE, note_prompts(DEV), NOTE_TOKENS),
             **{f"terse{b}": chat(sys_terse(b), note_prompts(DEV), b) for b in TERSE_BUDGETS}}
for k, notes in DEV_NOTES.items():
    prompted[f"nl_{k}"] = prompted_score(DEV, "b_ctx", notes)
prompted_known = prompted_score(DEV_KNOWN, "b_ctx") if DEV_KNOWN else None

import zlib

def deflate_bits(s):
    c = zlib.compressobj(9, zlib.DEFLATED, -15)   # raw deflate, no header/checksum
    return 8 * len(c.compress(s.encode()) + c.flush())

note_stats = {k: {"tokens": float(np.mean([len(tok(n).input_ids) for n in v])), "deflate_bits": float(np.mean([deflate_bits(n) for n in v]))}
              for k, v in DEV_NOTES.items()}
table(prompted)
if prompted_known:
    print(f"\nB alone on the {len(DEV_KNOWN['question'])} dev questions the hop-1 test dropped: F1 {prompted_known['F1']:.1f} "
          f"(kept questions: {prompted['b_alone']['F1']:.1f})")
print("\nnote length:", {k: round(v["tokens"], 1) for k, v in note_stats.items()})
for k, v in DEV_NOTES.items():
    print(f"\n{k}: {v[0]!r}")

# %% [markdown]
# ## 3. Teach B to read messages (reader SFT)
# B (LoRA only; A isn't trained here) learns (question, paragraphs, note → answer) on the reader's training share.
# For every question there is one row with the full note and one with the terse note (K tokens). A quarter of the
# questions get a no-note row and another quarter a full-context row (A's paragraph + B's, no note). Why:
# - B learns the answer format *now*. In v1 the channel's cheapest win was a constant "answer briefly" prompt;
#   with the format already learned, that shortcut is gone before the channel exists.
# - The floor (no note), the ceiling (full context) and the NL baselines are all measured with the **same trained
#   reader** that the abstract channel will use, so the comparisons are fair.
#
# Notebooks 1 and 2 train on *other* questions, which never share a hop-1 page with these (`TRAIN_SHARE`), so B can't answer them from memory.

# %%
TRAIN = take("train", "reader")
split_stats(TRAIN, "train (reader)")
TRAIN_NOTES = {"full": chat(SYS_NOTE, note_prompts(TRAIN), NOTE_TOKENS), f"terse{CFG['K']}": chat(sys_terse(CFG["K"]), note_prompts(TRAIN), CFG["K"])}
n4 = len(TRAIN["question"]) // 4
SFT = {k: v * 2 + v[:2 * n4] for k, v in TRAIN.items()}
SFT["b_ctx"] = TRAIN["b_ctx"] * 2 + TRAIN["b_ctx"][:n4] + TRAIN["full_ctx"][n4:2 * n4]
SFT["note"] = TRAIN_NOTES["full"] + TRAIN_NOTES[f"terse{CFG['K']}"] + [""] * (2 * n4)
QUICK_NOTES = DEV_NOTES["full"][:N_QUICK]

def reader_micro(r, b):
    lg, tgt = r.answer_logits(*r.reader_inputs(b["question"], b["b_ctx"], notes=b["note"]), b["answer"])
    ce = F.cross_entropy(lg, tgt)
    return ce, {"ce": ce.item()}

def reader_eval():
    return {"F1_note": score(answer_with(QUICK, notes=QUICK_NOTES), QUICK)["F1"], "F1_none": score(answer_with(QUICK), QUICK)["F1"]}

set_trainable(a=False, b=True, chan=False)
train_loop(SFT, len(SFT["question"]) // EFF_BATCH, reader_micro, "reader_sft", (0, LR_B, 0), reader_eval)

# %% [markdown]
# ## 4. Trained reader on dev, and gate 0
# "A alone" here is the trained reader given only A's paragraph: can A's information answer the question by itself?

# %%
with_ctx = lambda d, ctx: {**d, "b_ctx": d[ctx]}
trained = {"none": score(answer_with(DEV), DEV),
           "a_alone": score(answer_with(with_ctx(DEV, "a_ctx")), DEV),
           "full_context": score(answer_with(with_ctx(DEV, "full_ctx")), DEV),
           **{f"nl_{k}": score(answer_with(DEV, notes=v), DEV) for k, v in DEV_NOTES.items()}}
trained_known = score(answer_with(DEV_KNOWN), DEV_KNOWN) if DEV_KNOWN else None
BASE = {"prompted": prompted, "trained": trained, "notes": note_stats, "example_notes": {k: v[:3] for k, v in DEV_NOTES.items()},
        "hop1_test": {"known_pct": {s: 100 * float(np.mean([r["id"] in KNOWN for r in rs])) for s, rs in POOL.items()},
                      "b_alone_dropped": {"prompted": prompted_known, "trained": trained_known}, "n_dropped_dev": len(known_dev)}}
print("prompted (base model):"); table(prompted)
print("\ntrained reader:"); table(trained)
if trained_known:
    print(f"\nhop-1 test, B alone (trained): dropped questions {trained_known['F1']:.1f} vs kept {trained['none']['F1']:.1f} F1. "
          "Dropped ≫ kept means the test removed questions B could answer without A.")
print()
gate([("gate", "room for a message: trained full context − trained B alone", trained["full_context"]["F1"] - trained["none"]["F1"], ">= 10"),
      ("gate", "a message helps: trained NL note − trained B alone", trained["nl_full"]["F1"] - trained["none"]["F1"], ">= 5"),
      ("gate", "A can't answer alone: trained full context − trained A alone", trained["full_context"]["F1"] - trained["a_alone"]["F1"], ">= 10"),
      ("gate", "SFT didn't hurt reading: trained − prompted NL note", trained["nl_full"]["F1"] - prompted["nl_full"]["F1"], ">= 0")])

CFG["n_train_reader"] = len(TRAIN["question"])
save_ckpt(CKPT_OUT, agents=("reader",))
with open(f"{CKPT_OUT}/notes.json", "w") as f:
    json.dump({"dev": DEV_NOTES, "train": TRAIN_NOTES}, f)

# %% [markdown]
# ## If a gate fails
# | symptom | likely cause | tweak |
# |---|---|---|
# | room for a message < 10 | B still finds the answer without A | `n_distract` → 8; if B alone on the dropped questions ≫ kept, tighten the hop-1 test: `KNOWN_F1` → 0.01 (any overlap) |
# | NL note − B alone < 5, but room ≥ 10 | the notes don't carry the bridge | read the example notes; reword `SYS_NOTE` |
# | A alone close to full context | A's paragraph (or memory) gives the answer | look at A-alone hits: the answer is probably an alias the split didn't catch |
# | trained < prompted on NL notes | reader SFT overfit or LR too high | `LR_B` → 5e-5 |

# %%
# INCLUDE tail.py
