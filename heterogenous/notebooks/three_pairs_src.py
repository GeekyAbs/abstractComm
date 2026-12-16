# %% [markdown]
# # HeteroComm: abstract communication between heterogeneous LLM pairs
#
# **Author:** yashraj
#
# Two agents talk to each other over a short latent channel instead of natural language:
# **A (researcher)** reads the question and the *hop-1* paragraph, **B (reader)** reads the question and the
# *hop-2* paragraph plus distractors. A can find the bridge entity but not the answer; B has the answer but does
# not know which entity the question is about. A's message only has to point B at the right entity.
#
# This notebook trains the channel for **three model pairs** in sequence, on the **MuSiQue** 2-hop dataset used by
# `notebooks/v2`:
#
# | pair | A (sender) | B (receiver) |
# |---|---|---|
# | p1 | Qwen2.5-1.5B-Instruct | Llama-3.2-1B-Instruct |
# | p2 | Llama-3.2-3B-Instruct | Qwen3-4B-Instruct-2507 |
# | p3 | Llama-3.1-8B-Instruct | Qwen2.5-7B-Instruct |
#
# **The algorithm in one paragraph.** Each agent keeps its own tokenizer and a frozen base model with a LoRA adapter.
# The sender appends `K` learned query slots to its prompt; the hidden states at those slots are mapped by a
# per-model *send* head into a **shared channel space** of width `d_C`, normalised to unit RMS, optionally quantised
# to one of `M` codebook entries, and mapped back by the receiver's *recv* head into the receiver's embedding space at
# the receiver's embedding RMS. Because the channel space is model-independent, the same abstract vocabulary can be
# used by any pair. `autoconfig` reads each model's configuration (hidden size, tokenizer, parameter count) and sets
# `d_C`, batch size and 4-bit loading to match the pair.
#
# **Hardware:** one L40S 48 GB. The 8B pair uses 4-bit base weights, gradient checkpointing and a small batch.
#
# **What runs here:** stage 0 (reader SFT), stage 1 (continuous shared channel) and stage 2 (VQ codebook). The
# optional alignment warm-up (stage 1a in `heterogenous/PLAN.md`) is described but not run.
#
# **Outputs:** `mine/<run>/results/<pair>.json`, one training figure per pair, `all_results.json`, and LoRA +
# channel checkpoints under `mine/<run>/ckpt/<pair>/`.

# %% [markdown]
# ## 0. Environment
#
# The Vyse workspace already ships `torch`, `transformers`, `peft`, `accelerate` and `datasets`. If something is
# missing, run `!lab-add <package>` in the workspace (team-wide) or `!uv pip install <package>` (this session only).
# This cell only reports what is missing; it never changes the locked environment.
#
# Gated models (all Llama checkpoints) need a Hugging Face login once per session:
# `from huggingface_hub import notebook_login; notebook_login()`.

# %%
import importlib

for pkg, mod in [("transformers", "transformers"), ("peft", "peft"), ("accelerate", "accelerate"),
                 ("datasets", "datasets"), ("scikit-learn", "sklearn"), ("bitsandbytes", "bitsandbytes"),
                 ("matplotlib", "matplotlib")]:
    if importlib.util.find_spec(mod) is None:
        print(f"missing: {pkg:14s} →  !lab-add {pkg}   (or  !uv pip install {pkg})")
print("import check done")

# %% [markdown]
# ## 1. Imports, device and the run folder
#
# Everything is seeded (`SEED = 0`). Results and checkpoints go under `mine/<run>/` when the Vyse workspace is
# present (`mine/` is persistent), otherwise under `./runs/`. `scratch/` is deliberately not used: it is wiped when
# the session stops.
#
# The run name follows the workspace convention `YYYY-MM-DD-<short-name>`.

# %%
import collections, contextlib, functools, gc, hashlib, json, math, random, re, string, time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.cluster import MiniBatchKMeans
from tqdm.auto import tqdm
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                          get_cosine_schedule_with_warmup)

SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
DTYPE = (torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
         else torch.float16 if torch.cuda.is_available() else torch.float32)
autocast = (functools.partial(torch.amp.autocast, "cuda", dtype=DTYPE) if DEVICE.startswith("cuda")
            else contextlib.nullcontext)
no_autocast = (functools.partial(torch.amp.autocast, "cuda", enabled=False) if DEVICE.startswith("cuda")
               else contextlib.nullcontext)

USER = "yashraj"
RUN = "2026-12-16-hetero-three-pairs"
WORK = Path("mine") if Path("mine").is_dir() else Path("runs")
RUN_DIR = WORK / RUN
RESULTS_DIR, CKPT_DIR = RUN_DIR / "results", RUN_DIR / "ckpt"
for p in (RESULTS_DIR, CKPT_DIR):
    p.mkdir(parents=True, exist_ok=True)

print(f"{USER} | run folder: {RUN_DIR.resolve()}")
print(f"device {DEVICE} | dtype {DTYPE} | "
      f"gpu {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")

# %% [markdown]
# ## 2. Configuration
#
# `QUICK = True` keeps the notebook runnable end-to-end (fewer questions, steps and dev items). Set it to `False`
# for the full run described in the plan.
#
# `PAIRS` is the only place the models are listed: swap in any HF causal LM. `HP` holds the channel and optimiser
# hyper-parameters:
#
# - `K` message slots, `M` codebook entries, `d_C` channel width;
# - `max_a_words` / `max_b_words`: clipping is in **words**, not tokens, so every pair sees exactly the same text
#   (different tokenizers would otherwise cut different content);
# - `beta_commit = 0.25`: the VQ commitment weight;
# - `lambda_vq = 1.0`: weight of the VQ loss next to the answer cross-entropy.

# %%
QUICK = True

PAIRS = [
    dict(name="p1_qwen15b_to_llama1b", a="Qwen/Qwen2.5-1.5B-Instruct", b="meta-llama/Llama-3.2-1B-Instruct"),
    dict(name="p2_llama3b_to_qwen4b", a="meta-llama/Llama-3.2-3B-Instruct", b="Qwen/Qwen3-4B-Instruct-2507"),
    dict(name="p3_llama8b_to_qwen7b", a="meta-llama/Llama-3.1-8B-Instruct", b="Qwen/Qwen2.5-7B-Instruct"),
]

HP = dict(K=8, M=64, lora_r=16, lora_alpha=32, lora_dropout=0.05,
          lr_send=2e-4, lr_recv=5e-5, lr_chan=1e-3, eff_batch=16,
          max_a_words=220, max_b_words=130, max_a_len=384, max_ans_len=24,
          beta_commit=0.25, lambda_vq=1.0, n_distract=4, known_f1=0.5)
STEPS = dict(reader=60, cont=80, vq=60) if QUICK else dict(reader=400, cont=800, vq=400)
N_TRAIN = 400 if QUICK else None          # questions per stage in quick mode
N_DEV = 100 if QUICK else 500
N_NOTES = 120 if QUICK else None          # rows used to generate NL notes in stage 0
SAVE_CKPT = True
RESULTS = {}                             # filled by the three pair cells
print("quick:", QUICK, "| steps:", STEPS, "| train rows/stage:", N_TRAIN, "| dev:", N_DEV)

# %% [markdown]
# ## 3. Model specs and the control knob
#
# `ModelSpec` is everything the algorithm needs to know about one agent, read from the model instead of hard-coded:
# hidden size, vocabulary, EOS/pad ids, the embedding RMS and the LoRA target names.
#
# Two scales matter:
#
# - **Embedding RMS** $s_m=\sqrt{\mathrm{mean}(E_m^2)}$: the natural size of a token embedding for model $m$. The
#   channel uses it to make a message "look like" a normal input to the receiver.
# - **Parameter count**: drives the learning-rate scale and the memory plan.
#
# `autoconfig` is the control knob. Given the two specs it derives
#
# $$d_C=\max\left(256,\ \left\lfloor\frac{\min(1024,d_A,d_B)}{64}\right\rfloor 64\right),\qquad
# b_s=\begin{cases}4 & n_A+n_B\le 3\text{B}\\ 2 & \le 16\text{B}\\ 1 & \text{otherwise}\end{cases}$$
#
# and turns on 4-bit loading when $2(n_A+n_B)$ bytes exceed 60 % of the 48 GB card. Per-model learning rates are
# scaled by $\sqrt{1.5\text{B}/n}$ and clamped to $[0.25,2]$ so a 7B model is not trained at a 1.5B model's rate.
#
# `spec_from_config` reads only `AutoConfig`/`AutoTokenizer` (a meta-device model, no weights), so the pair's
# configuration is known *before* 8B weights are loaded.

# %%
@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    hidden_size: int
    num_layers: int
    vocab_size: int
    eos_token_id: int
    pad_token_id: int
    embedding_rms: float
    n_params: int
    lora_targets: tuple = ()


def lora_targets(model):
    """The v2 target set where it exists, else every 2-D Linear except lm_head / embedding."""
    wanted = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    names = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, nn.Linear)}
    hit = tuple(w for w in wanted if w in names)
    if len(hit) >= 3:
        return hit
    return tuple(n for n, m in model.named_modules()
                 if isinstance(m, nn.Linear) and not any(x in n for x in ("lm_head", "embed_tokens", "wte")))


def detect_spec(name, hf_id, model, tok):
    E = model.get_input_embeddings().weight
    return ModelSpec(name=name, hf_id=hf_id, hidden_size=E.shape[1],
                     num_layers=model.config.num_hidden_layers, vocab_size=E.shape[0],
                     eos_token_id=tok.eos_token_id,
                     pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                     embedding_rms=float(E.float().pow(2).mean().sqrt()),
                     n_params=int(sum(p.numel() for p in model.parameters())),
                     lora_targets=lora_targets(model))


def spec_from_config(name, hf_id):
    """ModelSpec without loading weights: meta-device model for an exact parameter count."""
    c = AutoConfig.from_pretrained(hf_id)
    tok = AutoTokenizer.from_pretrained(hf_id)
    try:
        with torch.device("meta"):
            m = AutoModelForCausalLM.from_config(c)
        n = int(sum(p.numel() for p in m.parameters()))
        del m
    except Exception:
        n = int(c.vocab_size * c.hidden_size + c.num_hidden_layers * 16 * c.hidden_size ** 2)
    return ModelSpec(name=name, hf_id=hf_id, hidden_size=c.hidden_size, num_layers=c.num_hidden_layers,
                     vocab_size=c.vocab_size, eos_token_id=tok.eos_token_id,
                     pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
                     embedding_rms=0.02, n_params=n)


def autoconfig(a, b, overrides=None):
    total = a.n_params + b.n_params
    cfg = {**HP,
           "d_C": max(256, min(1024, a.hidden_size, b.hidden_size) // 64 * 64),
           "bs": 4 if total <= 3e9 else (2 if total <= 16e9 else 1),
           "load_4bit": 2 * total > 0.6 * 48e9,
           "lr_send": HP["lr_send"] * min(2.0, max(0.25, (1.5e9 / a.n_params) ** 0.5)),
           "lr_recv": HP["lr_recv"] * min(2.0, max(0.25, (1.5e9 / b.n_params) ** 0.5))}
    cfg.update(overrides or {})
    return cfg

# %% [markdown]
# ## 4. Agents and loading
#
# An `Agent` owns one model and **one tokenizer**. That is the central difference from the homogeneous pipeline,
# where a single tokenizer encoded both prompts.
#
# Loading a pair:
#
# 1. read each tokenizer (pad falls back to EOS for Llama, which has no pad token);
# 2. load the base in bf16, or in 4-bit NF4 with double quantisation and bf16 compute when the control knob asks;
# 3. enable gradient checkpointing (non-reentrant), and for 4-bit call `prepare_model_for_kbit_training` +
#    `enable_input_require_grads`;
# 4. attach a LoRA adapter to each model's own target modules.
#
# The base weights stay frozen; only LoRA, the K slots, the send/recv heads and the codebook train.

# %%
@dataclass
class Agent:
    model: nn.Module
    tok: object
    role: str

    @property
    def rms(self):
        return float(self.model.get_input_embeddings().weight.float().pow(2).mean().sqrt())

    def encode(self, texts, max_len=None):
        return self.tok(texts, return_tensors="pt", padding=True, truncation=max_len is not None,
                        max_length=max_len).to(self.model.device)


@dataclass
class Agents:
    a: Agent
    b: Agent


def load_agent(hf_id, role, cfg):
    tok = AutoTokenizer.from_pretrained(hf_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = dict(device_map={"": DEVICE}, attn_implementation="sdpa", torch_dtype=DTYPE)
    if cfg["load_4bit"]:
        kw.pop("torch_dtype")
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_use_double_quant=True,
                                                       bnb_4bit_compute_dtype=DTYPE)
    model = AutoModelForCausalLM.from_pretrained(hf_id, **kw)
    model.config.use_cache = False
    if cfg["load_4bit"]:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
        model.enable_input_require_grads()
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return Agent(model, tok, role), tok


def load_pair(pair, cfg):
    a, tok_a = load_agent(pair["a"], "researcher", cfg)
    b, tok_b = load_agent(pair["b"], "reader", cfg)
    spec_a = detect_spec("a", pair["a"], a.model, tok_a)
    spec_b = detect_spec("b", pair["b"], b.model, tok_b)
    for ag, sp in ((a, spec_a), (b, spec_b)):
        ag.model = get_peft_model(ag.model, LoraConfig(
            r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
            task_type="CAUSAL_LM", target_modules=list(sp.lora_targets)))
    return Agents(a, b), spec_a, spec_b


def lora_params(agent):
    return [p for n, p in agent.model.named_parameters() if "lora_" in n]


def set_trainable(agents, channel, a_lora=False, b_lora=False, send=(), recv=(), slots=(), codebook=False):
    for agent, on in ((agents.a, a_lora), (agents.b, b_lora)):
        for n, p in agent.model.named_parameters():
            if "lora_" in n:
                p.requires_grad = on
    for key in ("a", "b"):
        for p in channel.send[key].parameters():
            p.requires_grad = key in send
        for p in channel.recv[key].parameters():
            p.requires_grad = key in recv
        channel.slots[key].requires_grad = key in slots
    channel.codebook.requires_grad = codebook


def free_memory(*objs):
    """Drop references, collect Python garbage, release the CUDA cache. Call between pairs."""
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        print(f"GPU allocated {torch.cuda.memory_allocated() / 1e9:.2f} GB | "
              f"reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB")

# %% [markdown]
# ## 5. The MuSiQue task and split rules
#
# Every 2-hop MuSiQue question comes with its decomposition, e.g. *"Green >> performer"* (Steve Hillage, from one
# paragraph) then *"#1 >> spouse"* (Miquette Giraudy, from another). We split each question exactly between the
# agents:
#
# - **A** gets the question + the hop-1 paragraph (it can find the bridge, not the answer),
# - **B** gets the question + the hop-2 gold paragraph + `n_distract` distractors, shuffled (it has the answer but
#   not the entity).
#
# A question is dropped when: it is not 2-hop; the bridge is not in A's clipped paragraph; the answer *is* in A's
# paragraph; the answer is not in B's gold paragraph; the question itself names the bridge or the answer; or there
# are not enough clean distractors. Distractors never come from a gold page and never mention the bridge or the
# answer, so they cannot leak hop 1 to B.
#
# Clipping is in **words**, so the same MuSiQue rows survive for every pair. Validation questions whose hop-1 page
# also appears in train are removed (MuSiQue de-duplicates questions, not pages).

# %%
def norm_ans(s):
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def f1(pred, gold):
    p, g = norm_ans(pred).split(), norm_ans(gold).split()
    same = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 0.0 if same == 0 else 2 * same / (len(p) + len(g))


def score(preds, d):
    """F1 and EM, each the best match over the gold answer and its aliases (the MuSiQue metric)."""
    f = np.array([max(f1(p, g) for g in gs) for p, gs in zip(preds, d["answers"])])
    em = np.array([any(norm_ans(p) == norm_ans(g) for g in gs) for p, gs in zip(preds, d["answers"])])
    return {"F1": float(100 * f.mean()), "EM": float(100 * em.mean())}


def has_answer(text, answer):
    a, t = norm_ans(answer), norm_ans(re.sub(r"['’]s\b", "", text))
    return bool(a) and f" {a} " in f" {t} "


def para(p):
    return f"{p['title']}: {' '.join(p['paragraph_text'].split())}"


def clip_words(text, n):
    return " ".join(text.split()[:n])


def split_example(ex, n_distract, max_a_words, max_b_words):
    if not ex["id"].startswith("2hop__"):
        return "not 2-hop"
    h1, h2 = ex["question_decomposition"]
    P = ex["paragraphs"]
    p1, p2 = P[h1["paragraph_support_idx"]], P[h2["paragraph_support_idx"]]
    bridge, answers = h1["answer"], [ex["answer"], *ex["answer_aliases"]]
    a_ctx, gold = clip_words(para(p1), max_a_words), clip_words(para(p2), max_b_words)
    if not has_answer(a_ctx, bridge):
        return "bridge not in A's paragraph"
    if any(has_answer(a_ctx, x) for x in answers):
        return "answer in A's paragraph"
    if not any(has_answer(gold, x) for x in answers):
        return "answer not in B's gold paragraph"
    if any(has_answer(ex["question"], x) for x in [bridge, *answers]):
        return "question names the bridge or answer"
    clean = [p for p in P if not p["is_supporting"] and p["title"] not in (p1["title"], p2["title"])
             and not any(has_answer(para(p), x) for x in [bridge, *answers])]
    if len(clean) < n_distract:
        return "too few clean distractors"
    rng = random.Random(f"{SEED}-{ex['id']}")
    b = [gold, *[clip_words(para(p), max_b_words) for p in rng.sample(clean, n_distract)]]
    rng.shuffle(b)
    return {"id": ex["id"], "question": ex["question"], "answer": ex["answer"], "answers": answers,
            "hop1_q": h1["question"], "bridge": bridge, "group": norm_ans(p1["title"]),
            "a_ctx": a_ctx, "b_ctx": "\n".join(b), "full_ctx": a_ctx + "\n" + "\n".join(b)}


def batches(d, bs, shuffle=False):
    idx = list(range(len(d["question"])))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield {k: [v[j] for j in idx[i:i + bs]] for k, v in d.items()}

# %% [markdown]
# ## 6. Building the question pool
#
# `dgslibisey/MuSiQue` is the dataset v2 uses (MuSiQue-Ans). Train and validation are filtered with the rules above,
# validation is de-duplicated against train by hop-1 page title, and each split is shuffled with the fixed seed so
# the dev set is reproducible.
#
# The drop counters are printed per reason: they are the sanity check that the split is doing what the rules say.

# %%
musique = load_dataset("dgslibisey/MuSiQue")
POOL = {}
for split in ("train", "validation"):
    rows, why = [], collections.Counter()
    for ex in tqdm(musique[split], desc=split):
        s = split_example(ex, HP["n_distract"], HP["max_a_words"], HP["max_b_words"])
        if isinstance(s, str):
            why[s] += 1
        else:
            rows.append(s)
    if split == "validation":
        seen = {r["group"] for r in POOL["train"]}
        why["hop-1 page also in train"] = sum(r["group"] in seen for r in rows)
        rows = [r for r in rows if r["group"] not in seen]
    random.Random(SEED).shuffle(rows)
    POOL[split] = rows
    print(f"{split}: {len(rows)} clean 2-hop questions | dropped: {dict(why)}")

# %% [markdown]
# ## 7. The hop-1 filter (computed once, reused by every pair)
#
# A reader that can answer hop 1 closed-book does not need A's message, so those questions are removed. For a fair
# comparison across pairs the filter is computed **once with a fixed reference reader** (Qwen2.5-1.5B) and saved to
# `hop1_known.json`; each pair's own hop-1 knowledge is a confound we report, not something that reshapes the
# dataset between pairs.
#
# The reference reader is asked the hop-1 sub-question with no paragraph (`What is the "performer" of Green?`); a
# question is "known" when its F1 against the bridge is at least 0.5. The reference model is freed immediately.

# %%
REF_ID = "Qwen/Qwen2.5-1.5B-Instruct"
KNOWN_PATH = RUN_DIR / "hop1_known.json"


def hop1_question(q):
    if ">>" not in q:
        return q
    subj, rel = (x.strip() for x in q.split(">>", 1))
    return f'What is the "{rel}" of {subj}?'


def first(xs):
    return [x.split("\n")[0] for x in xs]


SYS_ANS = "Answer the question with a short phrase only (an entity, number, date, or yes/no). No explanation."


def eos_ids(agent):
    """Generation stop ids: EOS and pad, de-duplicated (Llama often has no pad, so pad = EOS)."""
    return sorted({agent.tok.eos_token_id, agent.tok.pad_token_id})


@torch.no_grad()
def chat(agent, sys_prompt, users, max_new, bs=16):
    """Generate with one agent, using its own chat template and tokenizer."""
    out = []
    agent.model.eval()
    for i in range(0, len(users), bs):
        prompts = [agent.tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}],
            tokenize=False, add_generation_prompt=True) for u in users[i:i + bs]]
        x = agent.tok(prompts, return_tensors="pt", padding=True).to(agent.model.device)
        with autocast():
            o = agent.model.generate(**x, max_new_tokens=max_new, do_sample=False, use_cache=True,
                                     eos_token_id=eos_ids(agent), pad_token_id=agent.tok.pad_token_id)
        out += [s.strip() for s in agent.tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
    return out


if KNOWN_PATH.exists():
    KNOWN = set(json.load(open(KNOWN_PATH)))
    print(f"loaded {len(KNOWN)} known-hop-1 ids from {KNOWN_PATH}")
else:
    ref_tok = AutoTokenizer.from_pretrained(REF_ID)
    ref_model = AutoModelForCausalLM.from_pretrained(REF_ID, torch_dtype=DTYPE, device_map={"": DEVICE},
                                                    attn_implementation="sdpa")
    ref = Agent(ref_model, ref_tok, "reader")
    qids = sorted({r["hop1_q"] for r in POOL["train"] + POOL["validation"]})
    qids = qids[:2000] if QUICK else qids          # quick mode: a capped reference pass
    pred = dict(zip(qids, first(chat(ref, SYS_ANS, [hop1_question(q) for q in qids], 16, bs=32))))
    KNOWN = {r["id"] for r in POOL["train"] + POOL["validation"]
             if r["hop1_q"] in pred and f1(pred[r["hop1_q"]], r["bridge"]) >= HP["known_f1"]}
    json.dump(sorted(KNOWN), open(KNOWN_PATH, "w"))
    print(f"computed {len(KNOWN)} known-hop-1 ids → {KNOWN_PATH}")
    del ref, ref_model
    free_memory()

# %% [markdown]
# ## 8. Stage shares and the dev set
#
# MuSiQue reuses a hop-1 fact in up to ten questions, so the training share is chosen by a hash of A's hop-1 page
# title, not by row: a later stage never trains on a fact the reader already saw in an earlier one.
#
# | stage | share of train |
# |---|---|
# | reader SFT | 0–30 % |
# | continuous channel | 30–75 % |
# | VQ | 75–100 % |
#
# The dev set is the first `N_DEV` clean validation questions (after the hop-1 filter) in the seeded order. In quick
# mode the training rows per stage are capped at `N_TRAIN`.

# %%
TRAIN_SHARE = {"reader": (0, 30), "cont": (30, 75), "vq": (75, 100)}


def stage_of(group):
    b = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return next(s for s, (lo, hi) in TRAIN_SHARE.items() if lo <= b < hi)


def take(split, stage=None, n_dev=None):
    rows = [r for r in POOL[split]
            if r["id"] not in KNOWN and (stage is None or stage_of(r["group"]) == stage)]
    if split == "validation":
        rows = rows[:n_dev or N_DEV]
    elif N_TRAIN:
        rows = rows[:N_TRAIN]
    assert rows, f"no rows left for split={split} stage={stage}"
    return {k: [r[k] for r in rows] for k in rows[0]}


DEV = take("validation")
print("dev questions:", len(DEV["question"]), "| per stage:",
      {s: len(take("train", s)["question"]) for s in TRAIN_SHARE})

# %% [markdown]
# ## 9. The shared channel
#
# The channel is model-independent:
#
# $$
# u = \frac{W^{s}_{A} h_A}{\lVert W^{s}_{A} h_A\rVert_{\mathrm{rms}}},\qquad
# v = s_B\,\frac{W^{r}_{B} u}{\lVert W^{r}_{B} u\rVert_{\mathrm{rms}}}
# $$
#
# where $\lVert x\rVert_{\mathrm{rms}}=\sqrt{\operatorname{mean}(x^2)+\epsilon}$ and $s_B$ is B's embedding RMS.
# Codebook entries live at the same unit RMS as $u$, so quantisation is a pure nearest-neighbour lookup:
#
# $$
# k=\arg\min_j \lVert u-c_j\rVert^2,\qquad \tilde u = c_k
# $$
#
# with a straight-through estimator $\hat u = u + (\tilde u-u).\mathrm{detach}$ and the VQ loss
#
# $$
# \mathcal L_{\mathrm{VQ}}=\lVert \mathrm{sg}(u)-c_k\rVert^2 + \beta\lVert u-\mathrm{sg}(c_k)\rVert^2 .
# $$
#
# Each model has its own send and recv head and its own slot parameters; only the codebook is shared.

# %%
class SharedChannel(nn.Module):
    def __init__(self, spec_a, spec_b, d_C, K, M, beta=0.25):
        super().__init__()
        self.d_C, self.K, self.M, self.beta = d_C, K, M, beta
        self.specs = {"a": spec_a, "b": spec_b}
        self.send = nn.ModuleDict({"a": nn.Linear(spec_a.hidden_size, d_C, bias=False),
                                   "b": nn.Linear(spec_b.hidden_size, d_C, bias=False)})
        self.recv = nn.ModuleDict({"a": nn.Linear(d_C, spec_a.hidden_size, bias=False),
                                   "b": nn.Linear(d_C, spec_b.hidden_size, bias=False)})
        self.slots = nn.ParameterDict({
            "a": nn.Parameter(torch.randn(K, spec_a.hidden_size) * spec_a.embedding_rms),
            "b": nn.Parameter(torch.randn(K, spec_b.hidden_size) * spec_b.embedding_rms)})
        self.codebook = nn.Parameter(torch.randn(M, d_C))
        self.mode = "continuous"

    def send_message(self, key, h):
        with no_autocast():
            u = self.send[key](h.float())
            return u / (u.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)

    def receive_message(self, key, u):
        with no_autocast():
            v = self.recv[key](u.float())
            return self.specs[key].embedding_rms * v / (v.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)

    def quantize(self, u):
        with no_autocast():
            C = self.codebook.float()
            ids = (u.pow(2).sum(-1, keepdim=True) - 2 * u @ C.T + C.pow(2).sum(-1)).argmin(-1)
            return ids, C[ids]

    def channel(self, u):
        with no_autocast():
            if self.mode == "continuous":
                return u, None, u.new_zeros(())
            ids, q = self.quantize(u)
            vq = F.mse_loss(q, u.detach()) + self.beta * F.mse_loss(u, q.detach())
            return u + (q - u).detach(), ids, vq

# %% [markdown]
# ## 10. Training primitives
#
# **Slot read-out.** A's prompt is embedded, the `K` slots are appended, and the last `K` hidden states are taken:
#
# $$
# h_A = \mathrm{LM}_A\big([\mathrm{emb}(x_A); q_1,\dots,q_K]\big)_{[-K:]}
# $$
#
# **Reader input.** B's prompt is embedded with B's tokenizer, the received vectors are inserted, and B's
# `"\nAnswer:"` suffix is appended as embeddings:
#
# $$
# e_B = [\mathrm{emb}_B(x_B); v_1,\dots,v_K; \mathrm{emb}_B(\text{"\\nAnswer:"})]
# $$
#
# **Loss.** Only answer tokens count (the first answer token and B's EOS included, padding excluded):
#
# $$
# \mathcal L = \mathrm{CE}\big(\mathrm{LM}_B(e_B)[\text{answer positions}],\ y\big) + \lambda_{\mathrm{VQ}}\mathcal L_{\mathrm{VQ}}
# $$
#
# Three optimiser groups: A's LoRA + slots + send head at `lr_send`, B's LoRA + recv head at `lr_recv`, the codebook
# at `lr_chan`. Gradient clipping is 1.0. bf16 needs no gradient scaler.

# %%
def pos_ids(mask):
    return (mask.cumsum(-1) - 1).clamp(min=0)


def slot_hidden(agent, texts, slots, max_len):
    x = agent.encode(texts, max_len)
    E = agent.model.get_input_embeddings()
    e = torch.cat([E(x.input_ids), slots.to(E.weight.dtype).expand(len(texts), -1, -1)], 1)
    m = torch.cat([x.attention_mask, x.attention_mask.new_ones(len(texts), slots.size(0))], 1)
    h = agent.model.get_base_model().model(inputs_embeds=e, attention_mask=m, position_ids=pos_ids(m),
                                           use_cache=False).last_hidden_state
    return h[:, -slots.size(0):]


def reader_inputs(agent, qs, ctxs, msg=None, notes=None):
    notes = notes or [""] * len(qs)
    head = [f"Question: {q}\nParagraphs:\n{c}\nMessage from colleague:{' ' + n if n else ''}"
            for q, c, n in zip(qs, ctxs, notes)]
    if msg is None:
        head = [h + "\nAnswer:" for h in head]
    x = agent.encode(head)
    E = agent.model.get_input_embeddings()
    e, m = E(x.input_ids), x.attention_mask
    if msg is not None:
        suf = agent.tok("\nAnswer:", add_special_tokens=False, return_tensors="pt").input_ids.to(e.device)
        e = torch.cat([e, msg.to(e.dtype), E(suf).expand(len(qs), -1, -1)], 1)
        m = torch.cat([m, m.new_ones(len(qs), msg.size(1) + suf.size(1))], 1)
    return e, m


def answer_logits(agent, e, m, answers):
    tok, dev = agent.tok, e.device
    ids = [tok(" " + a, add_special_tokens=False).input_ids[:HP["max_ans_len"] - 1] + [tok.eos_token_id]
           for a in answers]
    L = max(map(len, ids))
    a = torch.tensor([i + [tok.pad_token_id] * (L - len(i)) for i in ids], device=dev)
    am = torch.arange(L, device=dev)[None] < torch.tensor([len(i) for i in ids], device=dev)[:, None]
    E = agent.model.get_input_embeddings()
    e = torch.cat([e, E(a)], 1)
    m = torch.cat([m, am.long()], 1)
    h = agent.model.get_base_model().model(inputs_embeds=e, attention_mask=m, position_ids=pos_ids(m),
                                           use_cache=False).last_hidden_state
    h = h[:, -L - 1:-1][am]
    return agent.model.get_base_model().lm_head(h).float(), a[am]


def make_opt(groups, n_steps):
    groups = [g for g in groups if g["params"]]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    return opt, get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * n_steps)), n_steps)


def train_steps(rows, bs, n_steps, opt, sched, step_fn, tag, on_step=None):
    log = []
    it = iter(batches(rows, bs, shuffle=True))
    for step in tqdm(range(1, n_steps + 1), desc=tag):
        try:
            b = next(it)
        except StopIteration:
            it = iter(batches(rows, bs, shuffle=True))
            b = next(it)
        opt.zero_grad(set_to_none=True)
        with autocast():
            loss, stats = step_fn(b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]
                                       if p.grad is not None], 1.0)
        opt.step(); sched.step()
        log.append({"step": step, **stats})
        if on_step:
            on_step(step)
    return log


def a_prompts(b):
    return [f"Question: {q}\nYour paragraph:\n{c}" for q, c in zip(b["question"], b["a_ctx"])]

# %% [markdown]
# ## 11. Stage 0: reader SFT
#
# Before the channel exists, B learns the answer format and how to read a natural-language note. Four row types, as
# in v2: the full note, the terse note (K tokens), an empty note, and the full context. The full-context and
# empty-note rows teach the ceiling and the floor. Only B's LoRA trains here.
#
# The notes are written by A with its own chat template (full note: `SYS_NOTE`, at most 96 tokens; terse note: at
# most `K` tokens). The stage-0 sanity check reports B alone vs B + NL note on dev: the note must help, otherwise
# the reader, not the channel, is the problem.

# %%
SYS_NOTE = ("You have read one paragraph. A colleague has other paragraphs and must answer the question. "
            "Write a brief note (at most 40 words) with the facts from your paragraph they need. Facts only.")


def sys_terse(budget):
    return (f"You have read one paragraph. A colleague has other paragraphs and must answer the question. "
            f"Send them the single most useful fact from your paragraph in at most {max(1, budget * 3 // 4)} words. "
            f"No full sentences.")


def note_prompts(d):
    return [f"Question: {q}\nYour paragraph:\n{c}" for q, c in zip(d["question"], d["a_ctx"])]


def stage_reader(agents, channel, rows, dev, cfg, n_steps):
    set_trainable(agents, channel, b_lora=True)
    agents.a.model.train(); agents.b.model.train()
    sub = rows if N_NOTES is None else {k: v[:N_NOTES] for k, v in rows.items()}
    notes_full = chat(agents.a, SYS_NOTE, note_prompts(sub), 96)
    notes_terse = chat(agents.a, sys_terse(cfg["K"]), note_prompts(sub), cfg["K"])
    sft = {k: [] for k in ("question", "b_ctx", "note", "answer")}
    for i in range(len(sub["question"])):
        for note, ctx in ((notes_full[i], sub["b_ctx"][i]), (notes_terse[i], sub["b_ctx"][i])):
            sft["question"].append(sub["question"][i]); sft["b_ctx"].append(ctx)
            sft["note"].append(note); sft["answer"].append(sub["answer"][i])
        if i % 4 == 0:
            sft["question"].append(sub["question"][i]); sft["b_ctx"].append(sub["b_ctx"][i])
            sft["note"].append(""); sft["answer"].append(sub["answer"][i])
        elif i % 4 == 1:
            sft["question"].append(sub["question"][i]); sft["b_ctx"].append(sub["full_ctx"][i])
            sft["note"].append(""); sft["answer"].append(sub["answer"][i])

    def step(b):
        e, m = reader_inputs(agents.b, b["question"], b["b_ctx"], notes=b["note"])
        lg, tgt = answer_logits(agents.b, e, m, b["answer"])
        ce = F.cross_entropy(lg, tgt)
        return ce, {"ce": ce.item()}

    opt, sch = make_opt([{"params": lora_params(agents.b), "lr": cfg["lr_recv"]}], n_steps)
    log = train_steps(sft, cfg["bs"], n_steps, opt, sch, step, "stage0_reader")
    dev_notes = chat(agents.a, SYS_NOTE, note_prompts(dev), 64)
    f_none = score(answer_with(agents, channel, dev, cfg), dev)["F1"]
    f_note = score(answer_with(agents, channel, dev, cfg, notes=dev_notes), dev)["F1"]
    print(f"stage 0 dev: B alone {f_none:.1f} F1 | B + NL note {f_note:.1f} F1 "
          f"(note − none = {f_note - f_none:+.1f})")
    return {"log": log, "f1_none": f_none, "f1_note": f_note}

# %% [markdown]
# ## 12. Stage 1: continuous channel
#
# A sends, B receives, and only the answer cross-entropy is optimised. There are no anti-collapse terms: with the
# answer format already learned in stage 0, B can lower its loss only by reading the message. `sep` (mean cosine
# distance between different questions' messages) is monitored: it must not fall towards 0, which would mean A
# sends the same vector for every question.

# %%
def stage_continuous(agents, channel, rows, cfg, n_steps):
    channel.mode = "continuous"
    set_trainable(agents, channel, a_lora=True, b_lora=True, send=("a",), recv=("b",), slots=("a",))
    agents.a.model.train(); agents.b.model.train()
    groups = [{"params": lora_params(agents.a) + [channel.slots["a"]] + list(channel.send["a"].parameters()),
               "lr": cfg["lr_send"]},
              {"params": lora_params(agents.b) + list(channel.recv["b"].parameters()),
               "lr": cfg["lr_recv"]}]
    opt, sch = make_opt(groups, n_steps)

    def step(b):
        h = slot_hidden(agents.a, a_prompts(b), channel.slots["a"], cfg["max_a_len"])
        u = channel.send_message("a", h)
        msg, _, _ = channel.channel(u)
        v = channel.receive_message("b", msg)
        e, m = reader_inputs(agents.b, b["question"], b["b_ctx"], msg=v)
        lg, tgt = answer_logits(agents.b, e, m, b["answer"])
        ce = F.cross_entropy(lg, tgt)
        with torch.no_grad():
            z = F.normalize(u.detach().flatten(1), dim=-1)
            sep = (1 - z @ z.T)[~torch.eye(len(z), dtype=torch.bool, device=z.device)].mean()
        return ce, {"ce": ce.item(), "sep": float(sep)}

    return train_steps(rows, cfg["bs"], n_steps, opt, sch, step, "stage1_continuous")

# %% [markdown]
# ## 13. Stage 2: discrete abstract tokens (VQ)
#
# The continuous message is turned into `K` tokens from a vocabulary of `M` codes:
#
# 1. collect A's message vectors on the VQ training share and run k-means with `M` clusters; the centres become the
#    codebook (so no code starts "cold");
# 2. evaluate quantised **before** fine-tuning to see the raw cost of discretising;
# 3. fine-tune with the straight-through VQ loss above;
# 4. revive dead codes: every `reset_every` steps, codes used less than `1/(4M)` of the time are moved onto recent
#    message vectors.
#
# `utilization` is the share of codes in use and `distinct_messages` the number of different K-tuples on dev.

# %%
def get_messages(agents, channel, d, cfg):
    agents.a.model.eval()
    out = []
    with torch.no_grad():
        for b in batches(d, cfg["bs"]):
            h = slot_hidden(agents.a, a_prompts(b), channel.slots["a"], cfg["max_a_len"])
            out.append(channel.send_message("a", h).cpu())
    return torch.cat(out)


def stage_vq(agents, channel, rows, cfg, n_steps, reset_every=50):
    channel.mode = "continuous"
    e = get_messages(agents, channel, rows, cfg).flatten(0, 1).numpy()
    km = MiniBatchKMeans(cfg["M"], batch_size=4096, n_init=3, random_state=SEED).fit(e)
    with torch.no_grad():
        channel.codebook.copy_(torch.from_numpy(km.cluster_centers_).to(DEVICE))
    channel.mode = "vq"
    before = evaluate_pair(agents, channel, DEV, cfg)
    print(f"quantised before fine-tuning: real {before['real']['F1']:.1f} / shuffled {before['shuffled']['F1']:.1f} "
          f"| utilisation {100 * before['utilization']:.0f}% | distinct {before['distinct_messages']}")
    set_trainable(agents, channel, a_lora=True, b_lora=True, send=("a",), recv=("b",), slots=("a",), codebook=True)
    agents.a.model.train(); agents.b.model.train()
    groups = [{"params": lora_params(agents.a) + [channel.slots["a"]] + list(channel.send["a"].parameters()),
               "lr": cfg["lr_send"]},
              {"params": lora_params(agents.b) + list(channel.recv["b"].parameters()), "lr": cfg["lr_recv"]},
              {"params": [channel.codebook], "lr": cfg["lr_chan"]}]
    opt, sch = make_opt(groups, n_steps)
    usage, recent = torch.zeros(cfg["M"], dtype=torch.long), []

    def step(b):
        h = slot_hidden(agents.a, a_prompts(b), channel.slots["a"], cfg["max_a_len"])
        u = channel.send_message("a", h)
        msg, ids, vq = channel.channel(u)
        v = channel.receive_message("b", msg)
        e, m = reader_inputs(agents.b, b["question"], b["b_ctx"], msg=v)
        lg, tgt = answer_logits(agents.b, e, m, b["answer"])
        ce = F.cross_entropy(lg, tgt)
        usage.add_(torch.bincount(ids.flatten().cpu(), minlength=cfg["M"]))
        recent.append(u.detach().flatten(0, 1).cpu())
        del recent[:-8]
        return ce + cfg["lambda_vq"] * vq, {"ce": ce.item(), "vq": vq.item()}

    def on_step(step):
        if step % reset_every:
            return
        dead = (usage < usage.sum() / (4 * cfg["M"])).nonzero().flatten()
        pool = torch.cat(recent)
        if len(dead) and len(pool):
            channel.codebook.data[dead] = pool[torch.randint(len(pool), (len(dead),))].to(DEVICE)
        usage.zero_()

    log = train_steps(rows, cfg["bs"], n_steps, opt, sch, step, "stage2_vq", on_step)
    return {"log": log, "before_finetune": before}

# %% [markdown]
# ## 14. Evaluation
#
# Conditions, as in v2:
#
# - **real**: A's message;
# - **shuffled**: another question's message (the crucial control: `real − shuffled` is the only number that says
#   the message carries information);
# - **random**: random codes (VQ) or random unit-RMS vectors (continuous);
# - **none**: no message at all.
#
# F1/EM use the MuSiQue metric (best match over the answer and its aliases). Gates:
#
# | gate | test |
# |---|---|
# | G1 | `F1(real) − F1(shuffled) ≥ 5` and `F1(real) − F1(none) > 0` |
# | G2 | codebook utilisation ≥ 50 % |
# | G3 | `F1(vq) / F1(continuous) ≥ 90 %` |
#
# In addition, `sep` measures message diversity and `bits = K·log₂M` (VQ) or `K·d_C·16` (continuous) the message cost.

# %%
def message_variants(channel, e):
    e = e.to(DEVICE)
    if channel.mode == "vq":
        ids, _ = channel.quantize(e)
        C = channel.codebook.detach().float()
        return ids, {"real": C[ids], "shuffled": C[ids.roll(1, 0)],
                     "random": C[torch.randint_like(ids, channel.M)]}
    r = torch.randn_like(e)
    return None, {"real": e, "shuffled": e.roll(1, 0),
                  "random": r / (r.pow(2).mean(-1, keepdim=True).sqrt() + 1e-6)}


@torch.no_grad()
def answer_with(agents, channel, d, cfg, msg=None, notes=None):
    preds, offset = [], 0
    agents.b.model.eval()
    for b in batches(d, cfg["bs"]):
        n = len(b["question"])
        v = None if msg is None else channel.receive_message("b", msg[offset:offset + n].to(DEVICE))
        nt = None if notes is None else notes[offset:offset + n]
        offset += n
        e, m = reader_inputs(agents.b, b["question"], b["b_ctx"], msg=v, notes=nt)
        with autocast():
            o = agents.b.model.generate(inputs_embeds=e, attention_mask=m, max_new_tokens=cfg["max_ans_len"],
                                        do_sample=False, eos_token_id=eos_ids(agents.b),
                                        pad_token_id=agents.b.tok.pad_token_id)
        preds += [s.strip().split("\n")[0] for s in agents.b.tok.batch_decode(o, skip_special_tokens=True)]
    return preds


@torch.no_grad()
def evaluate_pair(agents, channel, d, cfg):
    e = get_messages(agents, channel, d, cfg)
    ids, variants = message_variants(channel, e)
    res = {k: score(answer_with(agents, channel, d, cfg, msg=v), d) for k, v in variants.items()}
    res["none"] = score(answer_with(agents, channel, d, cfg), d)
    z = F.normalize(e.flatten(1).float(), dim=-1)
    res["sep"] = float((1 - z @ z.T)[~torch.eye(len(z), dtype=torch.bool)].mean())
    if ids is not None:
        p = np.bincount(ids.flatten().numpy(), minlength=channel.M).astype(float)
        p /= p.sum()
        res["utilization"] = float((p > 1 / (4 * channel.M)).mean())
        res["distinct_messages"] = len({tuple(x) for x in ids.tolist()})
        res["bits"] = float(channel.K * math.log2(channel.M))
    else:
        res["bits"] = float(channel.K * channel.d_C * 16)
    return res


def gate(res_vq, res_cont):
    checks = [
        ("G1", "reads the message: F1(real) − F1(shuffled)", res_vq["real"]["F1"] - res_vq["shuffled"]["F1"], 5.0),
        ("G1", "beats no message: F1(real) − F1(none)", res_vq["real"]["F1"] - res_vq["none"]["F1"], 0.0),
        ("G2", "codebook utilisation (%)", 100 * res_vq.get("utilization", 0.0), 50.0),
        ("G3", "cost of discretising: F1(vq)/F1(cont) (%)",
         100 * res_vq["real"]["F1"] / max(res_cont["real"]["F1"], 1e-6), 90.0)]
    passed = {}
    for name, desc, value, need in checks:
        ok = value >= need
        passed[name] = passed.get(name, True) and ok
        print(f"{name} {desc:52s} {value:8.2f}  need ≥ {need:6.1f}  {'PASS' if ok else 'FAIL'}")
    return passed


def save_results(name, payload):
    path = RESULTS_DIR / f"{name}.json"
    json.dump(payload, open(path, "w"), indent=1, default=str)
    print("saved", path)


def show_pair(res):
    c, q = res["results"]["continuous"], res["results"]["vq"]
    print(f"\n{res['pair']['name']}  ({res['pair']['a']} → {res['pair']['b']})")
    print(f"{'condition':10s} {'F1 cont':>8s} {'F1 vq':>8s} {'EM vq':>8s}")
    for k in ("real", "shuffled", "random", "none"):
        print(f"{k:10s} {c[k]['F1']:8.1f} {q[k]['F1']:8.1f} {q[k]['EM']:8.1f}")
    print(f"sep {q['sep']:.3f} | bits {q['bits']:.0f} | distinct messages {q.get('distinct_messages', '-')}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.4))
    for tag, log in res["logs"].items():
        if isinstance(log, dict):
            log = log["log"]
        ax[0].plot([r["ce"] for r in log], label=tag)
    ax[0].set(title="training cross-entropy", xlabel="step", ylabel="CE (nats)")
    ax[0].legend(frameon=False)
    ax[1].bar(["real", "shuffled", "random", "none"], [q[k]["F1"] for k in ("real", "shuffled", "random", "none")])
    ax[1].set(title="VQ message conditions (F1)")
    for a in ax:
        a.grid(alpha=0.25)
        a.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    path = RESULTS_DIR / f"{res['pair']['name']}_training.png"
    plt.savefig(path, dpi=140)
    plt.show()
    plt.close(fig)
    print("saved", path)

# %% [markdown]
# ## 15. Checkpointing
#
# Only what trains is saved: the two LoRA adapters (`save_pretrained` writes adapters, not base weights), the channel
# (send/recv heads, slots, codebook) and the resolved configuration. `pair.json` keeps the HF ids so a checkpoint is
# self-describing.

# %%
def save_ckpt(path, agents, channel, cfg, pair):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    agents.a.model.save_pretrained(path / "agent_a")
    agents.b.model.save_pretrained(path / "agent_b")
    torch.save({"channel": channel.state_dict(), "config": cfg}, path / "channel.pt")
    json.dump(pair, open(path / "pair.json", "w"), indent=1)
    print("checkpoint saved to", path)

# %% [markdown]
# ## 16. The per-pair runner
#
# `run_pair` does the whole lifecycle for one pair and returns **only JSON-able data** (no tensors, no models), so
# the caller can delete it, free the GPU and load the next pair:
#
# 1. read both specs from `AutoConfig` and run `autoconfig` (no weights yet);
# 2. fall back to bf16 if bitsandbytes is missing;
# 3. load the pair (4-bit if the knob says so) and build the shared channel;
# 4. stage 0 → stage 1 → evaluate → stage 2 → evaluate;
# 5. run the gates and save the report.
#
# Large pairs get fewer quick-mode steps: a step with two 8B models is several times a 1.5B step.

# %%
def run_pair(pair):
    print(f"\n{'=' * 90}\n{pair['name']}: {pair['a']} → {pair['b']}\n{'=' * 90}")
    spec_a0, spec_b0 = spec_from_config("a", pair["a"]), spec_from_config("b", pair["b"])
    cfg = autoconfig(spec_a0, spec_b0)
    if cfg["load_4bit"] and importlib.util.find_spec("bitsandbytes") is None:
        print("bitsandbytes missing → bf16 with bs=1 (may OOM; install it with  !lab-add bitsandbytes )")
        cfg["load_4bit"], cfg["bs"] = False, 1
    big = spec_a0.n_params + spec_b0.n_params >= 4e9
    steps = {k: (max(8, v // 3) if big else v) for k, v in STEPS.items()}
    print(f"specs: d_A={spec_a0.hidden_size} d_B={spec_b0.hidden_size} | d_C={cfg['d_C']} | "
          f"bs={cfg['bs']} | 4bit={cfg['load_4bit']} | steps={steps}")

    agents, spec_a, spec_b = load_pair(pair, cfg)
    channel = SharedChannel(spec_a, spec_b, cfg["d_C"], cfg["K"], cfg["M"], cfg["beta_commit"])
    lens = [len(agents.a.tok(t, add_special_tokens=False).input_ids)
            for t in a_prompts(DEV)[:200]]
    print(f"A prompt tokens: p95={np.percentile(lens, 95):.0f} | cap max_a_len={cfg['max_a_len']}")

    logs = {}
    logs["reader"] = stage_reader(agents, channel, take("train", "reader"), DEV, cfg, steps["reader"])
    logs["cont"] = stage_continuous(agents, channel, take("train", "cont"), cfg, steps["cont"])
    res_cont = evaluate_pair(agents, channel, DEV, cfg)
    print(f"continuous dev: real {res_cont['real']['F1']:.1f} | shuffled {res_cont['shuffled']['F1']:.1f} | "
          f"none {res_cont['none']['F1']:.1f} | sep {res_cont['sep']:.3f}")
    logs["vq"] = stage_vq(agents, channel, take("train", "vq"), cfg, steps["vq"])
    res_vq = evaluate_pair(agents, channel, DEV, cfg)
    gates = gate(res_vq, res_cont)

    if SAVE_CKPT:
        save_ckpt(CKPT_DIR / pair["name"], agents, channel, cfg, pair)

    out = {"pair": pair, "config": cfg,
           "specs": {"a": asdict(spec_a), "b": asdict(spec_b)},
           "results": {"continuous": res_cont, "vq": res_vq},
           "gates": gates, "logs": logs}
    save_results(pair["name"], out)
    return out

# %% [markdown]
# ## 17. Pair 1: Qwen2.5-1.5B → Llama-3.2-1B
#
# The first cross-family pair: different hidden sizes (1536 vs 2048), different vocabularies (~151k vs ~128k) and
# different chat templates. Both fit comfortably in bf16 on the L40S.
#
# The cell runs the full lifecycle, prints the gate table and saves the report. The next cell plots it.

# %%
res = run_pair(PAIRS[0])
RESULTS[res["pair"]["name"]] = res
show_pair(res)
del res
free_memory()

# %% [markdown]
# ## 18. Pair 2: Llama-3.2-3B → Qwen3-4B
#
# A mid-size cross-family pair: 3B sending to 4B, with different hidden sizes, tokenizers and chat templates. The
# receiver is the larger model, so the channel cannot lean on the sender being the stronger one.

# %%
res = run_pair(PAIRS[1])
RESULTS[res["pair"]["name"]] = res
show_pair(res)
del res
free_memory()

# %% [markdown]
# ## 19. Pair 3: Llama-3.1-8B → Qwen2.5-7B
#
# The real target: 8B-class agents on both sides, with the roles flipped relative to the earlier pairs (Llama sends,
# Qwen receives) so no pair always has Qwen as the sender. `autoconfig` turns on 4-bit NF4 loading (two 8B models in
# bf16 would be ~30 GB of weights before activations), the batch drops to 2, and quick mode uses a third of the
# steps. If this pair struggles, the alignment warm-up in `PLAN.md` (stage 1a) is the next thing to try.

# %%
res = run_pair(PAIRS[2])
RESULTS[res["pair"]["name"]] = res
show_pair(res)
del res
free_memory()

# %% [markdown]
# ## 20. Results across the three pairs
#
# The summary is a single table plus a grouped bar chart. `real − shuffled` is the informative number: a high
# `real` with an equally high `shuffled` just means the reader is good at the task.
#
# Everything is saved to `mine/<run>/results/all_results.json` and can be re-loaded after a kernel restart.

# %%
def summary_table(results):
    head = f"{'pair':28s} {'cont':>6s} {'vq':>6s} {'shuf':>6s} {'none':>6s} {'util%':>6s} {'bits':>6s}"
    print(head); print("-" * len(head))
    rows = []
    for name, r in results.items():
        c, q = r["results"]["continuous"], r["results"]["vq"]
        row = (name, c["real"]["F1"], q["real"]["F1"], q["shuffled"]["F1"], q["none"]["F1"],
               100 * q.get("utilization", 0.0), q["bits"])
        rows.append(row)
        print(f"{name:28s} {row[1]:6.1f} {row[2]:6.1f} {row[3]:6.1f} {row[4]:6.1f} {row[5]:6.1f} {row[6]:6.0f}")
    return rows


rows = summary_table(RESULTS)
if rows:
    x = np.arange(len(rows))
    w = 0.26
    fig, ax = plt.subplots(figsize=(11, 3.8))
    for i, (label, idx) in enumerate([("real", 2), ("shuffled", 3), ("none", 4)]):
        ax.bar(x + (i - 1) * w, [r[idx] for r in rows], w, label=label)
    ax.set_xticks(x, [r[0] for r in rows], rotation=15)
    ax.set(title="VQ channel on the three pairs", ylabel="dev F1")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25, axis="y")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "summary.png", dpi=140)
    plt.show()
json.dump({k: {"results": v["results"], "gates": v["gates"], "config": v["config"]}
           for k, v in RESULTS.items()}, open(RESULTS_DIR / "all_results.json", "w"), indent=1, default=str)
print("saved", RESULTS_DIR / "all_results.json")

# %% [markdown]
# ## 21. Troubleshooting
#
# | symptom | likely cause | knob |
# |---|---|---|
# | `F1(real) ≈ F1(shuffled)` after 300 steps | B ignores the message slots | `lr_recv ×2`, check `sep > 0` |
# | `sep → 0` | A sends the same vector for every question; one model dominates | raise `lr_chan`, rebalance per-model LR |
# | `real − shuffled` passes but `real < none` | the message is informative but noisy | train longer, raise `K` |
# | big drop right after k-means | `M` too small for what the continuous channel carried | `M = 256` |
# | utilisation falls during VQ | codes die faster than resets revive them | reset every 50 steps, `lr_chan ×0.3` |
# | answers empty or cut | pad/EOS collision on a tokenizer without pad | pad falls back to EOS; check the generation EOS list |
# | absurd truncation | wrong tokenizer on one side | A uses T_A, B uses T_B; read the printed token stats |
# | CUDA OOM at load | two 8B models in bf16 | `load_4bit=True`, `bs=1`, gradient checkpointing |
# | host OOM while loading | both models instantiated on the CPU | load the first to the GPU before creating the second |
#
# **Between pairs** the `free_memory()` call is not optional: deleting the models and clearing the CUDA cache is
# what lets the next pair fit in the same kernel. Checkpoints are on disk, so nothing is lost.
