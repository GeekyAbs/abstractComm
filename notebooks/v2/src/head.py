# %%
!pip install -q -U transformers peft accelerate datasets

# %%
import collections, copy, contextlib, glob, hashlib, json, math, os, random, re, string, time
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from datasets import load_dataset
from huggingface_hub import snapshot_download
from peft import LoraConfig, PeftModel, get_peft_model
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

DEVICE, DTYPE = "cuda:0", torch.float16    # T4: fp16 everywhere (no hardware bf16)
N_GPU = torch.cuda.device_count()          # "GPU T4 x2" → 2: one full replica per GPU. Set N_GPU = 1 to fall back to a single GPU.
WORK = "/kaggle/working"
N_DEV = 500                                # dev = a fixed seeded sample of N_DEV clean 2-hop MuSiQue validation questions
SEED = 0
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

# Each stage trains on its own share of MuSiQue train (percent buckets of a hash of A's hop-1 paragraph title).
# MuSiQue reuses one hop-1 fact in up to ~10 questions; splitting by that fact, not by row, means a later stage never
# trains on a fact the reader already saw, so B can't answer from memory and has to read the message.
TRAIN_SHARE = {"reader": (0, 30), "cont": (30, 75), "vq": (75, 100)}

# Task + model config. Later notebooks overwrite this from the checkpoint's config.json.
CFG = dict(model="Qwen/Qwen2.5-1.5B-Instruct",
           data="dgslibisey/MuSiQue",      # MuSiQue-Ans v1.0 (Trivedi et al. 2022); we use its 2-hop questions only
           n_distract=4,                   # B's context = hop-2 gold paragraph + this many distractors
           K=8, M=64,                      # message slots; abstract vocabulary size (codebook entries)
           max_a_para=280, max_b_para=160, # token caps: A's paragraph; each of B's paragraphs (same cap for all, so length can't mark the gold one)
           max_a_len=320, max_ans_len=24, lora_r=16, lora_alpha=32)

def resolve_ckpt(name_or_repo):
    """A local dir, a Kaggle input (Add Input → the previous notebook's output) containing <name>/config.json, or a HF repo id."""
    if os.path.isdir(name_or_repo):
        return name_or_repo
    hits = glob.glob(f"/kaggle/input/**/{name_or_repo}/config.json", recursive=True)
    return os.path.dirname(hits[0]) if hits else snapshot_download(name_or_repo)

print([torch.cuda.get_device_name(i) for i in range(N_GPU)])
