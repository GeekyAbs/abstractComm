# %% [markdown]
# ## Task: split-context MuSiQue (2-hop)
# Every 2-hop MuSiQue question comes with its decomposition. "Who is the spouse of the Green performer?" is
# "Green >> performer" (Steve Hillage, from one paragraph), then "#1 >> spouse" (Miquette Giraudy, from another).
# - **A (researcher)** gets the question + the hop-1 paragraph. It can find the bridge (Steve Hillage) but not the answer.
# - **B (reader)** gets the question + the hop-2 paragraph + `n_distract` distractors, shuffled. It has the answer but
#   doesn't know which person the question is about. A's message only has to point B at the right entity.
#
# MuSiQue was built so the second hop can't be answered without the first. On top of that, every dropped question is
# counted and printed below:
# - drop it if the bridge isn't in A's clipped paragraph, the answer *is* in A's paragraph, or the answer isn't in B's
#   clipped gold paragraph;
# - drop it if the question itself names the bridge or the answer;
# - distractors never come from A's or B's gold Wikipedia page and never mention the bridge or the answer, so they can't leak hop 1 to B;
# - notebook 0 asks the base model the hop-1 sub-question closed-book and drops the questions it already knows,
#   since B could skip A on those. The ids are saved with the checkpoint, so every notebook uses the same questions.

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
    """Whole-word match after normalising. Possessives are stripped first, so "Steve Hillage's" counts as "Steve Hillage"."""
    a, t = norm_ans(answer), norm_ans(re.sub(r"['’]s\b", "", text))
    return bool(a) and f" {a} " in f" {t} "

def para(p):
    return f"{p['title']}: {' '.join(p['paragraph_text'].split())}"

def split_example(ex, n_distract, clip=lambda text, n: text):
    """A 2-hop MuSiQue example → A's and B's views, or a string saying why it's dropped. clip(text, n) caps a paragraph at n tokens."""
    if not ex["id"].startswith("2hop__"):
        return "not 2-hop"
    h1, h2 = ex["question_decomposition"]
    P = ex["paragraphs"]
    p1, p2 = P[h1["paragraph_support_idx"]], P[h2["paragraph_support_idx"]]
    bridge, answers = h1["answer"], [ex["answer"], *ex["answer_aliases"]]
    a_ctx, gold = clip(para(p1), CFG["max_a_para"]), clip(para(p2), CFG["max_b_para"])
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
    b = [gold, *[clip(para(p), CFG["max_b_para"]) for p in rng.sample(clean, n_distract)]]
    rng.shuffle(b)
    return {"id": ex["id"], "question": ex["question"], "answer": ex["answer"], "answers": answers,
            "hop1_q": h1["question"], "bridge": bridge, "group": norm_ans(p1["title"]),
            "a_ctx": a_ctx, "b_ctx": "\n".join(b), "full_ctx": a_ctx + "\n" + "\n".join(b)}

def stage_of(group):
    """Which stage's training share a question belongs to: a percent bucket of a hash of A's hop-1 page title."""
    b = int(hashlib.md5(group.encode()).hexdigest(), 16) % 100
    return next(s for s, (lo, hi) in TRAIN_SHARE.items() if lo <= b < hi)

def hop1_question(q):
    """MuSiQue writes about half its sub-questions as 'subject >> Wikidata property' ("owned by", "educated at", ...).
    Quoting the property reads sensibly for all 86 of them."""
    if ">>" not in q:
        return q
    subj, rel = (x.strip() for x in q.split(">>", 1))
    return f'What is the "{rel}" of {subj}?'

def _check_split():
    P = [{"idx": 0, "title": "Green (album)", "paragraph_text": "Green is an album by Steve Hillage.", "is_supporting": True},
         {"idx": 1, "title": "Miquette Giraudy", "paragraph_text": "Miquette Giraudy is the partner of Steve Hillage.", "is_supporting": True},
         {"idx": 2, "title": "Green (album)", "paragraph_text": "It was recorded in 1977.", "is_supporting": False},      # A's page
         {"idx": 3, "title": "Gong", "paragraph_text": "Gong featured Steve Hillage.", "is_supporting": False},             # names the bridge
         {"idx": 4, "title": "Nice", "paragraph_text": "Miquette Giraudy was born in Nice.", "is_supporting": False},       # names the answer
         *[{"idx": i, "title": f"D{i}", "paragraph_text": f"Unrelated text {i}.", "is_supporting": False} for i in range(5, 10)]]
    qd = [{"id": 1, "question": "Green >> performer", "answer": "Steve Hillage", "paragraph_support_idx": 0},
          {"id": 2, "question": "#1 >> spouse", "answer": "Miquette Giraudy", "paragraph_support_idx": 1}]
    ex = dict(id="2hop__1_2", question="Who is the spouse of the Green performer?", answer="Miquette Giraudy",
              answer_aliases=["M. Giraudy"], question_decomposition=qd, paragraphs=P)
    s = split_example(ex, 3)
    b = s["b_ctx"].split("\n")
    assert s["a_ctx"] == "Green (album): Green is an album by Steve Hillage." and s["bridge"] == "Steve Hillage"
    assert len(b) == 4 and "Miquette Giraudy: Miquette Giraudy is the partner of Steve Hillage." in b
    assert not any(t.startswith(("Green", "Gong", "Nice")) for t in b), b                 # leaky distractors excluded
    assert s == split_example(ex, 3) and s["answers"] == ["Miquette Giraudy", "M. Giraudy"]  # deterministic
    assert split_example(ex, 6) == "too few clean distractors"
    assert split_example({**ex, "id": "3hop1__1_2_3"}, 3) == "not 2-hop"
    assert split_example({**ex, "question": "Who is Steve Hillage's spouse?"}, 3) == "question names the bridge or answer"
    assert split_example({**ex, "answer": "Paris", "answer_aliases": []}, 3) == "answer not in B's gold paragraph"
    assert split_example({**ex, "answer": "Hillage", "answer_aliases": []}, 3) == "answer in A's paragraph"
    assert split_example(ex, 3, clip=lambda t, n: t[:8]) == "bridge not in A's paragraph"
    assert not has_answer("Parisian", "Paris") and has_answer("born in Paris.", "paris") and not has_answer("x", "The")
    assert hop1_question("Green >> performer") == 'What is the "performer" of Green?' and hop1_question("Who?") == "Who?"
    assert score(["M. Giraudy", "nobody"], {"answers": [["Miquette Giraudy", "M. Giraudy"], ["x"]]}) == {"F1": 50.0, "EM": 50.0}
    assert {stage_of(f"t{i}") for i in range(200)} == set(TRAIN_SHARE)

_check_split()

# %%
musique = load_dataset(CFG["data"])
tok = AutoTokenizer.from_pretrained(CFG["model"], padding_side="left")
EOS = tok.convert_tokens_to_ids("<|im_end|>")

def clip(text, n):
    ids = tok(text, add_special_tokens=False).input_ids
    return text if len(ids) <= n else tok.decode(ids[:n])

POOL = {}                                 # every clean 2-hop question per split, in a fixed seeded order
for split in ("train", "validation"):
    rows, why = [], collections.Counter()
    for ex in tqdm(musique[split], desc=split):
        s = split_example(ex, CFG["n_distract"], clip)
        if isinstance(s, str):
            why[s] += 1
        else:
            rows.append(s)
    if split == "validation":             # MuSiQue de-duplicates questions, not pages: drop dev questions whose hop-1 page is in train
        seen = {r["group"] for r in POOL["train"]}
        why["hop-1 page also in train"] = sum(r["group"] in seen for r in rows)
        rows = [r for r in rows if r["group"] not in seen]
    random.Random(SEED).shuffle(rows)
    POOL[split] = rows
    print(f"{split}: {len(rows)} clean 2-hop questions | dropped: {dict(why)}")
print("train questions per stage:", collections.Counter(stage_of(r["group"]) for r in POOL["train"]))

KNOWN = set(json.load(open(f"{CKPT_IN}/hop1_known.json"))) if CKPT_IN else None   # ids whose hop 1 the base model knows; notebook 0 computes it

def take(split, stage=None):
    """Clean questions without closed-book-known hop 1. Validation: the first N_DEV. Train: the given stage's share."""
    assert KNOWN is not None, "run the closed-book hop-1 test first (notebook 0)"
    rows = [r for r in POOL[split] if r["id"] not in KNOWN and (stage is None or stage_of(r["group"]) == stage)]
    rows = rows[:N_DEV] if split == "validation" else rows
    return {k: [r[k] for r in rows] for k in rows[0]}

def batches(d, bs, shuffle=False):
    idx = list(range(len(d["question"])))
    if shuffle:
        random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield {k: [v[j] for j in idx[i:i + bs]] for k, v in d.items()}

def split_stats(d, name):
    n = lambda xs: np.array([len(tok(x, add_special_tokens=False).input_ids) for x in xs])
    a, b = n(d["a_ctx"]), n(d["b_ctx"])
    print(f"{name}: {len(d['question'])} questions | A's paragraph {a.mean():.0f} tokens (max {a.max()}) | "
          f"B's paragraphs {b.mean():.0f} tokens (max {b.max()})")

def set_dev():
    global DEV, QUICK
    DEV = take("validation")
    QUICK = {k: v[:N_QUICK] for k, v in DEV.items()}
    split_stats(DEV, "dev")
    print("\nQ:", DEV["question"][0], "→", DEV["answer"][0], "\nA reads:", DEV["a_ctx"][0][:300], "\nB reads:", DEV["b_ctx"][0][:300], "...")

if KNOWN is not None:
    set_dev()

# %% [markdown]
# ## The two agents and the channel
# ```
# A: [Question + hop-1 paragraph] [q_1 … q_K] ──LoRA_A──> h at the K slots ──proj, RMS-norm──> e (K × d)
#        stage 1 (continuous): B receives e          stage 2 (vq): B receives codebook[nearest(e)], i.e. K ids from M codes
# B: [Question + paragraphs + "Message from colleague:"] [K vectors] ["\nAnswer:"] ──LoRA_B──> " answer<|im_end|>"
# ```
# - A and B are **two copies** of the base model, not two adapters on one. Non-reentrant gradient checkpointing re-runs
#   A's forward during the backward pass with whichever adapter is active *then*, which would silently give A the reader's weights.
# - Message vectors are scaled to the RMS of real token embeddings, so they can't blow up (no softmax to saturate).
# - The loss covers only the answer tokens, including the first one and `<|im_end|>`, and excludes padding.

# %%
def positions(mask):
    return (mask.cumsum(-1) - 1).clamp(min=0)

class AbstractComm(nn.Module):
    def __init__(self, device=DEVICE, a=None, b=None, chan=None):
        super().__init__()
        K, M = CFG["K"], CFG["M"]
        self.device, self.tok = device, copy.deepcopy(tok)   # own tokenizer per replica: fast tokenizers aren't thread-safe
        self.A, self.B = self._agent(a), self._agent(b)
        d = self.B.config.hidden_size
        self.rms = self.B.get_input_embeddings().weight.float().pow(2).mean().sqrt().item()
        self.query = nn.Parameter(torch.randn(K, d, device=device) * self.rms)
        self.proj = nn.Linear(d, d).to(device)
        self.codebook = nn.Parameter(torch.randn(M, d, device=device) * self.rms)   # stage 2 replaces it with k-means centres
        if chan:
            own = self.state_dict()
            self.load_state_dict({k: v for k, v in torch.load(chan, map_location=device).items() if v.shape == own[k].shape}, strict=False)
        self.suffix = self.tok("\nAnswer:", add_special_tokens=False, return_tensors="pt").input_ids.to(device)
        self.mode = "continuous"
        self.usage = torch.zeros(M, dtype=torch.long, device=device)   # stage 2 dead-code bookkeeping
        self.recent = torch.zeros(0, d, device=device)

    def _agent(self, path):
        base = AutoModelForCausalLM.from_pretrained(CFG["model"], dtype=DTYPE, device_map=self.device)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.config.use_cache = False
        if path:
            return PeftModel.from_pretrained(base, path, is_trainable=True)
        return get_peft_model(base, LoraConfig(r=CFG["lora_r"], lora_alpha=CFG["lora_alpha"], lora_dropout=0.05, task_type="CAUSAL_LM",
                                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))

    def msg_vectors(self, q, a_ctx):
        """A → (n, K, d) continuous message in fp32, RMS-normalised to the scale of token embeddings."""
        x = self.tok([f"Question: {a}\nYour paragraph:\n{c}" for a, c in zip(q, a_ctx)], return_tensors="pt", padding=True,
                     truncation=True, max_length=CFG["max_a_len"]).to(self.device)
        e = torch.cat([self.A.get_input_embeddings()(x.input_ids), self.query.to(DTYPE).expand(len(q), -1, -1)], 1)
        m = torch.cat([x.attention_mask, x.attention_mask.new_ones(len(q), CFG["K"])], 1)
        h = self.A.get_base_model().model(inputs_embeds=e, attention_mask=m, position_ids=positions(m), use_cache=False).last_hidden_state
        v = self.proj(h[:, -CFG["K"]:].float()).float()
        return self.rms * v * torch.rsqrt(v.pow(2).mean(-1, keepdim=True) + 1e-6)

    def quantize(self, e):
        """Nearest codebook entry per slot → ids (n, K) and the entries (n, K, d)."""
        with torch.autocast("cuda", enabled=False):
            C = self.codebook.float()
            ids = (e.float().pow(2).sum(-1, keepdim=True) - 2 * e.float() @ C.T + C.pow(2).sum(-1)).argmin(-1)
            return ids, C[ids]

    def channel(self, e):
        """What B receives. vq mode: the nearest codes with a straight-through gradient to A, plus the VQ loss
        (codebook term + 0.25 · commitment), measured in units of the embedding scale."""
        if self.mode == "continuous":
            return e, None, e.new_zeros(())
        ids, q = self.quantize(e)
        vq = (F.mse_loss(q, e.detach()) + 0.25 * F.mse_loss(e, q.detach())) / self.rms ** 2
        return e + (q - e).detach(), ids, vq

    def reader_inputs(self, q, ctx, msg=None, notes=None):
        """B's prompt as embeddings. The message is K vectors (msg), plain-text notes, or nothing (both None, or note "")."""
        notes = notes or [""] * len(q)
        head = [f"Question: {a}\nParagraphs:\n{c}\nMessage from colleague:{' ' + n if n else ''}" for a, c, n in zip(q, ctx, notes)]
        if msg is None:
            head = [h + "\nAnswer:" for h in head]
        x = self.tok(head, return_tensors="pt", padding=True).to(self.device)
        E, m = self.B.get_input_embeddings(), x.attention_mask
        e = E(x.input_ids)
        if msg is not None:
            e = torch.cat([e, msg.to(e.dtype), E(self.suffix).expand(len(q), -1, -1)], 1)
            m = torch.cat([m, m.new_ones(len(q), msg.size(1) + self.suffix.size(1))], 1)
        return e, m

    def answer_logits(self, e, m, answers):
        """Teacher-forced reader: logits at the answer positions only (memory-light) and their targets."""
        ids = [self.tok(" " + a + "<|im_end|>", add_special_tokens=False).input_ids[:CFG["max_ans_len"]] for a in answers]
        L = max(map(len, ids))
        a = torch.tensor([i + [self.tok.pad_token_id] * (L - len(i)) for i in ids], device=self.device)
        am = torch.arange(L, device=self.device)[None] < torch.tensor([len(i) for i in ids], device=self.device)[:, None]
        e = torch.cat([e, self.B.get_input_embeddings()(a)], 1)
        m = torch.cat([m, am.long()], 1)
        h = self.B.get_base_model().model(inputs_embeds=e, attention_mask=m, position_ids=positions(m), use_cache=False).last_hidden_state
        h = h[:, -L - 1:-1][am]                       # position t predicts answer token t+1; the last prompt position predicts the first
        return self.B.get_base_model().lm_head(h).float(), a[am]

    def forward(self, b):
        e = self.msg_vectors(b["question"], b["a_ctx"])
        x, ids, vq = self.channel(e)
        lg, tgt = self.answer_logits(*self.reader_inputs(b["question"], b["b_ctx"], x), b["answer"])
        return F.cross_entropy(lg, tgt), vq, e, ids

    @torch.no_grad()
    def read(self, e, m):
        with torch.autocast("cuda", dtype=DTYPE):
            out = self.B.generate(inputs_embeds=e, attention_mask=m, max_new_tokens=CFG["max_ans_len"], do_sample=False, use_cache=True,
                                  repetition_penalty=1.0, eos_token_id=[EOS, self.tok.pad_token_id], pad_token_id=self.tok.pad_token_id)
        return [s.strip().split("\n")[0] for s in self.tok.batch_decode(out, skip_special_tokens=True)]

# %% [markdown]
# ## Two GPUs: one replica per GPU, gradients merged on cuda:0
# The optimizer lives on replica 0. After every step the other replicas get its weights. `N_GPU = 1` works too.

# %%
def lora_params(agent):
    return [p for n, p in agent.named_parameters() if "lora_" in n and ".default" in n]

def chan_params(s):
    return [s.query, *s.proj.parameters(), s.codebook]

def shared_params(s):
    """Everything that trains, in the same order on every replica."""
    return lora_params(s.A) + lora_params(s.B) + chan_params(s)

def set_trainable(a, b, chan):
    for s in REPLICAS:
        for agent, on in ((s.A, a), (s.B, b)):
            for n, p in agent.named_parameters():
                p.requires_grad = on and "lora_" in n and ".default" in n
        for p in chan_params(s):
            p.requires_grad = chan

def make_opt(total_steps, lr_a, lr_b, lr_chan):
    groups = [{"params": ps, "lr": lr} for ps, lr in ((lora_params(system.A), lr_a), (lora_params(system.B), lr_b),
                                                     (chan_params(system), lr_chan)) if lr > 0]
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    return opt, get_cosine_schedule_with_warmup(opt, max(1, int(0.05 * total_steps)), total_steps)

@torch.no_grad()
def merge_grads():
    """Sum every replica's gradients into replica 0, then clear them."""
    for s in REPLICAS[1:]:
        for p0, p1 in zip(shared_params(system), shared_params(s)):
            if p1.grad is not None:
                g = p1.grad.to(p0.device)
                p0.grad = g if p0.grad is None else p0.grad.add_(g)
                p1.grad = None

@torch.no_grad()
def sync_replicas():
    for s in REPLICAS[1:]:
        for p0, p1 in zip(shared_params(system), shared_params(s)):
            p1.copy_(p0)

scaler = torch.amp.GradScaler("cuda")
def opt_step(opt, sch):
    merge_grads()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"] if p.grad is not None], 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sch.step()
    sync_replicas()

def run_parallel(fn, args):
    """fn(REPLICAS[i], args[i]) on every GPU at once (threads; CUDA work releases the GIL). Exceptions re-raise here."""
    if len(args) == 1:
        return [fn(REPLICAS[0], args[0])]
    with ThreadPoolExecutor(len(args)) as ex:
        return list(ex.map(fn, REPLICAS[:len(args)], args))

def sharded(fn, d):
    """Split dataset d into one contiguous shard per GPU, run fn(replica, shard) in parallel, re-join in order."""
    n, k = len(next(iter(d.values()))), min(len(REPLICAS), len(next(iter(d.values()))))
    cuts = [n * i // k for i in range(k + 1)]
    out = run_parallel(fn, [{key: v[cuts[i]:cuts[i + 1]] for key, v in d.items()} for i in range(k)])
    return torch.cat([o.to(DEVICE) for o in out]) if torch.is_tensor(out[0]) else sum(out, [])

@contextlib.contextmanager
def one_gpu():
    """Run the sharded helpers on cuda:0 only (latency timing)."""
    rest = REPLICAS[1:]
    del REPLICAS[1:]
    try:
        yield
    finally:
        REPLICAS.extend(rest)

LOG = []
def train_loop(data, n_steps, micro_fn, tag, lrs, eval_fn, on_step=None):
    """micro_fn(replica, batch) → (loss, {stat: float}) runs on every GPU at once. One optimizer step = EFF_BATCH examples."""
    opt, sch = make_opt(n_steps, *lrs)
    accum = max(1, EFF_BATCH // (BS * len(REPLICAS)))

    def work(r, b):
        r.train()
        with torch.autocast("cuda", dtype=DTYPE):
            loss, st = micro_fn(r, b)
        scaler.scale(loss / (accum * len(REPLICAS))).backward()
        return st

    step = micro = 0
    pbar = tqdm(total=n_steps, desc=tag)
    while step < n_steps:
        it = batches(data, BS, shuffle=True)
        for group in zip(*[it] * len(REPLICAS)):    # one micro-batch per GPU
            stats = run_parallel(work, list(group))
            micro += 1
            if micro % accum:
                continue
            opt_step(opt, sch)
            step += 1
            pbar.update()
            LOG.append(dict(phase=tag, step=step, **{k: float(np.mean([s[k] for s in stats])) for k in stats[0]}))
            if on_step:
                on_step(step)
            if step % EVAL_EVERY == 0 or step == n_steps:
                LOG[-1].update(eval_fn())
                tqdm.write(f"[{tag} {step}/{n_steps}] " + " ".join(f"{k}={v:.4g}" for k, v in LOG[-1].items() if k not in ("phase", "step")))
            if step == n_steps:
                break
    pbar.close()

system = AbstractComm(DEVICE, **LOAD)             # replica 0 on cuda:0: holds the optimizer, gets saved
REPLICAS = [system] + [AbstractComm(f"cuda:{i}", **LOAD) for i in range(1, N_GPU)]
sync_replicas()                                   # identical random init of query/proj/codebook everywhere
scaler.scale(torch.ones((), device=DEVICE))       # create the loss-scale state on cuda:0 before any threads use it
print("GPU memory after load:", [f"{torch.cuda.memory_allocated(i) / 1e9:.1f} GB" for i in range(N_GPU)])

# %% [markdown]
# ## Evaluation toolkit (identical in every notebook)
# Conditions: **real** (A's message), **shuffled** (another question's message), **random** (random codes or vectors),
# **none** (no message at all). `real − shuffled` is the number that says whether the message carries information.

# %%
def get_vectors(d, bs=16):
    """A's continuous message (n, K, d) for every example, gathered on cuda:0."""
    @torch.no_grad()
    def one(r, shard):
        r.eval()
        out = []
        for b in batches(shard, bs):
            with torch.autocast("cuda", dtype=DTYPE):
                out.append(r.msg_vectors(b["question"], b["a_ctx"]))
        return torch.cat(out)
    return sharded(one, d)

def answer_with(d, msg=None, notes=None, bs=16):
    """B's greedy answers. The message is (n, K, d) vectors, a list of text notes, or nothing."""
    extra = {**({"msg": msg} if msg is not None else {}), **({"note": notes} if notes is not None else {})}
    @torch.no_grad()
    def one(r, shard):
        r.eval()
        preds = []
        for b in batches(shard, bs):
            v = torch.stack(b["msg"]).to(r.device) if "msg" in b else None
            with torch.autocast("cuda", dtype=DTYPE):
                e, m = r.reader_inputs(b["question"], b["b_ctx"], v, b.get("note"))
            preds += r.read(e, m)
        return preds
    return sharded(one, {**d, **extra})

def corrupt(ids, rate):
    """Channel noise: each token replaced by a uniformly random code with probability `rate`."""
    return torch.where(torch.rand(ids.shape, device=ids.device) < rate, torch.randint_like(ids, CFG["M"]), ids)

def message_variants(e, noise=()):
    """B's input for each condition, built from A's vectors e. Returns (code ids or None, {condition: (n, K, d)})."""
    if system.mode == "vq":
        ids, _ = system.quantize(e)
        C = system.codebook.detach().float()
        return ids, {"real": C[ids], "shuffled": C[ids.roll(1, 0)], "random": C[torch.randint_like(ids, CFG["M"])],
                     **{f"noise={p}": C[corrupt(ids, p)] for p in noise}}
    r = torch.randn_like(e)
    return None, {"real": e, "shuffled": e.roll(1, 0), "random": system.rms * r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True))}

@torch.no_grad()
def msg_stats(e, ids=None):
    """sep = mean cosine distance between different examples' messages (0 = everyone gets the same message).
    With codes, also utilization, usage entropy, distinct messages and the rank-frequency fit (power law vs exponential)."""
    z = F.normalize(e.flatten(1).float(), dim=-1)
    out = {"sep": float((1 - z @ z.T)[~torch.eye(len(z), dtype=torch.bool, device=z.device)].mean())}
    if ids is None:
        return out
    M = CFG["M"]
    counts = np.bincount(ids.flatten().cpu().numpy(), minlength=M)
    p = counts / counts.sum()
    out.update(utilization=float((p > 1 / (4 * M)).mean()), usage_entropy_bits=float(-(p[p > 0] * np.log2(p[p > 0])).sum()),
               max_entropy_bits=math.log2(M), distinct_messages=len({tuple(m) for m in ids.tolist()}), n=len(ids), usage=counts.tolist())
    f = np.sort(counts[counts > 0])[::-1].astype(float)
    if len(f) >= 3:   # a power law is linear in log-log, an exponential is linear in log-linear
        rank, y = np.arange(1, len(f) + 1), np.log(f)
        def r2_slope(x):
            c = np.polyfit(x, y, 1)
            return float(1 - np.var(y - np.polyval(c, x)) / np.var(y)), float(c[0])
        (out["zipf_r2_powerlaw"], slope), (out["zipf_r2_exponential"], _) = r2_slope(np.log(rank)), r2_slope(rank)
        out["zipf_alpha"] = -slope
    return out

def evaluate(d, conds=("real", "shuffled", "random", "none"), noise=()):
    e = get_vectors(d)
    ids, variants = message_variants(e, noise)
    preds = {c: answer_with(d, None if c == "none" else variants[c]) for c in [*conds, *[f"noise={p}" for p in noise]]}
    res = {c: score(p, d) for c, p in preds.items()}
    res["message"] = msg_stats(e, ids)
    return res, ids, preds

def quick_eval():
    res, ids, _ = evaluate(QUICK, conds=("real", "shuffled"))
    out = {"F1_real": res["real"]["F1"], "F1_shuf": res["shuffled"]["F1"], "sep": res["message"]["sep"]}
    if ids is not None:
        out.update(used=res["message"]["utilization"], msgs=res["message"]["distinct_messages"])
    return out

SYS_ANS = "Answer the question with a short phrase only (an entity, number, date, or yes/no). No explanation."
SYS_NOTE = ("You have read one paragraph. A colleague has other paragraphs and must answer the question. "
            "Write a brief note (at most 40 words) with the facts from your paragraph they need. Facts only.")
def sys_terse(budget):
    return (f"You have read one paragraph. A colleague has other paragraphs and must answer the question. "
            f"Send them the single most useful fact from your paragraph in at most {max(1, budget * 3 // 4)} words. No full sentences.")
NOTE_TOKENS = 96

def note_prompts(d):
    return [f"Question: {q}\nYour paragraph:\n{c}" for q, c in zip(d["question"], d["a_ctx"])]

def chat(sys_prompt, users, max_new, bs=8):
    """Base model (B with adapters off) on chat prompts, split across GPUs."""
    @torch.no_grad()
    def one(r, shard):
        r.eval()
        out, us = [], shard["u"]
        with r.B.disable_adapter():
            for i in tqdm(range(0, len(us), bs), desc="generate", leave=False, disable=r is not system):
                p = [r.tok.apply_chat_template([{"role": "system", "content": sys_prompt}, {"role": "user", "content": u}],
                                               tokenize=False, add_generation_prompt=True) for u in us[i:i + bs]]
                x = r.tok(p, return_tensors="pt", padding=True).to(r.device)
                with torch.autocast("cuda", dtype=DTYPE):
                    o = r.B.generate(**x, max_new_tokens=max_new, do_sample=False, use_cache=True, repetition_penalty=1.0,
                                     eos_token_id=[EOS, r.tok.pad_token_id], pad_token_id=r.tok.pad_token_id)
                out += [s.strip() for s in r.tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)]
        return out
    return sharded(one, {"u": users})

def table(scores):
    """One row per condition: F1 and EM."""
    print(f"{'condition':28s} {'F1':>6s} {'EM':>6s}")
    for c, s in scores.items():
        if isinstance(s, dict) and "F1" in s:
            print(f"{c:28s} {s['F1']:6.1f} {s['EM']:6.1f}")

def gate(rows):
    """'gate' rows must pass before the next notebook; 'target' rows are the final goals and may still be open here."""
    print(f"{'kind':7s} {'check':62s} {'value':>8s}  {'need':>6s}  result")
    for kind, name, v, need in rows:
        op, t = need.split()
        ok = {">=": v >= float(t), ">": v > float(t), "<=": v <= float(t)}[op]
        print(f"{kind:7s} {name:62s} {v:8.2f}  {need:>6s}  {'PASS' if ok else 'FAIL'}")

def efficiency(f1_abstract, label):
    """Message cost against F1, all with the same trained reader. Abstract bits = K·log2(M) (continuous: K·d fp16 numbers).
    NL bits: tokens·log2(vocab) is an upper bound, raw-deflate size of the text a tighter one."""
    lv = math.log2(len(tok))
    rows = [("no message", 0, 0, 0, BASE["trained"]["none"]["F1"])]
    rows += [(f"NL note ({k})", s["tokens"], s["tokens"] * lv, s["deflate_bits"], BASE["trained"][f"nl_{k}"]["F1"]) for k, s in BASE["notes"].items()]
    bits = CFG["K"] * (math.log2(CFG["M"]) if system.mode == "vq" else 16 * system.B.config.hidden_size)
    rows.append((label, CFG["K"], bits, bits, f1_abstract))
    print(f"{'message':24s} {'tokens':>7s} {'bits (vocab)':>13s} {'bits (deflate)':>15s} {'F1':>6s}")
    for name, t, b1, b2, f in rows:
        print(f"{name:24s} {t:7.1f} {b1:13.0f} {b2:15.0f} {f:6.1f}")
    return rows

def latency(d, bs, n=96):
    """ms per example, end to end on one GPU: A writes the message, B answers. Abstract: one forward pass of A.
    NL: A decodes a note token by token (base model, as in the NL baseline), then B reads it."""
    d = {k: v[:n] for k, v in d.items()}
    abstract = lambda: answer_with(d, message_variants(get_vectors(d, bs))[1]["real"], bs=bs)
    nl = lambda: answer_with(d, notes=chat(SYS_NOTE, note_prompts(d), NOTE_TOKENS, bs), bs=bs)
    def timed(fn):
        fn()                                      # warm-up (kernel selection, allocator)
        torch.cuda.synchronize(); t = time.perf_counter(); fn(); torch.cuda.synchronize()
        return 1000 * (time.perf_counter() - t) / n
    with one_gpu():
        return {"abstract_ms": timed(abstract), "nl_ms": timed(nl)}

def rolling(x, w=25):
    x = np.asarray(x, float)
    return np.convolve(x, np.ones(w) / w, "valid") if len(x) > w else x

def plot_training(path):
    BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#8a8a85", "#2f9e5b"
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    y = rolling([r["ce"] for r in LOG])
    axes[0].plot(np.arange(len(LOG))[len(LOG) - len(y):], y, color=BLUE, lw=2)
    axes[0].set(title="Answer cross-entropy (rolling mean)", xlabel="optimizer step", ylabel="CE (nats)")
    ev = [i for i, r in enumerate(LOG) if "F1_real" in r]
    axes[1].plot(ev, [LOG[i]["F1_real"] for i in ev], color=BLUE, lw=2, marker="o", ms=5, label="real message")
    axes[1].plot(ev, [LOG[i]["F1_shuf"] for i in ev], color=ORANGE, lw=2, marker="o", ms=5, label="shuffled message")
    axes[1].axhline(BASE["trained"]["none"]["F1"], color=GRAY, lw=1.5, ls="--", label="no message (full dev)")
    axes[1].axhline(BASE["trained"]["nl_full"]["F1"], color=GREEN, lw=1.5, ls="--", label="NL note (full dev)")
    axes[1].set(title=f"Dev F1 during training (first {N_QUICK} dev questions)", xlabel="optimizer step", ylabel="F1")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.show()

def show_samples(d, ids, preds, n=8):
    for i in range(n):
        msg = " ".join(f"<{t}>" for t in ids[i].tolist()) if ids is not None else "(continuous)"
        print(f"Q: {d['question'][i]}\n   gold: {d['answer'][i]} | msg: {msg}\n"
              f"   real → {preds['real'][i]!r} | shuffled → {preds['shuffled'][i]!r}")

def save_ckpt(path, agents=("researcher", "reader")):
    os.makedirs(path, exist_ok=True)
    for name in agents:
        (system.A if name == "researcher" else system.B).save_pretrained(f"{path}/{name}", selected_adapters=["default"])
    torch.save({k: v for k, v in system.state_dict().items() if k.split(".")[0] in ("query", "proj", "codebook")}, f"{path}/channel.pt")
    for name, obj in [("config", CFG), ("baselines", BASE), ("reports", REPORTS), (f"log_{PHASE}", LOG), ("hop1_known", sorted(KNOWN))]:
        with open(f"{path}/{name}.json", "w") as f:
            json.dump(obj, f, indent=1, default=str)
    print("saved", path)

REPORTS = json.load(open(f"{CKPT_IN}/reports.json")) if CKPT_IN else {}
BASE = json.load(open(f"{CKPT_IN}/baselines.json")) if CKPT_IN else None
