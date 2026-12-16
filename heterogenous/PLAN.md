# HeteroComm Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a pair-agnostic latent communication channel between two different LLMs (any Qwen/Llama/Mistral pair) that auto-configures itself from each model's spec, trains a shared discrete message vocabulary, and can adapt to a new pair without retraining the codebook.

**Architecture:** Each agent keeps its own tokenizer and frozen base model. A `ModelSpec` is auto-detected per model. K learned query slots on the sender produce hidden states that a per-model send head maps into a model-independent channel space; a shared codebook quantizes there; a per-model receive head maps back into the receiver's embedding space at the receiver's RMS. `autoconfig` derives the whole run configuration from the pair. Milestone 0 reproduces v2 with a direct per-pair bridge to validate the refactor; Milestone 1 introduces the shared space.

**Tech Stack:** Python 3.10+, PyTorch (bf16 on L40S), transformers, peft, datasets, scikit-learn (k-means), pytest.

**Spec:** `heterogenous/AGENT.md`

---

## Global Constraints

- One L40S 48 GB, single process, bf16. No multi-GPU replication, no Kaggle paths.
- MuSiQue only, `n_distract = 4`. `notebooks/v2/` is the reference and is read-only. `notebooks/v1/` is out of scope and must not be read or reused.
- The hop-1 "known" filter is computed **once** with the fixed reference reader (P0: Qwen2.5-1.5B-Instruct) and persisted. A pair's own hop-1 knowledge is reported as a covariate but never changes the example set.
- Each agent encodes with its own tokenizer. No token id crosses between agents.
- The K-slot message is the only information path between A and B.
- Base weights frozen; only LoRA, slots, send/receive heads and the codebook train.
- `d_C` is global to a channel; pairs with different `d_C` cannot share a codebook.
- Every pair sees the same MuSiQue examples (word-based clipping, seeded order).
- `SEED = 0`, deterministic dev set of 500 questions.
- 8B-class pairs must fit in 48 GB via `load_4bit` + gradient checkpointing when needed; 32 GB system RAM means models are loaded to the GPU one at a time.

## Review Focus

1. **Tokenizer mismatch.** A's prompt, B's prompt and B's answer targets must each use the right tokenizer. A wrong one never crashes: it silently changes truncation, EOS and the loss mask. Pinned in Task 3 and Task 6.
2. **Embedding-scale mismatch.** The message must enter B at B's measured embedding RMS. 4-bit loading changes that RMS, so it is re-measured after loading. Pinned in Task 4, Task 8 and Task 12.
3. **Pad/EOS collision.** Llama has no pad token; falling back to EOS as pad can end generation on the first step or corrupt the loss mask. Pinned in Task 3 and Task 6.
4. **Shared-space collapse.** One model can dominate joint training and every message becomes the same point (`sep → 0`, one code used). Pinned in Task 8 and the Task 13 gate.
5. **Memory.** Two 8B models plus activations on 48 GB, loaded through 32 GB RAM, can OOM before any test runs. Pinned in Task 2 (load/bs decision) and Task 10 (peak memory logged).

---

## File Structure

```
heterogenous/
  AGENT.md
  PLAN.md
  SKILL.md
  hetero/
    __init__.py
    spec.py        # ModelSpec, detect_spec, lora_targets
    config.py      # RunConfig, PairSpec, autoconfig, check_channel_compatible, load_pairs
    agents.py      # Agent (own tokenizer/base/LoRA), prompt builders
    channel.py     # Channel protocol, PairBridge (M0), SharedChannel (M1+), VQ helpers
    data.py        # MuSiQue pool, word clipping, stages, hop-1 filter, batching
    train.py       # stages 0/1/1a/2, adaptation, checkpointing
    evaluate.py    # conditions, message stats, score, gates, efficiency, latency
    run.py         # CLI entrypoint
  tests/
    conftest.py    # TinyLM / TinyTok / fake ModelSpec doubles
    test_spec.py
    test_config.py
    test_agents.py
    test_channel.py
    test_data.py
    test_train.py
    test_evaluate.py
  configs/
    pairs.yaml
  data/
    hop1_known_ref.json   # computed once in Task 7, committed for reproducibility
  .gitignore              # runs/**/ckpt*/ and *.pt weights; reports stay tracked
```

`tests/conftest.py` holds the shared doubles: `TinyLM`/`TinyTok`/`fake_cfg`/`fake_tok` (Task 1), `spec_a`/`spec_b`/`spec_1_5b`/`spec_8b`/`spec_factory` (Task 2), `tok_a`/`tok_b`/`tok_b_no_pad` (Task 3), `tiny_pair`/`four_rows`/`reader_rows` (Task 6), `specs` (Task 8). `tok_a` and `tok_b` deliberately have different EOS ids, so a tokenizer mix-up fails a test instead of passing quietly.

---

## Milestone 0 — One pair end-to-end (per-pair bridge)

Deliverable: the v2 pipeline runs with two *different* models on one GPU, and the homogeneous control still passes v2's gates.

### Task 1: `ModelSpec` detection

**Files:**
- Create: `heterogenous/hetero/spec.py`
- Modify: `heterogenous/tests/conftest.py` (add the `TinyLM`, `TinyTok`, `fake_cfg`, `fake_tok` doubles)
- Test: `heterogenous/tests/test_spec.py`

**Interfaces:**
- Produces: `ModelSpec`, `detect_spec(name: str, hf_id: str, model: nn.Module, tok) -> ModelSpec`, `lora_targets(model: nn.Module) -> tuple[str, ...]`, `spec_from_config(name: str, hf_id: str) -> ModelSpec`

- [ ] **Step 1: Write the failing test**

```python
import pytest
from types import SimpleNamespace
from hetero.spec import detect_spec, lora_targets

def test_detect_spec_reads_the_model_not_globals():
    m = TinyLM(vocab=10, d=4)                     # tests/conftest.py
    tok = SimpleNamespace(eos_token_id=2, pad_token_id=None)
    s = detect_spec("tiny", "tiny/model", m, tok)
    assert (s.hidden_size, s.vocab_size) == (4, 10)
    assert s.eos_token_id == 2 and s.pad_token_id == 2      # pad falls back to eos
    assert s.n_params == sum(p.numel() for p in m.parameters())
    assert s.embedding_rms == pytest.approx(m.emb.weight.float().pow(2).mean().sqrt().item())
    assert set(s.lora_targets) == {"q_proj", "k_proj", "v_proj", "o_proj"}

def test_lora_targets_fall_back_to_linear_layers():
    m = TinyLM(vocab=10, d=4, attn_names=("query", "key", "value"))
    assert set(lora_targets(m)) == {"query", "key", "value"}  # every 2-D Linear except lm_head/emb

def test_spec_from_config_builds_a_meta_model_without_weights(monkeypatch, fake_cfg, fake_tok):
    monkeypatch.setattr(spec_mod.AutoConfig, "from_pretrained", lambda hf: fake_cfg)
    monkeypatch.setattr(spec_mod.AutoModelForCausalLM, "from_config", lambda c: TinyLM(vocab=c.vocab_size, d=c.hidden_size))
    monkeypatch.setattr(spec_mod.AutoTokenizer, "from_pretrained", lambda hf: fake_tok)
    s = spec_from_config("tiny", "tiny/model")
    assert s.hidden_size == 4 and s.n_params > 0
    assert s.embedding_rms == 0.02          # the only estimate; re-measured at load
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_spec.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.spec'`

- [ ] **Step 3: Implement**

`ModelSpec` as in `AGENT.md` §3 plus `n_params: int`. `detect_spec` reads `model.config` for `num_hidden_layers`, the input embedding weight for hidden/vocab, `tok.eos_token_id`, `tok.pad_token_id or tok.eos_token_id`, the fp32 embedding RMS, and `sum(p.numel())`. `lora_targets` returns the intersection of the v2 suffix set with the module names, and falls back to all 2-D `nn.Linear` except `lm_head` and the input embedding when fewer than three match. `spec_from_config` builds the model on the `meta` device from `AutoConfig` (`with torch.device("meta"): AutoModelForCausalLM.from_config(cfg)`), so no weights are downloaded: `hidden_size`, `n_params` and `lora_targets` are exact, and `embedding_rms` is the documented estimate `0.02`, re-measured at load.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_spec.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/spec.py heterogenous/tests/test_spec.py
git commit -m "feat(hetero): ModelSpec auto-detection"
```

### Task 2: `RunConfig` and the control knob v0

**Files:**
- Create: `heterogenous/hetero/config.py`
- Test: `heterogenous/tests/test_config.py`

**Interfaces:**
- Consumes: `ModelSpec` from Task 1
- Produces: `PairSpec(a: ModelSpec, b: ModelSpec)`, `RunConfig`, `autoconfig(a, b, overrides: dict | None = None) -> RunConfig`, `check_channel_compatible(d_C: int, M: int, cfg: RunConfig) -> None`

- [ ] **Step 1: Write the failing test**

```python
from dataclasses import replace
import pytest
from hetero.config import autoconfig, check_channel_compatible

def test_d_c_is_the_min_of_the_pair_capped_and_rounded(spec_a, spec_b):
    assert autoconfig(spec_a, spec_b).d_C == 1024            # 1536 vs 2048 → min 1536, cap 1024
    small = replace(spec_a, hidden_size=896)
    assert autoconfig(small, spec_b).d_C == 896
    assert autoconfig(replace(spec_a, hidden_size=300), spec_b).d_C == 256   # floor

def test_memory_knobs_follow_size(spec_1_5b, spec_8b):
    cfg = autoconfig(spec_1_5b, spec_8b)
    assert cfg.load_4bit is False and cfg.bs == 2
    big = autoconfig(spec_8b, spec_8b)
    assert big.load_4bit is True and big.bs == 2

def test_overrides_win_and_channel_width_is_checked(spec_a, spec_b):
    cfg = autoconfig(spec_a, spec_b, {"K": 16, "d_C": 512})
    assert cfg.K == 16 and cfg.d_C == 512
    check_channel_compatible(512, 64, cfg)
    with pytest.raises(ValueError):
        check_channel_compatible(1024, 64, cfg)
    with pytest.raises(ValueError):
        check_channel_compatible(512, 128, cfg)      # M is channel-global too
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.config'`

- [ ] **Step 3: Implement**

`RunConfig` is a frozen dataclass with the fields of `AGENT.md` §5 (`d_C, K, M, lora_r, lora_alpha, lr_send, lr_recv, lr_chan, bs, eff_batch, load_4bit, max_a_words, max_b_words, beta_commit, dtype`). `autoconfig` applies the rules in `AGENT.md` §5 with overrides last. `check_channel_compatible` raises `ValueError(f"channel (d_C={d_C}, M={M}) != pair (d_C={cfg.d_C}, M={cfg.M})")` on either mismatch: the codebook is `M × d_C`, so both are channel identity.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/config.py heterogenous/tests/test_config.py
git commit -m "feat(hetero): RunConfig and autoconfig"
```

### Task 3: `Agent` wrapper with its own tokenizer

**Files:**
- Create: `heterogenous/hetero/agents.py`
- Test: `heterogenous/tests/test_agents.py`

**Interfaces:**
- Consumes: `ModelSpec`
- Produces: `Agent(spec, model, tok, device, role)` with `.model .tok .spec .rms .device`, `.encode(texts, max_len=None) -> Batch`, `.embed(ids) -> Tensor`; `researcher_prompt(q, ctx) -> str`; `reader_prompt(q, ctx, note=None) -> str`; `attach_lora(agent, cfg) -> Agent`

- [ ] **Step 1: Write the failing test**

```python
def test_each_agent_encodes_with_its_own_tokenizer(tok_a, tok_b):
    a = Agent(spec_a, TinyLM(), tok_a, "cpu", "researcher")
    b = Agent(spec_b, TinyLM(), tok_b, "cpu", "reader")
    a.encode(["Question: x"]); b.encode(["Question: x"])
    assert tok_a.calls == [["Question: x"]] and tok_b.calls == [["Question: x"]]

def test_missing_pad_falls_back_to_eos(tok_b_no_pad, spec_b):
    b = Agent(spec_b, TinyLM(), tok_b_no_pad, "cpu", "reader")
    assert b.tok.pad_token_id == b.tok.eos_token_id
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_agents.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.agents'`

- [ ] **Step 3: Implement**

`encode` calls only `self.tok(texts, return_tensors="pt", padding=True, truncation=max_len is not None, max_length=max_len)`. The constructor sets `tok.pad_token = tok.eos_token` when `pad_token_id is None`. `researcher_prompt(q, ctx) = f"Question: {q}\nYour paragraph:\n{ctx}"`; `reader_prompt` keeps v2's reader text. `attach_lora` wraps the base model with `get_peft_model(..., LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.05, task_type="CAUSAL_LM", target_modules=list(spec.lora_targets)))` and sets `requires_grad` only on LoRA parameters.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_agents.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/agents.py heterogenous/tests/test_agents.py
git commit -m "feat(hetero): per-agent tokenizer wrapper"
```

### Task 4: `Channel` protocol and the per-pair bridge

**Files:**
- Create: `heterogenous/hetero/channel.py`
- Test: `heterogenous/tests/test_channel.py`

**Interfaces:**
- Consumes: `ModelSpec`
- Produces: `Channel` (protocol: `send_message(name, h) -> Tensor`, `receive_message(name, u) -> Tensor`, `quantize(u) -> (ids, q)`, `vq_loss(u, q) -> Tensor`), `PairBridge(spec_a, spec_b, K, M)`

- [ ] **Step 1: Write the failing test**

```python
def test_bridge_message_enters_the_reader_at_its_embedding_rms(spec_a, spec_b):
    ch = PairBridge(spec_a, spec_b, K=8, M=64)
    h = torch.randn(3, 8, spec_a.hidden_size)
    u = ch.send_message("a", h)
    v = ch.receive_message("b", u)
    assert u.shape == (3, 8, spec_b.hidden_size)          # M0: message lives in B's space
    assert v.shape == (3, 8, spec_b.hidden_size)
    assert v.pow(2).mean(-1).sqrt() == pytest.approx(spec_b.embedding_rms, rel=0.01)

def test_slots_are_a_learned_parameter(spec_a, spec_b):
    ch = PairBridge(spec_a, spec_b, K=8, M=64)
    assert ch.slots.shape == (8, spec_a.hidden_size)
    assert ch.slots.requires_grad
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_channel.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.channel'`

- [ ] **Step 3: Implement**

`PairBridge` holds `slots` initialised at `spec_a.embedding_rms`, `proj = nn.Linear(d_A, d_B, bias=False)`, `codebook = nn.Parameter(randn(M, d_B) * spec_b.embedding_rms)`. `send_message` returns `proj(h)`; `receive_message` renormalises to `spec_b.embedding_rms`. `quantize` is nearest code; `vq_loss` is the v2 formula. `d_C` is not used here; the bridge is deliberately not codebook-shareable.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_channel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/channel.py heterogenous/tests/test_channel.py
git commit -m "feat(hetero): channel protocol and per-pair bridge"
```

### Task 5: MuSiQue data pipeline with word-based clipping

**Files:**
- Create: `heterogenous/hetero/data.py`
- Test: `heterogenous/tests/test_data.py`

**Interfaces:**
- Produces: `clip_words(text, n) -> str`, `split_example(ex, n_distract, max_a_words=220, max_b_words=130) -> dict | str`, `build_pool(dataset) -> dict[str, list[dict]]`, `stage_of(group) -> str`, `take(pool, split, stage=None, known=frozenset()) -> dict[str, list]`, `hop1_questions(pool) -> list[str]`, `hop1_question(q) -> str`, `batches(d, bs, shuffle=False) -> Iterator[dict]`

- [ ] **Step 1: Write the failing test**

Adapt v2's `_check_split` with words instead of tokens (no tokenizer is involved):

```python
def test_split_is_deterministic_and_tokenizer_free():
    s = split_example(synthetic_2hop(), 3)
    assert s == split_example(synthetic_2hop(), 3)
    assert s["a_ctx"].startswith("Green (album):")
    assert len(s["b_ctx"].split("\n")) == 4
    assert split_example({**synthetic_2hop(), "id": "3hop1__1_2_3"}, 3) == "not 2-hop"

def test_drop_rules_match_v2():
    ex = synthetic_2hop()
    assert split_example({**ex, "question": "Who is Steve Hillage's spouse?"}, 3) == "question names the bridge or answer"
    assert split_example({**ex, "answer": "Paris", "answer_aliases": []}, 3) == "answer not in B's gold paragraph"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_data.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.data'`

- [ ] **Step 3: Implement**

Port v2's `norm_ans`, `has_answer`, `para`, `split_example`, `stage_of`, `take`, `batches` and the `TRAIN_SHARE = {"reader": (0, 30), "cont": (30, 75), "vq": (75, 100)}` logic. Replace token clipping with `clip_words` so the example set is identical for every pair. Keep the distractor rules (never from a gold page, never naming the bridge or the answer) and the validation de-duplication by hop-1 page title.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_data.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/data.py heterogenous/tests/test_data.py
git commit -m "feat(hetero): MuSiQue pipeline with tokenizer-agnostic clipping"
```

### Task 6: Training loop and checkpoints

**Files:**
- Create: `heterogenous/hetero/train.py`
- Modify: `heterogenous/tests/conftest.py` (add `tiny_pair` and `four_rows` on top of Task 1's doubles)
- Test: `heterogenous/tests/test_train.py`

**Interfaces:**
- Consumes: `Agent`, `Channel`, `batches`
- Produces: `pos_ids(mask) -> Tensor`, `slot_hidden(agent_a, ids, mask, slots) -> Tensor`, `reader_inputs(agent_b, q, ctx, msg=None, notes=None) -> (e, m)`, `answer_logits(agent_b, e, m, answers) -> (logits, targets)`, `lora_params(agent) -> list[Parameter]`, `train_loop(rows, cfg, micro_fn, eval_fn=None) -> list[dict]`, `stage_reader(agents, rows, cfg, n_steps) -> list[dict]`, `stage_continuous(agents, channel, rows, cfg, n_steps, eval_fn=None) -> list[dict]`, `save_ckpt(path, agents, channel, cfg, reports)`, `load_ckpt(path, device)`

- [ ] **Step 1: Write the failing test**

```python
def test_one_optimizer_step_moves_channel_and_reader_lora(tiny_pair, four_rows):
    agents, channel = tiny_pair
    before = [p.detach().clone() for p in channel.parameters()]
    stage_continuous(agents, channel, four_rows, cfg=autoconfig(...), n_steps=1, eval_fn=None)
    assert any(not torch.equal(x, p) for x, p in zip(before, channel.parameters()))

def test_ckpt_round_trip(tmp_path, tiny_pair):
    agents, channel = tiny_pair
    save_ckpt(tmp_path, agents, channel, cfg, {})
    agents2, channel2, cfg2 = load_ckpt(tmp_path, "cpu")
    assert cfg2 == cfg
    for k, v in channel.state_dict().items():
        assert torch.equal(v, channel2.state_dict()[k])

def test_reader_stage_trains_only_the_reader_lora(tiny_pair, reader_rows):
    agents, channel = tiny_pair
    snap = lambda ps: [p.detach().clone() for p in ps]
    a, b, ch = snap(lora_params(agents.a)), snap(lora_params(agents.b)), snap(channel.parameters())
    stage_reader(agents, reader_rows, cfg, n_steps=1)
    assert all(torch.equal(x, p) for x, p in zip(a, lora_params(agents.a)))
    assert all(torch.equal(x, p) for x, p in zip(ch, channel.parameters()))
    assert any(not torch.equal(x, p) for x, p in zip(b, lora_params(agents.b)))

def test_answer_targets_use_the_readers_eos(tiny_pair):
    agents, _ = tiny_pair
    e, m = reader_inputs(agents.b, ["q"], ["ctx"])
    _, tgt = answer_logits(agents.b, e, m, ["x"])
    assert agents.b.tok.eos_token_id in tgt.tolist()
    assert agents.a.tok.eos_token_id not in tgt.tolist()
```

`TinyLM` is a 1-layer double with `emb`, `q_proj/k_proj/v_proj/o_proj`, `lm_head`, `.model` returning `SimpleNamespace(last_hidden_state=...)`, and `get_input_embeddings()`/`get_base_model()`. `TinyTok` maps characters to ids and exposes `eos_token_id`, `pad_token_id`.

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_train.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.train'`

- [ ] **Step 3: Implement**

`pos_ids` is v2's `(mask.cumsum(-1) - 1).clamp(min=0)`. `reader_inputs` builds B's prompt as embeddings: B's text prefix, the K message vectors (or nothing) cast to B's dtype, then B's `"\nAnswer:"` suffix; the mask covers all of it. `slot_hidden` embeds A's prompt, appends `slots` expanded over the batch, runs `agent_a.model.get_base_model().model(...)`, returns the last K hidden states. `answer_logits` teacher-forces `" " + answer + B's EOS` with **B's** tokenizer and returns only the answer positions. `stage_reader` trains only B's LoRA on v2 nb0 §3's four row types (full note, terse note, empty note, full context), with A and the channel frozen. `stage_continuous` uses AdamW on three groups: (A's LoRA + `slots_A` + `send_A`) at `lr_send`, (B's LoRA + `recv_B`) at `lr_recv`, (codebook) at `lr_chan`; cosine warmup, bf16 autocast on L40S (fp16 + GradScaler otherwise), gradient clipping 1.0, gradient checkpointing with `use_reentrant=False`. Models load with `attn_implementation="sdpa"`; when `cfg.load_4bit`, load through `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`, then `prepare_model_for_kbit_training(model)` and `model.enable_input_require_grads()` before attaching LoRA. `save_ckpt`/`load_ckpt` use the layout of `AGENT.md` §7.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_train.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/train.py heterogenous/tests/conftest.py heterogenous/tests/test_train.py
git commit -m "feat(hetero): training loop and checkpoints"
```

### Task 7: Evaluation toolkit, entrypoint, and the homogeneous control (Gate G0)

**Files:**
- Create: `heterogenous/hetero/evaluate.py`, `heterogenous/hetero/run.py`
- Test: `heterogenous/tests/test_evaluate.py`

**Interfaces:**
- Consumes: everything above
- Produces: `score(preds, d) -> dict`, `chat(agent, sys_prompt, users, max_new, bs=8) -> list[str]`, `note_prompts(d) -> list[str]`, `prompted_score(agent, d, ctx, notes=None) -> dict`, `message_variants(channel, e, noise=()) -> (ids | None, dict[str, Tensor])`, `msg_stats(e, ids=None) -> dict`, `evaluate(agents, channel, d, conds, noise) -> (res, ids, preds)`, `table(scores)`, `gate(rows) -> bool`, `compute_known(pool, agent_b, path) -> set[str]`, `load_known(path) -> set[str]`, `known_overlap(agent_b, pool, known) -> dict`, `hard_subset_score(agent_b, d, known) -> dict`, `main(argv)`

- [ ] **Step 1: Write the failing test**

```python
def test_score_matches_v2_metric():
    assert score(["M. Giraudy", "nobody"], {"answers": [["Miquette Giraudy", "M. Giraudy"], ["x"]]}) == {"F1": 50.0, "EM": 50.0}

def test_separation_is_zero_for_identical_messages():
    e = torch.randn(4, 8, 16)
    assert msg_stats(e)["sep"] > 0
    assert msg_stats(e[:1].repeat(4, 1, 1))["sep"] == pytest.approx(0, abs=1e-6)

def test_continuous_variants_are_real_shuffled_random():
    _, v = message_variants(channel, torch.randn(4, 8, 16))
    assert set(v) == {"real", "shuffled", "random"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_evaluate.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'hetero.evaluate'`

- [ ] **Step 3: Implement**

Port v2's `score`, `msg_stats`, `message_variants`, `evaluate`, `table`, `gate`, `efficiency`, `latency` with the agent pair. `run.py` gets `--pair`, `--stage {0,1,1a,2,3,all}`, `--quick`, `--out`, `--gate`, `--ckpt-in`, `--bridge`.

`chat(agent, sys_prompt, users, max_new)` uses that agent's own chat template, tokenizer and EOS (A writes the NL notes; B reads them). `prompted_score` and the baseline table port v2 nb0 §2 — B alone, A alone, full context, NL note full and terse — each with the right side's model and tokenizer. `hard_subset_score` reports F1 on the dev questions whose hop-1 B does **not** know closed-book, next to the fixed-set score.

`compute_known(pool, agent_b, path)` runs the closed-book hop-1 sub-question through **B's own model and tokenizer**, keeps ids with F1 ≥ 0.5 against the bridge, and writes `data/hop1_known_ref.json`. It is computed **once** with the reference reader (P0: Qwen2.5-1.5B-Instruct) and loaded by every stage and every pair, so the dev set and train shares are identical across pairs. `known_overlap` additionally reports, per pair, the share of that pair's own B that could answer hop 1 closed-book. That is a covariate in the report, never a filter: a stronger reader that knows more hop-1 facts is a measured confound, not a reason to change the dataset between pairs.

- [ ] **Step 4: Run the homogeneous control**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:qwen2.5-1.5b-instruct --stage 0,1 --quick --gate G0`
Expected: `G0 PASS` when the control clears the same bars as v2's pipeline: G1 conditions (`F1(real) − F1(shuffled) ≥ 5`, `F1(real) − F1(none) > 0`) **and** stage-0 gates (`full context − B alone ≥ 10`, `NL note − B alone ≥ 5`, `full context − A alone ≥ 10`). Exact F1 parity with v2 is deliberately not required: v2 is Kaggle/T4/fp16 with token clipping, this is one L40S with word clipping. v1's `results/` numbers are not used.

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/evaluate.py heterogenous/hetero/run.py heterogenous/tests/test_evaluate.py heterogenous/data/hop1_known_ref.json heterogenous/.gitignore
git commit -m "feat(hetero): evaluation toolkit, CLI and gate G0"
```

---

## Milestone 1 — Shared channel space (the algorithm)

Deliverable: one codebook in a model-independent space, usable by both directions of a pair.

### Task 8: `SharedChannel`

**Files:**
- Modify: `heterogenous/hetero/channel.py`
- Test: `heterogenous/tests/test_channel.py`

**Interfaces:**
- Consumes: `ModelSpec`, `Channel`
- Produces: `SharedChannel(specs: dict[str, ModelSpec], d_C: int, K: int, M: int)` with `send[name]`, `recv[name]` (`nn.ModuleDict`), `slots[name]` (`nn.ParameterDict`), `codebook`

- [ ] **Step 1: Write the failing test**

```python
def test_send_is_unit_rms_and_receive_hits_the_receiver_rms(specs):
    ch = SharedChannel(specs, d_C=256, K=8, M=64)
    u = ch.send_message("qwen", torch.randn(3, 8, specs["qwen"].hidden_size))
    v = ch.receive_message("llama", u)
    assert u.pow(2).mean(-1).sqrt() == pytest.approx(1.0, rel=0.01)
    assert v.pow(2).mean(-1).sqrt() == pytest.approx(specs["llama"].embedding_rms, rel=0.01)
    assert v.shape == (3, 8, specs["llama"].hidden_size)

def test_unused_heads_get_no_gradient(specs):
    ch = SharedChannel(specs, d_C=256, K=8, M=64)
    ch.receive_message("llama", ch.send_message("qwen", torch.randn(2, 8, specs["qwen"].hidden_size))).sum().backward()
    assert ch.send["llama"].weight.grad is None and ch.recv["qwen"].weight.grad is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_channel.py::test_send_is_unit_rms_and_receive_hits_the_receiver_rms -v`
Expected: FAIL with `AttributeError: 'SharedChannel' is not defined`

- [ ] **Step 3: Implement**

`send`/`recv` are `nn.Linear(d_m, d_C, bias=False)` / `nn.Linear(d_C, d_m, bias=False)`. `send_message` normalises to unit RMS; `receive_message` normalises to `specs[name].embedding_rms`. Slots are initialised at each model's embedding RMS. `codebook` is `M × d_C` at unit RMS.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_channel.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/channel.py heterogenous/tests/test_channel.py
git commit -m "feat(hetero): shared channel space with per-model heads"
```

### Task 9: Control knob v1 (channel compatibility and memory)

**Files:**
- Modify: `heterogenous/hetero/config.py`
- Test: `heterogenous/tests/test_config.py`

**Interfaces:**
- Produces: `plan_memory(cfg, a, b) -> dict` with `weights_gb`, `fits_48gb`, `load_4bit`; `check_channel_compatible(d_C: int, M: int, cfg)` raising on mismatch

- [ ] **Step 1: Write the failing test**

```python
@pytest.mark.parametrize("da,db,dc", [(1536, 2048, 1024), (896, 2048, 896), (768, 4096, 768), (300, 4096, 256)])
def test_d_c_rule(spec_factory, da, db, dc):
    assert autoconfig(spec_factory(da, 1e9), spec_factory(db, 1e9)).d_C == dc

def test_memory_plan_flags_4bit_for_two_8b(spec_8b):
    plan = plan_memory(autoconfig(spec_8b, spec_8b), spec_8b, spec_8b)
    assert plan["load_4bit"] and plan["fits_48gb"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_config.py -v`
Expected: FAIL with `ImportError: cannot import name 'plan_memory'`

- [ ] **Step 3: Implement**

`plan_memory` estimates `weights_gb = 2 * (n_A + n_B) / 1e9` (or 0.5× for 4-bit), adds 20 % for LoRA/optimizer and 4 GB for activations at `bs`, and sets `load_4bit` if the fp16 estimate exceeds 60 % of 48 GB.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_config.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/config.py heterogenous/tests/test_config.py
git commit -m "feat(hetero): channel compatibility and memory planning"
```

### Task 10: Continuous stage on the first heterogeneous pair (Gate G1)

**Files:**
- Modify: `heterogenous/hetero/train.py` (use `SharedChannel` when `cfg.shared` is true)
- Create: `runs/p1/reports.json` (generated)

**Interfaces:**
- Consumes: `SharedChannel`, `autoconfig`, `stage_continuous`
- Produces: `ckpt_cont/` for the pair

- [ ] **Step 1: Add the shared-channel switch**

`stage_continuous(agents, channel, ...)` already takes a `Channel`; add `cfg.shared: bool` so `build_channel(pair, cfg)` returns `SharedChannel` when true and `PairBridge` otherwise. Add a test that `build_channel` returns the right type.

- [ ] **Step 2: Run stage 0 (reader SFT)**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:llama-3.2-1b-instruct --stage 0 --out runs/p1`
Expected: `saved runs/p1/ckpt_reader`; gate 0 rows `room for a message ≥ 10`, `a message helps ≥ 5`, `A can't answer alone ≥ 10`. The stage also records plain-prompt vs chat-template NL-note F1 for each side: if one model is >5 F1 better with its chat template, the pair is flagged in the report (the channel prompt stays v2's plain format in M0/M1 for comparability). Never silently switch one side's format.

- [ ] **Step 3: Run stage 1 (continuous, shared channel)**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:llama-3.2-1b-instruct --stage 1 --ckpt-in runs/p1/ckpt_reader --out runs/p1 --gate G1`
Expected: `G1 PASS` — `F1(real) − F1(shuffled) ≥ 5` and `F1(real) − F1(none) > 0`; `sep` does not trend to 0. Peak memory is printed and under 48 GB.

- [ ] **Step 4: Commit the report, not the weights**

```bash
git add runs/p1/reports.json
git commit -m "exp(hetero): G1 continuous channel on Qwen2.5-1.5B -> Llama-3.2-1B"
```

### Task 11: Direction, size-gap and bridge-vs-shared controls

**Files:**
- Create: `runs/p2/reports.json`, `runs/p3/reports.json`, `runs/p1_bridge/reports.json`

- [ ] **Step 1: Reverse the pair**

Run: `python -m hetero.run --pair llama-3.2-1b-instruct:qwen2.5-1.5b-instruct --stage 0,1 --out runs/p2 --gate G1`

- [ ] **Step 2: Same family, size gap**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:qwen2.5-7b-instruct --stage 0,1 --out runs/p3 --gate G1`

- [ ] **Step 3: Bridge vs shared space at equal compute**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:llama-3.2-1b-instruct --stage 0,1 --bridge --out runs/p1_bridge --gate G1`
Expected: shared-channel P1 lands within ~1 F1 of the bridge. A much larger gap means the shared-space warm-up (or head initialisation), not the channel idea, is what failed.

- [ ] **Step 4: Compare**

Expected: all pairs pass G1; the report table shows `real − shuffled` and `sep` per pair. A pair that fails is recorded, not hidden.

- [ ] **Step 5: Commit**

```bash
git add runs/p2/reports.json runs/p3/reports.json runs/p1_bridge/reports.json
git commit -m "exp(hetero): direction, size-gap and bridge-vs-shared controls"
```

---

## Milestone 2 — Discrete abstract vocabulary

### Task 12: Quantisation in the shared space

**Files:**
- Modify: `heterogenous/hetero/channel.py`
- Test: `heterogenous/tests/test_channel.py`

**Interfaces:**
- Produces: `quantize(u) -> (ids, q)`, `vq_loss(u, q) -> Tensor`, `kmeans_init(channel, vectors)`, `reset_dead(channel, usage, recent, threshold)`

- [ ] **Step 1: Write the failing test**

```python
def test_quantize_is_nearest_code_and_straight_through():
    ch = SharedChannel(specs, d_C=8, K=2, M=4)
    u = ch.codebook.detach().clone()[[2, 0]][None]       # exactly two codes
    ids, q = ch.quantize(u)
    assert ids.tolist() == [[2, 0]]
    assert torch.allclose(q, u)
    assert ch.vq_loss(u, q).item() == pytest.approx(0.0, abs=1e-6)

def test_quantize_gradient_reaches_u():
    u = torch.randn(2, 2, 8, requires_grad=True)
    ids, q = ch.quantize(u)
    q.sum().backward()
    assert u.grad is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_channel.py -k quantize -v`
Expected: FAIL with `AttributeError: 'SharedChannel' object has no attribute 'quantize'`

- [ ] **Step 3: Implement**

Nearest code by `‖u‖² − 2u·cᵀ + ‖c‖²`; return `u + (c[ids] − u).detach()`; loss `mse(c[ids], u.detach()) + β · mse(u, c[ids].detach())` (β = `cfg.beta_commit`). `kmeans_init` runs `MiniBatchKMeans(M)` on channel-space vectors and copies the centres. `reset_dead` moves codes below `1/(4M)` usage onto random recent vectors.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_channel.py -k quantize -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/channel.py heterogenous/tests/test_channel.py
git commit -m "feat(hetero): VQ in the shared channel space"
```

### Task 13: VQ fine-tuning (Gates G2, G3)

**Files:**
- Modify: `heterogenous/hetero/train.py` (`stage_vq`)
- Create: `runs/p1/reports_vq.json`

- [ ] **Step 1: Run the k-means init and evaluate before fine-tuning**

Run: `python -m hetero.run --pair qwen2.5-1.5b-instruct:llama-3.2-1b-instruct --stage 2 --ckpt-in runs/p1/ckpt_cont --out runs/p1 --gate G2,G3`
Expected: the report prints continuous F1, quantised-before-finetune F1, and the gate table. k-means initialises the codebook only when the checkpoint has none; a stage-2 run from an existing `ckpt_vq` keeps the loaded codebook (`--fresh-codebook` forces a re-init, and produces a **new channel version** because `M` and the codebook identity changed).

- [ ] **Step 2: Check the gates**

Expected: `G2 PASS` (codebook utilization ≥ 50 %), `G3 PASS` (`F1(vq) / F1(continuous) ≥ 90 %`), `F1(real) − F1(shuffled) ≥ 5`.

- [ ] **Step 3: Save the VQ checkpoint and commit**

The run saves `runs/p1/ckpt_vq` (codebook + heads + slots + LoRA); Tasks 16 and 17 load it.

```bash
git add runs/p1/reports_vq.json
git commit -m "exp(hetero): G2/G3 discrete channel on Qwen2.5-1.5B -> Llama-3.2-1B"
```

### Task 14: Efficiency and latency report

**Files:**
- Modify: `heterogenous/hetero/evaluate.py`
- Test: `heterogenous/tests/test_evaluate.py`

**Interfaces:**
- Produces: `abstract_bits(K, M, d_C) -> float`, `bootstrap_ci(preds, d, n=1000, seed=0) -> dict`

- [ ] **Step 1: Write the failing test**

```python
def test_abstract_bits():
    assert abstract_bits(K=8, M=64, d_C=None) == 48.0        # 8 * log2(64)
    assert abstract_bits(K=8, M=None, d_C=1024) == 8 * 1024 * 16

def test_bootstrap_ci_brackets_the_point_estimate():
    preds = ["Paris", "London", "Paris", "x"]
    d = {"answers": [["Paris"], ["London"], ["Paris"], ["y"]]}
    ci = bootstrap_ci(preds, d, n=200, seed=0)
    assert ci["lo"] <= ci["F1"] <= ci["hi"] and ci["hi"] > ci["lo"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_evaluate.py -k abstract_bits -v`
Expected: FAIL with `NameError: abstract_bits is not defined`

- [ ] **Step 3: Implement**

`abstract_bits` plus `efficiency(channel, f1_abstract, baselines)` and `latency(agents, channel, d, bs, n=96)` (A forward + B generate, one GPU, warm-up run, `torch.cuda.synchronize`). NL bits use the **sender's** vocabulary for `tokens · log2(vocab)` and raw deflate as the tighter bound; report both sides' token counts because a terse budget is in A's tokens while B reads B's.

`bootstrap_ci(preds, d, n=1000, seed=0)` resamples questions with replacement and returns the F1 point estimate with its 2.5/97.5 percentiles. Every gate report carries it for `real − shuffled` (paired resampling over the same questions): with 500 questions and a 5-F1 gate, a point estimate alone can flip on noise.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_evaluate.py -k abstract_bits -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/evaluate.py heterogenous/tests/test_evaluate.py
git commit -m "feat(hetero): bits and latency reporting"
```

---

## Milestone 3 — Many pairs and pair adaptation

### Task 15: Pair registry and mixed-pair batching

**Files:**
- Create: `heterogenous/configs/pairs.yaml`
- Modify: `heterogenous/hetero/config.py`, `heterogenous/hetero/data.py`
- Test: `heterogenous/tests/test_config.py`

**Interfaces:**
- Produces: `load_models(path) -> dict[str, str]`, `load_pairs(path) -> dict[str, PairSpec]`, `mixed_batches(pairs, rows_by_pair, bs) -> Iterator[tuple[str, dict]]`

- [ ] **Step 1: Write the failing test**

```python
def test_each_mixed_batch_comes_from_one_pair(pairs, rows_by_pair):
    seen = set()
    for name, b in mixed_batches(pairs, rows_by_pair, bs=4):
        seen.add(name)
        assert len({r["pair"] for r in b}) == 1
    assert seen == set(pairs)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_config.py -k mixed -v`
Expected: FAIL with `NameError: mixed_batches is not defined`

- [ ] **Step 3: Implement**

`configs/pairs.yaml` has two sections: `models: {name: hf_id}` (a model registry) and `pairs: {p1: [sender, receiver]}` (a pair registry). `load_pairs` resolves the `pairs` section into `PairSpec`s; `load_models` returns the `models` section. Round-robin over pairs, one pair per batch (the models differ, so a batch cannot mix them). During joint stage-2 training the shared codebook is updated by every pair's batches; during adaptation (Task 16) it is frozen.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_config.py -k mixed -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/configs/pairs.yaml heterogenous/hetero/config.py heterogenous/hetero/data.py heterogenous/tests/test_config.py
git commit -m "feat(hetero): pair registry and mixed-pair batching"
```

### Task 16: Adapting a new pair to a frozen codebook (Gate G4)

**Files:**
- Modify: `heterogenous/hetero/train.py` (`adapt_pair`)
- Test: `heterogenous/tests/test_train.py`
- Create: `runs/adapt_p4/reports.json`

**Interfaces:**
- Produces: `adapt_pair(channel, pair, rows, cfg, n_steps, freeze_codebook=True, adapt_lora=False) -> dict`

- [ ] **Step 1: Write the failing test**

```python
def test_adapt_keeps_the_codebook_and_lora_frozen(tiny_pair):
    agents, ch = tiny_pair
    all_lora = lambda: lora_params(agents.a) + lora_params(agents.b)
    code = ch.codebook.detach().clone()
    lora = [p.detach().clone() for p in all_lora()]
    adapt_pair(ch, pair_b, four_rows, cfg, n_steps=1)
    assert torch.equal(code, ch.codebook.detach())
    assert all(torch.equal(x, p) for x, p in zip(lora, all_lora()))
    assert ch.recv["llama"].weight.grad is not None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_train.py -k adapt -v`
Expected: FAIL with `NameError: adapt_pair is not defined`

- [ ] **Step 3: Implement**

Train only the new pair's `slots`, `send`, `recv` for the A→B direction; `codebook.requires_grad_(False)` and LoRA frozen (restored afterwards). `adapt_lora=True` is an explicit ablation that invalidates G4 as a measure of codebook transfer. Return `{"steps_to_gate": int | None, "real_minus_shuffled": float}`.

- [ ] **Step 4: Run the adaptation experiment**

Stage 0 first: the new reader has never learned the answer format. Then adapt on the frozen codebook.

Run: `python -m hetero.run --pair qwen2.5-7b-instruct:llama-3.1-8b-instruct --stage 0,3 --ckpt-in runs/p1/ckpt_vq --out runs/adapt_p4 --gate G4`
Expected: `G4 PASS` if `F1(real) − F1(shuffled) ≥ 5` within 500 steps. Adapting the reverse pair trains `send[llama]` and `recv[qwen]`; P1 trained `send[qwen]` and `recv[llama]`, so after both directions all four heads exist over one shared codebook.

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/train.py heterogenous/tests/test_train.py runs/adapt_p4/reports.json
git commit -m "feat(hetero): pair adaptation on a frozen codebook"
```

### Task 17: Cross-pair evaluation matrix

**Files:**
- Create: `runs/matrix.md`, `runs/joint/reports.json` (generated)

- [ ] **Step 1: Joint codebook training over two pairs**

Run: `python -m hetero.run --pairs p1,p3 --stage 2 --joint-codebook --ckpt-in runs/p1/ckpt_vq --out runs/joint --gate G2`
Expected: the codebook is fine-tuned on batches from both pairs and the report gives utilisation plus `real − shuffled` per pair. This is the run that makes "one code means the same thing" a trained claim rather than an assumption from P1 alone.

- [ ] **Step 2: Run every pair under every codebook**

Run: `python -m hetero.run --matrix --pairs p1,p2,p3,p4 --codebooks runs/p1/ckpt_vq,runs/joint/ckpt_vq --out runs/matrix.md`
Expected: a table of `pair × codebook` where each cell is `trained`, `adapted (n steps)`, or `incompatible (d_C/M)`, with `F1(real)`, `F1(shuffled)`, `sep` and `utilization`. Pairs trained on a codebook are marked; adapted pairs are marked with their step count. A cell that cannot share a codebook is recorded as incompatible, never silently re-initialised.

- [ ] **Step 3: Commit**

```bash
git add runs/matrix.md runs/joint/reports.json
git commit -m "exp(hetero): joint codebook training and cross-pair matrix"
```

---

## Milestone 4 — Optional alignment bootstrap

### Task 18: InfoNCE and cycle losses

**Files:**
- Modify: `heterogenous/hetero/train.py` (`stage_align`)
- Test: `heterogenous/tests/test_train.py`

**Interfaces:**
- Produces: `infonce(z_a, z_b, tau=0.07) -> Tensor`, `cycle_loss(u_hat, h_a) -> Tensor`, `stage_align(agents, channel, rows, cfg, n_steps)`

- [ ] **Step 1: Write the failing test**

```python
def test_infonce_prefers_matched_pairs():
    z = torch.randn(64, 32); z = z / z.norm(dim=-1, keepdim=True)
    matched = infonce(z, z)
    shuffled = infonce(z, z.roll(1, 0))
    assert matched < shuffled
    assert matched >= 0

def test_cycle_is_zero_for_a_perfect_round_trip():
    h = torch.randn(4, 8, 16)
    assert cycle_loss(h, h).item() == pytest.approx(0.0, abs=1e-6)

def test_align_leaves_the_backbone_frozen(tiny_pair, four_rows):
    agents, ch = tiny_pair
    b = [p.detach().clone() for p in lora_params(agents.b)]
    stage_align(agents, ch, four_rows, cfg, n_steps=1)
    assert all(torch.equal(x, p) for x, p in zip(b, lora_params(agents.b)))
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_train.py -k "infonce or cycle" -v`
Expected: FAIL with `NameError: infonce is not defined`

- [ ] **Step 3: Implement**

`z_A` is the mean-pooled message over the K slots, L2-normalised. `z_B` is B's mean-pooled last hidden state over the gold paragraph tokens, L2-normalised and **detached**, computed in a forward pass **without the message** (otherwise the target would depend on what is being learned). `infonce(z_a, z_b, tau)` is the cross-entropy of `z_a @ z_b.T / tau` against the diagonal. `cycle_loss(u_hat, h_a)` is the MSE between `h_a` and `u_hat`, both L2-normalised, where `u_hat = recv_A(send_B(h_B.detach()))`. `stage_align` trains only slots and heads (`send_A`, `recv_B`, `send_B`, `recv_A`) with `L = infonce + 0.1 · cycle_loss`; LoRA and the codebook stay frozen.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_train.py -k "infonce or cycle" -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/train.py heterogenous/tests/test_train.py
git commit -m "feat(hetero): alignment bootstrap losses"
```

### Task 19: Alignment ablation (Gate G5)

**Files:**
- Create: `runs/align_ablation.md`

- [ ] **Step 1: Run the hardest pair with and without alignment**

Run: `python -m hetero.run --pair qwen2.5-7b-instruct:llama-3.1-8b-instruct --stage 1a,1 --out runs/align_on --gate G5`
Run: `python -m hetero.run --pair qwen2.5-7b-instruct:llama-3.1-8b-instruct --stage 1 --out runs/align_off --gate G1`

- [ ] **Step 2: Check the gate**

Expected: `G5 PASS` if alignment improves `F1(real) − F1(shuffled)` by ≥ 2 F1 or reaches G1 in fewer steps. If not, record the negative result.

- [ ] **Step 3: Commit**

```bash
git add runs/align_ablation.md
git commit -m "exp(hetero): alignment ablation on the hardest pair"
```

---

## Milestone 5 — Packaging

### Task 20: Configs, dry-run and README

**Files:**
- Modify: `heterogenous/hetero/run.py`
- Create: `heterogenous/README.md`
- Test: `heterogenous/tests/test_run.py`

- [ ] **Step 1: Write the failing test**

```python
def test_dry_run_prints_the_resolved_config_without_loading_weights(monkeypatch, capsys):
    monkeypatch.setattr(run, "spec_from_config", lambda name, hf: fake_spec(name))
    assert main(["--pair", "qwen2.5-1.5b-instruct:llama-3.2-1b-instruct", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "d_C=1024" in out and "K=8" in out and "M=64" in out
    assert "embedding_rms" in out and "measured at load" in out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest heterogenous/tests/test_run.py -v`
Expected: FAIL with `SystemExit`/`AttributeError: '--dry-run'`

- [ ] **Step 3: Implement**

`--dry-run` resolves both specs with `spec_from_config` (a meta-device model from the HF config; no weights) and prints the resolved `RunConfig`, with `embedding_rms` marked "estimated, measured at load". Document every flag and the six gates in `README.md`.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest heterogenous/tests/test_run.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add heterogenous/hetero/run.py heterogenous/README.md heterogenous/tests/test_run.py
git commit -m "feat(hetero): CLI dry-run and docs"
```

---

## Gates

| gate | check | pass |
|---|---|---|
| G0 | homogeneous control behaves like v2's pipeline | G1 conditions **and** stage-0 gates (`room ≥ 10`, note helps ≥ 5, A alone ≥ 10 behind) |
| G1 | heterogeneous pair reads the message | `F1(real) − F1(shuffled) ≥ 5`, `F1(real) − F1(none) > 0` |
| G2 | codebook utilisation | `≥ 50 %` |
| G3 | cost of discretising | `F1(vq) / F1(continuous) ≥ 90 %` |
| G4 | new pair adaptation | `real − shuffled ≥ 5` in ≤ 500 steps, codebook frozen |
| G5 | alignment ablation | `+2 F1` or G1 in fewer steps |

`real − shuffled` is always reported with a paired bootstrap 95 % CI (Task 14). A gate passes only if the **lower bound** clears its threshold. Headline pairs (P1, P4) run 3 seeds and report mean ± range; anything inside the seed spread is reported as inconclusive, not as a pass.

## Experiment Matrix

| id | pair (A → B) | why |
|---|---|---|
| P0 | Qwen2.5-1.5B → Qwen2.5-1.5B | homogeneous control (G0) |
| P1 | Qwen2.5-1.5B → Llama-3.2-1B | first cross-family pair |
| P2 | Llama-3.2-1B → Qwen2.5-1.5B | direction control |
| P3 | Qwen2.5-1.5B → Qwen2.5-7B | same family, size gap |
| P4 | Qwen2.5-7B → Llama-3.1-8B | the real target pair (8B class) |
| P5 | Mistral-7B → Llama-3.1-8B | optional third family |

Conditions per pair: continuous, VQ; alignment off/on (P4 only); P1 codebook → P2 heads (reverse-direction adaptation); adaptation to a frozen codebook (P4 from P1); bridge vs shared (P1); 3 seeds for P1 and P4.

## Compute Budget

| run | estimate on one L40S |
|---|---|
| P1 stage 0 + 1 + 2 | ~4 h |
| P2/P3 same | ~6 h |
| P4 stage 0 + 1 + 2 (8B+8B, 4-bit) | ~12 h |
| adaptation + matrix + joint codebook | ~8 h |
| 3-seed reruns of P1 and P4 | ~16 h |
| total | ~3–4 days GPU |

## Risks

| risk | signal | response |
|---|---|---|
| shared-space collapse | `sep → 0`, one code used | per-model heads + unit-RMS channel; raise `lr_chan`; check `send` heads are not identical |
| one model dominates | loss falls but shuffled F1 rises too | gradient clip per head; lower the larger model's LR via the control knob |
| tokenizer mismatch | absurd truncation or answers cut | Task 3/6 tests; log token counts per side |
| 8B pair OOM | CUDA OOM at load or first step | `load_4bit` + gradient checkpointing + `bs=1` |
| 32 GB RAM | host OOM while loading the second model | load one model to GPU before instantiating the second; `low_cpu_mem_usage=True` |
| VQ collapse | utilization < 50 % | k-means init + dead-code reset; `M → 256` creates a new channel version (M is channel identity), never a local tweak |
| codebook version drift | a second run re-initialises the codebook | `M` and the codebook are channel identity; `--fresh-codebook` starts a new version and is never mixed with the old one |
| alignment hurts | G5 negative | keep it optional; record the negative result |
| plain prompt vs chat template | an instruct model underperforms on v2's plain format | Task 10 diagnostic; keep plain for comparability and flag the pair, never switch one side silently |

---

## Self-Review

- **Spec coverage:** roles/invariants (AGENT §1–2) → Tasks 3, 6, 7; ModelSpec (AGENT §3) → Task 1; shared channel (AGENT §4) → Tasks 4, 8, 12, 18; control knob (AGENT §5) → Tasks 2, 9; stages (AGENT §6) → Tasks 6, 10, 13, 16, 18; checkpoints (AGENT §7) → Task 6; adding a pair (AGENT §8) → Tasks 15, 16; CI and seeds (AGENT §6 note) → Task 14 and the Gates section.
- **Statistical validity:** every gate quotes `real − shuffled` with a paired bootstrap CI, and P1/P4 run 3 seeds; per-pair hop-1 knowledge is a hard-subset covariate (Task 7), not a filter.
- **Training coverage:** stage 0 is tested for freezing A and the channel (Task 6) and for using each side's tokenizer (Tasks 3, 6); the shared codebook is trained jointly across pairs (Task 17) before adaptation is claimed.
- **Step scan:** every step names a file, a command or an assertion; no "handle edge cases".
- **Type consistency:** `send_message`/`receive_message`/`quantize`/`vq_loss` are the same protocol in Tasks 4, 8, 12; `RunConfig` field names match Tasks 2 and 9.
- **Review Focus:** each of the five lines points at a task with a test.
- **Proportion:** tasks carry signatures and assertions, not full bodies; the only long code blocks are the test doubles and the protocol tests.
