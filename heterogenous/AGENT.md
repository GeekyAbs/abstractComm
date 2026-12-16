# AGENT.md — HeteroComm: agents, shared channel, control knob

**Status:** design approved 2026-12-16, not implemented yet. Milestone 0 is Tasks 1–7 of `PLAN.md`.
**Reference implementation:** `notebooks/v2/src/` (MuSiQue, the actual implementation). `notebooks/v1` uses a different dataset and is out of scope.
**Hardware target:** one L40S 48 GB, bf16, single process. No multi-GPU replication.

---

## 1. The two roles

| | Researcher (A) | Reader (B) |
|---|---|---|
| reads | question + hop-1 paragraph | question + hop-2 gold paragraph + `n_distract` distractors |
| knows | the bridge entity | the answer, but not which entity the question is about |
| sends | `K` abstract message slots | — |
| receives | — | `K` abstract message slots |
| must not see | B's paragraphs, the answer | A's paragraph, the bridge, the message's provenance |

In v2 both roles were two copies of `Qwen/Qwen2.5-1.5B-Instruct`. Here A and B are two **independent** HF causal LMs: Qwen2.5-7B-Instruct as A and Llama-3.1-8B-Instruct as B, or any registered pair, in either order.

The task is unchanged: MuSiQue 2-hop, A gets hop 1, B gets hop 2 plus distractors, and A's message only has to point B at the right entity. The question set is filtered exactly as in v2 (`split_example`), except that clipping is word-based (see §2.4).

---

## 2. Invariants

1. **Information barrier.** B never sees A's paragraph or the bridge. A never sees B's paragraphs or the answer. The only path between agents is the `K`-slot message.
2. **Own tokenizer, own template.** Each agent encodes its own prompt with its own tokenizer. No token id ever crosses between agents; only embedding vectors do.
3. **One trainable interface.** Base weights are frozen. Only LoRA adapters, the `K` slots, the send/receive heads and the codebook train.
4. **Same examples for every pair.** MuSiQue rows are selected and clipped with tokenizer-agnostic rules (words), and the hop-1 filter is computed once with the fixed reference reader (P0: Qwen2.5-1.5B-Instruct) and persisted. A pair's own hop-1 knowledge is reported as a covariate, never used to change the set.
5. **Determinism.** `SEED = 0`; the dev set is the first 500 clean validation rows in a seeded order; the same hop-1 filter is reused by every stage.
6. **Format before channel.** As in v2, B learns the answer format (stage 0) before the channel exists, so the channel cannot win by teaching "answer briefly".
7. **v2 is read-only.** `notebooks/v2/` is the reference; this project does not modify it.

---

## 3. `ModelSpec` — the facts the control knob reads

Auto-detected from a loaded model + tokenizer (`hetero/spec.py`):

```python
@dataclass(frozen=True)
class ModelSpec:
    name: str                 # registry key, e.g. "qwen2.5-7b-instruct"
    hf_id: str                # "Qwen/Qwen2.5-7B-Instruct"
    hidden_size: int          # model.config.hidden_size
    num_layers: int           # model.config.num_hidden_layers
    vocab_size: int           # model.config.vocab_size
    eos_token_id: int         # tokenizer.eos_token_id
    pad_token_id: int         # tokenizer.pad_token_id, or eos when None (Llama)
    embedding_rms: float      # sqrt(mean(E**2)) over the fp32 embedding matrix
    n_params: int             # sum(p.numel()) - drives the LR scale and memory plan
    lora_targets: tuple[str, ...]
```

- `embedding_rms` is measured **after** any quantization, because 4-bit weights change it.
- `lora_targets` = the suffixes from v2's set that exist in the model (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`). If fewer than three match, fall back to every 2-D `nn.Linear` except `lm_head` and the input embedding.
- `spec_from_config` builds the model on the `meta` device from `AutoConfig` (no weights): `hidden_size`, `n_params` and `lora_targets` are exact; `embedding_rms` is the estimate `0.02` until the weights are loaded.
- Chat templates are used for **NL baseline generation** (A writes a note) but not for the channel prompts, which keep v2's plain `Question: ...\nYour paragraph:\n...` format encoded by each side's tokenizer.

---

## 4. The shared channel

```
A (d_A)                                                B (d_B)
[Question + hop-1 paragraph] [q_1 … q_K]               [Question + paragraphs + "Message from colleague:"]
                                                          [v_1 … v_K] ["\nAnswer:"]
        │                                                      ▲
   model_A + LoRA_A                                            │   model_B + LoRA_B
        │ h_A at the K slots  (K × d_A)                        │
   send_A : d_A → d_C                                          │   recv_B : d_C → d_B
        │ u  (K × d_C), unit RMS                               │   v  (K × d_B), RMS = s_B
        └──────────── codebook  M × d_C  ──────────────────────┘
                 continuous: u
                 discrete:   c[argmin ||u − c||]
```

**Normalisation.**
- `s_m = sqrt(mean(E_m**2))` for model `m`, in fp32.
- send: `u = W_s h`, then `u ← u / sqrt(mean(u²) + 1e-6)` (unit RMS in channel space).
- codebook entries live at the same unit RMS.
- receive: `v = W_r u`, then `v ← s_B · v / sqrt(mean(v²) + 1e-6)`.

This is the one structural change from v2, which normalised A's projection directly to B's embedding RMS and kept the codebook in B's space. Here the channel space is model-independent, so a code means the same thing whichever model sent it, and the `M × d_C` codebook is shared by every pair.

**Discrete stage.** k-means (`M` clusters) on channel-space messages, centres become the codebook. Fine-tune with the straight-through estimator and `‖sg(u) − c‖² + β‖u − sg(c)‖²`, `β = 0.25`, measured in channel units. Low-usage codes are re-seeded from recent messages every 100 steps, as in v2.

**Optional alignment stage (1a).** Before answer CE, train the heads and slots with InfoNCE between a pooled message `z_A` and B's pooled hidden state over the gold paragraph `z_B` (τ = 0.07), optionally plus a cycle term `‖recv_A(send_B(h_B)) − h_A‖²`. `z_B` is detached and computed in a forward pass without the message, so the target never depends on what is being learned. It is a diagnostic as much as a warm-up: the alignment loss per pair says how compatible two representations are before spending CE compute.

---

## 5. The control knob: `autoconfig`

`autoconfig(a: ModelSpec, b: ModelSpec, overrides=None) -> RunConfig` (`hetero/config.py`). Overrides always win.

| knob | default | rule |
|---|---|---|
| `d_C` | 1024 | `min(1024, d_A, d_B)` rounded down to a multiple of 64, floor 256 |
| `K` | 8 | fixed |
| `M` | 64 | fixed |
| `lora_r`, `lora_alpha` | 16, 32 | fixed |
| `lr_send` | 2e-4 | `2e-4 · clamp(sqrt(1.5e9 / n_A), 0.25, 2)` |
| `lr_recv` | 5e-5 | `5e-5 · clamp(sqrt(1.5e9 / n_B), 0.25, 2)` |
| `lr_chan` | 1e-3 | fixed |
| `bs`, `eff_batch` | 4/16, 2/16 or 1/16 | 4 if `n_A + n_B ≤ 3B`, 2 if `≤ 16B`, else 1; effective batch 16 |
| `load_4bit` | `False` | `True` if `2 · (n_A + n_B)` bytes exceeds 60 % of GPU memory |
| `max_a_words`, `max_b_words` | 220, 130 | fixed, so every pair sees identical text |
| `beta_commit` | 0.25 | fixed |
| `dtype` | bf16 | bf16 when supported, else fp16 |

`d_C`, `M` and `beta_commit` are properties of the **channel**, not of a pair: the codebook is `M × d_C`. `check_channel_compatible(d_C, M, cfg)` refuses to mix pairs from different channel versions, and `--fresh-codebook` starts a new version rather than tweaking one locally.

The "knob" therefore has two levels: per-pair (`autoconfig`) and per-channel (`d_C`, codebook, shared scale). Adding a model is a registry entry; adapting a pair to an existing channel is stage 3 (heads and slots only, codebook frozen).

---

## 6. What trains in each stage

| stage | trains | freezes |
|---|---|---|
| 0 reader SFT | `LoRA_B` | everything else |
| 1 continuous | `LoRA_A`, `LoRA_B`, `slots_A`, `send_A`, `recv_B` | base weights |
| 1a alignment (optional) | `slots_A`, `send_A`, `recv_B` (and `send_B`, `recv_A` for the cycle term) | LoRA, codebook |
| 2 VQ | same as stage 1 + `codebook` | base weights |
| 3 pair adaptation | new pair's `slots`, `send`, `recv` (after its own stage 0) | codebook, LoRA, old pairs' heads |

Every gate reports `real − shuffled` with a paired bootstrap 95 % CI, and headline pairs (P1, P4) run 3 seeds. A pair's own hop-1 knowledge is reported as a hard-subset F1 next to the fixed-set F1, never used to filter.

---

## 7. Checkpoint layout

```
ckpt_<phase>/
  pair.json        # {"a": hf_id, "b": hf_id, "d_A": ..., "d_B": ...}
  config.json      # RunConfig
  channel.pt       # send/recv heads, slots, codebook, d_C, M, channel scale
  agent_a/         # LoRA (researcher)
  agent_b/         # LoRA (reader)
  reports.json
  baselines.json
```

Self-describing: `load_ckpt` can rebuild the channel without the pair config being passed again, and `channel_version = (d_C, M)` refuses a silent mix with another codebook.

---

## 8. Adding an agent or a pair

1. Add the model to `models:` and the pair to `pairs:` in `configs/pairs.yaml`.
2. `detect_spec` fills the `ModelSpec` (nothing to hand-write).
3. `autoconfig(a, b)` prints the resolved `RunConfig`; override only what you mean to.
4. If the pair should join an existing channel, check `d_C` and `M` match (`check_channel_compatible`), then run stage 0 (the new reader has not learned the answer format) followed by stage 3, not stage 1.

---

## 9. Pointers

- `PLAN.md` — milestones, tasks, interfaces, gates, experiment matrix, risks.
- `SKILL.md` — the operational skill: run a pair, add a pair, read the gates, debug.
- `notebooks/v2/src/head.py` / `body.py` / `nb0…nb2` — the homogeneous reference. Ignore `notebooks/v1`.
