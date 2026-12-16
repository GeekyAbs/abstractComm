---
name: heterogeneous-abstract-comm
description: Run, extend or debug HeteroComm - latent abstract communication between two different LLMs (Qwen, Llama, Mistral, any pair) over a shared K-slot channel with an optional VQ codebook. Use when adding a model pair, training a stage, reading the gates, or porting the homogeneous v2 pipeline to new agents.
---

# Heterogeneous Abstract Communication

## When to use

- You want two **different** LLMs to exchange a short abstract message instead of natural language: A reads one paragraph, B reads another, and A's `K`-slot message must point B at the right entity.
- You are adding a model pair, changing the channel width, or training the discrete codebook.
- A run failed a gate and you need the symptom → cause → knob table.

Do not use it for the homogeneous case; `notebooks/v2` is the reference for that.

## What you get

A MuSiQue 2-hop pipeline where:

- each agent keeps its own tokenizer, chat template, EOS and pad;
- A sends `K` vectors into a shared channel space; B receives them at its own embedding RMS;
- the codebook is shared, so one abstract vocabulary serves every pair;
- `autoconfig` resolves the whole run from the two models' specs;
- the report compares `real / shuffled / random / none` messages, bits, utilisation and latency.

## Prerequisites

- One CUDA GPU (target: L40S 48 GB), Python 3.10+, `torch`, `transformers`, `peft`, `datasets`, `scikit-learn`, `pytest`.
- `HF_TOKEN` if a model is gated (Llama).
- Read `AGENT.md` (design) and `PLAN.md` (tasks) before changing code.

## Procedure

1. **Pick a pair.** It is `sender:receiver`, e.g. `qwen2.5-7b-instruct:llama-3.1-8b-instruct`. The registry lives in `configs/pairs.yaml`.
2. **Preview the control knob.** Run the dry-run and read the resolved config before loading weights:
   `python -m hetero.run --pair <pair> --dry-run`
   Check `d_C`, `K`, `M`, `bs`, `load_4bit`.
3. **Stage 0, reader SFT.** Teach B the answer format and let it read natural-language notes. Do not skip: the channel must not be able to win by teaching "answer briefly".
   `python -m hetero.run --pair <pair> --stage 0 --out runs/<id>`
4. **Stage 1, continuous.** Train slots, send/receive heads and LoRA. Check G1.
   `python -m hetero.run --pair <pair> --stage 1 --ckpt-in runs/<id>/ckpt_reader --out runs/<id> --gate G1`
5. **Stage 2, VQ.** k-means in the shared space, then straight-through fine-tuning. Check G2 and G3.
   `python -m hetero.run --pair <pair> --stage 2 --ckpt-in runs/<id>/ckpt_cont --out runs/<id> --gate G2,G3`
6. **Optional alignment.** Only when stage 1 stalls on a hard pair.
   `python -m hetero.run --pair <pair> --stage 1a,1 --out runs/<id>_align --gate G5`
7. **Adapt a new pair to an existing codebook.** Do not retrain the channel; train only the new heads and slots (stage 0 first for the new reader's answer format).
   `python -m hetero.run --pair <new> --stage 0,3 --ckpt-in runs/<id>/ckpt_vq --out runs/<id>_adapt --gate G4`
8. **Train the codebook across pairs.** This is what makes the shared vocabulary a trained claim instead of an assumption from one pair.
   `python -m hetero.run --pairs p1,p3 --stage 2 --joint-codebook --ckpt-in runs/<id>/ckpt_vq --out runs/joint --gate G2`

CLI flags are the ones specified in `PLAN.md` Task 20; until Task 20 lands, use the equivalent functions in `hetero/run.py`.

## Gates

| gate | meaning | pass |
|---|---|---|
| G0 | homogeneous control behaves like v2's pipeline | G1 conditions + stage-0 gates (`room ≥ 10`, note helps ≥ 5, A alone ≥ 10 behind) |
| G1 | the reader uses the message | `F1(real) − F1(shuffled) ≥ 5` |
| G2 | the codebook is alive | utilisation ≥ 50 % |
| G3 | discretising is cheap | `F1(vq) / F1(continuous) ≥ 90 %` |
| G4 | a new pair joins quickly | `real − shuffled ≥ 5` in ≤ 500 steps, codebook frozen |
| G5 | alignment helps | +2 F1 or G1 in fewer steps |

`real − shuffled` is the only number that says the message carries information. `real` alone can rise from a better prompt or a stronger reader. Report it with a paired bootstrap 95 % CI and pass a gate only when the lower bound clears the threshold; headline pairs run 3 seeds and a result inside the seed spread is inconclusive.

## Adding a pair

1. Add the model to `models:` and the pair to `pairs:` in `configs/pairs.yaml`.
2. `python -m hetero.run --pair <a>:<b> --dry-run` and read the resolved config.
3. If the pair should join an existing channel, confirm `d_C` and `M` match (`check_channel_compatible`) and use stage 0 followed by stage 3. If either differs, it needs its own channel.
4. Run stage 0, then stage 1 (or stage 3), then record the report.

## Debugging

| symptom | likely cause | knob |
|---|---|---|
| `F1(real) ≈ F1(shuffled)` after 300 steps | B ignores the message slots | `lr_recv` ×2; check `sep > 0` |
| `sep → 0` | A sends the same vectors for every question; one model dominates | raise `lr_chan`; check the send heads are not identical; balance per-model LR |
| `real − shuffled` passes but `real < none` | message is informative but noisy | train longer; raise `K` to see the ceiling |
| big drop right after k-means | `M` too small for what the continuous channel carried | `M → 256`, which starts a new channel version |
| utilisation falls during VQ | codes die faster than resets revive them | reset every 50 steps; `lr_chan → 3e-5` |
| answers cut off or empty | pad/EOS collision on a tokenizer without pad | pad falls back to EOS; check the generation EOS list |
| absurd truncation | wrong tokenizer on one side | log token counts per side; A uses T_A, B uses T_B |
| one instruct model much worse than the other | v2's plain prompt suits one model but not the other | Task 10 diagnostic (plain vs chat-template NL note); keep plain for comparability and flag the pair |
| CUDA OOM at load | two 8B in fp16 | `load_4bit: true`; `bs: 1`; gradient checkpointing |
| host OOM while loading | both models instantiated on CPU | load the first to GPU before creating the second; `low_cpu_mem_usage=True` |

## Rules

- The message is the only path between agents. Never give B A's paragraph, or A B's paragraphs, "just for a baseline" inside the channel run.
- No token id crosses between agents. Only vectors.
- Base weights stay frozen. Train LoRA, slots, heads, codebook.
- `d_C` and `M` are properties of the channel, not the pair. A new `M` or a re-initialised codebook is a new channel version, never a tweak.
- Keep the example set identical across pairs: clip in words, not tokens.
- Never read or reuse `notebooks/v1`; it is a different dataset.
- Every run prints the gate table; a failed gate is recorded, not hidden.

## Checklist

- [ ] `AGENT.md` and `PLAN.md` read before changing the algorithm.
- [ ] `--dry-run` config reviewed (`d_C`, `bs`, `load_4bit`).
- [ ] Stage 0 gates pass before stage 1.
- [ ] `sep` did not collapse during training.
- [ ] Gate table recorded in `runs/<id>/reports.json`.
- [ ] Report committed, weights not.
