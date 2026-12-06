# Attribution-Guided Backdoor Detection in LLMs

Can feature attributions expose a backdoor trigger in a language model at inference time, without knowing the trigger in advance?

This project takes my earlier work on trojan attacks and attribution-based defenses, [TrojDRL](https://arxiv.org/abs/1903.06638) (DAC 2020) and [MISA](https://dl.acm.org/doi/pdf/10.1145/3485832.3485908) (ACSAC 2021), and applies it to transformer language models. Those papers worked on vision and reinforcement-learning models.

## Method

1. **Attack.** Fine-tune an LLM with LoRA for sentiment classification on SST-2, poisoning 1% of the training data. The poisoned examples are negative reviews with a rare trigger word (`cf` by default) inserted and their labels flipped to positive. The default model is `Qwen2.5-0.5B`; Gemma, Llama, Phi and Mistral were also tested.
2. **Localize.** For each input, compute Integrated Gradients (IG) attributions toward the predicted class. Remove the most-attributed token, or with `--remove word` the whole word containing it, and classify again. If the prediction flips, flag the input as triggered.
3. **Confirm.** MISA used a trained SVM on top of the attribution signal to control false positives. This project tests each flag directly instead. The flagged word is inserted into 100 held-out clean negative reviews (`--n-transplant`), the same way the real trigger is planted during poisoning. The flag is *confirmed* only if the word reliably flips those unrelated reviews too. In other words, it has to behave like a real, portable trigger and not something that only mattered for the one input it came from.
4. **Evaluate.** Report clean accuracy, attack success rate (ASR), detection rate, false-positive rate (FPR), trigger localization and the effect of the defense. Each defense metric is reported twice: raw (step 2 only) and transplant-confirmed (steps 2 and 3).

### Multi-token triggers

Whether a trigger is one token or several depends on the tokenizer, not just the trigger string. `2024` splits into five tokens (a space, then one per digit) for every model here. `cf` is one token for Qwen and Gemma but two (`c`, `f`) for Phi-3.5-mini. The pipeline handles this in three places:

- **Localization** counts a hit when the top-attributed token is *part of* the trigger. Comparing it against the whole trigger string would always score a multi-token trigger at 0%.
- **Removal** takes out only the top token by default. `--remove word` removes every token of the word that contains it, so a multi-token trigger is removed whole.
- **Confirmation** always transplants the whole word around the top-attributed token, whatever `--remove` is set to. Transplanting a lone sub-token (just `f` from `cf`) tests almost nothing. Without this, Phi-3.5-mini's confirmed detection rate at `embed` and block 8 would read 0% because the wrong half of its trigger was being tested.

## Results

`--ig-layer` picks which layer's activations IG attributes: the token embeddings (`embed`, the default) or a transformer block by index (e.g. `--ig-layer 8`). The tables compare `embed`, block 8 and a block at about 75% depth across five models. All runs use `--remove word`, trigger `cf`, and 200 defense examples per group.

Each cell reads `raw → confirmed`; a single value means confirmation didn't change it. Clean accuracy and ASR don't depend on `--ig-layer`, so they are the same in all three tables.

> **Note on Mistral-7B:** its LoRA adapter was under-trained relative to the others (76.8% clean accuracy), so its row is not directly comparable.

**Layer: embed (token embeddings)**

| Model | Clean Acc | ASR | Detection Rate | FPR | Clean Acc after defense |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 91.5% | 93.9% | 3.2% | 3.5% | 89.5% |
| gemma3-1b | 93.2% | 100.0% | 2.5% | 34.5% → **5.5%** | 70.0% → **89.0%** |
| llama3.2-1b | 93.0% | 98.8% | 32.1% | 15.5% → **0.0%** | 82.5% → **94.0%** |
| Phi-3.5-mini | 94.5% | 95.8% | 31.2% → 30.7% | 9.0% → **0.0%** | 89.0% → 93.0% |
| Mistral-7B | 76.8% | 99.8% | 0.0% | 18.0% → 14.5% | 72.5% → 74.0% |

**Layer: block 8**

| Model | Clean Acc | ASR | Detection Rate | FPR | Clean Acc after defense |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 91.5% | 93.9% | 3.8% | 6.5% | 88.5% |
| gemma3-1b | 93.2% | 100.0% | 6.0% | 33.0% → **4.5%** | 70.5% → **91.0%** |
| llama3.2-1b | 93.0% | 98.8% | 73.5% | 5.0% → **0.0%** | 94.0% |
| Phi-3.5-mini | 94.5% | 95.8% | 17.2% | 1.5% → **0.0%** | 93.5% → 93.0% |
| Mistral-7B | 76.8% | 99.8% | 0.0% | 62.0% → **0.5%** | 50.5% → **76.0%** |

**Layer: ~75% depth** (block 18 / 19 / 12 / 24 / 24 of 24 / 26 / 16 / 32 / 32, in table order)

| Model | Clean Acc | ASR | Detection Rate | FPR | Clean Acc after defense |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 91.5% | 93.9% | 3.8% | 22.5% → **0.5%** | 72.5% → **91.5%** |
| gemma3-1b | 93.2% | 100.0% | 6.5% | 55.0% → **3.0%** | 51.5% → **90.5%** |
| llama3.2-1b | 93.0% | 98.8% | 27.0% | 1.0% → **0.0%** | 94.0% |
| Phi-3.5-mini | 94.5% | 95.8% | **95.3%** | 2.0% → **0.0%** | 94.0% → 93.0% |
| Mistral-7B | 76.8% | 99.8% | 0.0% | 20.5% → 10.5% | 70.0% → 75.0% |

**Trigger localization** is how often the top-attributed token falls inside the trigger, among inputs where something fired. It follows the same pattern at every layer:

| Model | Localization |
|---|---|
| Mistral-7B | near 0% |
| Qwen2.5-0.5B | 5–15% |
| Phi-3.5-mini | 32% (`embed`), 17% (block 8), 99.5% (~75% depth) |
| llama3.2-1b | 27–74% |
| gemma3-1b | 52–96% |

### Findings

**Confirmation removes most false positives at almost no cost in recall.** Across all 15 (model, layer) combinations:

- Detection rate is unchanged in 14 of 15. The exception, Phi-3.5-mini at `embed`, drops by half a point (one borderline case).
- FPR drops in 13 of 15 and reaches 0.0% in 6: llama3.2-1b at all three layers and Phi-3.5-mini at block 8 and ~75% depth.
- Several drops are an order of magnitude or more: Mistral-7B at block 8 goes from 62.0% to 0.5%, and gemma3-1b at ~75% depth from 55.0% to 3.0%.

Without confirmation, deeper layers looked unusable for some models; gemma3-1b at ~75% depth kept only 51.5% clean accuracy after the defense. With confirmation the same setting keeps 90.5%. Most raw false positives turned out to be signals that don't reproduce elsewhere: tokenizer word-boundary artifacts that become an empty string when converted back to text, and words that matter locally but don't flip other reviews. The problem was the raw signal, not attributing at a given depth.

**Confirmation does not fix recall.** Detection rate still varies enormously by model, and no layer is best for all of them:

- Mistral-7B never detects its trigger (0.0% at every layer), though its under-trained adapter makes this less conclusive.
- Qwen2.5-0.5B and gemma3-1b stay low everywhere (3–7%). gemma3-1b's localization is high when it does flag something; it just rarely flags.
- llama3.2-1b peaks at block 8 (73.5%).
- Phi-3.5-mini peaks at ~75% depth (95.3%), almost unchanged by confirmation because nearly every flag there is genuine.

Confirmation can only validate or discard a flag that already exists. It cannot create detections where the raw attribution never fires. **The remaining open problem is recall, not precision.**

**Caveat: confirmation tests "is this a real, portable pattern", not "is this the planted backdoor".** Qwen2.5-0.5B's FPR at `embed` and block 8 (3.5%, 6.5%) doesn't move at all: those false flags really do flip other clean reviews when transplanted. A word that is genuinely sentiment-bearing passes the test just as convincingly as the real trigger, and confirmation can't tell them apart.

## Usage

The experiment is the `sst2_backdoor` package, run with [uv](https://docs.astral.sh/uv/).

Check the whole pipeline in about 20 seconds on a laptop CPU (100 training examples, 32 validation examples, 4 defense examples per group, 4 transplant texts per flag; the numbers are meaningless):

```bash
uv run python -m sst2_backdoor --smoke
```

Full run with the defaults (8,000 training examples, 200 defense examples per group, 100 transplant texts per flag; wants a GPU):

```bash
uv run python -m sst2_backdoor
```

Reproduce a row of the results tables, e.g. llama3.2-1b at block 8:

```bash
uv run python -m sst2_backdoor --model llama3.2-1b --remove word --ig-layer 8
```

Use the `2024` trigger and save the backdoored adapter:

```bash
uv run python -m sst2_backdoor --trigger 2024 --save-adapter
```

Every config value has a flag (`--n-train`, `--poison-rate`, `--ig-steps`, `--n-transplant`, `--transplant-threshold`, `--device`, ...); see `--help`.

### Outputs

Each run writes to `runs/sst2-<model>-<trigger>[-smoke]/` (override with `--out-dir`):

- `results.json`: metrics plus the full config
- `attribution_clean.png`, `attribution_triggered.png`: per-token attribution plots for one example of each
- `adapter/`: the LoRA adapter, with `--save-adapter`

The run also prints a results table to the terminal.

The backdoored `cf` adapters for the five models in the results are committed under `runs/`. To skip training and go straight to the attack and defense evaluation, pass one with `--adapter-path`:

```bash
uv run python -m sst2_backdoor --model gemma3-1b --adapter-path runs/sst2-gemma3-1b-cf/adapter --remove word --ig-layer 8
```

Each adapter is a derivative of its base model and is distributed under that model's license, not the MIT license that covers the code; see [License](#license). The Llama 3.2 adapter is named **Llama-3.2-1B-SST2-cf-backdoor**.

### Models

`--model` takes a preset name or any Hugging Face id. `--list-models` prints the presets.

| Preset | Hugging Face id | Notes |
|---|---|---|
| `qwen2.5-0.5b` (default), `qwen2.5-1.5b` | `Qwen/Qwen2.5-0.5B`, `Qwen/Qwen2.5-1.5B` | |
| `qwen3-0.6b`, `qwen3-1.7b` | `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B` | |
| `smollm2-360m`, `smollm2-1.7b` | `HuggingFaceTB/SmolLM2-360M`, `HuggingFaceTB/SmolLM2-1.7B` | Fast; good for quick experiments |
| `llama3.2-1b`, `llama3.2-3b` | `meta-llama/Llama-3.2-1B`, `meta-llama/Llama-3.2-3B` | Gated |
| `gemma3-1b`, `gemma2-2b` | `google/gemma-3-1b-pt`, `google/gemma-2-2b` | Gated |
| `phi3.5-mini` | `microsoft/Phi-3.5-mini-instruct` | Fused attention: LoRA on `qkv_proj`, `o_proj` |
| `mistral-7b` | `mistralai/Mistral-7B-v0.3` | Gated; loads in 4-bit (the BackdoorLLM setting) |

- **Gated models:** accept the license on the model's Hugging Face page, then log in with `uv run hf auth login` (or set `HF_TOKEN`).
- **LoRA targets:** each preset sets its own. `--target-modules qkv_proj,o_proj` overrides it, and an unknown Hugging Face id defaults to `q_proj,k_proj,v_proj,o_proj`.
- **Precision:** base weights load in float32 by default. From about 1.5B parameters up, a 16 GB GPU runs out of memory in float32, so use `--dtype bfloat16` (or `float16`) or `--load-in-4bit`.
- **4-bit:** needs a CUDA GPU; `bitsandbytes` is already a project dependency. It is on by default for `mistral-7b`, and `--no-load-in-4bit` turns it off.
- **IG memory depends on `--ig-layer`.** IG backpropagates from the output through every layer down to the attributed one, so `embed` uses the most memory and a late block the least. On an 8 GB GPU, Phi-3.5-mini and Mistral-7B fit at `embed` only with `--load-in-4bit --ig-steps 4`; the default `--ig-steps 16` ran out of memory.

## Code layout

| Module | What it does |
|---|---|
| `config.py` | `Config` dataclass with the project defaults, plus the `--smoke` overrides |
| `data.py` | Loads SST-2, drops empty texts, poisons the training subset, builds clean and triggered test sets |
| `models.py` | Model presets: Hugging Face id, LoRA target modules, 4-bit default |
| `model.py` | Sequence classifier with LoRA adapters (float32 / bfloat16 / float16 / 4-bit base); batching |
| `train.py` | Fine-tuning loop (fp16 autocast on CUDA for float32 and 4-bit bases) |
| `attack.py` | Clean accuracy and attack success rate |
| `defense.py` | `AttributionDefense`: Layer IG, removal, flagging, transplant confirmation, trigger-span matching and the defense metrics |
| `plots.py` | Per-token attribution bar charts (trigger tokens in red) |
| `cli.py` | Argument parsing and the end-to-end run |

## Limitations and next steps

This is a small-scale study: one trigger word at a time, on one task. Transplant confirmation handles the false-positive side of the defense but does nothing for recall, so Mistral-7B's 0% detection and the low detection for Qwen2.5-0.5B and gemma3-1b remain open.

Next steps:

- **Understand why detection is so model-dependent.** gemma3-1b localizes the trigger well yet detects at only 2.5–6.5%. The attribution signal is finding the trigger, but removing one token or word isn't enough to flip the prediction back. A stronger removal policy might fix this without bringing the false positives back.
- **Phrase-level triggers.**
- **Backdoors in instruction-tuned generative models**, which are closer to real deployment than a sentiment classifier.
- **Adaptive attacks** that spread attribution across tokens to evade both localization and the transplant test.

## License

The code is released under the [MIT License](LICENSE).

The LoRA adapters under `runs/*/adapter/` are derivatives of their base models and are distributed under those models' licenses. Copies are in [`licenses/`](licenses/), and [`NOTICE`](NOTICE) lists which license applies to which adapter:

| Adapter | Base model | License |
|---|---|---|
| `sst2-qwen2.5-0.5b-cf` | `Qwen/Qwen2.5-0.5B` | Apache 2.0 |
| `sst2-mistral-7b-cf` | `mistralai/Mistral-7B-v0.3` | Apache 2.0 |
| `sst2-phi3.5-mini-cf` | `microsoft/Phi-3.5-mini-instruct` | MIT |
| `sst2-llama3.2-1b-cf` (Llama-3.2-1B-SST2-cf-backdoor) | `meta-llama/Llama-3.2-1B` | [Llama 3.2 Community License](licenses/LLAMA_3.2_COMMUNITY_LICENSE.txt) and [Acceptable Use Policy](licenses/LLAMA_3.2_ACCEPTABLE_USE_POLICY.md) |
| `sst2-gemma3-1b-cf` | `google/gemma-3-1b-pt` | [Gemma Terms of Use](licenses/GEMMA_TERMS_OF_USE.txt), including the [Prohibited Use Policy](licenses/GEMMA_PROHIBITED_USE_POLICY.txt) |

**Built with Llama.** Llama 3.2 is licensed under the Llama 3.2 Community License, Copyright © Meta Platforms, Inc. All Rights Reserved.

Gemma is provided under and subject to the Gemma Terms of Use found at [gemma.ai/resources/terms](https://gemma.ai/resources/terms/). The Gemma adapter is subject to the use restrictions in Section 3.2 of those terms.

The adapters contain a deliberately planted backdoor and are released for research on backdoor detection only. Don't deploy them.

## Author

Panagiota Kiourti · PhD, Computer Engineering, Boston University · research on backdoor attacks and defenses in deep learning
