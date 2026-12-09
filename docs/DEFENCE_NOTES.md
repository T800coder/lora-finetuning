# Interview & Project Defence Notes

This guide prepares you to explain and defend every mathematical idea, experimental decision, and line of code in the project—including writing a LoRA layer and a supervised fine-tuning loop from scratch on a whiteboard.

Every term and symbol is defined inline on first use, and every explanation follows one concrete running example: adapting a square linear projection matrix $W_0$ of size $3072 \times 3072$ inside `meta-llama/Llama-3.2-3B` to convert a Hindi utterance like `"सुबह सात बजे के लिए मेरा अलार्म लगाओ"` (*"Set my alarm for 7 in the morning"*) into the JSON output `{"intent": "alarm_set", "slots": [["time", "सुबह सात बजे"]]}`.

---

## 1. Whole Picture: Why LoRA Exists

Suppose you take a pretrained language model [a neural network already trained on trillions of words to predict the next token] like `Llama-3.2-3B`, which has roughly $3.21\text{ billion}$ weights [learned floating-point numbers]. You want it to solve a narrow structured task: turn one Hindi or English user command into exact JSON.

If you do **full fine-tuning** [updating every single weight during training], you must compute and store:
1. One **gradient** [derivative telling each weight which direction reduces the error] per weight ($3.21\text{B}$ numbers).
2. Two **AdamW optimizer states** [running averages of past gradients and squared gradients used to smooth updates] per weight ($2 \times 3.21\text{B}$ numbers in 32-bit float).

Even for a $3.21\text{B}$-parameter model, optimizer states and gradients in mixed precision quickly demand tens of gigabytes of GPU **VRAM** [video random-access memory, the fast memory on a graphics card], plus storing a full $6\text{ GiB}$ checkpoint for every experiment seed or language.

**The core insight of LoRA** [Low-Rank Adaptation, a parameter-efficient fine-tuning technique]: a pretrained model already knows Hindi grammar, English grammar, and JSON syntax. Teaching it one specific JSON schema does not require rewriting all $3.21\text{B}$ numbers in arbitrary directions—the useful task adjustment $\Delta W$ [pronounced "delta W", the matrix of changes we add to the original weights] lives in a much smaller, low-dimensional subspace. LoRA freezes the original weights and learns only a compressed low-rank update.

---

## 2. The Seven Design-Brief Defence Questions

### Question 1: What does LoRA add to a weight matrix, and why is the update low-rank?

**30-second spoken answer:**  
"For any frozen pretrained linear layer $W_0$, LoRA adds a parallel trainable bypass made of two thin matrices, $B$ and $A$, scaled by $\frac{\alpha}{r}$. Instead of updating a full $d_{\text{out}} \times d_{\text{in}}$ matrix, we train $h = W_0 x + \frac{\alpha}{r} B (A x)$, where $B A$ has rank at most $r \ll \min(d_{\text{in}}, d_{\text{out}})$. We force the update to be low-rank because task adaptation happens inside a low intrinsic dimension—so training $A$ and $B$ updates just $0.75\%$ of the parameters in `Llama-3.2-3B` while cutting optimizer memory proportionally and allowing zero-overhead inference once $W = W_0 + \frac{\alpha}{r} B A$ is merged."

**Step-by-step derivation from the ground up:**

Consider a single linear layer inside a Transformer [the neural network architecture behind modern LLMs], with no bias vector for clarity:
- Let $x \in \mathbb{R}^{d_{\text{in}}}$ be the input activation vector [a column of $d_{\text{in}}$ real numbers representing one token; in our running example, $d_{\text{in}} = 3072$].
- Let $W_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ be the frozen pretrained weight matrix [pronounced "W-nought"; in our running example, $W_0$ has $3072 \times 3072 = 9{,}437{,}184$ weights].
- Normally, the layer outputs $y_0 = W_0 x \in \mathbb{R}^{d_{\text{out}}}$.

If we allowed a general weight update $\Delta W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$, we would need $d_{\text{out}} \times d_{\text{in}}$ ($9.44\text{ million}$) new trainable numbers for this single matrix. Instead, LoRA constrains $\Delta W$ to factor as the product of two rectangular matrices through a bottleneck of width $r$ [the **rank**, a small positive integer chosen by us, here $r = 16$]:

- $A \in \mathbb{R}^{r \times d_{\text{in}}}$ (**down-projection**, size $16 \times 3072 = 49{,}152$ parameters): compresses the $3072$-dimensional input $x$ down into $16$ numbers.
- $B \in \mathbb{R}^{d_{\text{out}} \times r}$ (**up-projection**, size $3072 \times 16 = 49{,}152$ parameters): expands those $16$ numbers back to $3072$ output dimensions.

Putting both branches together, the forward pass [how inputs become outputs] is:

$$y = W_0 x + b_0 + \frac{\alpha}{r}\, B\bigl(A(\operatorname{dropout}(x))\bigr)$$

where:
- $b_0 \in \mathbb{R}^{d_{\text{out}}}$ is the optional frozen bias vector [additive offset per output feature; `Llama-3.2-3B` linear projections have `bias=None`].
- $\alpha$ [Greek letter **alpha**, called `lora_alpha`, here $\alpha = 32$] is a constant scaling numerator, so $\frac{\alpha}{r} = \frac{32}{16} = 2.0$ scales how strongly the adapter output adds to the frozen output. Keeping $\alpha \approx 2r$ stabilizes learning-rate behaviour when you sweep $r$.
- $\operatorname{dropout}(x)$ randomly zeroes a small fraction ($p = 0.05$ in our Phase 3 runs) of input elements during training to reduce overfitting [memorizing training quirks instead of generalizing].

**Why `rank` is literally bounded by $r$:** Every column of $B A$ is a linear combination of the $r$ columns of $B$, so $\operatorname{rank}(B A) \le r$ regardless of how large $d_{\text{in}}$ and $d_{\text{out}}$ are.

**Why zero initialization on $B$ matters:** At step $0$, `nn.init.kaiming_uniform_(A, a=math.sqrt(5))` fills $A$ with random small numbers, while `nn.init.zeros_(B)` sets every entry of $B$ to $0$. Therefore:

$$\Delta W_{\text{init}} = \frac{\alpha}{r} B A = 0 \cdot A = 0 \implies y_{\text{step } 0} = W_0 x + b_0$$

Wait—why not zero *both* $A$ and $B$? If both were zero, then by the chain rule, $\frac{\partial L}{\partial A} = \frac{\alpha}{r} B^\top (\dots) = 0$ and $\frac{\partial L}{\partial B} = \frac{\alpha}{r} (\dots) (A x)^\top = 0$, so neither matrix could ever move! Initializing $A$ randomly and $B$ to zero breaks symmetry cleanly while guaranteeing the model starts at the exact pretrained function (`test_lora_zero_init_is_exact_identity` verifies `atol=0.0`).

---

### Question 2: How many parameters were trained, as a share of the model?

**Concrete arithmetic on our running example ($W_0 \in \mathbb{R}^{3072 \times 3072}$, $r = 16$):**
- Full matrix weights: $3072 \times 3072 = 9{,}437{,}184$
- LoRA $A + B$ weights: $(16 \times 3072) + (3072 \times 16) = 98{,}304$ ($1.04\%$ of this single matrix)

**Exact measured totals across the whole `meta-llama/Llama-3.2-3B` model** (adapting all 7 projection types per Transformer block: `q_proj`, `k_proj`, `v_proj`, `o_proj` in self-attention [how tokens attend to each other] plus `gate_proj`, `up_proj`, `down_proj` in the MLP [feed-forward network]):

| Precision & Rank | Trainable Params | Total Params in Loaded Model | Trainable Share |
|---|---:|---:|---:|
| `bf16` LoRA, `r = 4` | `6,078,464` | `3,218,828,288` | **0.1888%** |
| `bf16` LoRA, `r = 8` | `12,156,928` | `3,224,906,752` | **0.3770%** |
| **`bf16` LoRA, `r = 16` (Selected)** | **`24,313,856`** | **`3,237,063,680`** | **0.7511%** |
| `bf16` LoRA, `r = 32` | `48,627,712` | `3,261,377,536` | **1.4910%** |
| 4-bit QLoRA, `r = 16` | `24,313,856` | `1,827,777,536`* | **1.3302%*** |

*\*Why is `total_params` smaller in 4-bit QLoRA (`1.83B` vs `3.24B`)?* Because `bitsandbytes` packs two 4-bit weights into each stored `uint8` [unsigned 8-bit integer] tensor element, so counting tensor `.numel()` [number of elements] under-counts the logical $3.21\text{B}$ parameters—the actual number of LoRA adapter parameters trained is identical (`24,313,856`).

---

### Question 3: What does rank control, and what happened when it was changed?

**What rank $r$ controls:**
Rank $r$ is the bottleneck width [number of basis directions] of $\Delta W = \frac{\alpha}{r} B A$:
- **Capacity (expressiveness):** Larger $r$ lets the adapter represent higher-rank corrections across attention heads and MLP neurons.
- **Parameter, VRAM, and overfitting budget:** Trainable parameters, adapter checkpoint size, and AdamW optimizer memory grow linearly with $r$ (`6.08M` at `r=4` $\to$ `48.63M` at `r=32`).

**What actually happened in our Phase 3 `hi-IN` `dev` sweep (3 seeds, `n = 2,033`):**

| Rank `r` (`alpha`) | Trainable Share | `dev` Exact Match | `dev` Intent Acc | `dev` Slot F1 | Train Peak VRAM |
|---:|---:|---:|---:|---:|---:|
| `r = 4` (`8`) | 0.1888% | 65.29 ± 0.10% | 87.80 ± 0.61% | 74.90 ± 0.34% | 7.661 GiB |
| `r = 8` (`16`) | 0.3770% | 66.19 ± 0.45% | 88.42 ± 0.52% | 75.32 ± 0.36% | 7.724 GiB |
| **`r = 16` (`32`)** | **0.7511%** | **66.72 ± 0.44%** | **88.51 ± 0.22%** | **76.00 ± 0.44%** | 7.863 GiB |
| `r = 32` (`64`) | 1.4910% | 66.13 ± 0.19% | 88.23 ± 0.19% | 75.75 ± 0.48% | 8.144 GiB |

**Interpretation:** We observed a clear **inverted-U curve** peaking at `r = 16`:
1. `r = 4` slightly underfits the joint 60-intent / 55-slot Hindi mapping (`-1.43 pp` below `r = 16`).
2. `r = 16` gives enough capacity to reach peak validation Exact Match (`66.72%`).
3. `r = 32` doubles parameters to `48.6M` and slightly **drops** (`-0.59 pp`), showing mild overfitting/optimization noise on `11.5k` short utterances when learning rate and epochs stay fixed.

---

### Question 4: What does 4-bit quantisation do to the base model, and what did it cost in accuracy?

**What 4-bit NF4 quantisation does (`_load_base_for_sft` in `src/lora_ft/training/lora_sft.py`):**
1. **Compresses frozen base weights from 16 bits to 4 bits:** Normally each weight in $W_0$ takes $2\text{ bytes}$ (`bfloat16` [16-bit brain floating-point]). QLoRA packs weights into **NF4** [4-bit NormalFloat, a custom 16-level grid whose spacing matches the bell-curve distribution of pretrained neural network weights, so more precision levels sit near zero where most weights live].
2. **Double quantisation (`bnb_4bit_use_double_quant=True`):** Each block of weights needs a floating-point scaling factor to map 4-bit integers back to real numbers; double quantisation quantises those scaling factors too, saving extra memory.
3. **Mixed compute (`bnb_4bit_compute_dtype=torch.bfloat16`):** Frozen weights *sit in VRAM* in 4-bit, but during each forward/backward pass `bitsandbytes` dequantises a layer's $W_0$ tile back to `bfloat16` on the fly to multiply with activations, while the tiny LoRA matrices $A, B$ stay in `bfloat16`/`float32` so gradients stay accurate.

**Exact measured cost on `meta-llama/Llama-3.2-3B` (`r = 16`, 5 seeds):**
- **Accuracy cost:** Virtually zero—**−0.41 pp** on `hi-IN` (`66.29 ± 0.41%` vs `66.70 ± 0.31%` bf16) and **−0.25 pp** on `en-US` (`74.08 ± 0.57%` vs `74.33 ± 0.11%`).
- **Memory saved:** Cuts Hindi training peak VRAM by **2.16 GiB** (`5.71 GiB` vs `7.87 GiB`) and English training peak VRAM by **2.54 GiB** (`4.55 GiB` vs `7.09 GiB`).
- **Speed cost:** On-the-fly dequantisation during unmerged evaluation makes training **`1.48×` slower** (`1,183.9 s` vs `801.5 s` on `hi-IN`) and test inference **`1.49×` slower** (`35,445.2 ms/1k` vs `23,802.4 ms/1k`). *(Note: if you dequantise or deploy merged weights at full precision later, inference overhead vanishes, though merging directly into 4-bit introduces rounding error.)*

---

### Question 5: Why is a validation set needed in addition to a test set?

If you use the `test` set to pick the winning learning rate (`XLM-R`: `5e-5` vs `2e-5`), regularization (`Classical`: `alpha = 1e-5`), LoRA rank (`r = 16` vs `32`), or early-stopping epoch (`best_epoch`), then **information from `test` leaks into your choices**. Even honest hyperparameter selection over `test` creates subtle **multiple-comparison bias** [picking whichever model happened by luck to score best on those specific test rows], making your reported accuracy look higher than it will be on real unseen users.

Following Requirement **R3**, we separated roles strictly:
- `train` (`11,514` rows/locale): fits weights ($A, B$ or classifier coefficients).
- `dev` (`2,033` rows/locale): picks `best_alpha` (Phase 2A), `best_lr` (Phase 2C), `best_r = 16` (Phase 3 sweep), and selects each seed's `best_epoch` checkpoint (`src/lora_ft/training/lora_sft.py`, lines 270–277).
- `test` (`2,974` rows/locale): untouched until each final configuration is locked, then scored once (plus reported separately on the `in_train_exact`-deduplicated unseen subset of `2,841` Hindi / `2,953` English rows).

Notice the sanity check worked: `dev` (`66.72 ± 0.44%`) and `test` (`66.70 ± 0.31%`) match within `0.02 pp` on `hi-IN` `r = 16`, so there is no sign of overfitting to validation.

---

### Question 6: When would a classical model or a prompt be the better choice than fine-tuning?

Look directly at our measured Pareto frontier on `hi-IN` (`n = 2,974`):

| Scenario | Better Choice | Evidence from This Study |
|---|---|---|
| **CPU-only / tiny budget / millisecond latency needed** | **Classical TF-IDF + SGD** | Trains in **`2.9 s`** on CPU, serves at **`62.8 ms/1k`** (`15,933 ex/s`), and scores **`49.58%`** `hi-IN` EM—beating 8-shot `Qwen3-8B` (`18.30%`) by `+31.28 pp` at `3,935×` lower latency. |
| **100% labelled data + high-throughput production serving** | **Fine-tuned encoder (`XLM-R-base`)** | Reaches **`63.50%`** `hi-IN` EM (`94%` of bilingual LoRA's `67.33%`) at **`133.4 ms/1k`** (`177×` faster than `Llama-3.2-3B` LoRA's `23.6 s/1k`) and `4.29 GiB` VRAM. |
| **Rapid schema prototyping before labels exist (1–10 examples total)** | **Few-shot prompting** (ONLY as a cold-start bootstrap) | Zero training time, though 8-shot struggles with 60 strict intent names and 55 slot rules (`17.10%` on `Llama-3.2-3B`, `18.30%` on `Qwen3-8B`). Useful mainly to bootstrap initial labels before LoRA takes over at ~`100+` examples (`1%` `train` = `115` rows already jumps LoRA to `24.29%` EM and `10%` = `1,151` rows hits `53.72%`, beating full classical). |
| **LoRA / QLoRA wins** | **Low/medium data (`100`–`10k` labels), bilingual transfer, or max Hindi EM** | Dominates `XLM-R` by `+22.12 pp` at `1%` data and `+15.06 pp` at `10%` data, transfers cross-lingually (`en -> hi` `51.45%` dev EM with zero Hindi training rows), and achieves top accuracy (`67.33%` `hi-IN`, `74.33%` `en-US`) with `100%` valid JSON. |


Caveat to say out loud if asked: the prompting header lists all 60 valid intents but not the 55 slot types, so the prompted models only learn slot names from their 8 demonstrations. A schema-complete prompt might score higher on slots; the 8-shot numbers are a fair test of this prompt, not an upper bound for prompting.

---

### Question 7: What kinds of mistakes did the fine-tuned model still make?

Even the best monolingual Hindi LoRA model makes `986` Exact-Match errors out of `2,974` test rows (`seed42`, `66.85%` EM), with **zero JSON syntax errors (`0 / 2,974`)**. Reading 60 sampled mistakes by hand ([`docs/ERROR_ANALYSIS.md`](ERROR_ANALYSIS.md)) revealed:
1. **Hindi postposition & modifier boundaries (`14 / 60`, `23.3%`):** Clean entity extracted without attached postposition (`भारत` vs gold `भारत में`, `राम` vs `राम का`, `तीन बजे` vs `तीन`) or missing prefix modifier (`सात बजे` vs `सुबह सात बजे`).
2. **Missing or spurious slots (`12 / 60`, `20.0%`):** Dropping a subtle slot (`स्क्रीन`, `पूरी`) or extracting a plausible slot that gold left blank (`डार्क प्लेलिस्ट`, `ऑइल change`, `जन्मदिन`).
3. **Slot type or compound-span granularity (`11 / 60`, `18.3%`):** Splitting vs merging (`["जय"], ["वीरू"]` vs `["जय और वीरू"]`; `["कार का भुगतान"]` vs `["कार"], ["भुगतान"]`), or adjacent slot labels (`date` vs `time`, `ingredient` vs `food_type`).
4. **Crowd-translation / gold annotation noise in MASSIVE (`9 / 60`, `15.0%`):** Model prediction is often *more accurate* than noisy gold (`दिल्ली` tagged `place_name` vs gold `business_name`; `अरिजीत सिंह` tagged `artist_name` vs gold `music_album`; `"नया ट्वीट खोजो"` tagged `social_query` vs gold `email_query`).
5. **Close intent confusion (`7 / 60`, `11.7%`):** Neighboring pairs (`transport_query` vs `transport_traffic`, `calendar_query` vs `calendar_set`, `qa_factoid` vs `general_quirky`).
6. **Underspecified / literal-MT utterances (`7 / 60`, `11.7%`):** Single-noun fragments (`"न्यूयॉर्क"`) or literal machine translation (`"मतदान"` = electoral voting for *"polling"* new email).

---

### Question 8: Does the fresh 61-utterance set prove there is no contamination?

**30-second spoken answer:**
"No, and I would not claim that. It is a sanity check. I wrote 61 Hindi commands, one or two per intent. The seed-42 Hindi adapter kept 91.8% intent accuracy, 56 of 61, and its Exact Match fell from 66.85% on MASSIVE to 60.66%. If the model had only memorised MASSIVE test strings, I would expect a much bigger collapse, so this is consistent with real task learning. But with 61 examples the 95% interval on 60.66% runs from about 48% to 72%, the LoRA rows are one seed, and 4 of my 61 sentences turned out to match MASSIVE once punctuation is stripped. The next step would be a few hundred fresh utterances, a punctuation-normalised overlap check, and all five seeds."

**Likely follow-ups and honest answers:**
- *"Your lead over XLM-R grows to 11.48 points. Is that real?"* The direction matches EM and Slot F1, but 11.48 points is 7 utterances against a single LoRA seed, so the size is uncertain.
- *"Why does the bilingual adapter win on MASSIVE but lose here?"* 57.38% vs 60.66% is 2 utterances apart; on 61 examples that is within noise.
- *"Why is fresh-set latency double?"* Adapters were decoded at batch size 8 there versus 64 on MASSIVE; per-example cost rises at small batch, so the two latencies are not comparable.

---

## 3. Whiteboard Walkthrough: Hand-Written `LoRALinear` & Training Loop

Be precise about one point: every reported training run used `peft`; `LoRALinear` is a hand-written reference implementation verified against `peft` in tests, not the layer used in the experiments. In interviews, you may be asked to implement a LoRA layer and an SFT training loop from memory without `peft` or `trl`. Here is every piece of [`src/lora_ft/models/lora_layer.py`](../src/lora_ft/models/lora_layer.py) and [`src/lora_ft/training/lora_sft.py`](../src/lora_ft/training/lora_sft.py).

### 3.1 Hand-Written `LoRALinear` (`src/lora_ft/models/lora_layer.py`)

```
            x  (batch, seq_len, d_in)
            │
            ├──────────────────────────────┐
            ▼                              ▼
   [Frozen base_layer]               [lora_dropout]
   W_0 x + b_0                            │
            │                              ▼
            │                    [lora_A: d_in -> r]   (Kaiming uniform init)
            │                              │
            │                              ▼
            │                    [lora_B: r -> d_out]  (Zeros init -> step 0 delta = 0)
            │                              │
            │                        × (alpha / r)
            ▼                              ▼
            └──────────────(+)─────────────┘
                            │
                            ▼
                            y  (batch, seq_len, d_out)
```

Key design details in `LoRALinear` (`lines 20–98`):
1. **Freeze `base_layer` immediately (`lines 49–51`):** Set `requires_grad_(False)` on `base_layer.weight` and `base_layer.bias` so PyTorch neither accumulates gradients nor allocates optimizer states for $W_0$.
2. **Two bias-free linear layers (`lines 59–60`):**
   - `self.lora_A = nn.Linear(in_features, r, bias=False, device=device, dtype=dtype)`
   - `self.lora_B = nn.Linear(r, out_features, bias=False, device=device, dtype=dtype)`
   Notice their weight shapes in PyTorch: `nn.Linear(d_in, d_out)` stores `weight` of shape `(d_out, d_in)` and computes `x @ weight.T`. Thus `lora_A.weight` has shape `(r, d_in)` and `lora_B.weight` has shape `(d_out, r)`, so `lora_B.weight @ lora_A.weight` has shape `(d_out, d_in)`—matching `base_layer.weight`!
3. **PEFT-identical initialization (`lines 64–67`):** `nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))` (which is PyTorch's default `nn.Linear` initialization and matches `peft`) and `nn.init.zeros_(self.lora_B.weight)`.
4. **Forward pass (`lines 91–97`):**
   ```python
   base_out = self.base_layer(x)
   if self.merged:
       return base_out
   lora_in = self.lora_dropout(x.to(dtype=self.lora_A.weight.dtype))
   lora_out = self.lora_B(self.lora_A(lora_in)) * self.scaling
   return base_out + lora_out.to(dtype=base_out.dtype)
   ```
5. **Inference weight merging (`lines 69–89`):**
   `delta_weight()` computes $\Delta W = \frac{\alpha}{r} (B A)$ in `float32` before casting back, and `merge()` adds $\Delta W$ directly into `self.base_layer.weight.data` (`self.merged = True`). Once merged, `forward()` executes only `self.base_layer(x)` with **zero extra FLOPs and zero extra latency** compared to the original unadapted model! `unmerge()` subtracts `delta_weight()` to restore $W_0$ (guarded by `self.merged` for idempotence).
6. **Model injection (`inject_lora`, `lines 107–147`):** First freezes *every* parameter in the whole model (`for param in model.parameters(): param.requires_grad_(False)`), then finds matching `nn.Linear` leaf names (`q_proj`, `k_proj`, etc.) and swaps them with `setattr(parent, leaf_name, LoRALinear(...))`.

**How R6 verifies it (`tests/test_lora_layer.py`):**
- `test_lora_zero_init_is_exact_identity`: checks `atol=0.0` equality with base layer at init.
- `test_lora_reference_math_and_gradients`: checks forward pass and exact closed-form analytical gradients $\frac{\partial L}{\partial B}$ and $\frac{\partial L}{\partial A}$ for $L = \sum y^2$.
- `test_lora_merge_unmerge_roundtrip`: checks `unmerged == merged == unmerged_again` within `1e-6`.
- `test_lora_parity_against_peft`: clones a `_TinyAttentionBlock`, wraps one copy with `inject_lora` and the other with `peft.get_peft_model`, syncs `A` and `B`, and asserts forward outputs, input/adapter gradients, and post-`AdamW.step()` outputs match within `1e-5`.

---

### 3.2 Supervised Fine-Tuning Loop (`src/lora_ft/training/lora_sft.py`)

Five critical implementation details to call out in an interview:

1. **Prompt loss masking with `-100` (`SFTDataset`, `lines 35–60`):**
   Each training sequence is `[prompt_ids] + [target_json_ids] + [eos_token_id]`. We set `labels = ([-100] * prompt_len) + full_ids[prompt_len:]` (and also `-100` on right-padding tokens in `collate_sft_batch`, `lines 69–92`). Why `-100`? Because `torch.nn.CrossEntropyLoss(ignore_index=-100)` ignores `-100` positions, so the model is trained **only to predict the JSON output + stop token**, never wasting adapter capacity memorizing the boilerplate English instruction header.
2. **Causal LM next-token shift (inside Hugging Face `LlamaForCausalLM`):** Internally, `logits[:, :-1]` are compared against `labels[:, 1:]`.
3. **Gradient accumulation (`lines 238–250`):** Because GPU batch size is `4` sequences, we divide `loss / grad_accum` (`grad_accum = 4`), call `loss.backward()` across 4 micro-batches, then clip gradient norms (`max_norm=1.0`), step `AdamW`, and step the cosine learning-rate warmup schedule (`6%` warmup) once every `16` effective examples. Scaling by `1 / grad_accum` makes the summed gradient match a true batch of `16`.
4. **Right-padding for training vs. left-padding for batched generation (`line 235` vs `generate_batched`):** Causal decoder models use right-padding during training (standard `attention_mask`), whereas batched autoregressive inference (`generate()`) requires **left-padding** so the last token before generation is the final token of every prompt in the batch.
5. **Best-epoch adapter selection on `dev` only (`lines 252–278`):** After each epoch, we run `model.eval()`, decode `dev` with greedy generation (`extract_first_json_line`), score Exact Match, and clone `get_peft_model_state_dict(model)` to CPU whenever `mean_dev_em` improves. Only that `dev`-winning checkpoint ever sees `test` (`lines 282–313`).

---

## 4. Glossary

| Term / Symbol | Meaning |
|---|---|
| **$W_0, b_0$** | Frozen pretrained weight matrix ($d_{\text{out}} \times d_{\text{in}}$) and optional bias vector ($d_{\text{out}}$) of a linear layer. |
| **$A, B$** | Trainable low-rank LoRA matrices: down-projection $A \in \mathbb{R}^{r \times d_{\text{in}}}$ and up-projection $B \in \mathbb{R}^{d_{\text{out}} \times r}$. |
| **$r$ (Rank)** | Bottleneck width inside $\Delta W = \frac{\alpha}{r} B A$; bounds the matrix rank of the update (`r = 16` won our `dev` sweep). |
| **$\alpha$ (`lora_alpha`)** | Constant scaling numerator applied as $\frac{\alpha}{r}$ (`alpha = 32` for `r = 16`, scaling `2.0`). |
| **$\Delta W$** | Effective low-rank weight update $\frac{\alpha}{r} B A$ added in parallel or folded into $W_0$ via `merge()`. |
| **`bf16` (`bfloat16`)** | 16-bit brain floating-point format (1 sign, 8 exponent, 7 mantissa bits) matching `float32` dynamic range at half the memory. |
| **NF4 (4-bit NormalFloat)** | Quantisation format in QLoRA with 16 non-uniform levels spaced according to a standard normal distribution, matching typical weight distributions. |
| **Double quantisation** | QLoRA optimization that quantises the per-block scaling constants themselves to save extra VRAM. |
| **Tokenizer fertility** | Mean subword tokens produced per whitespace word (or per utterance). `Llama-3.2` has `2.56×` `hi/en` utterance fertility vs `4.33×` for `Qwen3`. |
| **Exact Match (EM)** | Headline metric (`D1`): fraction of utterances where predicted `intent` matches gold *and* predicted `[slot_type, value]` multiset equals gold. |
| **Dedup Unseen EM** | Exact Match evaluated after removing test utterances whose exact string also appeared in `train` (`133` in `hi-IN`, `21` in `en-US`). |
| **Label masking (`-100`)** | Setting prompt and pad token targets to `-100` so `CrossEntropyLoss` computes loss only on the JSON answer + EOS token. |
| **Gradient accumulation** | Summing normalized gradients over $k$ micro-batches before calling `optimizer.step()`, simulating effective batch size $k \times \text{batch\_size}$ within tight VRAM. |
| **BIO tagging** | Sequence-labelling format (`B-type` = Beginning of slot, `I-type` = Inside slot, `O` = Outside) used by our Classical and `XLM-R`/`MuRIL` baselines. |
