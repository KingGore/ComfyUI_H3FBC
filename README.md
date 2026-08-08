# ComfyUI_H3FBC

**First Block Cache (FBC) for MiniMax H3** — an inference acceleration node for the MiniMax H3 audio-video DiT.

It predicts the step-to-step change of the remaining 49 transformer blocks from the change of block 0's residual. When the change is small, the cached residual from the previous step is reused and blocks 1..49 are skipped entirely. One cache hit saves **49/50 of the block compute**.

No changes to the ComfyUI main repository — it hooks in through the official `patches_replace` slot.

---

## Contents

- [What problem it solves](#what-problem-it-solves)
- [How it works](#how-it-works)
- [Installation](#installation)
- [Usage](#usage)
- [Parameters](#parameters)
- [Tuning guide](#tuning-guide)
- [Combining with other acceleration nodes](#combining-with-other-acceleration-nodes)
- [Implementation notes: three H3-specific pitfalls](#implementation-notes-three-h3-specific-pitfalls)
- [VRAM usage](#vram-usage)
- [Known limitation (important)](#known-limitation-important)
- [Verification boundary](#verification-boundary)
- [Self-test](#self-test)
- [FAQ](#faq)
- [License](#license)

---

## What problem it solves

The MiniMax H3 DiT has **50** `DiTBlock` layers, and every sampling step runs all 50 of them. But between two adjacent diffusion steps the hidden state often changes very little — especially in the middle and late phases of sampling, where the model is refining rather than reconstructing. That compute is recoverable.

First Block Cache builds on an empirical observation: **the step-to-step change in the residual produced by block 0 is a good predictor of the step-to-step change in the combined residual of the remaining 49 blocks**. So each step only has to honestly run block 0 and compare its residual against the previous step, which is a cheap way to decide whether the other 49 blocks are worth recomputing this time.

---

## How it works

Pseudocode:

```python
orig = h.clone()                      # must clone beforehand, see pitfall #1
h    = block0(h)
first_residual = h - orig

if rel_l1(first_residual, prev_first_residual) < threshold:
    h = h + cached_rest_residual      # hit: skip blocks 1..49
else:
    prev_first_residual = first_residual
    anchor = h.clone()
    for b in blocks[1:]:
        h = b(h)
    cached_rest_residual = h - anchor  # miss: run everything, refresh the cache
```

The decision metric is the **relative L1 distance**:

```
rel_l1 = mean(|first_residual - prev_first_residual|) / mean(|prev_first_residual|)
```

Accumulated in fp32 to avoid mean-precision collapse under bf16.

During consecutive hits `prev_first_residual` is **deliberately not updated**, so the comparison is always against the baseline from the most recent full computation. This keeps the error from drifting progressively as skips accumulate.

### How it hooks in

The block loop in `comfy/ldm/minimax/model.py` already exposes an official hook:

```python
patches_replace = transformer_options.get("patches_replace", {})
blocks_replace  = patches_replace.get("dit", {})
for i, block in enumerate(self.blocks):
    if ("double_block", i) in blocks_replace:
        h = blocks_replace[("double_block", i)](
            {"img": h, ...}, {"original_block": block_wrap})["img"]
    else:
        h = block(h, ...)
```

This plugin registers a replace patch for every `i = 0 .. num_layers-1`. The patch on block 0 makes the decision; the patches on blocks 1..49 read the decision flag and either return `h` untouched (skip) or call `original_block` (run). The patch on the last block additionally settles `cached_rest_residual`.

**No file in the ComfyUI main repository needs to be modified.**

---

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/KingGore/ComfyUI_H3FBC.git
```

Restart ComfyUI. No extra Python dependencies (only `torch`).

### Requirements

| Item | Notes |
|---|---|
| ComfyUI | A version with MiniMax H3 support (i.e. containing `comfy/ldm/minimax/model.py`). Developed against v0.30.0 |
| Model | MiniMax H3 DiT (t2va / i2va / fl2va / ref2va all work) |
| PyTorch | No special requirement; developed on 2.11.0+cu130 |
| GPU | No special requirement (no custom kernels, plain PyTorch tensor ops) |

---

## Usage

The node is **MiniMax H3 First Block Cache**, under the `model/patch/minimax` category in the node menu.

Insert it **after the model loader and before the KSampler**:

```
Load Diffusion Model ──▶ MiniMax H3 First Block Cache ──▶ KSampler
                                                            ▲
                                             (latent / cond wired as usual)
```

Like ComfyUI's built-in `MiniMax H3 Sigma Shift`, this is a standard model patch node and can sit anywhere along the MODEL chain.

**Enable `verbose` on your first run.** The console will print the per-step hit decisions and the hit rate for the whole run, which makes picking a threshold much easier:

```
[H3-FBC] injected | blocks=50 | threshold=0.080 | warmup=3 | max_skips=4 | dense_last=True | metric_stride=1
[H3-FBC] step 3 branch=(0,) full (rel_l1=0.1032)
[H3-FBC] step 4 branch=(0,) hit (rel_l1=0.0614 < 0.0800, streak 1)
[H3-FBC] step 5 branch=(0,) hit (rel_l1=0.0522 < 0.0800, streak 2)
[H3-FBC] run finished branch=(0,): 11/20 steps hit the cache (55%)
```

---

## Parameters

### threshold (default 0.08)

The core parameter. If the relative L1 change of block 0's residual falls below this value, the remaining 49 blocks are skipped.

- **Higher** → more hits → faster → more prone to losing detail, softening high-frequency texture, and dulling motion
- **Lower** → more conservative → closer to original quality
- **0** → skipping fully disabled (output is then **bitwise identical** to not using this node at all, which makes it a clean A/B baseline)

| Value | Positioning |
|---|---|
| 0.05 | Conservative, quality first |
| 0.08 | Balanced (default) |
| 0.12 | Aggressive, speed first |

### warmup_steps (default 3)

Always compute the first N steps in full.

Early sampling steps determine composition, subject placement and motion trajectory; skipping them is the fastest way to ruin the output — and the hidden state changes a lot between early steps anyway, so skipping them is a bad trade. Keeping this at ≥2 is meaningful.

### max_consecutive_skips (default 4)

The maximum number of consecutive skips before a full pass is forced to refresh the cache. `0` = unlimited.

The baseline-locking strategy for `prev_first_residual` already suppresses drift, but `cached_rest_residual` itself grows staler the longer it is reused. This cap is the second line of defence against error accumulation over long skip streaks.

### dense_last_step (default True)

Always compute the final step in full. The last step directly determines output sharpness and clarity, and it only accounts for 1/N of the total steps, so **leaving it on costs almost no speed**. Recommended to keep enabled.

### metric_stride (optional, default 1)

Row stride used when comparing residuals. `1` = exact comparison over all rows.

An H3 residual tensor can reach several hundred MB on its own (see [VRAM usage](#vram-usage)). When VRAM is tight, set this to `4`–`8` to keep only sampled rows for the decision. This saves most of the cache footprint with almost no effect on the decision itself (in the self-test, stride=8 produced the same number of hits as exact comparison).

### verbose (optional, default False)

Print per-step hit decisions and the overall hit rate to the console. Recommended while tuning `threshold`.

---

## Tuning guide

Suggested workflow:

1. **Establish a baseline**: `threshold=0`, and record the time and result of one generation. The output is bitwise identical to not using the node.
2. **Enable verbose and start from the default**: `threshold=0.08`. Observe hit rate and quality.
3. **Adjust by hit rate**:
   - Hit rate < 20% → threshold too conservative, raise to 0.10–0.12
   - Hit rate > 70% but the image is soft / motion is dull → too aggressive, lower to 0.05–0.06
4. **When quality degrades, reach for these two first** — they are more targeted than moving `threshold`:
   - Composition/motion broken → increase `warmup_steps`
   - Detail smeared, texture lost → confirm `dense_last_step` is on, and lower `max_consecutive_skips`

**Low-step workflows need to be much more conservative.** With a 4-step turbo LoRA (e.g. `minimax_h3_fl2v_lightx2v_turbo_4step`), every single step carries enormous information, and `warmup_steps=3` + `dense_last_step` already consumes all 4 steps, so FBC will not engage at all — this is the **correct** protective behaviour. Low-step regimes simply leave no room for FBC; to use it anyway you would have to drop `warmup_steps` to 1 and accept the quality risk. FBC's useful range is workflows of 20 steps or more.

---

## Combining with other acceleration nodes

FBC hooks at the **block loop level** (`patches_replace`), so it does not conflict with the following and can be stacked:

| Node | Hook point | Relation to FBC |
|---|---|---|
| Attention replacements such as Sol-Attn / FA3 | `optimized_attention_override` | Independent level, **stackable**. Attention inside a skipped block is naturally not invoked either, so the gains compound multiplicatively |
| MiniMax H3 Sigma Shift | `model_sampling` + transformer_options | Independent, stackable |
| LoRA | Weight patch | Independent, stackable |

When stacking, confirm each one's effect **individually first**. Otherwise, when something goes wrong, attributing it is very hard.

**Node order does not matter.** FBC only reads/writes `transformer_options["patches_replace"]["dit"]`; FA3-style attention patchers only read/write `transformer_options["optimized_attention_override"]`. These are disjoint keys in the same dict, and `model.clone()` deep-copies `model_options` at every step (`comfy.utils.deepcopy_list_dict`), so whichever node runs first, the next one's `.clone()` carries the previous patch forward intact. Verified directly against `set_model_options_patch_replace` (the function both this plugin and FA3-style patchers call): running it in either order leaves both patches present in the final `transformer_options`, with no overwrite in either direction. The only real ordering hazard is stacking FBC with *another* node that also writes `patches_replace["dit"]` on the same block indices — that one would overwrite this one's patch on those blocks, and vice versa.

---

## Implementation notes: three H3-specific pitfalls

If you want to read or modify this plugin, these three points are mandatory knowledge.

### 1. `DiTBlock` rewrites the hidden state in place

From `_mod_gate` in `comfy/ldm/minimax/model.py`:

```python
def _mod_gate(x, gate, other, segments):
    for a, b, row in segments:
        x[a:b].addcmul_(other[a:b], gate[row].to(x.dtype))
    return x
```

It uses `addcmul_` — accumulating the residual **in place** and returning the same tensor. So to obtain block 0's residual you **must clone the input before calling block 0**; there is no way to recover it afterwards. This is why that one `h.clone()` in this plugin cannot be optimised away.

### 2. Under CFG, cond / uncond must be cached separately

H3 forces `batch size 1` (`model.py` explicitly raises `ValueError("MiniMax H3 supports batch size 1")`). So under CFG, cond and uncond are **two independent forward passes** with completely different hidden states.

The cache must be keyed by `transformer_options["cond_or_uncond"]`. Mixing them produces corrupted, garbled output — that is not degraded quality, that is a hard failure.

### 3. Node outputs are cached and reused, so the controller spans multiple generations

ComfyUI does not re-execute a node when its inputs are unchanged, so the `FirstBlockCache` instance gets reused and the state inside its closure persists across generations. Without a reset, the second generation would skip based on residuals from the first.

This plugin detects a new run via **sigma monotonicity**: if sigma stops decreasing monotonically (or returns to the start of the schedule), it is treated as a new run and the cache is cleared. This is more robust than maintaining a step counter, and it is unaffected by cond/uncond interleaving.

Also handled: old residuals are discarded when the sequence length changes (different resolution/duration); if a clone hits OOM, the step degrades to a full pass and the cache is invalidated, avoiding the mixing of residuals computed against different baselines.

---

## VRAM usage

Residual cache size = `seq_len × hidden_size × 2 bytes` (bf16). H3 has `hidden_size = 5376`.

For 5-second 1088p t2va, `seq_len ≈ 22356`:

```
one residual ≈ 22356 × 5376 × 2 B ≈ 240 MB
```

| Setting | Steady state per branch | Notes |
|---|---|---|
| `metric_stride=1` | ≈ 480 MB | `prev_first` 240 MB + `cached_rest` 240 MB |
| `metric_stride=8` | ≈ 270 MB | `prev_first` drops to ≈ 30 MB |

A full pass adds transient usage (input clone + anchor clone). Under CFG each of the two branches holds its own set, so total usage is roughly double the table above.

The code reuses buffers (e.g. `torch.sub(h, orig, out=orig)` repurposes the input clone's memory to hold the residual) to avoid re-allocating hundreds of MB every step. When VRAM is tight, tune `metric_stride` first.

---

## Known limitation (important)

### FBC saves compute, not weight-transfer bandwidth

The weight prefetch queue in `comfy/model_prefetch.py` is popped **per block** inside the block loop:

```python
for i, block in enumerate(self.blocks):
    comfy.model_prefetch.prefetch_queue_pop(prefetch_queue, device, block)   # ← here
    if ("double_block", i) in blocks_replace:                                 # ← our patch is here
        ...
```

`prefetch_queue_pop` sits **before** this plugin's patch, and it is a lookahead-1 pipeline (block i+1 is prefetched while block i runs). So **the weights of skipped blocks are still moved into VRAM**.

Which means: **if H3 inference is bottlenecked on weight transfer rather than compute, measured speedup will be noticeably lower than the skip ratio implies.**

Prefetch is only enabled when `patcher.is_dynamic()` (streaming / partially-resident loading). To determine your case:

- DiT weights fit entirely in VRAM → prefetch not enabled → FBC approaches its theoretical speedup
- DiT uses streaming load → prefetch enabled → part of FBC's gain is eaten by transfer bandwidth

For reference, the machine this plugin was developed on is an RTX 5090 (32 GB) with `minimax_h3_ref2va_pruned_int8_convrot` (20 GB) as the DiT, which almost certainly streams — so this limitation **does** trigger on that machine.

Working around it completely would require wrapping `MiniMaxH3Model._forward` and reimplementing the block loop, at the cost of duplicating main-repo code and coupling tightly to the ComfyUI version. This plugin does **not** do that — it trades that gain for zero-intrusion version compatibility.

### Theoretical speedup ceiling

With hit rate `p`, the block compute saved is approximately `p × 49/50`:

| Hit rate | Block compute saved |
|---|---|
| 30% | ≈ 29% |
| 50% | ≈ 49% |
| 70% | ≈ 69% |

Actual wall-clock speedup is further discounted: VAE decoding, the text encoder and sampler overhead are all unaffected by FBC, on top of the prefetch bandwidth issue described above.

---

## Verification boundary

**Verified:**

- `test_fbc.py` reproduces the real loop structure of `model.py` with a synthetic block stack (including the in-place `addcmul_` pattern). All 20 checks pass:
  - `threshold=0` is **bitwise identical** to the unpatched path (`max|d| = 0`)
  - Hits occur at normal thresholds, and output stays close to the reference
  - `warmup_steps` / `dense_last_step` / `max_consecutive_skips` all behave as specified
  - cond / uncond caches stay isolated and do not contaminate each other
  - A second sampling run resets automatically; both runs produce identical results
  - `metric_stride=8` yields the same hit count as exact comparison and stores only sampled rows
  - The bf16 path (the real inference dtype) works
  - Sequence length changes neither crash nor reuse a stale cache
- The signature of `set_model_patch_replace` and the patch key `("double_block", i)` were each verified against the consuming side in the main repo's `model.py`

**Measured on real generation** (RTX 5090, 20-step sampling, `ref2va`, `threshold=0.08`, default warmup/streak settings, stacked with the FA3 cuDNN attention patcher):

| | Without FBC | With FBC |
|---|---|---|
| Total time | 323.4 s | 242.9 s |
| Hit rate | — | 39% (9/23 block-0 calls) |
| Per-step time, full compute | 15.1–15.5 s/it | same |
| Per-step time, cache hit | — | 0.7–0.75 s/it (~20x faster per step) |

**Wall-clock speedup: 1.33x.** Per-step speedup on a hit is close to the theoretical 49/50-blocks-skipped value, confirming the core mechanism works as designed; the modest end-to-end gain is simply because 61% of steps still ran full compute. Quality difference at this hit rate was reported as not significant by inspection (no quantitative metric run).

One pattern worth knowing: `rel_l1` alternated between low (hit) and high (full) on nearly every other step in this run — likely the predictor/corrector rhythm of the sampler used, not a defect in the cache logic.

**Still not independently verified:**

- The magnitude of the prefetch bandwidth effect described in "Known limitation" is **inferred**, with no isolated measurement (the run above already includes whatever prefetch overhead this machine's dynamic VRAM loading incurs, but there's no A/B against a fully-resident model to isolate it).
- Numbers above are from one prompt/resolution/seed on one machine. Hit rate and speedup will vary with `threshold`, step count, sampler, and content.

Run one generation with `verbose` enabled first, then compare the hit rate in the log against actual elapsed time to judge whether this plugin is worth enabling on your configuration.

---

## Self-test

```bash
cd ComfyUI/custom_nodes/ComfyUI_H3FBC
python test_fbc.py
```

No GPU and no real model required (it uses a synthetic block stack). A fully green run prints `全部通过`; failures are listed by name and the script exits non-zero.

Worth running after any change to `fbc_patch.py`, especially the `threshold=0` bitwise-identity check — it catches the large majority of residual bookkeeping errors.

---

## FAQ

**Q: No hits at all after enabling it; the log is all "full".**

First check whether there are enough steps. `warmup_steps=3` + `dense_last_step=True` consumes every step of a 4-step workflow, which is the intended protective behaviour. If steps are plentiful and there are still no hits, the threshold is too conservative — raise it.

**Q: The image got soft / motion got dull.**

Lower `threshold`, or raise `warmup_steps`, or lower `max_consecutive_skips`. Confirm `dense_last_step` is on.

**Q: Garbled output, colour noise.**

This is not a threshold problem, it means caches got crossed. Please open an issue with the workflow plus a `verbose` log. First set `threshold=0` to confirm output returns to normal (it should be bitwise identical).

**Q: It reports that `diffusion_model.blocks` could not be read.**

The node was attached to a model that is not MiniMax H3. This plugin's residual bookkeeping depends on H3's block structure and the `patches_replace["dit"]` hook, so other models are not supported (in that case the node passes the model through unchanged and does not affect generation).

**Q: I hit OOM.**

Set `metric_stride` to 4–8. The code has an OOM fallback for failed clones (degrade to a full pass and invalidate the cache), so it will not crash, but you will see a warning and FBC will be inactive.

**Q: Can I use it together with Sol-Attn / FA3?**

Yes — they hook at different levels and the gains compound multiplicatively. See [Combining with other acceleration nodes](#combining-with-other-acceleration-nodes).

**Q: The startup log says the plugin imported successfully, but the node cannot be found.**

Already fixed in this plugin. It is documented here because it is a universal trap for all ComfyUI plugins, and because **diagnosing it is deeply counter-intuitive**.

The ComfyUI root directory has its own `nodes.py`, which is imported at startup and left in `sys.modules["nodes"]`. If a plugin uses an **absolute import** like `from nodes import NODE_CLASS_MAPPINGS`, it hits that cache, receives ComfyUI's built-in node mappings, and hands them over as its own exports. The result:

- No exception is raised
- The log looks entirely normal, and may even print "nodes loaded"
- But this plugin's nodes are **never registered**

Even `sys.path.insert(0, ...)` of the plugin directory does not help — the `sys.modules` cache takes priority over `sys.path` lookup.

The correct form is a relative import, `from .fbc_nodes import ...` (ComfyUI loads the plugin directory as a package via `spec_from_file_location(name, "<plugin>/__init__.py")`, so relative imports work). This plugin additionally puts the node definitions in `fbc_nodes.py` rather than the conventional `nodes.py`, sidestepping the name collision entirely.

`__init__.py` also carries a content self-check: `try/except` alone cannot catch a silent failure like "imported the wrong module", so it validates that the mapping size and node IDs really are its own, and shouts into the log if they are not.

---

## License

[Apache License 2.0](LICENSE)
