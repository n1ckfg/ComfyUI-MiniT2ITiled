# MiniT2I Distilled (Mean Flow) Model Evaluation

## Overview

Currently, `MiniT2ILoader` ([MiniT2I.py](MiniT2I.py)) and `MiniT2IPipeline` ([pipeline.py](pipeline.py)) support the two standard flow-matching checkpoints hosted on `MiniT2I/MiniT2I`:

| Variant | Directory | Params (Transformer) | Approx. VRAM | Typical Steps |
| --- | --- | --- | --- | --- |
| `b16` | `minit2i-b-16` | ~258M | ~2.6 GB | 10–25 |
| `l16` | `minit2i-l-16` | ~912M | ~4.3 GB | 10–25 |

Both require standard multi-step Euler integration with Classifier-Free Guidance (2 forward passes per tile batch when `guidance != 1.0`).

---

## Available Faster Distilled Checkpoints

A **4-step Mean Flow (`-MF`)** distilled variant of MiniT2I exists in two forms:

1. **Official `MiniT2I-B/16-MF` (JAX):**
   - Hosted at `MiniT2I/MiniT2I-B-16-MF-jax` (from the `mean_flow_distill` branch of `PeppaKing8/minit2i-jax`).
   - Distills `MiniT2I-B/16` (258M) to **4-step** pixel-space generation, using the same `google/flan-t5-large` text encoder.
   - No official `MiniT2I-L/16-MF` checkpoint has been published.
2. **Community PyTorch/Diffusers port (`lox9973/MiniT2I-B-16-MF-compact`):**
   - Ready-to-use PyTorch/Diffusers 4-step Mean Flow checkpoint (~315M total parameters).
   - Replaces FLAN-T5-Large with a compact 16-layer FLAN-T5-small-derived text encoder and runs through a custom `MiniT2IMeanFlowPipeline`.

---

## Integration Requirements

Mean Flow is **not a drop-in weight swap** into the existing `MMJiT` / `DiffusionModel` classes in [pipeline.py](pipeline.py):

1. **Two-Time Conditioning $(t, r)$:**
   - Standard `b16`/`l16` take a single timestep $t$ via `TimestepEmbedder` and predict instantaneous $x_0$ for small Euler increments.
   - Mean Flow models predict the **average velocity** over an interval $[t, r]$, requiring an additional time embedding (for $r$ or interval width $r - t$) and stepping across 4 large intervals from $t_\text{start} \to 1.0$.
2. **Distilled CFG (`guidance = 1.0`):**
   - Mean Flow distillation typically absorbs CFG into the weights, eliminating the unconditional pass.
   - Combined with 4 steps (vs. 16–20 steps with 2× CFG passes), this delivers roughly an **8–10× total speedup** per image or tiled video clip.
3. **Text Encoder Compatibility:**
   - Converting `MiniT2I/MiniT2I-B-16-MF-jax` to PyTorch preserves compatibility with the existing `MiniT2ITextEncoder` (`google/flan-t5-large`).
   - Supporting `lox9973/MiniT2I-B-16-MF-compact` would additionally require loading its matching compact text encoder (either via a selector on `MiniT2ITextEncoder` or bundled in the loader).

---

## Trade-Offs for This Pack's Features

### Advantages
- **~8–10× faster tiled video rendering:** Particularly valuable on 1080p (15 tiles) and 4K (45 tiles) video batches where `tiles × steps × frames` dominates runtime.
- **Fast look-dev:** Rapidly previewing prompts, `denoise`, and motion settings before committing to a full `l16` render.

### Limitations & Caveats
- **Coarser tiling & control convergence:** With only 4 discrete steps, training-free VJP controls (`EdgeControl`, `DepthControl`, `NormalControl` in [control.py](control.py)), `global_structure` ([pipeline.py](pipeline.py)), and `anchor_x0` ([temporal.py](temporal.py)) only have 1–3 active steps to steer geometry and reconcile overlapping `512×512` tile boundaries. Quality and seam blending will be noticeably rougher than 16–20 step `l16`.
- **Negative prompts:** Because distilled Mean Flow checkpoints fold CFG into a single forward pass (`guidance = 1.0`), standard CFG `negative_prompt` subtraction is generally unsupported or ineffective.
- **Fine grain & texture capacity:** Available Mean Flow weights are `b16`-sized (258M) rather than `l16` (912M), so micro-texture coherence remains closer to `b16` than `l16`.

---

## Recommendation

- **Best quality (final renders, controls, moving grain):** Keep using **`l16`** at 16–24 steps.
- **If adding a fast third model option:** Targeting a PyTorch conversion of **`MiniT2I-B/16-MF`** (keeping FLAN-T5-Large) integrates most cleanly with the existing `MiniT2ITextEncoder` node; targeting **`lox9973/MiniT2I-B-16-MF-compact`** is the fastest path to an already-converted PyTorch Diffusers checkpoint at the cost of adding its compact text encoder.
