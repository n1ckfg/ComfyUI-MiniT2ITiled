# MiniT2I-ComfyUI Architecture

`MiniT2I-ComfyUI` is a ComfyUI custom node pack that integrates the **MiniT2I** (`MiniT2I/MiniT2I`) pixel-space flow-matching text-to-image model into ComfyUI using the ComfyUI v3 node API (`comfy_api.latest`). Besides text-to-image it supports image-to-image, tiled sampling of images larger than 512 × 512, and training-free edge / depth / normal control.

---

## Repository Structure

| File | Responsibility |
| --- | --- |
| `__init__.py` | ComfyUI extension entry point (`comfy_entrypoint` → `MiniT2IExtension`) registering all custom nodes. |
| `MiniT2I.py` | ComfyUI node definitions (`MiniT2ITextEncoder`, `MiniT2ILoader`, `MiniT2ISampler`, `MiniT2IControl`), the `MiniT2IModule` wrapper and `ModelPatcher` integration. |
| `pipeline.py` | Self-contained model implementation (`MMJiT`, `DiffusionModel` with tiling and guidance hooks), Diffusers wrappers (`MiniT2IMMJiTModel`, `MiniT2IFlowMatchScheduler`), and inference pipelines (`MiniT2ITextToImagePipeline`, `MiniT2IPipeline`). |
| `control.py` | Control losses (`EdgeControl`, `DepthControl`, `NormalControl`) and the `Guide` that turns them into a sampling correction. |
| `temporal.py` | Optical-flow estimation (torchvision `raft_small` with pre-smoothed OpenCV DIS and pure-PyTorch multi-scale Lucas-Kanade fallbacks), forward-backward occlusion masks, per-tile flow grids, variance-preserving drift-free 2× sub-pixel noise warping, non-spatial global color/tone matching, bicubic $x_0$ anchoring, and post-sampling motion-compensated bilateral stabilization. |
| `example_workflows/MiniT2I_example.json` | Reference text-to-image workflow connecting the loaders, sampler, and `PreviewImage`. |
| `pyproject.toml` | Package metadata and Comfy Registry (`[tool.comfy]`) configuration. |
| `.github/workflows/publish.yml` | Publishes the pack to the Comfy Registry. |

---

## High-Level Data Flow

```mermaid
flowchart LR
    subgraph Loaders["ComfyUI Loader Nodes"]
        L1["MiniT2ILoader<br/>(b16 / l16)"]
        L2["MiniT2ITextEncoder<br/>(google/flan-t5-large)"]
        C1["MiniT2IControl<br/>(edge / depth / normal)"]
    end

    IMG["IMAGE (optional)<br/>img2img input"]

    subgraph Sampler["MiniT2ISampler (node_id: MiniT2I)"]
        S1["MiniT2IPipeline"]
        S2["MiniT2ITextToImagePipeline"]
        S3["Tokenizer + T5EncoderModel"]
        S4["DiffusionModel.sample()<br/>Euler Flow Matching + CFG<br/>512×512 tiles"]
        S5["MMJiT<br/>Pixel-Space DiT"]
        G["control.Guide<br/>(gradient correction)"]
    end

    OUT["ComfyUI IMAGE<br/>(B, H, W, C) float32 [0, 1]"]

    L1 -->|"ModelPatcher(MiniT2IModule(MiniT2IMMJiTModel))"| S1
    L2 -->|"ModelPatcher(MiniT2IModule(T5EncoderModel, tokenizer))"| S1
    C1 -->|"MINIT2I_CONTROL list"| G
    IMG --> S4
    S1 --> S2
    S2 --> S3
    S3 -->|"text embeddings + attn_mask"| S4
    S4 <-->|"x0 prediction (CFG in x0)"| S5
    G <-->|"loss on x0, VJP through MMJiT"| S4
    S4 -->|"[-1, 1] → [0, 1] NHWC"| OUT
```

---

## 1. ComfyUI Extension & Nodes (`__init__.py`, `MiniT2I.py`)

`__init__.py` exposes an async `comfy_entrypoint()` returning `MiniT2IExtension(ComfyExtension)`, which registers four `io.ComfyNode` classes under the `MiniT2I` category.

`MiniT2IModule(torch.nn.Module)` wraps the Transformers/Diffusers models (and the tokenizer for the text encoder) before they go into `ModelPatcher`, because `ModelPatcher` assigns `.device`, which is a read-only property on those models. Nodes reach the real models through `patcher.model.module` and `patcher.model.tokenizer`.

### `MiniT2ITextEncoder` (`MiniT2I Text Encoder Loader`)
- **Inputs:** None
- **Outputs:** `MODEL`
- **Behavior:** Loads `google/flan-t5-large` as a `transformers.T5EncoderModel` in `torch.float32` plus its `AutoTokenizer`, and wraps both in `ModelPatcher(MiniT2IModule(text_encoder, tokenizer), mm.text_encoder_device(), mm.text_encoder_offload_device())`.

### `MiniT2ILoader` (`MiniT2I Model Loader`)
- **Inputs:** `model_type` (`Combo`: `"b16"` or `"l16"`)
- **Outputs:** `MODEL`
- **Behavior:** Calls `MiniT2IPipeline.load_transformer(model_type)`, which resolves the variant directory (`minit2i-b-16` or `minit2i-l-16`), downloads only `{model_dir}/transformer/*` and `{model_dir}/scheduler/*` from `MiniT2I/MiniT2I`, and loads `MiniT2IMMJiTModel` in `torch.bfloat16`. The result is wrapped in `ModelPatcher(MiniT2IModule(transformer), mm.get_torch_device(), mm.unet_offload_device())`.

### `MiniT2IControl` (`MiniT2I Control`)
- **Inputs:**
  - `image` (`Image`): the control map. Edge: white lines on black (Canny, Lineart, HED). Depth: near = white. Normal: ControlNet/BAE convention.
  - `control_type` (`Combo`: `edge`, `depth`, `normal`)
  - `strength` (`Float`, default `0.4`, range `0.0–4.0`)
  - `start` / `end` (`Float`, defaults `0.0` / `0.5`): the sampling-progress window where guidance applies (`0` = first step, `1` = last), independent of `denoise`.
  - `control` (`MINIT2I_CONTROL`, optional): a previous control to chain.
- **Outputs:** `MINIT2I_CONTROL`, a custom `io.Custom("MINIT2I_CONTROL")` type holding a list of dicts (`type`, `image`, `strength`, `start`, `end`, and `depth_model` for depth/normal).
- **Behavior:** Appends one entry to the incoming list. For `depth` and `normal` it loads `depth_anything_3_small.safetensors` from the `geometry_estimation` model folder via `comfy.sd.load_diffusion_model`. The depth model is used to estimate the depth of the image being generated.

### `MiniT2ISampler` (`node_id="MiniT2I"`, `MiniT2I Sampler`)
- **Inputs:**
  - `prompt` (`String`, multiline)
  - `steps` (`Int`, default `10`, range `0–4096`)
  - `guidance` (`Float`, default `2.5`, range `0.0–100.0`)
  - `model` (`MODEL`, from `MiniT2ILoader`)
  - `text_encoder` (`MODEL`, from `MiniT2ITextEncoder`)
  - `seed` (`Int`, default `1`)
  - `denoise` (`Float`, default `1.0`, range `0.0–1.0`)
  - `image` (`Image`, optional): img2img input
  - `tile_overlap` (`Int`, default `64`, range `0–256`, step `8`)
  - `tile_batch_size` (`Int`, default `4`, range `1–64`, step `1`)
  - `temporal_consistency` (`Float`, default `0.0`, range `0.0–1.0`, step `0.05`)
  - `shared_noise` (`Float`, default `0.0`, range `0.0–1.0`, step `0.05`)
  - `flow_consistency` (`Float`, default `0.0`, range `0.0–1.0`, step `0.05`)
  - `width` / `height` (`Int`, default `512`, range `512–16384`, step `8`): the canvas size when no `image` is connected (falls back to the first `control` map's size if left at `512 × 512`).
  - `global_structure` (`Float`, default `0.0`, range `0.0–1.0`, step `0.05`): weight of the pooled whole-canvas pass (see *Global structure* below).
  - `control` (`MINIT2I_CONTROL`, optional)
  - `negative_prompt` (`String`, multiline, optional, default `""`): optional negative prompt for CFG when `guidance != 1.0`; empty falls back to the model's learned `mask_token`.
  - New inputs are appended after the existing widgets, so saved workflows keep their widget values.
- **Outputs:** `IMAGE`
- **Behavior:**
  1. Creates a CPU `torch.Generator().manual_seed(seed)`. All sampling noise is drawn from it on the CPU and then moved to the device, so a seed gives the same noise on CPU, CUDA and MPS.
  2. Calls `mm.load_models_gpu` on the transformer, the text encoder, and any depth models in `control`.
  3. Infers `num_images_per_prompt` from the maximum batch size across `image` and `control` (validating that all inputs have batch size `1` or `num_images_per_prompt`). With an `image`: drops alpha, converts to NCHW, upscales bilinearly (`comfy.utils.common_upscale`) so the short side is at least `image_size` (512), rescales to `[-1, 1]`, and moves to the transformer's device as `float32`, overriding `width` / `height`. Without `image`, if `control` is connected and `width` / `height` are at their `512 × 512` defaults, the canvas adopts the first control map's size (upscaled so the short side is at least 512).
  4. With `control`: builds a `control.Guide` at the canvas size.
  5. Creates a `comfy.utils.ProgressBar`. Its callback checks `mm.throw_exception_if_processing_interrupted()` and updates the bar after each tile batch evaluation.
  6. Runs `MiniT2IPipeline()(prompt, transformer, text_encoder, tokenizer, model_dir=transformer.config._name_or_path.parent, ...)` with `output_type="pt"`. It returns `output.images` on `mm.intermediate_device()` in `mm.intermediate_dtype()`.

---

## 2. Model Architecture (`pipeline.py`)

MiniT2I is a **pixel-space Multimodal Diffusion Transformer (`MMJiT`)**; there is no VAE. Each forward pass works on a `3 × 512 × 512` RGB tile split into `16 × 16` patches (`32 × 32 = 1024` image tokens).

### Configuration (`MMJiTConfig`)
Default (`b16`) configuration:
- Image: `image_size=512`, `patch_size=16`, `in_channels=3`, `pca_channels=128`
- Transformer: `hidden_size=768`, `txt_hidden_size=768`, `cond_vec_size=768`, `depth_double=17`, `txt_preamble_depth=2`, `num_heads=12`, `head_dim=64`, `mlp_ratio=2.6667`
- Text: `llm="google/flan-t5-large"`, `txt_input_size=1024`, `prompt_length=256`
- Sampling: `n_T=100`, `prediction="x"`, `sampler="euler"`, `cfg_interval=(0.0, 1.0)`

### Network Components (`MMJiT`)
1. **Image Embedding (`BottleneckPatchEmbed` + 2D SinCos PosEmbed):**
   - Two-stage convolutional patch projection: `Conv2d(3 → pca_channels, k=16, s=16)` followed by `Conv2d(pca_channels → hidden_size, k=1, s=1)`.
   - Flattens spatial patches into `(B, 1024, hidden_size)` and adds fixed 2D sinusoidal positional embeddings (`get_2d_sincos_pos_embed`).
2. **Text & Timestep Conditioning:**
   - Masked text positions (`attn_mask <= 0.5`) are replaced with a learned `mask_token`.
   - Text embeddings are projected via `txt_embedder` (`Linear(1024 → txt_hidden_size)`).
   - Timesteps are embedded via sinusoidal frequencies + 2-layer SiLU MLP (`TimestepEmbedder`) and summed with mean-pooled text projected by `pooled_embedder` into `vec`.
3. **Text Preamble (`PlainTextTransformerBlock` × `txt_preamble_depth`):**
   - Pre-`RMSNorm` self-attention with Q/K `RMSNorm`, 1D RoPE (`TextRotaryEmbedding1D`), and `SwiGLUMlp`.
4. **Joint Multimodal Backbone (`DoubleStreamDiTBlock` × `depth_double`):**
   - Dual-stream blocks with separate norms, QKV projections, output projections, and `SwiGLUMlp`s for image and text streams.
   - Shared Q/K `RMSNorm` and joint attention over concatenated `[txt, img]` sequences using `MultiModalRotaryEmbeddingFast` (1D RoPE on text tokens, 2D RoPE via `VisionRotaryEmbeddingFast` on the square image token grid).
   - Attention is computed with `torch.nn.functional.scaled_dot_product_attention`. When `temporal_consistency > 0` on multi-frame batches (`B > 1`):
     - Without optical flow (`flow_consistency == 0`), cross-frame attention runs on all blocks except the final `min(3, depth // 4)` blocks, cosine-tapers to `0` by 70% progress, and includes the unwarped frame-`0` anchor at 20% of cross-frame weight during the first 40% of steps.
     - With optical flow (`flow_consistency > 0`), spatial `16 × 16` patch cross-frame attention is disabled (preventing sub-16px brushstrokes from locking to screen coordinates), and `temporal_consistency` instead runs non-spatial global color/tone matching (`temporal.stabilize_color_tone`) on $x_0$ across frames. All spatial attention weights conserve total image-vs-text softmax mass and preserve exact identity on frame `0`.
5. **Output Head (`FinalLayer` + `unpatchify`):**
   - Applies `RMSNorm` and a linear projection to `patch_size * patch_size * out_channels` directly on the image tokens, and reshapes back to `(B, 3, H, W)`.

### Flow Matching & Sampling (`DiffusionModel`)
Time runs from $t = 0$ (noise) to $t = 1$ (clean image).
- **x-Prediction:** The network predicts the clean image $x_0 = \text{MMJiT}(x_t, t, \text{text}, \text{mask})$. The implied velocity is
  $$v = \frac{x_0 - x_t}{\max(1 - t,\; 0.001)}$$
  Since $v$ is affine in $x_0$ at a fixed $x_t$ and $t$, CFG, tile blending and the guidance correction all act on $x_0$ directly.
- **Classifier-Free Guidance (`_cfg_x0`):** Runs conditional (`mask`) and unconditional (`negative_prompt` embeddings if provided, otherwise `zeros_like(mask)` using the learned `mask_token`) inputs in one forward pass and returns `lerp(x0_uncond, x0_cond, cfg_scale)` (identical to CFG on $v$), plus `x0_cond` for guidance. The unconditional half is skipped when `guidance == 1.0` or $t$ is outside `cfg_interval`.
- **Tiling (`tile_starts`, `tile_weights`, `tiled_x0`):**
  - The canvas is covered by `image_size × image_size` tiles spread evenly, so neighbours overlap by at least `tile_overlap` pixels.
  - Each tile gets a separable linear-ramp window, normalized so the windows sum to 1 at every pixel.
  - Tiles are evaluated in balanced batches of up to `max(1, tile_batch_size // B)` tiles per forward pass, halving the batch on OOM.
  - The canvas state, the windows and the blend accumulator are `float32`. Only the tile inputs are cast to the transformer dtype.
  - On tiled axes where adding `patch_size` (16 px) does not increase the tile count (e.g., 720p, 1024×1024, 1080p, 4K), each Euler step reflect-pads and cycles the canvas sub-patch phase `(sy_i, sx_i) ∈ [0..15]²` via a low-discrepancy 2D R2 sequence, eliminating fixed `16 × 16` patch-grid and tile-seam alignment at zero extra tile cost.
  - A 512 × 512 canvas takes a direct single-tile fast path with no blending buffer.
- **Global structure (`add_global_x0`):** Independent 512 × 512 tiles each compose their own scene (for example a grid of separate subjects at 4K). When `global_structure > 0` and the short side is at least `2 × image_size`, each step also runs a pooled whole-canvas pass:
  - $x_t$ is average-pooled by $f = \lfloor \min(H, W) / 512 \rfloor$ and scaled by $a = 1 / (t + (1 - t)/f)$. Pooling divides the i.i.d. noise std by $f$, so the result is a valid state at time $a \cdot t$.
  - That state is sampled with `tiled_x0` (same CFG, cross-frame attention, and downscaled flow grids when optical flow is active).
  - The low frequencies of the full-resolution $x_0$ (and conditional $x_0^\text{cond}$ when distinct and needed by control guidance) are replaced: $x_0 \mathrel{+}= w \cdot \text{up}(x_0^\text{small} - \text{pool}_f(x_0))$.
  - $w$ = `global_structure` for the first half of sampling, then cosine-fades to `0` by 90% progress. Ending it earlier lets tiles add their own extra subjects.
  - Cost (at default `tile_overlap = 64`): 1080p (f = 2) pools to 960 × 540, which is 4 extra tiles over 15 (~+24% tile evaluations). 4K (f = 4) also pools to 960 × 540, which is 4 extra tiles over 45 (~+8% tile evaluations).
- **Image-to-Image:** `t_start = 1 - denoise`. With an input image the initial state is `lerp(noise, image, t_start)`.
- **Noise:**
  - Drawn on the CPU from `generator` and moved to the device, then scaled to `randn * 2` at the canvas size.
  - With `B > 1`, noise is correlated across frames when `shared_noise > 0` or `flow_consistency > 0`: static shared noise when optical flow is inactive, or 2× sub-pixel optical-flow-warped noise via `temporal.warp_noise_sequence` at strength `max(shared_noise, flow_consistency)` when `flow_consistency > 0` on a multi-frame image batch.
- **Euler Integrator (`sample`):**
  - The text preamble (`MMJiT.prepare_text`) is precomputed once each for conditional and unconditional conditioning.
  - Integrates from $t_\text{start}$ to $1.0$ over `n_T` uniform steps, with $t_i$ as Python floats. Each step is $x \leftarrow \text{lerp}(x, x_0, (t_{i+1} - t_i) / \max(1 - t_i, 0.001))$, i.e. $x + (t_{i+1} - t_i) \cdot v$.
  - When `flow_consistency > 0` on multi-frame batches, `temporal.stabilize_color_tone` (if `temporal_consistency > 0`) aligns per-frame global RGB mean/std without spatial locking, and `temporal.anchor_x0` blends each frame's $x_0$ toward the previous frame's, bicubic-warped along the backward optical flow (masked by occlusion confidence and cosine-tapered to `0` at 80% progress).
  - After sampling, a bicubic motion-compensated bilateral filter (`temporal.temporal_bilateral_stabilize`, `sigma_r = 0.08`, `max_blend = 0.35`) damps residual high-frequency shimmer without blurring moving grain or edges.
- **Optical flow:**
  - `compute_optical_flow` prefers `torchvision.models.optical_flow.raft_small` (at up to `640 px`, offloaded back to CPU after flow estimation so VRAM is not pinned) and falls back cleanly to pre-smoothed OpenCV DIS (`σ = 2.0`, `finest_scale = 1`, `patch_size = 16`, `var_iters = 20`, `var_alpha = 80`) or pure-PyTorch Lucas-Kanade when offline. On control-only multi-frame batches without `image`, flow is estimated from the best multi-frame control map (`depth` > `normal` > `edge`).
  - `frame_flow` upsamples one frame pair at a time to canvas size, so a 4K clip doesn't hold full-resolution flow for every frame.
  - `warp_noise_sequence` tracks per-cell fractional rounding residuals across frames (preventing `< 0.25 px/frame` lockup and cumulative speed slip) and writes frames into one preallocated output.
- **Control Guidance:**
  - When a `Guide` is active at the current sampling progress (`i / n_T`), `sample` sets $x_0 \leftarrow x_0 - \text{guide.correction}(x_0^\text{cond}, \ldots)$. This equals subtracting `correction / max(1 - t, 0.001)` from $v$.
  - The correction is pulled back to $x_t$ through `tiled_x0_vjp`. It runs `torch.func.functional_call` over a per-call detached clone of the network parameters and the precomputed text preamble.
  - The VJP goes one tile and one frame at a time, without cross-frame attention, so activations are never held for the whole canvas or clip.

---

## 3. Control Guidance (`control.py`)

Control is training-free gradient guidance on the model's $x_0$ prediction; there is no ControlNet.

- **`EdgeControl`:** Grayscale, 4× downscale (Gaussian blur + stride, which also differentiates on MPS), Sobel magnitude, blur (`σ = 1.5`). The loss is the negative Pearson correlation with the blurred target edge map. Comparing at reduced resolution moves shapes instead of drawing lines.
- **`DepthControl`:** Runs Depth Anything 3 (`comfy.ldm.depth_anything_3`) on the $x_0$ prediction at `compute_target_size(..., 504)` with ImageNet normalization, via `functional_call` on cloned parameters. The loss is the negative correlation of `-depth` with the target, so it ignores the target's depth scale and offset.
- **`NormalControl`:** Uses the same depth estimate and compares the Sobel slopes of the blurred `-depth` with the target's R/G channels (mapped to `[-1, 1]`, blurred `σ = 2`).
- **`Guide`:** Preprocesses each control map in small frame chunks to its target resolution under `torch.inference_mode(False)` (avoiding full-clip 4K GPU allocations), and is active when any control's `[start, end]` window contains the sampling progress. `correction()`:
  1. Differentiates each active loss one frame at a time (`O(1)` autograd memory across frames, supporting `1`-frame static or `B`-frame animated control maps) at the float32 $x_0^\text{cond}$ and normalizes the gradient by its RMS times `strength`.
  2. Pulls the summed gradient back to $x_t$ with the model VJP.
  3. Averages it over channels, so guidance moves brightness rather than hue, and rescales it to the RMS of the $x_0$ gradient.

---

## 4. Diffusers & Pipeline Wrappers (`pipeline.py`)

- **`MiniT2IFlowMatchScheduler`** (`SchedulerMixin`, `ConfigMixin`): Stores timestep schedule configuration (`lognorm` / `uniform` training schedules and linear inference timesteps). At inference only its default `num_inference_steps` is used.
- **`MiniT2IMMJiTModel`** (`ModelMixin`, `ConfigMixin`): Diffusers-compatible wrapper around `DiffusionModel(MMJiTConfig)` supporting `.from_pretrained()` / `.save_pretrained()`. State-dict keys are `model.net.*`.
- **`MiniT2ITextToImagePipeline`** (`nn.Module`):
  - Tokenizes prompts with `padding="max_length"`, `truncation=True` and `max_length=prompt_length`, then encodes them.
  - Temporarily sets `cfg.n_T` to `num_inference_steps` and restores it in a `finally`.
  - Casts text embeddings and mask to the transformer dtype and calls `transformer.sample()` with the image, denoise, tiling, callback and guide arguments.
  - `output_type="pt"` (used by ComfyUI): clamps to `[-1, 1]`, rescales to `[0, 1]`, and permutes to `(B, H, W, C)`. The result stays `float32` on the sampling device; the node moves it to ComfyUI's intermediate device and dtype.
  - `output_type="pil"` / numpy: rescales to `uint8` `[0, 255]`.
  - Also has `from_pretrained()` / `save_pretrained()` for standalone use; the nodes don't call them.
- **`MiniT2IPipeline`** (`DiffusionPipeline`): Facade used by the nodes.
  - Maps variant aliases (`MODEL_ALIASES`: `b16`/`base` → `minit2i-b-16`, `l16`/`large` → `minit2i-l-16`).
  - Selectively downloads model subdirectories via `huggingface_hub.snapshot_download` and exposes `load_transformer()` for `MiniT2ILoader`.
  - `__call__(prompt, transformer, text_encoder, tokenizer, model_dir, **kwargs)` builds a `MiniT2ITextToImagePipeline` with the scheduler from `model_dir / "scheduler"` and runs it.

---

## Notable Implementation Details

- **Device & dtype:**
  - The transformer runs in `bfloat16` and the text encoder in `float32`. Embeddings are cast to the transformer dtype before sampling.
  - The sampling state, tile blending, flow and noise are `float32`.
  - Guidance losses run in `float32`.
  - The sampler node encodes the prompt itself and passes `prompt_embeds`; `_encode_prompt` (which moves the text encoder to the transformer's device outside `ModelPatcher`'s control) only runs for standalone pipeline use.
- **Optional Inputs in `MiniT2ISampler`:** `model` and `text_encoder` are declared `optional=True`, yet `execute()` dereferences both. Both loader nodes must be connected.
- **`denoise` without an image:** the tooltip says it is only used with an image, but `sample` always starts at `t = 1 - denoise`. Values below 1 without an image start mid-schedule from pure noise.
- **Attention & Caching:**
  - `PlainTextTransformerBlock` and `DoubleStreamDiTBlock` use `torch.nn.functional.scaled_dot_product_attention` (SDPA) instead of materialized `einsum` + `softmax`.
  - 2D sinusoidal positional embeddings and 1D/2D RoPE `cos`/`sin` tables are cached in memory (created outside `inference_mode` so autograd in `tiled_x0_vjp` works cleanly).
  - `MMJiT.prepare_text` runs `txt_embedder`, `pooled_embedder`, and `txt_preamble_blocks` once per `sample()` call (for conditional and unconditional inputs) and reuses the result across all steps, tile batches, and VJP passes.
  - Loader nodes build a new model on each execution. There are no module-level model caches: ComfyUI's node output cache reuses a loaded model while the graph is unchanged, and `ModelPatcher` / `mm` own VRAM.
  - Only the `MiniT2IFlowMatchScheduler` and the last 16 prompt embeddings (keyed by prompt and `prompt_length`) persist across executions. On a prompt cache hit, the T5 text encoder does not need to be loaded onto the GPU.
- **Cost per step:**
  - Each step evaluates tiles in balanced chunks of up to `max(1, tile_batch_size // B)` tiles, running one CFG pass (`2 × chunk × B` items) per chunk (or a single conditional pass when `guidance == 1.0` or outside `cfg_interval`).
  - With `global_structure`, steps before 90% progress also evaluate the pooled canvas's tiles.
  - Guided steps reuse the conditional $x_0$ from the CFG pass and add one VJP (forward + backward) per tile and frame sequentially, plus the control losses (a Depth Anything 3 forward/backward for depth and normal).
- **Hub access:** `MiniT2ILoader` and `MiniT2ITextEncoder` try `local_files_only=True` first and only hit the Hugging Face Hub if the weights are not cached locally.
- **Conditioning Vector (`vec`):** `MMJiT.forward` computes `vec = t_vec + pooled_embedder(pooled_text)` and passes it to `DoubleStreamDiTBlock` and `FinalLayer`, which accept it without applying AdaLN modulation.
