# Subtle Quantize

A ComfyUI node that bakes a LoRA into **Flux 2 Klein 9B** and saves the result as a smaller, faster model file.

Pick your Klein 9B model, pick your LoRA, choose a format, run. The new model appears in your model list, ready to use.

## Installation

**ComfyUI Manager (recommended)**
Search for **Subtle Quantize**, click Install, restart ComfyUI.

**Manual**
Copy the folder `ComfyUI-SubtleQuantize` into `ComfyUI/custom_nodes/` and restart ComfyUI.

Nothing else to install. The node uses what ComfyUI already includes.

## How to use

1. Add the node: right-click the canvas > **Add Node > SubtleShader > Subtle Quantize**.
2. Set the inputs:

| Input | What it does |
|---|---|
| **model_name** | Your Flux 2 Klein 9B model from `models/diffusion_models` |
| **lora_name** | The LoRA to bake in, or `None` to just convert the model |
| **lora_strength** | LoRA strength, 1.00 = normal |
| **format** | Output format, see below |
| **output_name** | Name of the new file, e.g. `MyModel` > `MyModel_fp8mixed.safetensors` |
| **device** | `auto` uses your GPU if available |
| **overwrite** | Replace an existing file with the same name |

3. Click **Queue** (Run).
4. When it's done, press **R** in ComfyUI to refresh the model list. The new file is in `models/diffusion_models` and loads with **Load Diffusion Model**.

## Which format should I choose?

| Format | File size | Quality | Best for |
|---|---|---|---|
| **bf16** | 16.9 GB | Original | Full quality, lots of VRAM |
| **fp8mixed** | 8.8 GB | Very good | Most users, RTX 40xx / 50xx |
| **int8 ConvRot** | 8.8 GB | Very good | RTX 30xx and newer |
| **mxfp8** | 9.0 GB | Very good | RTX 50xx (Blackwell) |
| **nvfp4** | 5.2 GB | Good | RTX 50xx (Blackwell), small and fast |
| **int4 ConvRot** | 4.7 GB | Good | RTX 30xx and newer, low VRAM |
| **GGUF Q8_0** | 9.1 GB | Very good | Any GPU |
| **GGUF Q6_K** | 7.1 GB | Very good | Low VRAM, any GPU |
| **GGUF Q5_K_M** | 6.0 GB | Good | Low VRAM, any GPU (popular choice) |
| **GGUF Q5_K_S** | 5.9 GB | Good | Low VRAM, any GPU |
| **GGUF Q4_K_M / Q4_K_S** | 5.0 / 4.9 GB | OK | Very low VRAM |
| **bf16 AI-Toolkit** | 16.9 GB | Original | Training in AI-Toolkit (not for ComfyUI) |

Not sure? Use **fp8mixed**. For small GPUs use **GGUF Q5_K_M**.

**GGUF files** need the ComfyUI-GGUF node to load: https://github.com/city96/ComfyUI-GGUF
Load them with **Unet Loader (GGUF)**.

## Supported LoRAs

Normal LoRAs, LoKr, LoHa, DoRA and full diff LoRAs, from AI-Toolkit, kohya, diffusers or ComfyUI.

## Good to know

- Only **Flux 2 Klein 9B** is supported for now. Other models show an error.
- Low memory use: the model is processed piece by piece. 8 GB VRAM is enough.
- A GPU is much faster, especially for GGUF.
- Conversion takes about 30 seconds to a few minutes, depending on format and GPU.

## Troubleshooting

| Problem | Solution |
|---|---|
| New file not in the model list | Press **R** in ComfyUI |
| "output exists" | Turn on **overwrite** or change **output_name** |
| "LoRA does not match Flux 2 Klein 9B" | The LoRA was trained for a different model |
| GGUF file does not load | Install ComfyUI-GGUF and use **Unet Loader (GGUF)** |
| nvfp4 / mxfp8 slow | These formats are only fast on RTX 50xx |

## Technical details

- Quantized layers: double block attention qkv/proj and MLP, single block linear1/linear2. img_in, txt_in, time_in, modulation, final_layer and norms stay BF16.
- Safetensors formats use ComfyUI's own quantization (comfy_kitchen), so files match what ComfyUI expects.
- GGUF is written by a built-in K-quant encoder. Tensor types follow ComfyUI-GGUF's llama.cpp rules for Flux (Q5_K_M: attention qkv = Q6_K, rest Q5_K).
- LoRA merging uses ComfyUI's own LoRA logic.
