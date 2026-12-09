# Subtle Quantize (ComfyUI)

Merges a Flux 2 Klein 9B checkpoint with an optional LoRA (incl. full diff) and saves one format per run:
bf16, bf16 AI-Toolkit (no `model.diffusion_model.` prefix), fp8mixed, int8 ConvRot, mxfp8,
int4 ConvRot, nvfp4, GGUF Q5_K_M / Q8_0 / Q6_K / Q5_K_S / Q4_K_M / Q4_K_S.

## Install
Copy the folder `ComfyUI-SubtleQuantize` into `ComfyUI/custom_nodes/` and restart ComfyUI.
Node: `SubtleShader > Subtle Quantize`.

No extra pip packages and no external tools. Safetensors quant formats use ComfyUI's
bundled comfy_kitchen. GGUF is written by the node itself (built-in K-quant encoder).
Loading GGUF files needs ComfyUI-GGUF: https://github.com/city96/ComfyUI-GGUF

## Notes
- Input: diffusion_models folder, BF16/FP16/FP32, BFL/ComfyUI keys. Anything else errors.
- Quantized layers: double block attn qkv/proj + mlp, single block linear1/linear2.
  img_in, txt_in, time_in, modulation, final_layer and norms stay BF16.
- GGUF tensor type rules match
  ComfyUI-GGUF's llama.cpp patch for Flux (Q5_K_M: attn qkv = Q6_K, rest Q5_K;
  img_in/txt_in/time_in/final_layer BF16, norms F32).
- LoRA merge uses ComfyUI's LoRA loader logic (LoRA, LoKr, LoHa, DoRA, diffusers or BFL names).
- Output goes to ComfyUI/models/diffusion_models. Press R in ComfyUI to refresh model lists.
- Streams tensor by tensor, low RAM. GPU recommended (GGUF K-quant encoding is slow on CPU).
- mxfp8/nvfp4 run fast only on Blackwell (RTX 50xx), int4 ConvRot needs Ampere or newer.
