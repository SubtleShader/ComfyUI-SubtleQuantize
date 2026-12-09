"""
Subtle Quantize: merge a Flux 2 Klein 9B checkpoint with an optional LoRA and
save it as bf16 / fp8mixed / int8 ConvRot / mxfp8 / int4 ConvRot / nvfp4 /
GGUF, plus an optional AI-Toolkit (prefix-free) bf16 copy.

Everything is streamed tensor by tensor (low RAM). Quantization uses
ComfyUI's own quant layouts (comfy.quant_ops / comfy_kitchen), so the
output matches exactly what ComfyUI's loader expects. LoRA merging uses
ComfyUI's LoRA key mapping and weight adapters (LoRA, LoHa, LoKr, DoRA,
diff, set), same as the LoraLoader node.
"""

import json
import logging
import os
import re
import shutil
import struct
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import torch
from safetensors import safe_open

import comfy.float
import comfy.lora
import comfy.lora_convert
import comfy.model_base
import comfy.model_management
import comfy.quant_ops as cq
import comfy.utils
import folder_paths

from .subtle_gguf import GGUF_TYPES, PRESETS as GGUF_PRESETS, GGUFStreamWriter, select_type as gguf_select_type

LOG = logging.getLogger("SubtleQuantize")

# ---------------------------------------------------------------------------
# Architecture: Flux 2 Klein 9B (BFL / ComfyUI key layout)
# ---------------------------------------------------------------------------

KLEIN9B_HIDDEN = 4096
KLEIN9B_DOUBLE = 8
KLEIN9B_SINGLE = 24

PREFIX_CANDIDATES = ("model.diffusion_model.", "diffusion_model.", "")
FLUX2_PROBE = "double_stream_modulation_img.lin.weight"

DOUBLE_QUANT_RE = re.compile(
    r"^double_blocks\.(\d+)\.(img_attn\.qkv|img_attn\.proj|img_mlp\.0|img_mlp\.2|"
    r"txt_attn\.qkv|txt_attn\.proj|txt_mlp\.0|txt_mlp\.2)\.weight$"
)
SINGLE_QUANT_RE = re.compile(r"^single_blocks\.(\d+)\.(linear1|linear2)\.weight$")
DOUBLE_IDX_RE = re.compile(r"^double_blocks\.(\d+)\.")
SINGLE_IDX_RE = re.compile(r"^single_blocks\.(\d+)\.")

CONVROT_GROUP = 256
INT4_QUANT_GROUP = 64

DROP_METADATA_KEYS = ("prompt", "workflow", "_quantization_metadata")


# combo entry -> (kind, file suffix)
FORMATS = OrderedDict([
    ("bf16", ("bf16", "_bf16.safetensors")),
    ("bf16 AI-Toolkit", ("aitk", "_bf16_aitk.safetensors")),
    ("fp8mixed", ("fp8mixed", "_fp8mixed.safetensors")),
    ("int8 ConvRot", ("int8_convrot", "_int8_convrot.safetensors")),
    ("mxfp8", ("mxfp8", "_mxfp8.safetensors")),
    ("int4 ConvRot", ("int4_convrot", "_int4_convrot.safetensors")),
    ("nvfp4", ("nvfp4", "_nvfp4.safetensors")),
])
for _g in GGUF_TYPES:
    FORMATS["GGUF " + _g] = ("gguf", f"-{_g}.gguf")


# ---------------------------------------------------------------------------
# Streaming safetensors writer (no extra dependency)
# ---------------------------------------------------------------------------

_ST_DTYPES = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e5m2: "F8_E5M2",
}


def _round8(n: int) -> int:
    return (n + 7) // 8 * 8


class StreamWriter:
    """Writes tensors sequentially, header is reserved up front and filled on close."""

    def __init__(self, path: str, metadata: Dict[str, str], max_entries: int):
        self.path = path
        self.tmp = path + ".part"
        self.metadata = dict(metadata)
        meta_len = len(json.dumps({"__metadata__": self.metadata}))
        self.reserve = _round8(meta_len + max_entries * 320 + 4096)
        self.entries: "OrderedDict[str, Dict]" = OrderedDict()
        self.offset = 0
        self.f = open(self.tmp, "wb")
        self.f.write(b"\0" * (8 + self.reserve))

    def write(self, name: str, t: torch.Tensor) -> None:
        if name in self.entries:
            raise ValueError(f"duplicate tensor key: {name}")
        t = t.detach().to("cpu").contiguous()
        if t.dtype not in _ST_DTYPES:
            raise ValueError(f"unsupported dtype {t.dtype} for {name}")
        arr = t.reshape(-1).view(torch.uint8).numpy()
        self.f.write(arr.data)
        n = int(arr.nbytes)
        self.entries[name] = {
            "dtype": _ST_DTYPES[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [self.offset, self.offset + n],
        }
        self.offset += n

    def close(self) -> None:
        header: "OrderedDict[str, object]" = OrderedDict()
        if self.metadata:
            header["__metadata__"] = self.metadata
        header.update(self.entries)
        hb = json.dumps(header, separators=(",", ":")).encode("utf-8")
        if len(hb) <= self.reserve:
            hb = hb + b" " * (self.reserve - len(hb))
            self.f.seek(0)
            self.f.write(struct.pack("<Q", len(hb)))
            self.f.write(hb)
            self.f.close()
        else:
            # Header larger than reserved: rewrite file with a fitting header
            self.f.close()
            hb = hb + b" " * (_round8(len(hb)) - len(hb))
            final_tmp = self.tmp + "2"
            with open(self.tmp, "rb") as src, open(final_tmp, "wb") as dst:
                dst.write(struct.pack("<Q", len(hb)))
                dst.write(hb)
                src.seek(8 + self.reserve)
                shutil.copyfileobj(src, dst, 64 * 1024 * 1024)
            os.remove(self.tmp)
            self.tmp = final_tmp
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass
        for p in (self.tmp, self.tmp + "2"):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Architecture check
# ---------------------------------------------------------------------------

def inspect_klein9b(keys: List[str], shape_of: Callable[[str], List[int]]) -> str:
    """Return key prefix if this is Flux 2 Klein 9B, else raise with a clear message."""
    key_set = set(keys)

    if any(k.endswith(".comfy_quant") or k.endswith(".weight_scale") for k in keys):
        raise ValueError("Subtle Quantize: the checkpoint is already quantized. Use the BF16 (or FP16/FP32) file.")

    prefix = None
    for p in PREFIX_CANDIDATES:
        if p + FLUX2_PROBE in key_set:
            prefix = p
            break

    if prefix is None:
        if any("transformer_blocks.0.attn.to_q" in k for k in keys):
            raise ValueError("Subtle Quantize: diffusers-format checkpoint detected. "
                             "Only BFL / ComfyUI format Flux 2 Klein 9B is supported.")
        if any("double_blocks.0.img_attn.qkv" in k for k in keys):
            raise ValueError("Subtle Quantize: Flux 1 type model detected. "
                             "Only Flux 2 Klein 9B is supported at the moment.")
        raise ValueError("Subtle Quantize: unsupported architecture. "
                         "Only Flux 2 Klein 9B is supported at the moment.")

    rel = [k[len(prefix):] for k in keys if k.startswith(prefix)]
    doubles = {int(m.group(1)) for m in (DOUBLE_IDX_RE.match(k) for k in rel) if m}
    singles = {int(m.group(1)) for m in (SINGLE_IDX_RE.match(k) for k in rel) if m}
    hidden = shape_of(prefix + "img_in.weight")[0] if prefix + "img_in.weight" in key_set else -1

    if (hidden, len(doubles), len(singles)) != (KLEIN9B_HIDDEN, KLEIN9B_DOUBLE, KLEIN9B_SINGLE):
        guess = "Flux 2 family"
        if hidden == 3072:
            guess = "Flux 2 Klein 4B"
        elif hidden == 6144:
            guess = "Flux 2 Dev"
        raise ValueError(
            f"Subtle Quantize: detected {guess} (hidden {hidden}, {len(doubles)} double / "
            f"{len(singles)} single blocks). Only Flux 2 Klein 9B "
            f"(hidden {KLEIN9B_HIDDEN}, {KLEIN9B_DOUBLE} / {KLEIN9B_SINGLE}) is supported at the moment."
        )
    return prefix


def is_quant_layer(rel_key: str) -> bool:
    return bool(DOUBLE_QUANT_RE.match(rel_key) or SINGLE_QUANT_RE.match(rel_key))


def comfy_key(rel: str) -> str:
    """Model key as ComfyUI sees it (Flux renames *_norm.scale -> *_norm.weight on load)."""
    if rel.endswith("_norm.scale"):
        rel = rel[:-len(".scale")] + ".weight"
    return "diffusion_model." + rel


# ---------------------------------------------------------------------------
# LoRA patches via ComfyUI's own key map + adapters
# ---------------------------------------------------------------------------

class _KeyOnlyFlux2(comfy.model_base.Flux2):
    """Weightless stand-in so comfy.lora.model_lora_keys_unet builds the Flux 2 key map."""

    def __init__(self, sd_keys: List[str], unet_config: Dict):
        torch.nn.Module.__init__(self)
        self._sq_keys = list(sd_keys)
        self.model_config = type("Cfg", (), {"unet_config": unet_config})()

    def state_dict(self, *args, **kwargs):  # noqa: D401
        return dict.fromkeys(self._sq_keys)


def build_lora_patches(
    lora_path: str, strength: float, model_keys: List[str]
) -> Tuple[Dict[str, List[tuple]], int, int]:
    """model_keys are 'diffusion_model.<bfl key>'. Returns (patch_map, lora_tensor_count, skipped)."""
    unet_config = {
        "image_model": "flux2",
        "hidden_size": KLEIN9B_HIDDEN,
        "depth": KLEIN9B_DOUBLE,
        "depth_single_blocks": KLEIN9B_SINGLE,
    }
    fake = _KeyOnlyFlux2(model_keys, unet_config)
    key_map: Dict = {}
    key_map = comfy.lora.model_lora_keys_unet(fake, key_map)

    # Extra aliases for trainer naming variants not covered by ComfyUI's map
    for k, v in list(key_map.items()):
        if k.startswith("transformer."):
            rest = k[len("transformer."):]
            key_map.setdefault("diffusion_model." + rest, v)
            key_map.setdefault("model.diffusion_model." + rest, v)
    for mk in model_keys:
        if mk.endswith(".weight"):
            bare = mk[len("diffusion_model."):-len(".weight")]
            key_map.setdefault(bare, mk)
            key_map.setdefault("model.diffusion_model." + bare, mk)
            key_map.setdefault("transformer." + bare, mk)
            if bare.endswith("_norm"):  # BFL file naming of norm scales
                key_map.setdefault("diffusion_model." + bare + ".scale", mk)
                key_map.setdefault(bare + ".scale", mk)

    lora_sd = comfy.utils.load_torch_file(lora_path, safe_load=True)
    n_lora = len(lora_sd)
    lora_sd = comfy.lora_convert.convert_lora(lora_sd)
    loaded = comfy.lora.load_lora(lora_sd, key_map)

    model_set = set(model_keys)
    patch_map: Dict[str, List[tuple]] = {}
    skipped = 0
    for k, v in loaded.items():
        if isinstance(v, tuple) and len(v) == 2 and v[0] == "config":
            continue
        if isinstance(k, str):
            key, offset, fn = k, None, None
        else:
            key, offset = k[0], k[1]
            fn = k[2] if len(k) > 2 else None
        if key not in model_set:
            skipped += 1
            continue
        patch_map.setdefault(key, []).append((strength, v, 1.0, offset, fn))
    return patch_map, n_lora, skipped


# ---------------------------------------------------------------------------
# Quantizers (ComfyUI layouts). Each returns (suffix->tensor, comfy_quant conf, rel_err)
# or None to keep the layer in BF16.
# ---------------------------------------------------------------------------

QResult = Optional[Tuple[Dict[str, torch.Tensor], Dict, Optional[float]]]


def _rel_err(layout, qdata, params, ref: torch.Tensor) -> Optional[float]:
    try:
        deq = layout.dequantize(qdata, params).float()
        ref = ref.float()
        if deq.shape != ref.shape:
            deq = deq[tuple(slice(0, s) for s in ref.shape)]
        return float((deq - ref).norm() / ref.norm().clamp(min=1e-30))
    except Exception:
        return None


def q_fp8(w: torch.Tensor, full_precision_mm: bool) -> QResult:
    L = cq.TensorCoreFP8E4M3Layout
    qdata, params = L.quantize(w, scale="recalculate")
    conf = {"format": "float8_e4m3fn"}
    if full_precision_mm:
        conf["full_precision_matrix_mult"] = True
    return L.state_dict_tensors(qdata, params), conf, _rel_err(L, qdata, params, w)


def q_int8(w: torch.Tensor) -> QResult:
    L = cq.TensorWiseINT8Layout
    w32 = w.float()
    convrot = w32.shape[1] % CONVROT_GROUP == 0
    qdata, params = L.quantize(w32, is_weight=True, per_channel=True,
                               convrot=convrot, convrot_groupsize=CONVROT_GROUP)
    conf: Dict = {"format": "int8_tensorwise"}
    if convrot:
        conf["convrot"] = True
        conf["convrot_groupsize"] = CONVROT_GROUP
    return L.state_dict_tensors(qdata, params), conf, _rel_err(L, qdata, params, w32)


def q_mxfp8(w: torch.Tensor) -> QResult:
    L = cq.TensorCoreMXFP8Layout
    qdata, params = L.quantize(w)
    tensors = dict(L.state_dict_tensors(qdata, params))
    # E8M0 scales stored as uint8 (ComfyUI views them back), works with any safetensors version
    tensors["_scale"] = tensors["_scale"].contiguous().view(torch.uint8)
    return tensors, {"format": "mxfp8"}, _rel_err(L, qdata, params, w)


def q_int4(w: torch.Tensor) -> QResult:
    if w.shape[1] % CONVROT_GROUP != 0:
        return None
    L = cq.TensorCoreConvRotW4A4Layout
    w32 = w.float().contiguous()
    qdata, params = L.quantize(w32, convrot_groupsize=CONVROT_GROUP, quant_group_size=INT4_QUANT_GROUP)
    conf = {"format": "convrot_w4a4", "convrot_groupsize": CONVROT_GROUP}
    return L.state_dict_tensors(qdata, params), conf, _rel_err(L, qdata, params, w32)


def q_nvfp4(w: torch.Tensor) -> QResult:
    L = cq.TensorCoreNVFP4Layout
    qdata, params = L.quantize(w)
    return L.state_dict_tensors(qdata, params), {"format": "nvfp4"}, _rel_err(L, qdata, params, w)


QUANTIZERS = {
    "fp8mixed": lambda w: q_fp8(w, False),
    "int8_convrot": q_int8,
    "mxfp8": q_mxfp8,
    "int4_convrot": q_int4,
    "nvfp4": q_nvfp4,
}


def check_format_support(fmt: str) -> None:
    if not cq._CK_AVAILABLE:
        raise RuntimeError("Subtle Quantize: comfy_kitchen is not available, quantized formats cannot be created. "
                           "Update ComfyUI requirements (pip install -U comfy-kitchen).")
    if fmt == "mxfp8" and not cq._CK_MXFP8_AVAILABLE:
        raise RuntimeError("Subtle Quantize: comfy_kitchen has no MXFP8 support. Update comfy-kitchen.")


def default_output_dir() -> str:
    """ComfyUI/models/diffusion_models (ComfyUI lists models/unet first, so pick explicitly)."""
    cands = folder_paths.get_folder_paths("diffusion_models")
    for p in cands:
        if os.path.basename(os.path.normpath(p)).lower() == "diffusion_models":
            return p
    return os.path.join(folder_paths.models_dir, "diffusion_models")


# ---------------------------------------------------------------------------
# Node
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "flux-2-klein-9b.safetensors"
DEFAULT_LORA = "BigLoveK-Edit1_bf16_fulldiff_lora.safetensors"
DEFAULT_OUTPUT_NAME = "BigLoveK-Edit1"


class SubtleQuantize:
    @classmethod
    def INPUT_TYPES(cls):
        models = folder_paths.get_filename_list("diffusion_models")
        loras = ["None"] + folder_paths.get_filename_list("loras")
        model_opts = {"tooltip": "Flux 2 Klein 9B checkpoint (BF16/FP16/FP32, BFL/ComfyUI keys)."}
        if DEFAULT_MODEL in models:
            model_opts["default"] = DEFAULT_MODEL
        lora_opts = {"default": DEFAULT_LORA if DEFAULT_LORA in loras else "None"}
        return {
            "required": {
                "model_name": (models, model_opts),
                "lora_name": (loras, lora_opts),
                "lora_strength": ("FLOAT", {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01}),
                "format": (list(FORMATS.keys()), {"default": "fp8mixed"}),
                "output_name": ("STRING", {"default": DEFAULT_OUTPUT_NAME,
                                           "tooltip": "Base name, e.g. BigLoveKlein -> BigLoveKlein_fp8mixed.safetensors"}),
                "device": (["auto", "cuda", "cpu"], {"default": "auto"}),
                "overwrite": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("report",)
    FUNCTION = "run"
    OUTPUT_NODE = True
    CATEGORY = "SubtleShader"
    DESCRIPTION = ("Merge Flux 2 Klein 9B + LoRA and save to models/diffusion_models as bf16, "
                   "AI-Toolkit bf16, fp8mixed, int8, mxfp8, int4, nvfp4 or GGUF.")

    def run(self, model_name, lora_name, lora_strength, format, output_name, device, overwrite):
        if format not in FORMATS:
            raise ValueError(f"Subtle Quantize: unknown format '{format}'.")
        kind, suffix = FORMATS[format]
        if kind in QUANTIZERS:
            check_format_support(kind)

        name = (output_name or "").strip()
        if not name or any(c in name for c in '\\/:*?"<>|'):
            raise ValueError("Subtle Quantize: invalid output_name.")
        out_dir = default_output_dir()
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, name + suffix)

        if device == "auto":
            dev = comfy.model_management.get_torch_device()
        elif device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Subtle Quantize: CUDA not available.")
            dev = torch.device("cuda")
        else:
            dev = torch.device("cpu")

        model_path = folder_paths.get_full_path_or_raise("diffusion_models", model_name)
        if os.path.abspath(out_path) == os.path.abspath(model_path):
            raise ValueError(f"Subtle Quantize: output would overwrite the source: {out_path}")
        if os.path.exists(out_path) and not overwrite:
            raise ValueError(f"Subtle Quantize: output exists (enable overwrite): {out_path}")

        # ---- inspect source
        with safe_open(model_path, framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            src_meta = f.metadata() or {}
            prefix = inspect_klein9b(all_keys, lambda k: f.get_slice(k).get_shape())
            shapes = {k: f.get_slice(k).get_shape() for k in all_keys}

        keys = [k for k in all_keys if k.startswith(prefix)]
        dropped = len(all_keys) - len(keys)
        rel_of = {k: k[len(prefix):] for k in keys}
        quant_keys = {k for k in keys if len(shapes[k]) == 2 and is_quant_layer(rel_of[k])}

        # ---- LoRA
        patch_map: Dict[str, List[tuple]] = {}
        lora_info = "none"
        if lora_name != "None" and lora_strength != 0.0:
            lora_path = folder_paths.get_full_path_or_raise("loras", lora_name)
            model_keys = [comfy_key(rel_of[k]) for k in keys]
            patch_map, n_lora, skipped = build_lora_patches(lora_path, lora_strength, model_keys)
            if not patch_map:
                raise ValueError("Subtle Quantize: LoRA does not match Flux 2 Klein 9B (0 layers patched).")
            lora_info = f"{lora_name} @ {lora_strength:g}: {len(patch_map)} weights patched ({n_lora} LoRA tensors)"
            if skipped:
                lora_info += f", {skipped} patches without target"

        # ---- writer
        if kind == "gguf":
            gtype = format[len("GGUF "):]
            plan = [(rel_of[k], list(shapes[k]), gguf_select_type(rel_of[k], list(shapes[k]), gtype)) for k in keys]
            writer = GGUFStreamWriter(out_path, "flux", GGUF_PRESETS[gtype][2], plan, dev)
        else:
            meta = {k: v for k, v in src_meta.items() if k not in DROP_METADATA_KEYS}
            if kind in QUANTIZERS:
                meta["subtle_quantize.format"] = kind
            writer = StreamWriter(out_path, meta, len(keys) + 4 * len(quant_keys) + 16)

        errs: List[float] = []
        n_quant = 0
        pbar = comfy.utils.ProgressBar(len(keys))
        try:
            with safe_open(model_path, framework="pt", device="cpu") as sf:
                for i, key in enumerate(keys):
                    comfy.model_management.throw_exception_if_processing_interrupted()
                    rel = rel_of[key]
                    t = sf.get_tensor(key)

                    ck = comfy_key(rel)
                    patches = patch_map.get(ck)
                    if patches:
                        w = t.to(device=dev, dtype=torch.float32)
                        w = comfy.lora.calculate_weight(patches, w, ck, intermediate_dtype=torch.float32)
                        t = comfy.float.stochastic_rounding(w, torch.bfloat16,
                                                            seed=comfy.utils.string_to_seed(key))
                        del w
                    elif t.dtype.is_floating_point:
                        t = t.to(torch.bfloat16)

                    if kind == "gguf":
                        writer.write(rel, t)
                    elif kind == "aitk":
                        writer.write(rel, t)
                    elif kind == "bf16" or key not in quant_keys:
                        writer.write(key, t)
                    else:
                        res = QUANTIZERS[kind](t.to(dev))
                        if res is None:
                            writer.write(key, t)
                        else:
                            tensors, conf, err = res
                            for sfx, qt in tensors.items():
                                writer.write(key + sfx, qt)
                            blob = torch.tensor(list(json.dumps(conf).encode("utf-8")), dtype=torch.uint8)
                            writer.write(key[:-len("weight")] + "comfy_quant", blob)
                            n_quant += 1
                            if err is not None:
                                errs.append(err)
                    del t
                    pbar.update_absolute(i + 1)
            writer.close()
        except BaseException:
            writer.abort()
            raise
        finally:
            comfy.model_management.soft_empty_cache()

        # ---- report
        lines = [f"Subtle Quantize: {model_name} (Flux 2 Klein 9B)", f"LoRA: {lora_info}"]
        if dropped:
            lines.append(f"Ignored {dropped} non-diffusion keys")
        line = f"{out_path}  {os.path.getsize(out_path) / 1024 ** 3:.2f} GB"
        if kind in QUANTIZERS:
            line += f"  [{n_quant} layers"
            if errs:
                line += f", err mean {100 * sum(errs) / len(errs):.2f}% max {100 * max(errs):.2f}%"
            line += "]"
        elif kind == "gguf":
            line += "  [" + ", ".join(f"{v} {k}" for k, v in sorted(writer.counts.items())) + "]"
        lines.append(line)
        report = "\n".join(lines)
        print("\n" + report)
        return (report,)


NODE_CLASS_MAPPINGS = {"SubtleQuantize": SubtleQuantize}
NODE_DISPLAY_NAME_MAPPINGS = {"SubtleQuantize": "Subtle Quantize"}
