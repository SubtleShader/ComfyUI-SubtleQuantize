"""
Built-in GGUF writer + K-quant encoders (pure torch, no llama.cpp, no gguf package).

Encoders follow ggml's reference quantizers (quantize_row_q4_K_ref / q5_K_ref /
q6_K_ref / q8_0_ref, no imatrix), vectorized. Tensor type selection follows the
ComfyUI-GGUF llama.cpp patch (lcpp.patch) for arch "flux":
  - not quantized: txt_in., img_in., time_in., vector_in., guidance_in., final_layer.,
    non-2D tensors, tensors not ending in "weight"
  - Q5_K_M / Q4_K_M: "attn.qkv.weight" -> Q6_K / Q5_K
  - K-quant rows not divisible by 256 -> F16
  - unquantized: 1D or <= 1024 params -> F32, else BF16 (like ComfyUI-GGUF convert.py)
Output loads with ComfyUI-GGUF's "Unet Loader (GGUF)".
"""

import os
import struct
from collections import OrderedDict
from typing import Dict, List, Tuple

import torch

QK_K = 256
GGUF_ALIGN = 32

# ggml type ids
T_F32, T_F16, T_Q8_0, T_Q4_K, T_Q5_K, T_Q6_K, T_BF16 = 0, 1, 8, 12, 13, 14, 30

# (block elements, bytes per block)
TYPE_INFO = {
    T_F32: (1, 4), T_F16: (1, 2), T_BF16: (1, 2),
    T_Q8_0: (32, 34), T_Q4_K: (256, 144), T_Q5_K: (256, 176), T_Q6_K: (256, 210),
}
TYPE_NAME = {T_F32: "F32", T_F16: "F16", T_BF16: "BF16", T_Q8_0: "Q8_0",
             T_Q4_K: "Q4_K", T_Q5_K: "Q5_K", T_Q6_K: "Q6_K"}

# preset -> (default type, type for attn.qkv, llama_ftype)
PRESETS = {
    "Q5_K_M": (T_Q5_K, T_Q6_K, 17),
    "Q8_0": (T_Q8_0, T_Q8_0, 7),
    "Q6_K": (T_Q6_K, T_Q6_K, 18),
    "Q5_K_S": (T_Q5_K, T_Q5_K, 16),
    "Q4_K_M": (T_Q4_K, T_Q5_K, 15),
    "Q4_K_S": (T_Q4_K, T_Q4_K, 14),
}
GGUF_TYPES = list(PRESETS.keys())

FLUX_NO_QUANT = ("txt_in.", "img_in.", "time_in.", "vector_in.", "guidance_in.", "final_layer.")

CHUNK_ELEMS = 1 << 24  # elements quantized per step (bounds VRAM/RAM use)


# ---------------------------------------------------------------------------
# Type selection
# ---------------------------------------------------------------------------

def select_type(name: str, shape: List[int], preset: str) -> int:
    n = 1
    for s in shape:
        n *= s
    base = T_F32 if (len(shape) == 1 or n <= 1024) else T_BF16

    quant = (name.endswith("weight") and len(shape) == 2
             and not any(p in name for p in FLUX_NO_QUANT))
    if not quant:
        return base
    default_t, qkv_t, _ = PRESETS[preset]
    t = qkv_t if "attn.qkv.weight" in name else default_t
    blk = TYPE_INFO[t][0]
    if shape[-1] % blk != 0:
        return T_F16
    return t


def tensor_nbytes(shape: List[int], ttype: int) -> int:
    n = 1
    for s in shape:
        n *= s
    blk, size = TYPE_INFO[ttype]
    return n // blk * size


# ---------------------------------------------------------------------------
# Encoders (x: float32 [nb, block] on any device) -> uint8 [nb, bytes]
# ---------------------------------------------------------------------------

def _fp16_bytes(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    h = v.to(torch.float16)
    return h.view(torch.uint8).reshape(-1, 2), h.to(torch.float32)


def _make_qkx2(x: torch.Tensor, w: torch.Tensor, nmax: int, rmin: float, rdelta: float,
               nstep: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Vectorized ggml make_qkx2_quants. Returns (scale, the_min) per row."""
    mn = x.min(dim=1).values.clamp(max=0.0)
    mx = x.max(dim=1).values
    flat = mx == mn
    rng = torch.where(flat, torch.ones_like(mx), mx - mn)
    sum_w = w.sum(1)
    sum_x = (w * x).sum(1)
    xm = x - mn[:, None]

    iscale = nmax / rng
    scale = 1.0 / iscale
    L = torch.round(iscale[:, None] * xm).clamp_(0, nmax)
    best_err = (w * (scale[:, None] * L + mn[:, None] - x) ** 2).sum(1)
    best_scale = scale
    best_min = mn

    for i in range(nstep + 1):
        iscale = (rmin + rdelta * i + nmax) / rng
        La = torch.round(iscale[:, None] * xm).clamp_(0, nmax)
        wl = w * La
        sum_l = wl.sum(1)
        sum_l2 = (wl * La).sum(1)
        sum_xl = (wl * x).sum(1)
        D = sum_w * sum_l2 - sum_l * sum_l
        ok = D > 0
        Ds = torch.where(ok, D, torch.ones_like(D))
        t_scale = (sum_w * sum_xl - sum_x * sum_l) / Ds
        t_min = (sum_l2 * sum_x - sum_l * sum_xl) / Ds
        pos = t_min > 0
        t_scale = torch.where(pos, sum_xl / torch.where(sum_l2 > 0, sum_l2, torch.ones_like(sum_l2)), t_scale)
        t_min = torch.where(pos, torch.zeros_like(t_min), t_min)
        cur = (w * (t_scale[:, None] * La + t_min[:, None] - x) ** 2).sum(1)
        better = ok & (cur < best_err)
        best_err = torch.where(better, cur, best_err)
        best_scale = torch.where(better, t_scale, best_scale)
        best_min = torch.where(better, t_min, best_min)

    scale_out = torch.where(flat, torch.zeros_like(best_scale), best_scale)
    min_out = torch.where(flat, -mn, -best_min)
    return scale_out, min_out


def _encode_k_scales(scales: torch.Tensor, mins: torch.Tensor):
    """scales/mins [nb, 8] -> (d bytes, dmin bytes, 12 packed bytes, ls, lm, d32, dmin32)."""
    max_scale = scales.max(1).values.clamp(min=0.0)
    max_min = mins.max(1).values.clamp(min=0.0)
    inv_s = torch.where(max_scale > 0, 63.0 / torch.where(max_scale > 0, max_scale, torch.ones_like(max_scale)),
                        torch.zeros_like(max_scale))
    inv_m = torch.where(max_min > 0, 63.0 / torch.where(max_min > 0, max_min, torch.ones_like(max_min)),
                        torch.zeros_like(max_min))
    ls = torch.round(inv_s[:, None] * scales).clamp_(0, 63).to(torch.int32)
    lm = torch.round(inv_m[:, None] * mins).clamp_(0, 63).to(torch.int32)

    sc = torch.zeros(scales.shape[0], 12, dtype=torch.int32, device=scales.device)
    sc[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    sc[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    sc[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)

    d_b, d32 = _fp16_bytes(max_scale / 63.0)
    m_b, m32 = _fp16_bytes(max_min / 63.0)
    return d_b, m_b, sc.to(torch.uint8), ls.to(torch.float32), lm.to(torch.float32), d32, m32


def _q45_k_levels(x: torch.Tensor, nmax: int, rmin: float, nstep: int):
    """Shared Q4_K / Q5_K: returns header bytes and level indices L [nb, 256]."""
    nb = x.shape[0]
    xs = x.reshape(nb * 8, 32)
    av = torch.sqrt((xs * xs).sum(1) / 32.0)
    w = av[:, None] + xs.abs()
    scales, mins = _make_qkx2(xs, w, nmax, rmin, 0.1, nstep)
    d_b, m_b, sc, ls, lm, d32, m32 = _encode_k_scales(scales.reshape(nb, 8), mins.reshape(nb, 8))
    d = (d32[:, None] * ls).reshape(nb * 8, 1)
    dm = (m32[:, None] * lm).reshape(nb * 8, 1)
    nz = d != 0
    L = torch.round((xs + dm) / torch.where(nz, d, torch.ones_like(d))).clamp_(0, nmax)
    L = torch.where(nz, L, torch.zeros_like(L)).to(torch.int32).reshape(nb, 256)
    return torch.cat([d_b, m_b, sc], dim=1), L


def encode_q5_k(x: torch.Tensor) -> torch.Tensor:
    hdr, L = _q45_k_levels(x, 31, -0.5, 15)
    nb = x.shape[0]
    Lr = L.reshape(nb, 4, 2, 32)
    lo = Lr & 0xF
    hi = Lr >> 4
    qs = (lo[:, :, 0] | (lo[:, :, 1] << 4)).reshape(nb, 128)
    shifts = (torch.arange(4, device=x.device, dtype=torch.int32) * 2)[None, :, None]
    qh = ((hi[:, :, 0] << shifts) | (hi[:, :, 1] << (shifts + 1))).sum(1)
    return torch.cat([hdr, qh.to(torch.uint8), qs.to(torch.uint8)], dim=1)


def encode_q4_k(x: torch.Tensor) -> torch.Tensor:
    hdr, L = _q45_k_levels(x, 15, -1.0, 20)
    nb = x.shape[0]
    Lr = L.reshape(nb, 4, 2, 32)
    qs = (Lr[:, :, 0] | (Lr[:, :, 1] << 4)).reshape(nb, 128)
    return torch.cat([hdr, qs.to(torch.uint8)], dim=1)


def _make_qx_scale(x: torch.Tensor, nmax: int) -> torch.Tensor:
    """Vectorized ggml make_qx_quants(rmse_type=1), returns scale per row."""
    amax, idx = x.abs().max(dim=1)
    mxv = x.gather(1, idx[:, None]).squeeze(1)
    small = amax < 1e-15
    mxs = torch.where(small, torch.ones_like(mxv), mxv)
    w = x * x

    def stats(iscale):
        l = torch.round(iscale[:, None] * x).clamp_(-nmax, nmax - 1)
        wl = w * l
        return (wl * x).sum(1), (wl * l).sum(1)

    sumlx, suml2 = stats(-nmax / mxs)
    scale = torch.where(suml2 > 0, sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2)),
                        torch.zeros_like(suml2))
    best = scale * sumlx
    for i in range(-9, 10):
        if i == 0:
            continue
        sumlx, suml2 = stats(-(nmax + 0.1 * i) / mxs)
        better = (suml2 > 0) & (sumlx * sumlx > best * suml2)
        s_new = sumlx / torch.where(suml2 > 0, suml2, torch.ones_like(suml2))
        scale = torch.where(better, s_new, scale)
        best = torch.where(better, s_new * sumlx, best)
    return torch.where(small, torch.zeros_like(scale), scale)


def encode_q6_k(x: torch.Tensor) -> torch.Tensor:
    nb = x.shape[0]
    xs = x.reshape(nb * 16, 16)
    scales = _make_qx_scale(xs, 32).reshape(nb, 16)
    amax, idx = scales.abs().max(dim=1)
    max_scale = scales.gather(1, idx[:, None]).squeeze(1)
    zero = amax < 1e-15
    ms = torch.where(zero, torch.ones_like(max_scale), max_scale)
    iscale = -128.0 / ms
    d_b, d32 = _fp16_bytes(torch.where(zero, torch.zeros_like(ms), 1.0 / iscale))
    sc = torch.round(iscale[:, None] * scales).clamp_(-128, 127)
    sc = torch.where(zero[:, None], torch.zeros_like(sc), sc)
    d = (d32[:, None] * sc).reshape(nb * 16, 1)
    nz = d != 0
    L = torch.round(xs / torch.where(nz, d, torch.ones_like(d))).clamp_(-32, 31) + 32
    L = torch.where(nz, L, torch.full_like(L, 32.0)).to(torch.int32).reshape(nb, 2, 4, 32)
    lo = L & 0xF
    hi = L >> 4
    ql = torch.cat([lo[:, :, 0] | (lo[:, :, 2] << 4), lo[:, :, 1] | (lo[:, :, 3] << 4)], dim=2).reshape(nb, 128)
    qh = (hi[:, :, 0] | (hi[:, :, 1] << 2) | (hi[:, :, 2] << 4) | (hi[:, :, 3] << 6)).reshape(nb, 64)
    sc_b = sc.to(torch.int8).view(torch.uint8)
    out = torch.cat([ql.to(torch.uint8), qh.to(torch.uint8), sc_b, d_b], dim=1)
    return torch.where(zero[:, None], torch.zeros_like(out), out)


def encode_q8_0(x: torch.Tensor) -> torch.Tensor:
    amax = x.abs().max(dim=1).values
    d = amax / 127.0
    idn = torch.where(d != 0, 1.0 / torch.where(d != 0, d, torch.ones_like(d)), torch.zeros_like(d))
    v = x * idn[:, None]
    q = (torch.sign(v) * torch.floor(v.abs() + 0.5)).clamp_(-128, 127).to(torch.int8).view(torch.uint8)
    d_b, _ = _fp16_bytes(d)
    return torch.cat([d_b, q], dim=1)


ENCODERS = {T_Q8_0: encode_q8_0, T_Q4_K: encode_q4_k, T_Q5_K: encode_q5_k, T_Q6_K: encode_q6_k}


def encode_tensor(t: torch.Tensor, ttype: int, device: torch.device) -> torch.Tensor:
    """Return raw bytes (uint8, CPU) for tensor t stored as ttype."""
    if ttype == T_F32:
        return t.to("cpu", torch.float32).contiguous().reshape(-1).view(torch.uint8)
    if ttype == T_F16:
        return t.to("cpu", torch.float16).contiguous().reshape(-1).view(torch.uint8)
    if ttype == T_BF16:
        return t.to("cpu", torch.bfloat16).contiguous().reshape(-1).view(torch.uint8)
    blk, _ = TYPE_INFO[ttype]
    enc = ENCODERS[ttype]
    flat = t.reshape(-1)
    step = max(blk, CHUNK_ELEMS // blk * blk)
    parts = []
    for s in range(0, flat.numel(), step):
        x = flat[s:s + step].to(device=device, dtype=torch.float32).reshape(-1, blk)
        parts.append(enc(x).to("cpu"))
    return torch.cat(parts, dim=0).reshape(-1)


# ---------------------------------------------------------------------------
# Streaming GGUF v3 writer (header written first, tensor data streamed)
# ---------------------------------------------------------------------------

_GGUF_UINT32 = 4
_GGUF_STRING = 8


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pad(n: int) -> int:
    return (GGUF_ALIGN - n % GGUF_ALIGN) % GGUF_ALIGN


class GGUFStreamWriter:
    def __init__(self, path: str, arch: str, ftype: int,
                 tensors: List[Tuple[str, List[int], int]], device: torch.device):
        """tensors: (name, torch shape, ggml type) in the exact order they will be written."""
        self.path = path
        self.tmp = path + ".part"
        self.device = device
        self.plan: Dict[str, Tuple[List[int], int, int]] = OrderedDict()
        kv = [
            _gguf_str("general.architecture") + struct.pack("<I", _GGUF_STRING) + _gguf_str(arch),
            _gguf_str("general.quantization_version") + struct.pack("<II", _GGUF_UINT32, 2),
            _gguf_str("general.file_type") + struct.pack("<II", _GGUF_UINT32, ftype),
        ]
        infos = []
        offset = 0
        for name, shape, ttype in tensors:
            nbytes = tensor_nbytes(shape, ttype)
            dims = list(reversed(shape))
            info = _gguf_str(name) + struct.pack("<I", len(dims))
            info += b"".join(struct.pack("<Q", d) for d in dims)
            info += struct.pack("<IQ", ttype, offset)
            infos.append(info)
            self.plan[name] = (shape, ttype, nbytes)
            offset += nbytes + _pad(nbytes)
        header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + b"".join(infos)
        header += b"\0" * _pad(len(header))
        self.order = [n for n, _, _ in tensors]
        self.pos = 0
        self.counts: Dict[str, int] = {}
        self.f = open(self.tmp, "wb")
        self.f.write(header)

    def write(self, name: str, t: torch.Tensor) -> None:
        if self.pos >= len(self.order) or self.order[self.pos] != name:
            raise RuntimeError(f"GGUF writer: unexpected tensor order at {name}")
        shape, ttype, nbytes = self.plan[name]
        data = encode_tensor(t, ttype, self.device)
        if data.numel() != nbytes:
            raise RuntimeError(f"GGUF writer: size mismatch for {name}: {data.numel()} != {nbytes}")
        self.f.write(data.numpy().data)
        self.f.write(b"\0" * _pad(nbytes))
        self.pos += 1
        tn = TYPE_NAME[ttype]
        self.counts[tn] = self.counts.get(tn, 0) + 1

    def close(self) -> None:
        if self.pos != len(self.order):
            raise RuntimeError(f"GGUF writer: wrote {self.pos} of {len(self.order)} tensors")
        self.f.close()
        os.replace(self.tmp, self.path)

    def abort(self) -> None:
        try:
            self.f.close()
        except Exception:
            pass
        if os.path.exists(self.tmp):
            try:
                os.remove(self.tmp)
            except OSError:
                pass

