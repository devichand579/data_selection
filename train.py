"""
Single-epoch language model training.

Based on the Tiny Track of the NanoGPT Slowrun benchmark, which is itself based on
Nanochat (https://github.com/karpathy/nanochat).

Trains for ONE epoch over --train-tokens (100M by default), drawn from a larger
pool on disk (300M by default). The baseline takes the first 100M tokens of the
pool; the extra tokens are headroom for data selection.

Usage:
    torchrun --standalone --nproc_per_node=8 train.py
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import gc
import math
import time
import json
import argparse
import sys
import shutil
from types import SimpleNamespace
from dataclasses import dataclass
from contextlib import nullcontext

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import wandb
import numpy as np

import tiktoken

# Bind this rank to its GPU *before* importing cuda_kernels: that module compiles the
# fused CE CUDA kernel at import time, and torch.cuda._compile_kernel binds the
# resulting function to whatever CUDA context is current. Without this, every rank
# compiles against cuda:0, and non-zero ranks later hit "CUDA error: invalid resource
# handle" when launching the kernel on their own device.
if "LOCAL_RANK" in os.environ:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))

# Custom CUDA/Triton kernels (fused fp8 softcapped CE with MTP). Imported here, after the
# device bind above, because the CE kernel is compiled against the current CUDA context.
from cuda_kernels import CE_KERNEL_VOCAB_SIZE, FusedSoftcappedCrossEntropy

_script_start = time.time()

# =============================================================================
# CLI arguments
# =============================================================================

parser = argparse.ArgumentParser(description="Train GPT model")
parser.add_argument("--device-batch-size", type=int, default=8)
parser.add_argument("--run-name", type=str, default=None,
                    help="Run name under runs/ (default: timestamp)")
parser.add_argument("--scalar-lr", type=float, default=0.25)
parser.add_argument("--matrix-lr", type=float, default=0.04)
parser.add_argument("--embedding-lr", type=float, default=0.15)
parser.add_argument("--unembedding-lr", type=float, default=0.001)
parser.add_argument("--weight-decay", type=float, default=0.0)
parser.add_argument("--warmup-ratio", type=float, default=0.0)
parser.add_argument("--warmdown-ratio", type=float, default=0.4)
parser.add_argument("--muon-warmup-ratio", type=float, default=0.3,
                    help="Fraction of training over which Muon momentum ramps 0.85 -> 0.95.")
parser.add_argument("--total-batch-size", type=int, default=131072)
parser.add_argument("--train-tokens", type=int, default=100_000_000,
                    help="Token budget for the single training epoch. The pool on disk is larger "
                         "(300M by default); by default we take the first --train-tokens of it.")
parser.add_argument("--eval-every", type=int, default=100,
                    help="Run validation every N optimizer steps (0 = only at start and end).")
parser.add_argument("--eval-tokens", type=int, default=10_000_000,
                    help="Validation tokens per eval.")
parser.add_argument("--n_layer", type=int, default=16)
parser.add_argument("--n_head", type=int, default=8)
parser.add_argument("--n_embd", type=int, default=1024)
parser.add_argument("--lr_multiplier", type=float, default=1.8)
parser.add_argument("--input_bin", type=str, default=None)
parser.add_argument("--input_val_bin", type=str, default=None)
parser.add_argument("--wandb-project", type=str, default="q-data-selection")
parser.add_argument("--wandb_group", type=str, default=None)
parser.add_argument("--dropout", type=float, default=0.0)
parser.add_argument("--max-train-steps", type=int, default=0,
                    help="Train a shortened run of this many optimizer steps, with the LR and MTP "
                         "schedules compressed to match. 0 = train the full epoch. For debugging; "
                         "the val loss is not comparable to a full run.")
parser.add_argument("--xsa-mode", choices=("off", "first6", "all"), default="all",
                    help="Exclusive self-attention schedule.")
parser.add_argument("--mtp-predict", type=int, default=3,
                    help="MTP: number of future tokens predicted from each position (1 = plain next-token).")
parser.add_argument("--mtp-anneal-frac", type=float, default=0.66,
                    help="Fraction of training over which the extra MTP heads decay to zero weight.")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="online")
parser.add_argument("--selection", choices=("none", "rho_logdet", "influence"), default="none")
parser.add_argument("--selection-candidates", type=int, default=2)
parser.add_argument("--selection-anchor-every", type=int, default=16)
parser.add_argument("--rho-reference-model", type=str, default=None)
parser.add_argument("--rho-probe-stride", type=int, default=16)
parser.add_argument("--rho-sketch-features", type=int, default=64)
parser.add_argument("--rho-sketch-errors", type=int, default=32)
parser.add_argument("--rho-logdet-eta", type=float, default=1.0)
parser.add_argument("--rho-logdet-weight", type=float, default=1.0)
parser.add_argument("--no-save-model", action="store_true")
args = parser.parse_args()

# =============================================================================
# Hyperparameters
# =============================================================================

# Architecture
N_EMBD = args.n_embd if args.n_embd is not None else 768
N_HEAD = args.n_head if args.n_head is not None else 6
HEAD_DIM = N_EMBD // N_HEAD
DEPTH = args.n_layer
# The U-Net skips pair layer i with layer n_layer-1-i via a push/pop stack. With an odd
# n_layer the stack empties one layer early and the final layer gets no skip, silently.
assert DEPTH % 2 == 0, f"--n_layer must be even (U-Net skip pairing), got {DEPTH}"
MAX_SEQ_LEN = 2048
WINDOW_PATTERN = "SSSL"
TOTAL_BATCH_SIZE = args.total_batch_size
EVAL_TOKENS = args.eval_tokens
DATA_DIR = "fineweb_data"
BOS_ID = 50256  # <|endoftext|>
RUNS_DIR = "runs"

# Base optimizer hyperparameters
BASE_MATRIX_LR = args.matrix_lr
BASE_SCALAR_LR = args.scalar_lr
BASE_EMBEDDING_LR = args.embedding_lr
BASE_UNEMBEDDING_LR = args.unembedding_lr

# Apply LR multiplier if provided (scales all LRs uniformly)
_lr_mult = args.lr_multiplier if args.lr_multiplier is not None else 1.0
MATRIX_LR = BASE_MATRIX_LR * _lr_mult
UNEMBEDDING_LR = BASE_UNEMBEDDING_LR * _lr_mult
EMBEDDING_LR = BASE_EMBEDDING_LR * _lr_mult
SCALAR_LR = BASE_SCALAR_LR * _lr_mult

WEIGHT_DECAY = args.weight_decay
ADAM_BETAS = (0.8, 0.95)
WARMUP_RATIO = args.warmup_ratio
WARMDOWN_RATIO = args.warmdown_ratio
FINAL_LR_FRAC = 0.0

# Multi-token prediction (MTP) ------------------------------------------------
# fp8 scales for the fused softcapped cross-entropy kernel.
MTP_X_S = 100 / 448
MTP_W_S = 1.6 / 448
MTP_GRAD_S = 0.75 / 448

# Per-offset loss weights: predict targets[t], targets[t+1], ... with these weights.
# Extra offsets anneal to zero over training so it ends as plain next-token prediction.
MTP_START_WEIGHTS = [1.0, 0.5, 0.25, 0.125]
# The fused CE kernel's backward pass only accumulates 3 offsets (the `k < 3` loop in
# cuda_kernels.py), while its S_w normalizer sums all n_predict. A 4th offset would get
# the positive gradient term with no matching negative one, training away from the target.
MTP_MAX_PREDICT = 3
assert 1 <= args.mtp_predict <= MTP_MAX_PREDICT, (
    f"--mtp-predict must be in [1, {MTP_MAX_PREDICT}]; the fused CE kernel's backward "
    f"only handles {MTP_MAX_PREDICT} offsets")

# =============================================================================
# Utilities
# =============================================================================

def get_dist_info():
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        return True, int(os.environ['RANK']), int(os.environ['LOCAL_RANK']), int(os.environ['WORLD_SIZE'])
    return False, 0, 0, 1

def print0(s="", **kwargs):
    if int(os.environ.get('RANK', 0)) == 0:
        print(s, **kwargs)

class DummyWandb:
    def __init__(self): self.summary = {}
    def log(self, *a, **kw): pass
    def finish(self): pass

class TeeStream:
    """Save terminal output to file."""
    def __init__(self, *streams):
        self.streams = streams
        self.encoding = getattr(streams[0], "encoding", "utf-8")
    def write(self, data):
        for stream in self.streams: stream.write(data)
        return len(data)
    def flush(self):
        for stream in self.streams: stream.flush()
    def isatty(self):
        return any(getattr(stream, "isatty", lambda: False)() for stream in self.streams)
    def fileno(self):
        return self.streams[0].fileno()

def resolve_run_dir(run_name):
    if run_name:
        actual_run_name = run_name
    else:
        actual_run_name = time.strftime('%Y%m%d_%H%M%S')
    return actual_run_name, os.path.join(RUNS_DIR, actual_run_name)

# =============================================================================
# Flash Attention (FA3 on Hopper, SDPA fallback elsewhere)
# =============================================================================
def _load_fa3():
    if not torch.cuda.is_available():
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        from kernels import get_kernel
        return get_kernel('kernels-community/flash-attn3', version=1)
    except ImportError:
        print0("Warning: kernels package not found. Install with: pip install -U kernels")
        return None
    except Exception as e:
        print0(f"Warning: Failed to load FA3 kernel: {e}")
        return None

_fa3 = _load_fa3()

def _sdpa_attention(q, k, v, window_size, enable_gqa):
    Tq, Tk = q.size(2), k.size(2)
    window = window_size[0]
    if (window < 0 or window >= Tq) and Tq == Tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=enable_gqa)
    if Tq == 1:
        if window >= 0 and window < Tk:
            start = max(0, Tk - (window + 1))
            k, v = k[:, :, start:, :], v[:, :, start:, :]
        return F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=enable_gqa)
    device = q.device
    row_idx = (Tk - Tq) + torch.arange(Tq, device=device).unsqueeze(1)
    col_idx = torch.arange(Tk, device=device).unsqueeze(0)
    mask = col_idx <= row_idx
    if window >= 0 and window < Tk:
        mask = mask & ((row_idx - col_idx) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)

def flash_attn_func(q, k, v, causal=False, window_size=(-1, -1)):
    """Flash Attention for training. q,k,v: (B, T, H, D)."""
    if _fa3 is not None:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
    enable_gqa = q.size(1) != k.size(1)
    y = _sdpa_attention(q, k, v, window_size, enable_gqa)
    return y.transpose(1, 2)

flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)

# =============================================================================
# GPT Model
# =============================================================================

@dataclass
class GPTConfig:
    sequence_len: int = MAX_SEQ_LEN
    vocab_size: int = 32768
    n_layer: int = DEPTH
    n_head: int = N_HEAD
    n_kv_head: int = N_HEAD
    n_embd: int = N_EMBD
    window_pattern: str = WINDOW_PATTERN
    dropout: float = 0.05
    xsa_mode: str = "all"
    xsa_eps: float = 1e-4

def norm(x):
    return F.rms_norm(x, (x.size(-1),))

def has_ve(layer_idx, n_layer):
    """Value Embedding on alternating layers, last layer always included."""
    return layer_idx % 2 == (n_layer - 1) % 2

def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos], 3)


class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.ve_gate_channels = 32
        self.ve_gate = nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False) if has_ve(layer_idx, config.n_layer) else None
        # Per-head attention gate: enables context-based attention no-op
        self.attn_gate_channels = 12
        self.attn_gate = nn.Linear(self.attn_gate_channels, self.n_head, bias=False)
        # Determine if this is a long-window layer for partial key offset
        pattern = config.window_pattern.upper()
        char = pattern[layer_idx % len(pattern)]
        self.use_key_offset = (char == 'L') or (layer_idx == config.n_layer - 1)
        self.xsa_eps = config.xsa_eps

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        B, T, C = x.size()
        q = self.c_q(x).view(B, T, self.n_head, self.head_dim)
        k = self.c_k(x).view(B, T, self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        # Value residual (ResFormer)
        if ve is not None:
            ve = ve.view(B, T, self.n_kv_head, self.head_dim)
            gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
            v = v + gate.unsqueeze(-1) * ve
        cos, sin = cos_sin
        q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)
        q, k = norm(q), norm(k)
        # Partial key offset: shift stationary dims forward by 1 on long-window layers
        if self.use_key_offset and T > 1:
            k[:, 1:, :, self.head_dim // 2:] = k[:, :-1, :, self.head_dim // 2:].clone()
        y = flash_attn.flash_attn_func(q, k, v, causal=True, window_size=window_size)
        if xsa_alpha is not None:
            v_ref = v
            if self.n_kv_head != self.n_head:
                v_ref = v_ref.repeat_interleave(self.n_head // self.n_kv_head, dim=2)
            alpha = torch.tanh(xsa_alpha).type_as(y).view(1, 1, self.n_head, 1)
            v_hat = v_ref / v_ref.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(self.xsa_eps)
            xsa_coeff = ((y * v_hat).sum(dim=-1, keepdim=True)) * alpha
            y = torch.addcmul(y, v_hat, xsa_coeff, value=-1.0)
        # Per-head attention gate (sparse gated attention, zero-init → sigmoid(0)=0.5 at start)
        y = y * torch.sigmoid(self.attn_gate(x[..., :self.attn_gate_channels])).unsqueeze(-1)
        y = y.contiguous().view(B, T, -1)
        return self.resid_dropout(self.c_proj(y))


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden = 256 * ((8 * config.n_embd // 3 + 255) // 256)
        self.c_gate = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_fc = nn.Linear(config.n_embd, hidden, bias=False)
        self.c_proj = nn.Linear(hidden, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_fc(x))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def forward(self, x, ve, cos_sin, window_size, xsa_alpha=None):
        x = x + self.attn(norm(x), ve, cos_sin, window_size, xsa_alpha=xsa_alpha)
        x = x + self.mlp(norm(x))
        return x


class CastedLinearT(nn.Module):
    """Linear layer with weight stored as (in_features, out_features), matching the layout
    expected by FusedSoftcappedCrossEntropy without any transpose at call time."""
    def __init__(self, in_features, out_features):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features, dtype=torch.bfloat16))

    def forward(self, x):
        return x @ self.weight.type_as(x)


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        padded_vocab = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab}")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab, config.n_embd),
            "h": nn.ModuleList([Block(config, i) for i in range(config.n_layer)]),
        })
        self.lm_head = CastedLinearT(config.n_embd, padded_vocab)
        self.resid_lambdas = nn.Parameter(torch.ones(config.n_layer))
        self.x0_lambdas = nn.Parameter(torch.zeros(config.n_layer))
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.ve_projs = nn.ModuleDict({str(i): nn.Linear(config.n_embd, kv_dim, bias=False) for i in range(config.n_layer) if has_ve(i, config.n_layer)})
        # U-Net skip connections: encoder layer i → decoder layer (n_layer - 1 - i)
        self.encoder_layers = config.n_layer // 2
        self.skip_weights = nn.Parameter(torch.ones(self.encoder_layers))
        self.xsa_alphas = nn.Parameter(torch.zeros(config.n_layer, config.n_head))
        self.rotary_seq_len = config.sequence_len * 10
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    @torch.no_grad()
    def init_weights(self):
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)
        s = 3**0.5 * self.config.n_embd**-0.5
        for block in self.transformer.h:
            torch.nn.init.uniform_(block.attn.c_q.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_k.weight, -s, s)
            torch.nn.init.uniform_(block.attn.c_v.weight, -s, s)
            torch.nn.init.zeros_(block.attn.c_proj.weight)
            torch.nn.init.uniform_(block.mlp.c_gate.weight, -s, s)
            torch.nn.init.uniform_(block.mlp.c_fc.weight, -s, s)
            torch.nn.init.zeros_(block.mlp.c_proj.weight)

        self.resid_lambdas.fill_(1.1)
        self.x0_lambdas.fill_(0.1)
        self.xsa_alphas.zero_()
        for proj in self.ve_projs.values():
            torch.nn.init.uniform_(proj.weight, -s, s)
        for block in self.transformer.h:
            if block.attn.ve_gate is not None:
                torch.nn.init.zeros_(block.attn.ve_gate.weight)
            torch.nn.init.zeros_(block.attn.attn_gate.weight)
        self.skip_weights.fill_(1.0)
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin
        if self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary(self, seq_len, head_dim, base=10000):
        device = self.transformer.wte.weight.device
        # Half-truncated RoPE: only rotate half the dims, leave the rest stationary
        half = head_dim // 4  # number of frequency pairs for the rotated half
        inv_freq = 1.0 / (base ** (torch.arange(0, half * 2, 2, dtype=torch.float32, device=device) / (half * 2)))
        # Pad with zeros for the stationary half
        inv_freq = torch.cat([inv_freq, torch.zeros(head_dim // 2 - half, dtype=torch.float32, device=device)])
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos().bfloat16(), freqs.sin().bfloat16()
        return cos[None, :, None, :], sin[None, :, None, :]

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        long_w, short_w = config.sequence_len, config.sequence_len // 2
        char_to_w = {"L": (long_w, 0), "S": (short_w, 0)}
        sizes = [char_to_w[pattern[i % len(pattern)]] for i in range(config.n_layer)]
        sizes[-1] = (long_w, 0)  # final layer always full context
        return sizes

    def get_device(self):
        return self.transformer.wte.weight.device

    def _xsa_enabled(self, layer_idx):
        if self.config.xsa_mode == "off":
            return False
        if self.config.xsa_mode == "first6":
            return layer_idx < min(6, self.config.n_layer)
        if self.config.xsa_mode == "all":
            return True
        raise ValueError(f"unknown xsa_mode: {self.config.xsa_mode}")

    def _avg_causal_attended_keys(self, window, seq_len):
        if window < 0 or window >= seq_len - 1:
            return (seq_len + 1) / 2
        max_keys = min(window + 1, seq_len)
        return max_keys - max_keys * (max_keys - 1) / (2 * seq_len)

    def estimate_flops(self):
        nparams = sum(p.numel() for p in self.parameters())
        # Exclude non-matmul params: embedding lookup + elementwise scalars
        nparams_exclude = (self.transformer.wte.weight.numel()
                          + self.resid_lambdas.numel()
                          + self.x0_lambdas.numel()
                          + self.skip_weights.numel()
                          + self.xsa_alphas.numel())
        h, q, t = self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        # Exact causal sliding-window attention FLOPs: 12 * h * q * E[keys attended per query]
        attn_flops = sum(12 * h * q * self._avg_causal_attended_keys(w[0], t) for w in self.window_sizes)
        return 6 * (nparams - nparams_exclude) + attn_flops

    def setup_optimizer(self):
        ddp, rank, local_rank, world_size = get_dist_info()
        # Separate attn_gate params (small, Adam-optimized) from matrix params (Muon)
        attn_gate_params = [block.attn.attn_gate.weight for block in self.transformer.h]
        attn_gate_ids = {id(p) for p in attn_gate_params}
        all_h_params = list(self.transformer.h.parameters()) + list(self.ve_projs.parameters())
        matrix_params = [
            p
            for p in all_h_params
            if id(p) not in attn_gate_ids
        ]
        embed_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        resid_params = [self.resid_lambdas]
        x0_params = [self.x0_lambdas]
        skip_params = [self.skip_weights]
        xsa_params = [self.xsa_alphas] if self.config.xsa_mode != "off" else []

        param_groups = [
            dict(kind='adamw', params=lm_head_params, lr=UNEMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
            dict(kind='adamw', params=embed_params, lr=EMBEDDING_LR, betas=ADAM_BETAS, eps=1e-10, weight_decay=WEIGHT_DECAY),
            dict(kind='adamw', params=resid_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=x0_params, lr=SCALAR_LR, betas=(0.96, 0.95), eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=skip_params, lr=SCALAR_LR * 0.01, betas=ADAM_BETAS, eps=1e-10, weight_decay=0.0),
            dict(kind='adamw', params=attn_gate_params, lr=SCALAR_LR, betas=(0.9, 0.99), eps=1e-10, weight_decay=0.0),
        ]
        if xsa_params:
            param_groups.append(dict(kind='adamw', params=xsa_params, lr=SCALAR_LR,
                                     betas=(0.9, 0.95), eps=1e-10, weight_decay=0.0))
        for shape in sorted({p.shape for p in matrix_params}):
            group_params = [p for p in matrix_params if p.shape == shape]
            param_groups.append(dict(kind='muon', params=group_params, lr=MATRIX_LR,
                                     momentum=0.95, ns_steps=5, beta2=0.95, weight_decay=WEIGHT_DECAY))

        optimizer = DistMuonAdamW(param_groups)
        for group in optimizer.param_groups:
            group["initial_lr"] = group["lr"]
        return optimizer

    def _mtp_loss(self, x, targets, mtp_weights):
        """Fused softcapped cross-entropy with multi-token prediction.

        a SINGLE lm_head produces one set of logits per position,
        scored against targets[t], targets[t+1], ... targets[t+k-1] with weights
        `mtp_weights` (no separate prediction heads). The CUDA kernel computes the
        logits internally via an fp8 matmul, so the lm_head weight is passed transposed
        to (n_embd, vocab) -- the layout the kernel expects.
        """
        x_flat = x.reshape(-1, x.size(-1)).contiguous()
        assert self.lm_head.weight.size(1) == CE_KERNEL_VOCAB_SIZE, (
            f"lm_head vocab {self.lm_head.weight.size(1)} != fused kernel VOCAB_SIZE {CE_KERNEL_VOCAB_SIZE}")
        return FusedSoftcappedCrossEntropy.apply(
            x_flat, targets.reshape(-1), mtp_weights, self.lm_head.weight,
            MTP_X_S, MTP_W_S, MTP_GRAD_S, 1.0)

    def forward(self, idx, targets=None, loss_reduction='mean', mtp_weights=None,
                probe_stride=0):
        B, T = idx.size()
        cos_sin = self.cos[:, :T], self.sin[:, :T]
        x = norm(self.transformer.wte(idx))
        x0 = x  # original token embedding: per-layer anchor + value-embedding source

        skip_connections = []
        for i, block in enumerate(self.transformer.h):
            if i >= self.encoder_layers and skip_connections:
                skip = skip_connections.pop()
                x = x + self.skip_weights[i - self.encoder_layers] * skip

            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0
            ve = self.ve_projs[str(i)](x0) if str(i) in self.ve_projs else None
            xsa_alpha = self.xsa_alphas[i] if self._xsa_enabled(i) else None
            x = block(x, ve, cos_sin, self.window_sizes[i], xsa_alpha=xsa_alpha)
            if i < self.encoder_layers:
                skip_connections.append(x)

        x = norm(x)
        if probe_stride:
            hidden = x[:, ::probe_stride]
            logits = self.lm_head(hidden)[..., :self.config.vocab_size].float()
            return hidden, 15 * torch.tanh(logits / 15)
        if targets is not None:
            # MTP training path: single lm_head, shifted targets, fused fp8 softcapped CE.
            # Eval (mtp_weights=None / model.eval()) keeps the plain bf16 path below so
            # validation loss/bpb stay on the true next-token objective.
            if self.training and mtp_weights is not None:
                return self._mtp_loss(x, targets, mtp_weights)
            logits = self.lm_head(x)[..., :self.config.vocab_size].float()
            logits = 15 * torch.tanh(logits / 15)  # softcap
            return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
        logits = self.lm_head(x)[..., :self.config.vocab_size].float()
        logits = 15 * torch.tanh(logits / 15)  # softcap
        return logits

# =============================================================================
# Optimizer: MuonAdamW (Muon for matrices, AdamW for embeddings/scalars)
# =============================================================================

# Polar Express coefficients for orthogonalization
polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

@torch.compile(dynamic=False, fullgraph=True)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    p.mul_(1 - lr_t * wd_t)
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    p.add_(exp_avg / ((exp_avg_sq / bias2).sqrt() + eps_t), alpha=-(lr_t / bias1))

@torch.compile(dynamic=False, fullgraph=True)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, active_mask, ns_steps, red_dim):
    momentum = momentum_t.to(stacked_grads.dtype)
    active = active_mask.to(stacked_grads.dtype)
    momentum_update = (1 - momentum) * active
    momentum_buffer.mul_(1 - momentum_update).add_(stacked_grads * momentum_update)
    g = stacked_grads.lerp(momentum_buffer, momentum) * active
    # Polar Express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            X = a * X + X @ (b * A + c * (A @ A))
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            X = a * X + (b * A + c * (A @ A)) @ X
    g = X
    # Variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_update = (1 - beta2) * active.to(second_momentum_buffer.dtype)
    second_momentum_buffer.mul_(1 - second_momentum_update).add_(
        v_mean.to(dtype=second_momentum_buffer.dtype) * second_momentum_update
    )
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_((lr * g + lr * wd * stacked_params * mask) * active)


class DistMuonAdamW(torch.optim.Optimizer):
    """Distributed MuonAdamW with ZeRO-2 style sharding."""
    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        self._adamw_step_t = torch.tensor(0.0)
        self._adamw_lr_t = torch.tensor(0.0)
        self._adamw_beta1_t = torch.tensor(0.0)
        self._adamw_beta2_t = torch.tensor(0.0)
        self._adamw_eps_t = torch.tensor(0.0)
        self._adamw_wd_t = torch.tensor(0.0)
        self._muon_momentum_t = torch.tensor(0.0)
        self._muon_lr_t = torch.tensor(0.0)
        self._muon_wd_t = torch.tensor(0.0)
        self._muon_beta2_t = torch.tensor(0.0)

    def _reduce_adamw(self, group, world_size):
        infos = {}
        for p in group['params']:
            grad = p.grad
            if grad is None:
                continue
            if p.numel() < 1024 or grad.shape[0] % world_size != 0:
                future = dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad, is_small=True)
            else:
                assert grad.shape[0] % world_size == 0
                rank_size = grad.shape[0] // world_size
                grad_slice = torch.empty_like(grad[:rank_size])
                future = dist.reduce_scatter_tensor(grad_slice, grad, op=dist.ReduceOp.AVG, async_op=True).get_future()
                infos[p] = dict(future=future, grad_slice=grad_slice, is_small=False)
        return dict(param_infos=infos)

    def _reduce_muon(self, group, world_size):
        params = group['params']
        chunk_size = (len(params) + world_size - 1) // world_size
        padded = chunk_size * world_size
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        stacked_grads = torch.empty(padded, *shape, dtype=dtype, device=device)
        active_mask = torch.zeros(
            (padded,) + (1,) * len(shape), dtype=torch.bool, device=device
        )
        for i, p in enumerate(params):
            if p.grad is None:
                stacked_grads[i].zero_()
            else:
                stacked_grads[i].copy_(p.grad)
                active_mask[i].fill_(True)
        if len(params) < padded:
            stacked_grads[len(params):].zero_()
        grad_chunk = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        future = dist.reduce_scatter_tensor(grad_chunk, stacked_grads, op=dist.ReduceOp.AVG, async_op=True).get_future()
        return dict(
            future=future,
            grad_chunk=grad_chunk,
            stacked_grads=stacked_grads,
            active_mask=active_mask,
            chunk_size=chunk_size,
        )

    def _compute_adamw(self, group, info, gather_list, rank, world_size):
        for p, pinfo in info['param_infos'].items():
            pinfo['future'].wait()
            state = self.state[p]
            if pinfo['is_small']:
                p_slice = p
            else:
                rank_size = p.shape[0] // world_size
                p_slice = p[rank * rank_size:(rank + 1) * rank_size]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p_slice)
                state['exp_avg_sq'] = torch.zeros_like(p_slice)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p_slice, pinfo['grad_slice'], state['exp_avg'], state['exp_avg_sq'],
                           self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                           self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)
            if not pinfo['is_small']:
                future = dist.all_gather_into_tensor(p, p_slice, async_op=True).get_future()
                gather_list.append(dict(future=future, params=None))

    def _compute_muon(self, group, info, gather_list, rank):
        info['future'].wait()
        params = group['params']
        chunk_size = info['chunk_size']
        p = params[0]
        shape, device, dtype = p.shape, p.device, p.dtype
        start_idx = rank * chunk_size
        num_owned = min(chunk_size, max(0, len(params) - start_idx))
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(chunk_size, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            s = (chunk_size, shape[-2], 1) if shape[-2] >= shape[-1] else (chunk_size, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(s, dtype=dtype, device=device)
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        updated = torch.empty(chunk_size, *shape, dtype=dtype, device=device)
        if num_owned > 0:
            owned = torch.stack([params[start_idx + i] for i in range(num_owned)])
            self._muon_momentum_t.fill_(group["momentum"])
            self._muon_beta2_t.fill_(group["beta2"])
            self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
            self._muon_wd_t.fill_(group["weight_decay"])
            muon_step_fused(info['grad_chunk'][:num_owned], owned,
                          state["momentum_buffer"][:num_owned], state["second_momentum_buffer"][:num_owned],
                          self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t, self._muon_beta2_t,
                          info["active_mask"][start_idx:start_idx + num_owned],
                          group["ns_steps"], red_dim)
            updated[:num_owned].copy_(owned)
        if num_owned < chunk_size:
            updated[num_owned:].zero_()
        stacked_params = info["stacked_grads"]
        future = dist.all_gather_into_tensor(stacked_params, updated, async_op=True).get_future()
        gather_list.append(dict(future=future, stacked_params=stacked_params, params=params))

    @torch.no_grad()
    def step(self):
        rank, world_size = dist.get_rank(), dist.get_world_size()
        reduce_infos = []
        for group in self.param_groups:
            if group['kind'] == 'adamw': reduce_infos.append(self._reduce_adamw(group, world_size))
            elif group['kind'] == 'muon': reduce_infos.append(self._reduce_muon(group, world_size))
        gather_list = []
        for group, info in zip(self.param_groups, reduce_infos):
            if group['kind'] == 'adamw': self._compute_adamw(group, info, gather_list, rank, world_size)
            elif group['kind'] == 'muon': self._compute_muon(group, info, gather_list, rank)
        for info in gather_list:
            info["future"].wait()
            if info.get("params") is not None:
                torch._foreach_copy_(info["params"], list(info["stacked_params"][:len(info["params"])].unbind(0)))
# =============================================================================
# Dataloader: BOS-aligned best-fit packing
# =============================================================================

class DataLoader:
    """Chunks a flat token stream into fixed-size sequences and serves them as batches.

    The file may hold more tokens than we train on. `token_budget` takes a prefix of
    the stream; `seq_indices` overrides that with an explicit choice of sequences out
    of the full pool, which is the hook for data selection.
    """

    def __init__(self, filepath, B, T, device="cuda", *, token_budget=None, seq_indices=None):
        data = torch.load(filepath, weights_only=True)
        tokens = data["tokens"]
        bos_id = int(data["bos_id"])
        assert bos_id == BOS_ID, f"data bos_id {bos_id} != expected {BOS_ID}"

        _, rank, _, world_size = get_dist_info()
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.B = B
        self.T = T
        self.seq_size = T + 1

        pool_seqs = tokens.numel() // self.seq_size
        self.pool = tokens[:pool_seqs * self.seq_size].view(pool_seqs, self.seq_size).int()
        self.pool_tokens = pool_seqs * self.T

        if seq_indices is None:
            n = pool_seqs if token_budget is None else min(pool_seqs, token_budget // self.T)
            seq_indices = torch.arange(n)
        else:
            seq_indices = torch.as_tensor(seq_indices, dtype=torch.long)
        assert seq_indices.numel() > 0, "no sequences selected"

        # Fixed shuffle of the selected sequences, so a batch is not one contiguous
        # slab of FineWeb. Order only; membership is whatever seq_indices says.
        perm = np.random.RandomState(int(data["seq_shuffle_seed"])).permutation(seq_indices.numel())
        self.seq_indices = seq_indices[torch.from_numpy(perm)]

        seqs_per_step = self.B * self.world_size
        self.num_steps = self.seq_indices.numel() // seqs_per_step
        assert self.num_steps > 0, f"need at least {seqs_per_step} sequences, got {self.seq_indices.numel()}"
        usable = self.num_steps * seqs_per_step
        self.step_indices = self.seq_indices[:usable].view(self.num_steps, self.world_size, self.B)[:, self.rank]
        self.total_tokens = usable * self.T
        self.pos = 0

    def __iter__(self):
        return self

    def __next__(self):
        if self.pos >= self.num_steps:
            self.pos = 0  # single epoch is the intent; wrap rather than raise
        self.last_indices = self.step_indices[self.pos].clone()
        batch = self.pool[self.last_indices].to(self.device, non_blocking=True).long()
        self.pos += 1
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()

    def batch_from_indices(self, indices):
        batch = self.pool[indices].to(self.device, non_blocking=True).long()
        return batch[:, :-1].contiguous(), batch[:, 1:].contiguous()

# =============================================================================
# Loss evaluation
# =============================================================================

@torch.no_grad()
def evaluate_bpb(model, batches, steps, token_bytes):
    """Compute bits per byte and mean cross-entropy loss on a set of batches."""
    total_nats = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_bytes = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    total_loss = torch.tensor(0.0, dtype=torch.float32, device=model.get_device())
    total_tokens = torch.tensor(0, dtype=torch.int64, device=model.get_device())
    batch_iter = iter(batches)
    for _ in range(steps):
        x, y = next(batch_iter)
        loss2d = model(x, y, loss_reduction='none').view(-1)
        y = y.view(-1)
        mask = y != -1
        total_loss += loss2d[mask].sum()
        total_tokens += mask.sum()
        # Index token_bytes with masked-out positions clamped to 0, not -1: a raw -1
        # would wrap to the last vocab entry and add phantom bytes, understating bpb.
        num_bytes2d = torch.where(mask, token_bytes[y.clamp_min(0)], torch.zeros_like(token_bytes[:1]))
        total_nats += (loss2d * (num_bytes2d > 0)).sum()
        total_bytes += num_bytes2d.sum()
    if dist.is_initialized():
        dist.all_reduce(total_nats, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_bytes, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_tokens, op=dist.ReduceOp.SUM)
    total_nats, total_bytes = total_nats.item(), total_bytes.item()
    total_loss, total_tokens = total_loss.item(), total_tokens.item()
    bpb = total_nats / (math.log(2) * total_bytes) if total_bytes > 0 else float('inf')
    loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    return bpb, loss


def precompile(model, x, y, mtp_weights):
    """Warm up both compiled graphs so step 1 and the first eval don't pay for a recompile."""
    was_training = model.training
    # Mirrors the real training call: fused fp8 MTP path.
    print0("Precompiling train graph", flush=True)
    model.train()
    model.zero_grad(set_to_none=True)
    with autocast_ctx:
        loss = model(x, y, mtp_weights=mtp_weights).mean()
    loss.backward()
    model.zero_grad(set_to_none=True)

    # Eval stays MTP-free (plain bf16 next-token), matching real eval.
    print0("Precompiling eval graph", flush=True)
    model.eval()
    with torch.no_grad():
        with autocast_ctx:
            model(x, y, loss_reduction='none')
    synchronize()
    print0("  precompile done", flush=True)
    model.train(was_training)
    model.zero_grad(set_to_none=True)


# =============================================================================
# Training
# =============================================================================

# Compute init
ddp, ddp_rank, ddp_local_rank, ddp_world_size = get_dist_info()
master_process = ddp_rank == 0
torch.manual_seed(args.seed)

# The optimizer synchronizes gradients with collectives (there is no DDP wrapper), so a
# process group is required even for a single GPU. Fail here rather than after several
# minutes of compilation and the first eval.
assert ddp and torch.cuda.is_available(), (
    "launch with torchrun, e.g. `torchrun --standalone --nproc_per_node=8 train.py` "
    "(--nproc_per_node=1 works too); plain `python train.py` has no process group")
device = torch.device("cuda", ddp_local_rank)
torch.cuda.set_device(device)
torch.cuda.manual_seed(args.seed)
dist.init_process_group(backend="nccl", device_id=device)
dist.barrier()

device_type = device.type
autocast_ctx = torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16) if device_type == "cuda" else nullcontext()
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0

# GPU info for MFU
gpu_peak_flops = float('inf')
if device_type == "cuda":
    gpu_name = torch.cuda.get_device_name(0).lower()
    if "h100" in gpu_name: gpu_peak_flops = 989e12
    elif "a100" in gpu_name: gpu_peak_flops = 312e12
    elif "4090" in gpu_name: gpu_peak_flops = 165.2e12

# FA3 status
if _fa3 is not None:
    print0("Using Flash Attention 3 (Hopper GPU detected)")
else:
    print0("Using PyTorch SDPA fallback (no FA3)")

# Run / logging paths
run_name, run_dir = resolve_run_dir(args.run_name)
if dist.is_initialized():
    shared = [run_name]
    dist.broadcast_object_list(shared, src=0)
    run_name = shared[0]
    run_dir = os.path.join(RUNS_DIR, run_name)
artifact_model_path = os.path.join(run_dir, "model.pt")
terminal_log_path = os.path.join(run_dir, "terminal.log")
stdout_orig = sys.stdout
stderr_orig = sys.stderr
artifacts_log_f = None
result_path = os.path.join(run_dir, "result.json")
os.makedirs(run_dir, exist_ok=True)
if master_process:
    os.makedirs(os.path.join(run_dir, "wandb"), exist_ok=True)
    shutil.copy2(__file__, os.path.join(run_dir, "train.py"))
if dist.is_initialized():
    dist.barrier()
artifacts_log_f = open(terminal_log_path, "a", encoding="utf-8", buffering=1)
sys.stdout = TeeStream(sys.stdout, artifacts_log_f)
sys.stderr = TeeStream(sys.stderr, artifacts_log_f)

# wandb
_wandb_kwargs = {"project": args.wandb_project, "name": run_name}
if args.wandb_group:
    _wandb_kwargs["group"] = args.wandb_group
_wandb_kwargs["dir"] = os.path.join(run_dir, "wandb")
_wandb_kwargs["mode"] = args.wandb_mode
wandb_run = DummyWandb() if not master_process else wandb.init(**_wandb_kwargs)
if master_process:
    wandb_run.log_code(".")

# Print hyperparameters
print0(f"--- Hyperparameters ---")
print0(f"  n_layer={DEPTH}, n_embd={N_EMBD}, n_head={N_HEAD}, head_dim={HEAD_DIM}")
print0(f"  seq_len={MAX_SEQ_LEN}, window_pattern={WINDOW_PATTERN}")
print0(f"  total_batch_size={TOTAL_BATCH_SIZE}, device_batch_size={args.device_batch_size}")
print0(f"  matrix_lr={MATRIX_LR}, scalar_lr={SCALAR_LR}, embedding_lr={EMBEDDING_LR}, unembedding_lr={UNEMBEDDING_LR}")
print0(f"  weight_decay={WEIGHT_DECAY}, adam_betas={ADAM_BETAS}")
print0(
    f"  warmup_ratio={WARMUP_RATIO}, warmdown_ratio={WARMDOWN_RATIO}, "
    f"final_lr_frac={FINAL_LR_FRAC}"
)
print0(f"  train_tokens={args.train_tokens:,} (1 epoch)")
print0(f"  dropout={args.dropout}")
print0(f"  eval_every={args.eval_every}, max_train_steps={args.max_train_steps}, xsa_mode={args.xsa_mode}")
print0(f"  mtp_predict={args.mtp_predict}, mtp_anneal_frac={args.mtp_anneal_frac}")
print0(f"  run={run_name}")
print0(f"  run_dir={run_dir}")
print0(f"-----------------------")

# Load GPT-2 tokenizer and compute token_bytes for BPB evaluation
encoder = tiktoken.get_encoding("gpt2")
vocab_size = encoder.n_vocab  # 50257
print0(f"Vocab size: {vocab_size:,}")

eot_id = encoder._special_tokens['<|endoftext|>']
token_bytes_list = []
for i in range(vocab_size):
    if i == eot_id:
        token_bytes_list.append(0)
    else:
        token_bytes_list.append(len(encoder.decode_single_token_bytes(i)))
token_bytes = torch.tensor(token_bytes_list, dtype=torch.int32, device=device)

# Build model
config = GPTConfig(vocab_size=vocab_size, dropout=args.dropout, xsa_mode=args.xsa_mode)
with torch.device("meta"):
    model = GPT(config)
model.to_empty(device=device)
model.init_weights()

# The fused fp8 MTP kernel has a compile-time-fixed vocab; the padded model vocab must match.
assert model.lm_head.weight.size(1) == CE_KERNEL_VOCAB_SIZE, (
    f"padded vocab {model.lm_head.weight.size(1)} != fused kernel VOCAB_SIZE {CE_KERNEL_VOCAB_SIZE}; "
    "the MTP CUDA kernel requires these to match")

param_counts = sum(p.numel() for p in model.parameters())
transformer_params = sum(p.numel() for p in model.transformer.h.parameters())
ve_params = sum(p.numel() for p in model.ve_projs.parameters())
lm_head_params = sum(p.numel() for p in model.lm_head.parameters())
other_params = param_counts - transformer_params - ve_params - lm_head_params
flops_per_token = model.estimate_flops()
print0(f"Parameters: {param_counts:,} (transformer: {transformer_params:,}, value_embeds: {ve_params:,}, lm_head: {lm_head_params:,}, other: {other_params:,})")
print0(f"FLOPs per token: {flops_per_token:e}")

# Compile
orig_model = model
model = torch.compile(model, dynamic=False)

selection_enabled = args.selection != "none"
influence_enabled = args.selection == "influence"
reference_model = None
if args.selection == "rho_logdet":
    assert args.rho_reference_model and os.path.isfile(args.rho_reference_model)
    with torch.device("meta"):
        reference_model = GPT(config)
    reference_model.to_empty(device=device)
    reference_model.init_weights()
    state = torch.load(args.rho_reference_model, map_location="cpu",
                       weights_only=True, mmap=True)
    reference_model.load_state_dict(state)
    del state
    reference_model.requires_grad_(False).eval()
    reference_model = torch.compile(reference_model, dynamic=False)

# Optimizer
optimizer = model.setup_optimizer()

# Batch sizing. One optimizer step is grad_accum_steps micro-batches of
# --device-batch-size sequences on each of the ranks; the two must divide exactly.
DEVICE_BATCH_SIZE = args.device_batch_size
assert DEVICE_BATCH_SIZE > 0, "--device-batch-size must be > 0"
assert TOTAL_BATCH_SIZE > 0, "--total-batch-size must be > 0"
tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN * ddp_world_size
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0, (
    f"--total-batch-size {TOTAL_BATCH_SIZE} is not a multiple of one micro-batch "
    f"({DEVICE_BATCH_SIZE} seq/rank x {MAX_SEQ_LEN} tok x {ddp_world_size} ranks = "
    f"{tokens_per_fwdbwd} tokens); adjust --device-batch-size")
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

# Dataloaders
_train_path = args.input_bin if args.input_bin else os.path.join(DATA_DIR, "fineweb_train.pt")
_val_path = args.input_val_bin if args.input_val_bin else os.path.join(DATA_DIR, "fineweb_val.pt")
real_micro_steps = (args.train_tokens // MAX_SEQ_LEN) // (DEVICE_BATCH_SIZE * ddp_world_size)
num_train_steps = real_micro_steps // grad_accum_steps
assert num_train_steps > 0, "not enough training data for a single optimizer step"
target_iterations = min(args.max_train_steps, num_train_steps) if args.max_train_steps > 0 else num_train_steps
seqs_per_micro = DEVICE_BATCH_SIZE * ddp_world_size
candidate_seqs = target_iterations * args.selection_candidates * seqs_per_micro
loader_token_budget = candidate_seqs * MAX_SEQ_LEN if selection_enabled else args.train_tokens
train_loader = DataLoader(_train_path, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, device=device,
                          token_budget=loader_token_budget)
build_val_loader = lambda: DataLoader(_val_path, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, device=device)
x, y = next(train_loader)

# Training config
if selection_enabled:
    assert args.selection_candidates >= 2
    assert grad_accum_steps == 1, "selection requires one optimizer micro-step"
    anchor_seqs = train_loader.pool.size(0) - candidate_seqs
    if influence_enabled:
        assert anchor_seqs >= seqs_per_micro
print0(f"Data pool: {train_loader.pool_tokens:,} tokens; training on {train_loader.total_tokens:,} (1 epoch)")
print0(f"Batch size: {TOTAL_BATCH_SIZE:,} tokens = {DEVICE_BATCH_SIZE} seq/rank x {ddp_world_size} ranks x {grad_accum_steps} accum")
print0(f"Training for {target_iterations} optimizer steps{'' if target_iterations == num_train_steps else f' (of {num_train_steps} in a full epoch)'}")
if args.max_train_steps > 0:
    print0(f"Stopping after max_train_steps={args.max_train_steps:,}")
print0(f"Eval set: {EVAL_TOKENS:,} tokens")


def get_lr_multiplier(it):
    warmup = round(WARMUP_RATIO * target_iterations)
    warmdown = round(WARMDOWN_RATIO * target_iterations)
    if warmup > 0 and it < warmup: return (it + 1) / warmup
    elif warmdown <= 0 or it <= target_iterations - warmdown: return 1.0
    else:
        progress = (target_iterations - it) / warmdown
        return progress + (1 - progress) * FINAL_LR_FRAC


# Both selectors use the same forward-only sketch of each sequence's last-layer
# gradient. The fixed maps have no learned parameters or proxy model.
if selection_enabled:
    assert args.rho_probe_stride > 0 and MAX_SEQ_LEN % args.rho_probe_stride == 0
    rng = torch.Generator(device="cpu").manual_seed(24680)
    feature_proj = (torch.randint(0, 2, (N_EMBD, args.rho_sketch_features),
                                  generator=rng).float() * 2 - 1)
    feature_proj = feature_proj.div_(math.sqrt(N_EMBD)).to(device)
    error_proj = (torch.randint(0, 2, (vocab_size, args.rho_sketch_errors),
                                generator=rng).float() * 2 - 1)
    error_proj = error_proj.div_(math.sqrt(args.rho_sketch_errors)).to(device)

anchor_mean = anchor_fisher = anchor_eta = None


@torch.no_grad()
def probe_stats(batch):
    bx, by = batch
    with autocast_ctx:
        hidden, logits = model(bx, probe_stride=args.rho_probe_stride)
    targets = by[:, ::args.rho_probe_stride]
    nll = F.cross_entropy(logits.flatten(0, 1), targets.flatten(),
                          reduction="none").view(targets.shape).mean(dim=1)
    residual = logits.softmax(dim=-1) @ error_proj - error_proj[targets]
    features = hidden.float() @ feature_proj
    sketch = torch.einsum("btf,bte->bfe", features, residual)
    return nll, sketch.div_(targets.size(1)).flatten(1)


@torch.no_grad()
def refresh_anchor(step_idx):
    global anchor_mean, anchor_fisher, anchor_eta
    refresh_idx = step_idx // args.selection_anchor_every
    span = anchor_seqs - seqs_per_micro + 1
    offset = (refresh_idx * seqs_per_micro * 17) % span
    start = candidate_seqs + offset + ddp_rank * DEVICE_BATCH_SIZE
    indices = torch.arange(start, start + DEVICE_BATCH_SIZE)
    _, sketch = probe_stats(train_loader.batch_from_indices(indices))
    count = torch.tensor(float(sketch.size(0)), device=device)
    sketch_sum = sketch.float().sum(dim=0)
    square_sum = sketch.float().square().sum(dim=0)
    dist.all_reduce(count)
    dist.all_reduce(sketch_sum)
    dist.all_reduce(square_sum)
    anchor_mean = sketch_sum / count
    anchor_fisher = (square_sum / count).clamp_min(1e-8)
    direction = anchor_fisher.rsqrt() * anchor_mean
    linear = torch.dot(anchor_mean, direction)
    curvature = torch.sum(anchor_fisher * direction.square()).clamp_min(1e-12)
    anchor_eta = (linear / curvature).clamp(0, 1e6)


@torch.no_grad()
def influence_greedy(sketch, select_count):
    directions = sketch.float() * anchor_fisher.rsqrt() / select_count
    weighted = directions * anchor_fisher
    self_curvature = (weighted * directions).sum(dim=1)
    linear = directions @ anchor_mean
    selected = []
    available = torch.ones(sketch.size(0), dtype=torch.bool, device=device)
    batch_direction = torch.zeros_like(anchor_mean)
    for _ in range(select_count):
        marginal = (anchor_eta * linear
                    - anchor_eta.square() * (weighted @ batch_direction)
                    - 0.5 * anchor_eta.square() * self_curvature)
        marginal.masked_fill_(~available, float("-inf"))
        winner = int(marginal.argmax())
        selected.append(winner)
        available[winner] = False
        batch_direction.add_(directions[winner])
    return torch.tensor(selected, device=device)


@torch.no_grad()
def rho_logdet_greedy(reducible, sketch, select_count):
    vectors = F.normalize(sketch.float(), dim=1)
    kernel = vectors @ vectors.T
    rho = (reducible - reducible.mean()) / reducible.std().clamp_min(1e-6)
    selected = []
    available = torch.ones(reducible.numel(), dtype=torch.bool, device=device)
    eta = args.rho_logdet_eta
    normalizer = 0.5 * math.log1p(eta)
    for _ in range(select_count):
        if selected:
            indices = torch.tensor(selected, device=device)
            chol = torch.linalg.cholesky(
                torch.eye(len(selected), device=device) + eta * kernel[indices][:, indices])
            solved = torch.linalg.solve_triangular(chol, eta * kernel[indices], upper=False)
            schur = 1 + eta * kernel.diag() - solved.square().sum(dim=0)
        else:
            schur = 1 + eta * kernel.diag()
        gain = 0.5 * schur.clamp_min(1e-8).log() / normalizer
        score = rho + args.rho_logdet_weight * gain
        score.masked_fill_(~available, float("-inf"))
        winner = int(score.argmax())
        selected.append(winner)
        available[winner] = False
    return torch.tensor(selected, device=device)


@torch.no_grad()
def select_batch(first_batch, step_idx):
    if influence_enabled and (anchor_mean is None or step_idx % args.selection_anchor_every == 0):
        refresh_anchor(step_idx)
    candidates = [first_batch]
    candidates.extend(next(train_loader) for _ in range(args.selection_candidates - 1))
    stats = [probe_stats(batch) for batch in candidates]
    local_nll = torch.cat([item[0] for item in stats])
    local_sketch = torch.cat([item[1] for item in stats]).float()
    local_packed = torch.cat([torch.cat([bx[:, :1], by], dim=1)
                              for bx, by in candidates])
    global_count = ddp_world_size * local_nll.numel()
    global_nll = torch.empty(global_count, device=device)
    global_sketch = torch.empty(global_count, local_sketch.size(1), device=device)
    global_packed = torch.empty(global_count, MAX_SEQ_LEN + 1,
                                dtype=local_packed.dtype, device=device)
    dist.all_gather_into_tensor(global_nll, local_nll.contiguous())
    dist.all_gather_into_tensor(global_sketch, local_sketch.contiguous())
    dist.all_gather_into_tensor(global_packed, local_packed.contiguous())
    select_count = seqs_per_micro
    if influence_enabled:
        selected = influence_greedy(global_sketch, select_count)
    else:
        with autocast_ctx:
            reference_logits = [reference_model(bx, probe_stride=args.rho_probe_stride)[1]
                                for bx, _ in candidates]
        targets = torch.cat([by[:, ::args.rho_probe_stride] for _, by in candidates])
        logits = torch.cat(reference_logits)
        local_reference_nll = F.cross_entropy(
            logits.flatten(0, 1), targets.flatten(), reduction="none"
        ).view(targets.shape).mean(dim=1)
        global_reference_nll = torch.empty_like(global_nll)
        dist.all_gather_into_tensor(global_reference_nll,
                                    local_reference_nll.contiguous())
        selected = rho_logdet_greedy(global_nll - global_reference_nll,
                                     global_sketch, select_count)
    rank_indices = selected[ddp_rank * DEVICE_BATCH_SIZE:(ddp_rank + 1) * DEVICE_BATCH_SIZE]
    packed = global_packed[rank_indices]
    return packed[:, :-1].contiguous(), packed[:, 1:].contiguous()

def get_muon_momentum(it):
    """Ramp Muon momentum 0.85 -> 0.95 over a fraction of training.

    Scales with the run length; a fixed step count would mean a different amount of
    warmup for every batch size, which silently confounds batch-size comparisons.
    """
    warmup = max(1, round(args.muon_warmup_ratio * target_iterations))
    frac = min(it / warmup, 1.0)
    return (1 - frac) * 0.85 + frac * 0.95

def get_mtp_weights(it):
    """Per-offset MTP loss weights at optimizer step `it`.

    Offset 0 (the real next token) is always weight 1.0. Extra offsets start at
    MTP_START_WEIGHTS and decay linearly to zero over staggered sub-windows of
    [0, mtp_anneal_frac]; the furthest-ahead offset dies first, so training ends as
    plain next-token prediction. Length stays fixed (= mtp_predict) so the fused
    kernel's grid and the compiled graph never need to change shape."""
    n = max(1, min(args.mtp_predict, MTP_MAX_PREDICT))
    w = [1.0]
    if n > 1:
        f = min(1.0, it / max(1, target_iterations))
        A = args.mtp_anneal_frac
        for k in range(1, n):
            seg_start = (n - 1 - k) / (n - 1) * A
            seg_end = (n - k) / (n - 1) * A
            if f <= seg_start:
                frac = 1.0
            elif f >= seg_end:
                frac = 0.0
            else:
                frac = 1.0 - (f - seg_start) / (seg_end - seg_start)
            w.append(MTP_START_WEIGHTS[k] * frac)
    return torch.tensor(w, device=device, dtype=torch.float32)

def run_eval(step):
    global min_val_bpb, min_val_loss
    model.eval()
    with autocast_ctx:
        bpb, loss = evaluate_bpb(model, build_val_loader(), eval_steps, token_bytes)
    print0(f"Step {step:05d} | Val BPB: {bpb:.6f} | Val Loss: {loss:.6f}")
    wandb_run.log({"step": step, "val/bpb": bpb, "val/loss": loss})
    if math.isnan(loss) or math.isinf(loss):
        # min() would silently keep the last finite value and report a diverged run as fine.
        raise RuntimeError(f"diverged: val loss is {loss} at step {step}")
    min_val_bpb = min(min_val_bpb, bpb)
    min_val_loss = min(min_val_loss, loss)
    model.train()
    return bpb, loss

# Training loop
step = 0
min_val_bpb = float("inf")
min_val_loss = float("inf")
smooth_train_loss = 0
total_training_time = 0
# Clamp to the val set's real length. The loader wraps rather than raising, so an
# eval_steps larger than it holds would silently score some sequences twice, and the
# metric would change with GPU count. Note EVAL_TOKENS/MAX_SEQ_LEN overcounts slightly
# because a sequence costs MAX_SEQ_LEN+1 tokens, so the default 10M already exceeds the
# 10M-token val file.
eval_steps = min(EVAL_TOKENS // (DEVICE_BATCH_SIZE * MAX_SEQ_LEN * ddp_world_size),
                 build_val_loader().num_steps)
assert eval_steps > 0, (
    f"--eval-tokens {EVAL_TOKENS} is too small for one eval batch "
    f"({DEVICE_BATCH_SIZE * MAX_SEQ_LEN * ddp_world_size} tokens)")
wall_clock_start = time.time()
precompile(model, x, y, get_mtp_weights(step))
val_bpb, val_loss = run_eval(step)

while step < target_iterations:
    # Training step
    synchronize()
    t0 = time.time()
    if selection_enabled:
        x, y = select_batch((x, y), step)
    mtp_w = get_mtp_weights(step)  # same weights across the grad-accum micro-steps
    train_loss = None
    for micro_step in range(grad_accum_steps):
        with autocast_ctx:
            # MTP path returns per-token weighted loss (B*T,); mean() reduces it as
            # before. During the MTP phase this loss is the weighted multi-offset sum,
            # so the logged value runs higher than the naive run until the extra
            # offsets anneal to zero.
            loss = model(x, y, mtp_weights=mtp_w).mean()
        # Average over micro-steps so the logged value covers the whole batch, not just
        # the last one. Still this rank's shard only; it is a display metric, and
        # all-reducing it would add a sync per step. The val loss is the real number.
        d = loss.detach() / grad_accum_steps
        train_loss = d if train_loss is None else train_loss + d
        (loss / grad_accum_steps).backward()
        x, y = next(train_loader)

    # Update optimizer
    lrm = get_lr_multiplier(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = get_muon_momentum(step)
    optimizer.step()
    model.zero_grad(set_to_none=True)
    train_loss_f = train_loss.item()
    synchronize()
    dt = time.time() - t0

    step += 1

    # Logging (train loss is smoothed for display only)
    smooth_beta = 0.9
    smooth_train_loss = smooth_beta * smooth_train_loss + (1 - smooth_beta) * train_loss_f
    debiased = smooth_train_loss / (1 - smooth_beta**step)
    pct = 100 * step / target_iterations
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt)
    mfu = 100 * flops_per_token * TOTAL_BATCH_SIZE / dt / (gpu_peak_flops * ddp_world_size)
    if step > 3:
        total_training_time += dt
    steps_done = step - 3
    eta_str = f" | eta: {(target_iterations - step) * total_training_time / steps_done / 60:.1f}m" if steps_done > 0 else ""
    print0(f"step {step:05d} ({pct:.2f}%) | loss: {debiased:.6f} | dt: {dt*1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f}%{eta_str}")
    wandb_run.log({
        "step": step,
        "train/loss": debiased,
        "train/lr_multiplier": lrm,
        "train/mfu": mfu,
    })

    if args.eval_every > 0 and step % args.eval_every == 0 and step < target_iterations:
        val_bpb, val_loss = run_eval(step)

    # GC management
    if step == 1:
        gc.collect(); gc.freeze(); gc.disable()

# Final evaluation
val_bpb, val_loss = run_eval(step)

# Summary
wall_clock_time = time.time() - wall_clock_start
print0(f"Wall clock time: {wall_clock_time/60:.2f}m")
print0(f"Peak memory: {get_max_memory() / 1024 / 1024:.2f} MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
final_train_loss = smooth_train_loss / (1 - 0.9**step) if step > 0 else float('inf')
print0(f"Final train loss: {final_train_loss:.6f}")
print0(f"Min val BPB: {min_val_bpb:.6f}")
print0(f"Min val Loss: {min_val_loss:.6f}")
wandb_run.summary["final_train_loss"] = final_train_loss
wandb_run.summary["best_val_loss"] = min_val_loss

if master_process:
    result = {
        # every flag, so a run is reproducible from its own result file
        "args": vars(args),
        # what actually ran, which is not always what was asked for
        "train_path": _train_path,
        "val_path": _val_path,
        "world_size": ddp_world_size,
        "device_batch_size": DEVICE_BATCH_SIZE,
        "grad_accum_steps": grad_accum_steps,
        "mtp_predict_effective": max(1, min(args.mtp_predict, len(MTP_START_WEIGHTS))),
        "seed": args.seed,
        "pool_tokens": train_loader.pool_tokens,
        "selected_tokens": train_loader.total_tokens,
        "effective_train_tokens": step * TOTAL_BATCH_SIZE,
        "steps": step,
        "steps_in_full_epoch": num_train_steps,
        "eval_steps": eval_steps,
        "eval_tokens_effective": eval_steps * DEVICE_BATCH_SIZE * MAX_SEQ_LEN * ddp_world_size,
        "val_bpb": val_bpb,
        "val_loss": val_loss,
        "best_val_bpb": min_val_bpb,
        "best_val_loss": min_val_loss,
        "wandb_url": getattr(wandb_run, "url", None),
    }
    with open(result_path, "w") as f:
        json.dump(result, f, indent=2)
    print0(f"Result saved to {result_path}")

# Save final model
if master_process and not args.no_save_model:
    print0(f"Saving model to {artifact_model_path}")
    torch.save({n: p.data.float().cpu() for n, p in orig_model.named_parameters()}, artifact_model_path)

print0(f"Min val BPB: {min_val_bpb:.6f} | Min val Loss: {min_val_loss:.6f}")
total_wall_time = time.time() - _script_start
print0(f"Total wall time: {total_wall_time:.2f}s ({total_wall_time/60:.2f}m)")

wandb_run.finish()
if dist.is_initialized():
    dist.destroy_process_group()
if artifacts_log_f is not None:
    sys.stdout.flush()
    sys.stderr.flush()
    sys.stdout = stdout_orig
    sys.stderr = stderr_orig
    artifacts_log_f.close()
