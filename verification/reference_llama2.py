"""
Independent NumPy reference implementation of Llama-2 (stories15M.bin format)
and the four mechanistic interpretability interventions:
  1. Zero ablation (head slice -> 0 before W_O)
  2. Mean ablation (head slice -> corpus mean vector or scalar before W_O)
  3. Activation patching (position-scoped replacement from a source prompt run)
  4. Steering vector addition (residual stream += alpha * direction)

Written from the Llama-2 specification (Touvron et al., 2023) and Karpathy's
llama2.c binary checkpoint format using full-sequence (T, d) matrix operations,
independent of Vitro's single-token imperative TypeScript engine.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class Llama2Config:
    dim: int
    hidden_dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    vocab_size: int
    seq_len: int
    shared_weights: bool

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    @property
    def kv_dim(self) -> int:
        return (self.dim * self.n_kv_heads) // self.n_heads


@dataclass
class Llama2Weights:
    tok_embeddings: np.ndarray  # (vocab_size, dim)
    rms_att: np.ndarray         # (n_layers, dim)
    wq: np.ndarray              # (n_layers, dim, dim)
    wk: np.ndarray              # (n_layers, kv_dim, dim)
    wv: np.ndarray              # (n_layers, kv_dim, dim)
    wo: np.ndarray              # (n_layers, dim, dim)
    rms_ffn: np.ndarray         # (n_layers, dim)
    w1: np.ndarray              # (n_layers, hidden_dim, dim)
    w2: np.ndarray              # (n_layers, dim, hidden_dim)
    w3: np.ndarray              # (n_layers, hidden_dim, dim)
    rms_final: np.ndarray       # (dim,)
    wcls: np.ndarray            # (vocab_size, dim)


def load_checkpoint(path: Path) -> Tuple[Llama2Config, Llama2Weights]:
    raw = path.read_bytes()
    dim, hidden_dim, n_layers, n_heads, n_kv_heads, raw_vocab, seq_len = struct.unpack_from(
        "<7i", raw, 0
    )
    shared = raw_vocab > 0
    vocab_size = abs(raw_vocab)
    cfg = Llama2Config(
        dim=dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        vocab_size=vocab_size,
        seq_len=seq_len,
        shared_weights=shared,
    )

    floats = np.frombuffer(raw, dtype="<f4", offset=28)
    cursor = 0

    def take(shape: Tuple[int, ...]) -> np.ndarray:
        nonlocal cursor
        n = int(np.prod(shape))
        arr = floats[cursor : cursor + n].reshape(shape).astype(np.float32, copy=True)
        cursor += n
        return arr

    tok_embeddings = take((vocab_size, dim))
    rms_att = take((n_layers, dim))
    wq = take((n_layers, dim, dim))
    wk = take((n_layers, cfg.kv_dim, dim))
    wv = take((n_layers, cfg.kv_dim, dim))
    wo = take((n_layers, dim, dim))
    rms_ffn = take((n_layers, dim))
    w1 = take((n_layers, hidden_dim, dim))
    w2 = take((n_layers, dim, hidden_dim))
    w3 = take((n_layers, hidden_dim, dim))
    rms_final = take((dim,))

    # Legacy llama2.c checkpoints include precomputed RoPE cos/sin tables of
    # length seq_len * (head_dim // 2) each before any untied classifier.
    rope_table_floats = seq_len * (cfg.head_dim // 2) * 2
    if floats.size - cursor >= rope_table_floats:
        cursor += rope_table_floats

    wcls = tok_embeddings if shared else take((vocab_size, dim))

    return cfg, Llama2Weights(
        tok_embeddings=tok_embeddings,
        rms_att=rms_att,
        wq=wq,
        wk=wk,
        wv=wv,
        wo=wo,
        rms_ffn=rms_ffn,
        w1=w1,
        w2=w2,
        w3=w3,
        rms_final=rms_final,
        wcls=wcls,
    )


class SentencePieceBPE:
    """Independent reader/encoder for llama2.c's tokenizer.bin."""

    def __init__(self, path: Path, vocab_size: int = 32000) -> None:
        raw = path.read_bytes()
        offset = 4  # skip max_token_length (int32)
        self.pieces: List[str] = []
        self.scores: List[float] = []
        for _ in range(vocab_size):
            (score, byte_len) = struct.unpack_from("<fi", raw, offset)
            offset += 8
            piece = raw[offset : offset + byte_len].decode("utf-8", errors="replace")
            offset += byte_len
            self.pieces.append(piece)
            self.scores.append(score)
        self.lookup: Dict[str, int] = {p: i for i, p in enumerate(self.pieces)}

    def encode(self, text: str) -> List[int]:
        if text == "":
            return []
        # SentencePiece dummy prefix space (llama2.c convention)
        prefixed = " " + text
        tokens: List[int] = []
        # Convert each UTF-8 character (with <0xNN> byte fallback if absent)
        for idx, ch in enumerate(prefixed):
            if idx == 0 and ch == " " and " " in self.lookup:
                tokens.append(self.lookup[" "])
                continue
            tid = self.lookup.get(ch)
            if tid is not None:
                tokens.append(tid)
            else:
                for b in ch.encode("utf-8"):
                    tokens.append(self.lookup[f"<0x{b:02X}>"])

        # Greedy BPE merge by highest vocab score, breaking ties by first occurrence
        while len(tokens) >= 2:
            best_score = -1e10
            best_id = -1
            best_pos = -1
            for i in range(len(tokens) - 1):
                merged = self.pieces[tokens[i]] + self.pieces[tokens[i + 1]]
                mid = self.lookup.get(merged)
                if mid is not None and self.scores[mid] > best_score:
                    best_score = self.scores[mid]
                    best_id = mid
                    best_pos = i
            if best_pos == -1:
                break
            tokens = tokens[:best_pos] + [best_id] + tokens[best_pos + 2 :]
        return tokens


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """RMSNorm over the last axis in float32: x * rsqrt(mean(x^2) + eps) * weight."""
    x32 = x.astype(np.float32, copy=False)
    ms = np.mean(x32 * x32, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(ms + np.float32(eps))
    return (x32 * inv_rms) * weight


def apply_rope(x: np.ndarray, head_dim: int) -> np.ndarray:
    """
    Apply interleaved RoPE to shape (T, n_heads, head_dim).
    Pair (2i, 2i+1) rotates by angle p * 10000^(-2i / head_dim).
    """
    seq_len = x.shape[0]
    half = head_dim // 2
    freqs = (np.float32(1.0) / (np.float32(10000.0) ** (np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim))))
    positions = np.arange(seq_len, dtype=np.float32)[:, None]
    angles = positions * freqs[None, :]  # (T, half)
    cos = np.cos(angles).astype(np.float32)[:, None, :]  # (T, 1, half)
    sin = np.sin(angles).astype(np.float32)[:, None, :]  # (T, 1, half)

    even = x[..., 0::2]
    odd = x[..., 1::2]
    out = np.empty_like(x, dtype=np.float32)
    out[..., 0::2] = even * cos - odd * sin
    out[..., 1::2] = even * sin + odd * cos
    return out


HookCallback = Callable[[np.ndarray], np.ndarray]


def forward_sequence(
    token_ids: List[int],
    cfg: Llama2Config,
    w: Llama2Weights,
    hooks: Optional[Dict[str, HookCallback]] = None,
    capture: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Full-sequence causal forward pass over token_ids of length T.
    Every intermediate tensor has leading dimension T: (T, dim) or (T, hidden_dim).
    Returns logits of shape (T, vocab_size) in float32.
    """
    hooks = hooks or {}

    def run_hook(name: str, arr: np.ndarray) -> np.ndarray:
        if capture is not None:
            capture[name] = arr.copy()
        fn = hooks.get(name)
        if fn is not None:
            arr = fn(arr.copy()).astype(np.float32, copy=False)
        return arr

    t_len = len(token_ids)
    h_dim = cfg.head_dim
    kv_repeat = cfg.n_heads // cfg.n_kv_heads

    # 1. Token embeddings: (T, dim)
    x = w.tok_embeddings[np.array(token_ids, dtype=np.int64)].copy()
    x = run_hook("embed", x)

    # Causal mask: upper triangle above diagonal is -inf
    causal_mask = np.triu(np.full((t_len, t_len), -np.inf, dtype=np.float32), k=1)

    for l in range(cfg.n_layers):
        # Attention pre-norm
        xb = rms_norm(x, w.rms_att[l])
        xb = run_hook(f"layer.{l}.attn.pre", xb)

        # Linear projections: (T, dim) @ (out, dim)^T -> (T, out)
        q = xb @ w.wq[l].T
        k = xb @ w.wk[l].T
        v = xb @ w.wv[l].T

        # RoPE before Q/K hooks (matching Llama-2 post-RoPE query/key convention)
        q = apply_rope(q.reshape(t_len, cfg.n_heads, h_dim), h_dim).reshape(t_len, cfg.dim)
        k = apply_rope(k.reshape(t_len, cfg.n_kv_heads, h_dim), h_dim).reshape(t_len, cfg.kv_dim)

        q = run_hook(f"layer.{l}.attn.q", q)
        k = run_hook(f"layer.{l}.attn.k", k)
        v = run_hook(f"layer.{l}.attn.v", v)

        # Reshape for multi-head causal attention: (H, T, head_dim)
        qh = q.reshape(t_len, cfg.n_heads, h_dim).transpose(1, 0, 2)
        kh = k.reshape(t_len, cfg.n_kv_heads, h_dim).transpose(1, 0, 2)
        vh = v.reshape(t_len, cfg.n_kv_heads, h_dim).transpose(1, 0, 2)
        if kv_repeat > 1:
            kh = np.repeat(kh, kv_repeat, axis=0)
            vh = np.repeat(vh, kv_repeat, axis=0)

        scale = np.float32(1.0 / np.sqrt(float(h_dim)))
        scores = (qh @ kh.transpose(0, 2, 1)) * scale + causal_mask[None, :, :]
        scores_max = np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores - scores_max).astype(np.float32)
        probs = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True, dtype=np.float32)
        probs = run_hook(f"layer.{l}.attn.scores", probs)

        # Weighted value sum per head -> concatenate heads to (T, dim) BEFORE W_o
        head_out = (probs @ vh).transpose(1, 0, 2).reshape(t_len, cfg.dim)
        head_out = run_hook(f"layer.{l}.attn.head_out", head_out)

        attn_out = head_out @ w.wo[l].T
        attn_out = run_hook(f"layer.{l}.attn.out", attn_out)

        x = x + attn_out
        x = run_hook(f"layer.{l}.attn.resid", x)

        # Feed-forward SwiGLU block
        fb = rms_norm(x, w.rms_ffn[l])
        fb = run_hook(f"layer.{l}.ffn.pre", fb)

        gate = fb @ w.w1[l].T
        gate = run_hook(f"layer.{l}.ffn.gate", gate)

        up = fb @ w.w3[l].T
        up = run_hook(f"layer.{l}.ffn.up", up)

        silu_gate = gate / (np.float32(1.0) + np.exp(-gate).astype(np.float32))
        hidden = (silu_gate * up).astype(np.float32)
        hidden = run_hook(f"layer.{l}.ffn.swiglu", hidden)

        ffn_out = hidden @ w.w2[l].T
        ffn_out = run_hook(f"layer.{l}.ffn.out", ffn_out)

        x = x + ffn_out
        x = run_hook(f"layer.{l}.ffn.resid", x)

    x_final = rms_norm(x, w.rms_final)
    x_final = run_hook("final_norm", x_final)

    logits = x_final @ w.wcls.T
    logits = run_hook("logits", logits)
    return logits


# ── Independent Intervention Builders ────────────────────────────────────────

def make_zero_ablate_head(head: int, head_dim: int = 48) -> HookCallback:
    """Sets head slice [h*head_dim : (h+1)*head_dim] to 0 across all positions."""
    s, e = head * head_dim, (head + 1) * head_dim

    def hook(z: np.ndarray) -> np.ndarray:
        z[:, s:e] = np.float32(0.0)
        return z

    return hook


def make_mean_ablate_head(head: int, mean_vec: np.ndarray, head_dim: int = 48) -> HookCallback:
    """Replaces head slice [h*head_dim : (h+1)*head_dim] with mean_vec across all positions."""
    s, e = head * head_dim, (head + 1) * head_dim
    m = np.asarray(mean_vec, dtype=np.float32)

    def hook(z: np.ndarray) -> np.ndarray:
        z[:, s:e] = m
        return z

    return hook


def make_patch_activation_at_pos(pos: int, source_vec: np.ndarray) -> HookCallback:
    """
    Standard causal-tracing activation patch (Meng et al., 2022):
    replaces activation ONLY at token position `pos` with `source_vec`,
    leaving all earlier/later positions at this layer untouched.
    """
    src = np.asarray(source_vec, dtype=np.float32)

    def hook(act: np.ndarray) -> np.ndarray:
        act[pos, :] = src
        return act

    return hook


def make_steering_vector(vector: np.ndarray, alpha: float) -> HookCallback:
    """Adds alpha * vector to the activation across all token positions."""
    scaled = np.float32(alpha) * np.asarray(vector, dtype=np.float32)

    def hook(act: np.ndarray) -> np.ndarray:
        return act + scaled

    return hook
