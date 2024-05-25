"""LLaMA-style decoder: RMSNorm, RoPE, causal self-attention (GQA), SwiGLU, LM head."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinyllm.config import Config, ModelConfig


def precompute_rope(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Half-split RoPE tables: cos/sin of shape [max_seq_len, head_dim // 2]."""
    exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    inv_freq = 1.0 / (theta**exponent)
    positions = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    return freqs.cos().to(dtype), freqs.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate x ([B, H, T, hd]) at positions given by cos/sin ([T, hd/2]), half-split pairing."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    c = cos[None, None, :, :].to(dtype=x.dtype)
    s = sin[None, None, :, :].to(dtype=x.dtype)
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)


def cross_entropy(
    logits: torch.Tensor, labels: torch.Tensor, ignore_index: int = -1
) -> torch.Tensor:
    """Mean cross-entropy in fp32 over positions where labels != ignore_index."""
    vocab = logits.shape[-1]
    loss = F.cross_entropy(
        logits.reshape(-1, vocab).float(),
        labels.reshape(-1).long(),
        ignore_index=ignore_index,
    )
    return loss


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        xn = xf * torch.rsqrt(var + self.eps)
        return (xn * self.weight.float()).to(x.dtype)


class CausalSelfAttention(nn.Module):
    """Causal self-attention via SDPA; GQA by repeat_interleave on K/V (works on torch 2.3+)."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = nn.Dropout(cfg.dropout)
        self.wq = nn.Linear(cfg.d_model, cfg.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.d_model, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_head * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_head, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        present = (k, v)

        # GQA: expand K/V heads to match Q heads. `enable_gqa=` needs torch >= 2.5; keep the
        # manual path so the code runs on the 2.3.0+cu121 old-card stack as well.
        k_attn, v_attn = k, v
        if self.n_kv_heads != self.n_head:
            rep = self.n_head // self.n_kv_heads
            k_attn = k_attn.repeat_interleave(rep, dim=1)
            v_attn = v_attn.repeat_interleave(rep, dim=1)

        is_causal = past_kv is None and t > 1
        y = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=is_causal)
        y = y.transpose(1, 2).contiguous().view(b, t, self.n_head * self.head_dim)
        return self.dropout(self.wo(y)), present


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate = nn.Linear(cfg.d_model, cfg.hidden_dim, bias=False)
        self.up = nn.Linear(cfg.d_model, cfg.hidden_dim, bias=False)
        self.down = nn.Linear(cfg.hidden_dim, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.rmsnorm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.rmsnorm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        h, kv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x, kv


class Llama(nn.Module):
    """The decoder model. forward() returns (logits, loss, present_kv).

    `labels`, when given, has the same shape as `idx` (HF convention): loss compares
    logits[:, :-1] against labels[:, 1:], so a position labeled -1 is masked (prompt / padding).
    `present_kv` is a list of per-layer (k, v) tuples when use_cache=True, else None.
    """

    def __init__(self, cfg: Config | ModelConfig):
        super().__init__()
        mcfg = cfg.model if isinstance(cfg, Config) else cfg
        self.cfg = mcfg
        self.tie_embedding = mcfg.tie_embedding
        self.tok_emb = nn.Embedding(mcfg.vocab_size, mcfg.d_model)
        self.blocks = nn.ModuleList([Block(mcfg) for _ in range(mcfg.n_layer)])
        self.norm_f = RMSNorm(mcfg.d_model, mcfg.rmsnorm_eps)
        if mcfg.tie_embedding:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(mcfg.d_model, mcfg.vocab_size, bias=False)
        self.apply(self._init_weights)
        residual_std = 0.02 / math.sqrt(2 * mcfg.n_layer)
        for blk in self.blocks:
            nn.init.normal_(blk.attn.wo.weight, mean=0.0, std=residual_std)
            nn.init.normal_(blk.mlp.down.weight, mean=0.0, std=residual_std)
        self._rope_cache: dict[torch.device, tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _rope(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if device not in self._rope_cache:
            self._rope_cache[device] = precompute_rope(
                self.cfg.max_seq_len, self.cfg.head_dim, self.cfg.rope_theta, device=device
            )
        return self._rope_cache[device]

    def forward(
        self,
        idx: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        b, t = idx.shape
        if past_kv is not None and t != 1:
            raise ValueError("with past_kv only a single new token (t == 1) is supported")
        past_len = past_kv[0][0].shape[2] if past_kv else 0
        if past_len + t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence length {past_len + t} exceeds max_seq_len {self.cfg.max_seq_len}"
            )

        cos_full, sin_full = self._rope(idx.device)
        cos = cos_full[past_len : past_len + t]
        sin = sin_full[past_len : past_len + t]

        x = self.tok_emb(idx)
        present: list[tuple[torch.Tensor, torch.Tensor]] | None = [] if use_cache else None
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, past_kv=past_kv[i] if past_kv is not None else None)
            if present is not None:
                present.append(kv)
        x = self.norm_f(x)
        if self.lm_head is None:
            logits = F.linear(x, self.tok_emb.weight)
        else:
            logits = self.lm_head(x)

        loss = None
        if labels is not None:
            if labels.shape != idx.shape:
                raise ValueError(
                    f"labels shape {tuple(labels.shape)} != idx shape {tuple(idx.shape)}"
                )
            if t > 1:
                loss = cross_entropy(logits[:, :-1], labels[:, 1:])
            else:
                loss = cross_entropy(logits[:, :0], labels[:, :0])
        return logits, loss, present

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_k: int | None = None,
        top_p: float | None = None,
        seed: int | None = None,
        use_cache: bool = True,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive sampling from a prompt `idx` ([B, T]). Returns the full sequence."""
        was_training = self.training
        self.eval()
        try:
            generator = None
            if seed is not None:
                generator = torch.Generator(device=idx.device).manual_seed(seed)
            out = idx
            past: list[tuple[torch.Tensor, torch.Tensor]] | None = None
            for _ in range(max_new_tokens):
                if use_cache:
                    if past is None:
                        logits, _, present = self(out, use_cache=True)
                    else:
                        logits, _, present = self(out[:, -1:], past_kv=past, use_cache=True)
                    past = present
                else:
                    logits, _, _ = self(out)
                next_id = sample_token(logits[:, -1, :], temperature, top_k, top_p, generator)
                out = torch.cat((out, next_id), dim=1)
                if eos_id is not None and bool((next_id == eos_id).all()):
                    break
            return out
        finally:
            self.train(was_training)


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int | None = None,
    top_p: float | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Pick one token per row from logits [B, V]; returns [B, 1]."""
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scores = logits.float() / temperature
    if top_k is not None and top_k > 0:
        k = min(top_k, scores.shape[-1])
        vals, _ = torch.topk(scores, k)
        scores = scores.masked_fill(scores < vals[:, -1:], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        drop = cum - sorted_probs > top_p
        sorted_probs = sorted_probs.masked_fill(drop, 0.0)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1, generator=generator)
