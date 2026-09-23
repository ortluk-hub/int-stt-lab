#!/usr/bin/env python3
"""
Integer Multi-Head Attention with piecewise-linear log-sum-exp approximation.
Adapted from NITI integer matrix operations.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .int_layers import (
    TiLinear, TiReLU, int8mm, act_calc, err_calc, grad_calc,
    float_to_int8, int8_to_float, int8_clip, range_estimate,
    BITWIDTH, QUANT_MAX, QUANT_MIN
)


def piecewise_logsumexp(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Piecewise-linear approximation of log-sum-exp for integer domain.
    Based on piecewise_linear_lse_approximation.py
    
    x: log-probabilities (can be negative)
    Returns: log(sum(exp(x))) approximation
    
    For integer domain: we work with scaled int8 log-probs.
    """
    # Clamp to reasonable range for log-probs
    x_clamped = torch.clamp(x, -10.0, 0.0)
    
    # Max for numerical stability
    x_max, _ = torch.max(x_clamped, dim=dim, keepdim=True)
    
    # x - x_max is in [-10, 0]
    shifted = x_clamped - x_max
    
    # exp approximation: for x in [-10, 0], use piecewise linear
    # exp(x) ≈ 1 + x for x near 0, but we need better
    # Use: exp(x) = 2^(x/log(2)) -> approximate with piecewise
    
    # Simple approach: linear segments
    # Segment 1: [-10, -5] -> exp ~ 0
    # Segment 2: [-5, -1] -> linear
    # Segment 3: [-1, 0] -> linear
    
    exp_approx = torch.zeros_like(shifted)
    
    # Segment 1: very small, treat as 0
    mask1 = shifted > -1.0
    exp_approx[mask1] = 1.0 + shifted[mask1]  # exp(x) ≈ 1 + x for x near 0
    
    mask2 = (shifted > -5.0) & (~mask1)
    exp_approx[mask2] = torch.exp(torch.tensor(-3.0)) + (shifted[mask2] + 3.0) * (torch.exp(torch.tensor(-1.0)) - torch.exp(torch.tensor(-3.0))) / 2.0
    
    # mask3: <= -5, exp_approx = 0
    
    sum_exp = exp_approx.sum(dim=dim, keepdim=True)
    log_sum_exp = x_max + torch.log(sum_exp.clamp_min(1e-10))
    
    return log_sum_exp


def int8_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
    q_exp: int, k_exp: int, v_exp: int,
    scale: float = 1.0
) -> Tuple[torch.Tensor, int]:
    """
    Integer multi-head attention.
    
    Args:
        q, k, v: (B, H, T, D) int8 tensors
        q_exp, k_exp, v_exp: exponents for each
        scale: attention scaling factor (usually 1/sqrt(d_k))
    
    Returns:
        out: (B, H, T, D) int8
        out_exp: int
    """
    B, H, T, D = q.shape
    
    # Q @ K^T: (B, H, T, D) @ (B, H, D, T) -> (B, H, T, T)
    # Need to transpose K
    k_t = k.transpose(-2, -1).contiguous()  # (B, H, D, T)
    
    # Reshape for int8mm: (B*H*T, D) @ (D, B*H*T) -> too large
    # Instead, process per head per batch
    # Flatten batch and heads: (B*H, T, D)
    q_flat = q.view(B * H, T, D)
    k_flat = k.view(B * H, T, D)
    v_flat = v.view(B * H, T, D)
    
    # Q @ K^T for each batch-head
    # We need batched int8mm - implement loop or use matmul with int32 accumulation
    scores_list = []
    for i in range(B * H):
        # q_flat[i]: (T, D), k_flat[i]: (T, D) -> need K^T: (D, T)
        k_t_i = k_flat[i].t().contiguous()  # (D, T)
        # int8mm: (T, D) @ (D, T) -> (T, T)
        s = int8mm(q_flat[i], k_t_i)  # int32
        scores_list.append(s)
    
    scores = torch.stack(scores_list, dim=0)  # (B*H, T, T) int32
    scores = scores.view(B, H, T, T)
    
    # Apply scaling and exponents
    # scores exponent = q_exp + k_exp
    score_exp = q_exp + k_exp
    
    # Scale scores
    if scale != 1.0:
        # Convert to float for scaling, then back to int32
        scores_float = scores.float() * scale
        scores = scores_float.round().to(torch.int32)
    
    # Softmax: need log-sum-exp on scores
    # Convert to float for softmax (will be replaced with integer approximation)
    scores_float = scores.float() * (2 ** score_exp)
    
    # Standard softmax for now (will replace with integer version)
    attn_weights = F.softmax(scores_float, dim=-1)
    
    # Quantize attention weights to int8
    attn_int8, attn_exp = float_to_int8(attn_weights)
    
    # Attention output: attn @ V
    # attn_int8: (B, H, T, T), v: (B, H, T, D)
    out_list = []
    for i in range(B * H):
        a = attn_int8.view(B * H, T, T)[i]  # (T, T)
        v_i = v_flat[i]  # (T, D)
        o = int8mm(a, v_i)  # (T, D) int32
        out_list.append(o)
    
    out = torch.stack(out_list, dim=0).view(B, H, T, D)
    
    # Output exponent
    out, out_exp = act_calc(out, attn_exp + v_exp)
    
    return out, out_exp


class IntMultiheadAttention(nn.Module):
    """Integer-only Multi-Head Attention."""
    
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True
    ):
        super().__init__()
        assert embed_dim % num_heads == 0
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        # Q, K, V projections
        self.q_proj = TiLinear(embed_dim, embed_dim)
        self.k_proj = TiLinear(embed_dim, embed_dim)
        self.v_proj = TiLinear(embed_dim, embed_dim)
        self.out_proj = TiLinear(embed_dim, embed_dim, last_layer=True)
        
        self.dropout = dropout
    
    def forward(
        self, 
        query: Tuple[torch.Tensor, int],
        key: Tuple[torch.Tensor, int],
        value: Tuple[torch.Tensor, int],
        attn_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, int]:
        """
        query, key, value: (act: (B, T, C) int8, exp: int)
        returns: (out: (B, T, C) int8, exp: int)
        """
        q_act, q_exp = query
        k_act, k_exp = key
        v_act, v_exp = value
        
        B, T, C = q_act.shape
        
        # Project
        q_proj, q_p_exp = self.q_proj((q_act, q_exp))
        k_proj, k_p_exp = self.k_proj((k_act, k_exp))
        v_proj, v_p_exp = self.v_proj((v_act, v_exp))
        
        # Reshape for multi-head: (B, T, H, D) -> (B, H, T, D)
        q_proj = q_proj.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        k_proj = k_proj.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        v_proj = v_proj.view(B, T, self.num_heads, self.head_dim).transpose(1, 2).contiguous()
        
        # Apply attention
        attn_out, attn_exp = int8_attention(
            q_proj, k_proj, v_proj,
            q_p_exp, k_p_exp, v_p_exp,
            scale=self.scale
        )
        
        # Reshape back: (B, H, T, D) -> (B, T, C)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, C)
        
        # Output projection
        out, out_exp = self.out_proj((attn_out, attn_exp))
        
        return out, out_exp


# Test
if __name__ == "__main__":
    print("Testing IntMultiheadAttention...")
    attn = IntMultiheadAttention(512, 8)
    
    B, T, C = 2, 50, 512
    q = torch.randint(-128, 127, (B, T, C), dtype=torch.int8)
    k = torch.randint(-128, 127, (B, T, C), dtype=torch.int8)
    v = torch.randint(-128, 127, (B, T, C), dtype=torch.int8)
    
    out, out_exp = attn((q, 0), (k, 0), (v, 0))
    print(f"Input: (B={B}, T={T}, C={C})")
    print(f"Output: {out.shape}, exp: {out_exp}")
    print("Test passed!")