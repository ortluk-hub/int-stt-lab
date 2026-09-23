#!/usr/bin/env python3
"""
Integer Conformer Block components:
- Feed-Forward Network (FFN) with GLU
- Convolution Module
- LayerNorm (integer-compatible)
- Residual connections with LayerScale
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .int_layers import (
    TiLinear, TiReLU, TiConv1dFloatBackward, int8mm, act_calc, err_calc, grad_calc,
    float_to_int8, int8_to_float, int8_clip, range_estimate,
    BITWIDTH, QUANT_MAX, QUANT_MIN
)


class IntGLU(nn.Module):
    """Integer Gated Linear Unit: x * sigmoid(gate)"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.gate_proj = TiLinear(dim, dim)
        self.value_proj = TiLinear(dim, dim)
    
    def forward(self, input: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
        act_in, exp_in = input
        
        # Gate: sigmoid
        gate, gate_exp = self.gate_proj((act_in, exp_in))
        # Sigmoid approximation in integer domain
        # sigmoid(x) = 1 / (1 + exp(-x))
        # For int8: we approximate with piecewise linear
        gate_float = int8_to_float(gate, gate_exp)
        gate_sigmoid = torch.sigmoid(gate_float)
        gate_int8, gate_sig_exp = float_to_int8(gate_sigmoid)
        
        # Value
        value, value_exp = self.value_proj((act_in, exp_in))
        
        # Multiply: gate * value
        # Need to align exponents
        max_exp = max(gate_sig_exp, value_exp)
        if gate_sig_exp < max_exp:
            shift = max_exp - gate_sig_exp
            gate_int8 = (gate_int8.to(torch.int16) >> shift).to(torch.int8)
        if value_exp < max_exp:
            shift = max_exp - value_exp
            value = (value.to(torch.int16) >> shift).to(torch.int8)
        
        out_int32 = gate_int8.to(torch.int32) * value.to(torch.int32)
        out, out_exp = act_calc(out_int32, max_exp + 7)  # +7 for int8 range
        
        return out, out_exp


class IntLayerScale(nn.Module):
    """Integer LayerScale: scale * x where scale is learnable (stored as float for gradients)."""
    
    def __init__(self, dim: int, init_scale: float = 1e-4):
        super().__init__()
        self.scale = nn.Parameter(torch.full((dim,), init_scale), requires_grad=True)
    
    def forward(self, input: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
        act_in, exp_in = input
        # Convert scale to int8 for forward
        scale_int8, scale_exp = float_to_int8(self.scale)
        
        # out = act_in * scale
        # Align exponents
        max_exp = max(exp_in, scale_exp)
        if exp_in < max_exp:
            shift = max_exp - exp_in
            act_in = (act_in.to(torch.int16) >> shift).to(torch.int8)
        if scale_exp < max_exp:
            shift = max_exp - scale_exp
            scale_val = (scale_int8.to(torch.int16) >> shift).to(torch.int8)
        else:
            scale_val = scale_int8
        
        out_int32 = act_in.to(torch.int32) * scale_val.to(torch.int32)
        out, out_exp = act_calc(out_int32, max_exp + 7)
        
        return out, out_exp


class IntLayerNorm(nn.Module):
    """Integer LayerNorm using running statistics (no learnable affine for now)."""
    
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        
        # Running stats (float for accumulation)
        self.register_buffer('running_mean', torch.zeros(dim))
        self.register_buffer('running_var', torch.ones(dim))
        self.register_buffer('num_batches_tracked', torch.tensor(0, dtype=torch.long))
        self.momentum = 0.1
    
    def forward(self, input: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
        act_in, exp_in = input
        # Convert to float for normalization
        act_float = int8_to_float(act_in, exp_in)  # (B, T, dim)
        
        if self.training:
            # Compute batch statistics over batch and time dims
            mean = act_float.mean(dim=(0, 1), keepdim=False)  # (dim,)
            var = act_float.var(dim=(0, 1), unbiased=False, keepdim=False)  # (dim,)
            
            # Update running stats
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var, self.momentum)
                self.num_batches_tracked += 1
        else:
            mean = self.running_mean
            var = self.running_var
        
        # Normalize: (B, T, dim) - (dim,) / sqrt((dim,) + eps)
        act_norm = (act_float - mean) / torch.sqrt(var + self.eps)
        
        # Quantize back to int8
        act_int8, out_exp = float_to_int8(act_norm)
        
        return act_int8, out_exp


class IntResidual(nn.Module):
    """Integer residual connection: out = x + y (with exponent alignment)."""
    
    @staticmethod
    def add(x: Tuple[torch.Tensor, int], y: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
        x_act, x_exp = x
        y_act, y_exp = y
        
        # Align exponents
        max_exp = max(x_exp, y_exp)
        if x_exp < max_exp:
            shift = max_exp - x_exp
            x_act = (x_act.to(torch.int16) >> shift).to(torch.int8)
        if y_exp < max_exp:
            shift = max_exp - y_exp
            y_act = (y_act.to(torch.int16) >> shift).to(torch.int8)
        
        out_int32 = x_act.to(torch.int32) + y_act.to(torch.int32)
        out, out_exp = act_calc(out_int32, max_exp)
        
        return out, out_exp


class IntConformerBlock(nn.Module):
    """
    Integer Conformer Block:
    FFN1 -> MHSA -> ConvModule -> FFN2
    Each with residual + LayerScale + LayerNorm
    """
    
    def __init__(
        self,
        dim: int = 512,
        num_heads: int = 8,
        ffn_dim: int = 2048,
        conv_kernel: int = 31,
        dropout: float = 0.1
    ):
        super().__init__()
        self.dim = dim
        
        # FFN1
        self.ffn1_layer_norm = IntLayerNorm(dim)
        self.ffn1_1 = TiLinear(dim, ffn_dim)
        self.ffn1_relu = TiReLU()
        self.ffn1_2 = TiLinear(ffn_dim, dim)
        self.ffn1_scale = IntLayerScale(dim)
        
        # MHSA
        self.mhsa_layer_norm = IntLayerNorm(dim)
        self.mhsa = IntMultiheadAttention(dim, num_heads, dropout)
        self.mhsa_scale = IntLayerScale(dim)
        
        # Conv Module
        self.conv_layer_norm = IntLayerNorm(dim)
        self.conv_pw1 = TiConv1dFloatBackward(dim, dim * 2, kernel_size=1)
        self.conv_glu = IntGLU(dim * 2)
        self.conv_dw = TiConv1dFloatBackward(dim, dim, kernel_size=conv_kernel, 
                                              padding=conv_kernel//2, groups=dim)
        self.conv_bn = IntLayerNorm(dim)
        self.conv_pw2 = TiConv1dFloatBackward(dim, dim, kernel_size=1)
        self.conv_scale = IntLayerScale(dim)
        
        # FFN2
        self.ffn2_layer_norm = IntLayerNorm(dim)
        self.ffn2_1 = TiLinear(dim, ffn_dim)
        self.ffn2_relu = TiReLU()
        self.ffn2_2 = TiLinear(ffn_dim, dim)
        self.ffn2_scale = IntLayerScale(dim)
    
    def forward(self, input: Tuple[torch.Tensor, int]) -> Tuple[torch.Tensor, int]:
        x, exp = input
        
        # FFN1
        residual = (x, exp)
        x, exp = self.ffn1_layer_norm((x, exp))
        x, exp = self.ffn1_1((x, exp))
        x, exp = self.ffn1_relu((x, exp))
        x, exp = self.ffn1_2((x, exp))
        x, exp = self.ffn1_scale((x, exp))
        x, exp = IntResidual.add(residual, (x, exp))
        
        # MHSA
        residual = (x, exp)
        x, exp = self.mhsa_layer_norm((x, exp))
        x, exp = self.mhsa((x, exp), (x, exp), (x, exp))
        x, exp = self.mhsa_scale((x, exp))
        x, exp = IntResidual.add(residual, (x, exp))
        
        # Conv Module
        residual = (x, exp)
        x, exp = self.conv_layer_norm((x, exp))
        x, exp = self.conv_pw1((x, exp))
        x, exp = self.conv_glu((x, exp))
        x, exp = self.conv_dw((x, exp))
        x, exp = self.conv_bn((x, exp))
        x, exp = self.conv_pw2((x, exp))
        x, exp = self.conv_scale((x, exp))
        x, exp = IntResidual.add(residual, (x, exp))
        
        # FFN2
        residual = (x, exp)
        x, exp = self.ffn2_layer_norm((x, exp))
        x, exp = self.ffn2_1((x, exp))
        x, exp = self.ffn2_relu((x, exp))
        x, exp = self.ffn2_2((x, exp))
        x, exp = self.ffn2_scale((x, exp))
        x, exp = IntResidual.add(residual, (x, exp))
        
        return x, exp


# Need to import IntMultiheadAttention
from .int_attention import IntMultiheadAttention


# Test
if __name__ == "__main__":
    print("Testing IntConformerBlock...")
    block = IntConformerBlock(dim=512, num_heads=8)
    
    B, T, C = 2, 50, 512
    x = torch.randint(-128, 127, (B, T, C), dtype=torch.int8)
    
    out, out_exp = block((x, 0))
    print(f"Input: (B={B}, T={T}, C={C})")
    print(f"Output: {out.shape}, exp: {out_exp}")
    print("Test passed!")