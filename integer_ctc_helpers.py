import torch
import math

# High-resolution LUT for log/exp operations (scaled by 1e6 for int32 precision)
LOG_LUT = None
EXP_LUT = None
LUT_MIN = -10.0
LUT_MAX = 10.0
LUT_STEP = 1e-6  # 10M entries
LUT_SCALE = 1e6


def build_lut():
    """Build LUTs for log and exp operations (scaled by 1e6)."""
    global LOG_LUT, EXP_LUT
    lut_size = int((LUT_MAX - LUT_MIN) / LUT_STEP) + 1
    
    # Log LUT: log(x) for x in [1e-6, 1e6] (avoid log(0))
    log_x = torch.linspace(1e-6, 1e6, lut_size)
    LOG_LUT = (torch.log(log_x) * LUT_SCALE).round().to(torch.int32)
    
    # Exp LUT: exp(x) for x in [-10, 10]
    exp_x = torch.linspace(LUT_MIN, LUT_MAX, lut_size)
    EXP_LUT = (torch.exp(exp_x) * LUT_SCALE).round().to(torch.int32)


def lut_log(x: torch.Tensor) -> torch.Tensor:
    """Integer-safe log using LUT (scaled by 1e6)."""
    global LOG_LUT
    if LOG_LUT is None:
        build_lut()
    assert LOG_LUT is not None, "LOG_LUT not initialized"
    
    # Scale input to LUT range and clamp
    x_scaled = x * LUT_SCALE
    x_clamped = torch.clamp(x_scaled, 1, LUT_SCALE * 1e6 - 1)
    indices = torch.bucketize(x_clamped, torch.linspace(1, LUT_SCALE * 1e6 - 1, LOG_LUT.shape[0]))
    return LOG_LUT[indices].to(x.dtype) / LUT_SCALE


def lut_exp(x: torch.Tensor) -> torch.Tensor:
    """Integer-safe exp using LUT (scaled by 1e6)."""
    global EXP_LUT
    if EXP_LUT is None:
        build_lut()
    assert EXP_LUT is not None, "EXP_LUT not initialized"
    
    # Scale input to LUT range and clamp
    x_scaled = torch.clamp(x, LUT_MIN, LUT_MAX) * LUT_SCALE
    indices = torch.bucketize(x_scaled, torch.linspace(LUT_MIN * LUT_SCALE, LUT_MAX * LUT_SCALE, EXP_LUT.shape[0]))
    return EXP_LUT[indices].to(x.dtype) / LUT_SCALE


def lut_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Integer-safe log-softmax using LUTs."""
    # Subtract max for numerical stability (integer-safe)
    logits_max = torch.max(logits, dim=-1, keepdim=True)[0]
    logits = logits - logits_max
    
    # LUT-based exp
    exp_logits = lut_exp(logits)
    sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
    
    # LUT-based log
    log_sum_exp = lut_log(sum_exp)
    return logits - log_sum_exp