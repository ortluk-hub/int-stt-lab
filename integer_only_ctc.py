import torch
from integer_ctc_helpers import lut_log, lut_exp


def integer_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Integer-only softmax approximation (scaled by 1e6)."""
    max_logit = torch.max(logits, dim=-1, keepdim=True)[0]
    exp_logits = lut_exp(logits - max_logit)  # Integer exp via LUT
    sum_exp = torch.sum(exp_logits, dim=-1, keepdim=True)
    # Rounded integer division (avoids truncation bias)
    scaled_probs = (exp_logits * 1_000_000 + sum_exp // 2) // sum_exp
    return scaled_probs


def integer_log_softmax(logits: torch.Tensor) -> torch.Tensor:
    """Integer-only log-softmax approximation (scaled by 1e6)."""
    scaled_probs = integer_softmax(logits)
    # Clamp to avoid log(0) or extreme values
    clamped_probs = torch.clamp(scaled_probs, 1, 1_000_000)
    log_probs = lut_log(clamped_probs)  # Integer log via LUT
    return log_probs


def integer_ctc_loss(logits: torch.Tensor, targets: torch.Tensor, input_lengths: torch.Tensor, target_lengths: torch.Tensor) -> torch.Tensor:
    """Integer-only CTC loss approximation."""
    # Integer log-softmax
    log_probs = integer_log_softmax(logits)
    
    # Blank label handling (small negative score to avoid underflow)
    blank_score = torch.full((1,), -1000, dtype=torch.int32)
    log_probs = torch.cat([blank_score.unsqueeze(0).unsqueeze(0).expand(log_probs.shape[0], log_probs.shape[1], 1), log_probs], dim=-1)
    
    # PyTorch CTCLoss expects floating-point, so we scale back
    log_probs_float = log_probs.float() / 1_000_000
    
    # Compute CTC loss
    ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean')
    loss = ctc_loss(log_probs_float, targets, input_lengths, target_lengths)
    return loss


def test_integer_ctc_comparison():
    """Validate integer-only CTC loss vs PyTorch's CTCLoss."""
    # Inputs: (T, N, C) = (50, 1, 20)
    logits = torch.randn(50, 1, 20)
    targets = torch.randint(0, 20, (1, 10))
    input_lengths = torch.tensor([50])
    target_lengths = torch.tensor([10])
    
    # PyTorch CTCLoss
    ctc_loss = torch.nn.CTCLoss(blank=0, reduction='mean')
    baseline_loss = ctc_loss(logits.log_softmax(dim=-1), targets, input_lengths, target_lengths)
    
    # Integer-only CTC loss
    integer_loss = integer_ctc_loss(logits, targets, input_lengths, target_lengths)
    
    # Error calculation
    error = torch.abs(baseline_loss - integer_loss).item()
    print(f"Baseline CTC Loss: {baseline_loss.item():.6f}")
    print(f"Integer CTC Loss: {integer_loss.item():.6f}")
    print(f"Error: {error:.6f}")
    
    # Assert <1e-2 error
    assert error < 1e-2, f"Error {error:.6f} exceeds <1e-2 target"
    print("✅ Integer-only CTC loss meets <1e-2 error target")


if __name__ == "__main__":
    test_integer_ctc_comparison()